"""BM25 lexical retriever — pure stdlib. Recomputed per query; at conversation
scale (hundreds-thousands of turns) that's sub-second, so no index/vector DB needed."""

from __future__ import annotations

import math
from collections import Counter
from typing import TYPE_CHECKING

from ...domain.search import SearchHit, make_snippet, searchable_text, tokenize
from ...ports.retriever import Retriever

if TYPE_CHECKING:
    from ...domain.models import Conversation


class BM25Retriever(Retriever):
    name = "bm25"

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b

    def search(self, conversation: Conversation, query: str, *, k: int = 10) -> list[SearchHit]:
        messages = conversation.messages
        texts = [searchable_text(m) for m in messages]
        docs = [tokenize(t) for t in texts]
        n = len(docs)
        if n == 0:
            return []

        q_terms = list(dict.fromkeys(tokenize(query)))
        if not q_terms:
            return []

        df: Counter[str] = Counter()
        for toks in docs:
            df.update(set(toks))
        avgdl = sum(len(toks) for toks in docs) / n
        idf = {t: math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5)) for t in q_terms if df.get(t)}
        if not idf:
            return []

        scored: list[tuple[float, int, list[str]]] = []
        for i, toks in enumerate(docs):
            if not toks:
                continue
            tf = Counter(toks)
            dl = len(toks)
            score = 0.0
            matched: list[str] = []
            for t, weight in idf.items():
                f = tf.get(t, 0)
                if not f:
                    continue
                score += weight * (f * (self.k1 + 1)) / (f + self.k1 * (1 - self.b + self.b * dl / avgdl))
                matched.append(t)
            if score > 0:
                scored.append((score, i, matched))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            SearchHit(
                message=messages[i],
                score=round(score, 3),
                snippet=make_snippet(texts[i], matched),
                matched_terms=matched,
            )
            for score, i, matched in scored[:k]
        ]
