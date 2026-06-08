"""SemanticRetriever — embeddings + brute-force cosine. No vector DB.

Per-turn vectors are cached and regenerated incrementally: only turns whose text
hash is absent from the cache get re-embedded, so growth/edits are cheap and the
cache never goes stale. `reindex=True` forces a full rebuild.
"""

from __future__ import annotations

import hashlib
import logging
from typing import TYPE_CHECKING

import numpy as np

from ...domain.search import SearchHit, make_snippet, searchable_text, tokenize
from ...ports.retriever import Retriever

if TYPE_CHECKING:
    from ...domain.models import Conversation
    from ...ports.embedding import Embedder, IndexStore

log = logging.getLogger("claudemnesia.semantic")


def _hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8", "ignore"), usedforsecurity=False).hexdigest()[:16]


class SemanticRetriever(Retriever):
    name = "semantic"

    def __init__(self, embedder: Embedder, store: IndexStore, *, reindex: bool = False):
        self.embedder = embedder
        self.store = store
        self.reindex = reindex

    def search(self, conversation: Conversation, query: str, *, k: int = 10) -> list[SearchHit]:
        messages = conversation.messages
        if not messages:
            return []
        texts = [searchable_text(m) for m in messages]
        hashes = [_hash(t) for t in texts]
        session = conversation.session_id or "adhoc"

        cache = {} if self.reindex else (self.store.load(session, self.embedder) or {})
        missing = [i for i, h in enumerate(hashes) if h not in cache]
        if missing:
            verb = "rebuilding" if self.reindex else ("embedding" if not cache else "updating")
            log.info(
                "%s %d/%d turns with %s (cached afterwards)", verb, len(missing), len(texts), self.embedder.model_id
            )
            vectors = self.embedder.embed([texts[i] for i in missing])
            for j, i in enumerate(missing):
                cache[hashes[i]] = np.asarray(vectors[j], dtype="float32")

        # Prune to current turns; persist if anything changed.
        current = {h: cache[h] for h in hashes if h in cache}
        if missing or len(current) != len(cache):
            self.store.save(session, self.embedder, current)

        matrix = np.stack([current[h] for h in hashes])  # (N, dim), aligned to messages
        q = np.asarray(self.embedder.embed([query])[0], dtype="float32")
        scores = matrix @ q  # cosine (vectors normalized)
        order = np.argsort(scores)[::-1][:k]

        q_terms = tokenize(query)
        return [
            SearchHit(message=messages[i], score=round(float(scores[i]), 3), snippet=make_snippet(texts[i], q_terms))
            for i in order
            if scores[i] > 0
        ]
