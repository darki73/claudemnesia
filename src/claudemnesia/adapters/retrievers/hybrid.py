"""HybridRetriever — fuse lexical (BM25) and semantic rankings with Reciprocal Rank
Fusion. RRF combines *ranks*, not raw scores, so BM25 and cosine magnitudes never
need to be reconciled. Robust and parameter-light.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ...domain.search import SearchHit
from ...ports.retriever import Retriever

if TYPE_CHECKING:
    from ...domain.models import Conversation


class HybridRetriever(Retriever):
    name = "hybrid"

    def __init__(self, lexical: Retriever, semantic: Retriever, *, rrf_k: int = 60, pool: int = 50):
        self.lexical = lexical
        self.semantic = semantic
        self.rrf_k = rrf_k
        self.pool = pool

    def search(self, conversation: Conversation, query: str, *, k: int = 10) -> list[SearchHit]:
        pool = max(self.pool, k * 3)
        rankings = [self.lexical.search(conversation, query, k=pool), self.semantic.search(conversation, query, k=pool)]

        fused: dict[int, dict] = {}
        for hits in rankings:
            for rank, hit in enumerate(hits):
                entry = fused.setdefault(hit.message.index, {"hit": hit, "score": 0.0})
                entry["score"] += 1.0 / (self.rrf_k + rank + 1)
                # Prefer the snippet that highlights query terms (the lexical one).
                if not entry["hit"].matched_terms and hit.matched_terms:
                    entry["hit"] = hit

        ranked = sorted(fused.values(), key=lambda e: e["score"], reverse=True)[:k]
        # Raw RRF scores are tiny (max 2/(rrf_k+1) ≈ 0.033) and read as "bad". Normalize
        # to 0-1 where 1.0 == top rank in BOTH retrievers, so the number is interpretable.
        norm = (self.rrf_k + 1) / 2.0
        return [
            SearchHit(
                message=e["hit"].message,
                score=round(e["score"] * norm, 4),
                snippet=e["hit"].snippet,
                matched_terms=e["hit"].matched_terms,
            )
            for e in ranked
        ]
