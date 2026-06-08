"""QueryService — recall use-cases over a conversation.

The CLI's `--search` and the MCP server's `recall` tool both call this. It extracts the
lean conversation, delegates ranking to a Retriever, then applies optional scope filters
(role / turn-range / since-last-compact) so a recall can be narrowed to "just what's new".
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..domain import navigate
from ..domain.policy import ExtractionPolicy

if TYPE_CHECKING:
    from ..domain.models import ConversationRef, Role
    from ..domain.search import SearchHit
    from ..ports.retriever import Retriever
    from .service import ExtractionService


class QueryService:
    def __init__(self, extraction: ExtractionService, retriever: Retriever):
        self.extraction = extraction
        self.retriever = retriever

    def search(
        self,
        ref: ConversationRef,
        query: str,
        *,
        k: int = 10,
        policy: ExtractionPolicy | None = None,
        role: Role | None = None,
        after: int = -1,
        before: int = -1,
        since_compact: bool = False,
    ) -> list[SearchHit]:
        conversation = self.extraction.extract(ref, policy or ExtractionPolicy())

        # When scoping, over-fetch then post-filter — this keeps ranking and the embedding
        # cache (keyed on the full conversation) untouched, unlike pre-filtering the corpus.
        scoped = role is not None or after >= 0 or before >= 0 or since_compact
        hits = self.retriever.search(conversation, query, k=max(k * 5, 50) if scoped else k)

        if since_compact:
            marker, after_turns = navigate.since_last_compact(conversation)
            if marker is not None and after_turns:  # no compaction => no extra filter
                after = max(after, after_turns[0].index - 1)
        if role is not None:
            hits = [h for h in hits if h.message.role is role]
        if after >= 0:
            hits = [h for h in hits if h.message.index > after]
        if before >= 0:
            hits = [h for h in hits if h.message.index < before]
        return hits[:k]

    def search_across(
        self, refs: list[ConversationRef], query: str, *, k: int = 10, policy: ExtractionPolicy | None = None
    ) -> list[tuple[ConversationRef, SearchHit]]:
        """Rank turns across MANY conversations; return the global top-k as (ref, hit).
        Each conversation is searched independently (reusing its own embedding cache), then
        results are merged by score. A broken/empty transcript is skipped, not fatal.

        Caveat: lexical (BM25) scores are corpus-relative, so cross-conversation ordering is
        approximate in lexical mode; semantic/hybrid scores are more comparable across
        conversations. Cross-conversation ordering is therefore only approximate — treat
        the top results as candidates to read and judge, not a hard ranking."""
        policy = policy or ExtractionPolicy()
        merged: list[tuple[ConversationRef, SearchHit]] = []
        for ref in refs:
            try:
                merged.extend((ref, h) for h in self.search(ref, query, k=k, policy=policy))
            except Exception:
                continue
        merged.sort(key=lambda rh: rh[1].score, reverse=True)
        return merged[:k]
