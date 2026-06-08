"""Port: rank a conversation's turns against a query.

Adapters: BM25Retriever (lexical, now); a SemanticRetriever (embeddings) and a
HybridRetriever can implement the same interface later — callers don't change.
The MCP server's `search`/`recall` tools will call this through QueryService.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..domain.models import Conversation
    from ..domain.search import SearchHit


class Retriever(ABC):
    name: str = "?"

    @abstractmethod
    def search(self, conversation: Conversation, query: str, *, k: int = 10) -> list[SearchHit]:
        """Return up to k turns most relevant to query, best first."""
