"""Composition root — build and wire the default object graph (ports -> adapters)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .adapters.claude_code import ClaudeCodeSource
from .adapters.cli.interactive import InteractiveSelector
from .application.query_service import QueryService
from .application.service import ExtractionService
from .domain.classify import HeuristicClassifier

if TYPE_CHECKING:
    from pathlib import Path

    from .ports.retriever import Retriever
    from .ports.selector import ConversationSelector
    from .ports.source import TranscriptSource


def build_source(projects_dir: Path | None = None) -> TranscriptSource:
    return ClaudeCodeSource(projects_dir)


def build_service(source: TranscriptSource | None = None) -> ExtractionService:
    return ExtractionService(source or build_source(), HeuristicClassifier())


def build_retriever(*, mode: str = "auto", embedder: str = "local", reindex: bool = False, warn=None) -> Retriever:
    """Build a retriever.

    mode: 'lexical' (BM25 only), 'semantic' (embeddings only), 'hybrid' (both),
          or 'auto' (hybrid if a semantic backend is available, else BM25 silently).
    Explicit 'semantic'/'hybrid' raise if the backend is missing; 'auto' degrades.
    """
    from .adapters.retrievers import BM25Retriever, HybridRetriever

    lexical = BM25Retriever()
    if mode == "lexical":
        return lexical

    try:
        # Lazy: keep numpy / torch / openai off the default import path.
        from .adapters.embedders import build_embedder
        from .adapters.index_store import NumpyFileStore
        from .adapters.retrievers.semantic import SemanticRetriever

        semantic = SemanticRetriever(build_embedder(embedder), NumpyFileStore(), reindex=reindex)
    except (ImportError, RuntimeError, ValueError) as exc:
        hint = "semantic search needs an extra: uv tool install '.[semantic-local]'  (or '.[semantic-openai]')"
        if mode in ("semantic", "hybrid"):
            raise RuntimeError(f"{exc}\n{hint}") from exc
        if warn:
            warn(f"semantic backend unavailable ({exc}); using BM25. {hint}")
        return lexical  # auto -> degrade to BM25

    if mode == "semantic":
        return semantic
    return HybridRetriever(lexical, semantic)


def build_query_service(source: TranscriptSource | None = None, *, retriever: Retriever | None = None) -> QueryService:
    return QueryService(build_service(source), retriever or build_retriever())


def build_selector() -> ConversationSelector:
    return InteractiveSelector()


# Future driving adapter: adapters/mcp/ — an MCP server that builds the same
# ExtractionService (and a QueryService) here and exposes them as tools.
