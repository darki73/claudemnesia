"""Retrieval adapters. BM25 + Hybrid are dependency-free; semantic is imported
lazily (it needs numpy + an embedder) only when actually selected."""

from .hybrid import HybridRetriever
from .lexical import BM25Retriever

__all__ = ["BM25Retriever", "HybridRetriever"]
