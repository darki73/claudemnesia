"""Embedder adapters. Heavy/optional deps are imported lazily, per chosen backend,
so the default (BM25) CLI never pays for numpy / torch / openai."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ...ports.embedding import Embedder


def build_embedder(kind: str = "local", **kwargs) -> Embedder:
    if kind in ("local", "fastembed"):
        from .fastembed_embedder import FastEmbedEmbedder

        return FastEmbedEmbedder(**kwargs)
    if kind in ("torch", "st", "sentence-transformers"):
        from .sentence_transformer import SentenceTransformerEmbedder

        return SentenceTransformerEmbedder(**kwargs)
    if kind == "openai":
        from .openai_embedder import OpenAIEmbedder

        return OpenAIEmbedder(**kwargs)
    raise ValueError(f"unknown embedder {kind!r}; choose 'local', 'torch', or 'openai'")


__all__ = ["build_embedder"]
