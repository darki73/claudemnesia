"""Ports for semantic retrieval: turn text into vectors, and cache them.

Deliberately numpy-free at the interface level (vectors are `Any`) so importing the
ports never drags in numpy — only the concrete adapters do, and only when chosen.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import Any


class Embedder(ABC):
    """Turns texts into L2-normalized embedding vectors (so cosine == dot product)."""

    model_id: str = "?"
    dim: int = 0

    @property
    def key(self) -> str:
        """Filesystem-safe id for cache filenames (distinguishes models)."""
        return re.sub(r"[^A-Za-z0-9]+", "-", self.model_id).strip("-")

    @abstractmethod
    def embed(self, texts: list[str]) -> Any:
        """Return an (N, dim) float32 array of normalized embeddings."""


class IndexStore(ABC):
    """Persists embedding vectors keyed by a hash of each turn's text (staleness)."""

    @abstractmethod
    def load(self, session_id: str, embedder: Embedder) -> dict[str, Any] | None:
        """Return {text_hash: vector} for a cache matching (model_id, dim), else None."""

    @abstractmethod
    def save(self, session_id: str, embedder: Embedder, cache: dict[str, Any]) -> None: ...

    @abstractmethod
    def clear(self, session_id: str, embedder: Embedder) -> None: ...
