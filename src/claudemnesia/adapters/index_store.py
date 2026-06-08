"""NumpyFileStore — the embedding cache. A file, not a database.

One compressed .npz per (conversation, model) under a user cache dir (NOT in
~/.claude). Holds the (N, dim) matrix plus the per-turn text hashes that drive
incremental, staleness-aware regeneration.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from ..ports.embedding import Embedder, IndexStore


def default_cache_dir() -> Path:
    """Where embedding caches live ($CLAUDEMNESIA_CACHE, else an OS cache dir)."""
    env = os.environ.get("CLAUDEMNESIA_CACHE")
    if env:
        return Path(env)
    if os.name == "nt":
        root = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(root) / "claudemnesia" / "cache"
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "claudemnesia"


class NumpyFileStore(IndexStore):
    def __init__(self, cache_dir: Path | None = None):
        self.dir = Path(cache_dir) if cache_dir else default_cache_dir()

    def _path(self, session_id: str, embedder: Embedder) -> Path:
        return self.dir / f"{session_id}.{embedder.key}.npz"

    def load(self, session_id: str, embedder: Embedder) -> dict[str, np.ndarray] | None:
        path = self._path(session_id, embedder)
        if not path.exists():
            return None
        try:
            data = np.load(path, allow_pickle=False)
        except (OSError, ValueError, EOFError):
            return None
        if str(data["model_id"]) != embedder.model_id or int(data["dim"]) != embedder.dim:
            return None  # model changed -> ignore stale cache
        vectors, keys = data["vectors"], data["keys"]
        return {str(k): vectors[i] for i, k in enumerate(keys)}

    def save(self, session_id: str, embedder: Embedder, cache: dict[str, np.ndarray]) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        keys = list(cache.keys())
        vectors = np.stack([cache[k] for k in keys]) if keys else np.zeros((0, embedder.dim), dtype="float32")
        np.savez(
            self._path(session_id, embedder),
            vectors=vectors.astype("float32"),
            keys=np.array(keys),
            model_id=np.array(embedder.model_id),
            dim=np.array(embedder.dim),
        )

    def clear(self, session_id: str, embedder: Embedder) -> None:
        self._path(session_id, embedder).unlink(missing_ok=True)
