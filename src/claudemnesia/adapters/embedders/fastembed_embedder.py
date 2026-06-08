"""Local embedder via fastembed (Qdrant) — purpose-built fast retrieval embeddings.

Uses ONNX Runtime, NO torch, so it loads in ~1-2s (vs ~15-30s for
sentence-transformers/torch). fastembed handles model download/caching, tokenization,
pooling and normalization. Default model is a small, strong retrieval model.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np

from ...ports.embedding import Embedder

log = logging.getLogger("claudemnesia.embedder")

_HINT = "fastembed is not installed (it provides fast, torch-free embeddings).\n    uv pip install fastembed"


def _models_dir() -> str:
    """A persistent place to cache model files (fastembed defaults to %TEMP%)."""
    base = os.environ.get("CLAUDEMNESIA_MODELS") or os.environ.get("LOCALAPPDATA") or str(Path.home() / ".cache")
    path = Path(base) / "claudemnesia" / "models"
    path.mkdir(parents=True, exist_ok=True)
    return str(path)


# all-MiniLM-L6-v2: a small (384-dim), fast, well-established retrieval model. Override
# per-deployment with $CLAUDEMNESIA_MODEL (e.g. a BGE model for higher MTEB scores).
_DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class FastEmbedEmbedder(Embedder):
    def __init__(self, model_name: str | None = None, cache_dir: str | None = None):
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:
            raise ImportError(_HINT) from exc
        model_name = model_name or os.environ.get("CLAUDEMNESIA_MODEL") or _DEFAULT_MODEL
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        log.info("fastembed: loading %s", model_name)
        self._model = TextEmbedding(model_name=model_name, cache_dir=cache_dir or _models_dir())
        self.model_id = f"fastembed:{model_name}"
        self.dim = int(self.embed(["dimension probe"]).shape[1])
        log.info("fastembed: ready (dim=%d)", self.dim)

    def embed(self, texts: list[str]):
        vecs = np.asarray(list(self._model.embed(list(texts))), dtype="float32")
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9  # cosine == dot
        return vecs
