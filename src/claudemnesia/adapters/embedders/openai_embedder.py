"""OpenAI embedder — feather-light dependency, but data leaves the machine.

(Anthropic has no embeddings endpoint, so semantic recall uses an external provider
or the local model.) Needs OPENAI_API_KEY.
"""

from __future__ import annotations

import os

from ...ports.embedding import Embedder

_DIMS = {"text-embedding-3-small": 1536, "text-embedding-3-large": 3072, "text-embedding-ada-002": 1536}
_HINT = (
    "openai is not installed. Install the extra:\n"
    "    uv tool install '.[semantic-openai]'   (or: uv pip install openai)"
)


class OpenAIEmbedder(Embedder):
    def __init__(self, model: str = "text-embedding-3-small", api_key: str | None = None, batch_size: int = 256):
        self.model = model
        self.model_id = f"openai:{model}"
        self.dim = _DIMS.get(model, 1536)
        self.batch_size = batch_size
        self._api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not self._api_key:
            raise RuntimeError("OPENAI_API_KEY is not set (or pass api_key=...).")

    def embed(self, texts: list[str]):
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError(_HINT) from exc
        import numpy as np

        client = OpenAI(api_key=self._api_key)
        texts = [t if t.strip() else " " for t in texts]  # API rejects empty strings
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            resp = client.embeddings.create(model=self.model, input=texts[i : i + self.batch_size])
            vectors.extend(d.embedding for d in resp.data)
        arr = np.asarray(vectors, dtype="float32")
        arr /= np.linalg.norm(arr, axis=1, keepdims=True) + 1e-9
        return arr
