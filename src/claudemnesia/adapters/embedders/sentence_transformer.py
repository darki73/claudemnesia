"""Local embedder via sentence-transformers — private, free, heavier dependency."""

from __future__ import annotations

from ...ports.embedding import Embedder

_HINT = (
    "sentence-transformers is not installed. Install the extra:\n"
    "    uv tool install '.[semantic-local]'   (or: uv pip install sentence-transformers)"
)


class SentenceTransformerEmbedder(Embedder):
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(_HINT) from exc
        self._model = SentenceTransformer(model_name)
        self.model_id = f"st:{model_name}"
        try:
            self.dim = int(self._model.get_embedding_dimension())  # newer API
        except AttributeError:
            self.dim = int(self._model.get_sentence_embedding_dimension())  # older API

    def embed(self, texts: list[str]):
        return self._model.encode(
            list(texts),
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype("float32")
