"""Text embeddings for semantic search (fastembed, ONNX; no PyTorch).

BAAI/bge-small-en-v1.5: 384 dimensions, normalised, MIT licence. Items and
queries go through the same model. The model is loaded on first use, so the
API starts fast and keyword-only deployments never load it.
"""
import os

MODEL = "BAAI/bge-small-en-v1.5"
DIM = 384


class FastEmbedder:
    def __init__(self, model: str = MODEL, cache_dir: str | None = None):
        self.model_name, self._model = model, None
        self.cache_dir = cache_dir or os.environ.get("FASTEMBED_CACHE_PATH")

    def _load(self):
        if self._model is None:
            from fastembed import TextEmbedding
            self._model = TextEmbedding(model_name=self.model_name, cache_dir=self.cache_dir)
        return self._model

    def embed(self, texts: list[str], batch_size: int = 256) -> list[list[float]]:
        return [v.tolist() for v in self._load().embed(texts, batch_size=batch_size)]


def to_pgvector(v) -> str:
    """pgvector text format, so no extra Python driver package is needed."""
    return "[" + ",".join(f"{x:.6f}" for x in v) + "]"
