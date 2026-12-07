"""Text embedders. All return L2-normalized float32 vectors, so dot product = cosine."""

import hashlib
from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from docmind.textutils import tokenize

Vectors = NDArray[np.float32]


class Embedder(Protocol):
    dim: int

    def embed_documents(self, texts: Sequence[str]) -> Vectors: ...

    def embed_query(self, text: str) -> Vectors: ...


def _normalize(m: NDArray[Any]) -> Vectors:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    out: Vectors = (m / np.maximum(norms, 1e-12)).astype(np.float32)
    return out


class E5Embedder:
    """multilingual-e5 models expect 'query: ' / 'passage: ' prefixes."""

    def __init__(self, model_name: str = "intfloat/multilingual-e5-small", batch_size: int = 32):
        from sentence_transformers import SentenceTransformer  # heavy import, keep lazy

        self._model = SentenceTransformer(model_name, device="cpu")
        self._batch_size = batch_size
        dim = (
            self._model.get_embedding_dimension()  # sentence-transformers >= 5
            if hasattr(self._model, "get_embedding_dimension")
            else self._model.get_sentence_embedding_dimension()
        )
        if dim is None:
            raise ValueError(f"{model_name} does not report an embedding dimension")
        self.dim = int(dim)

    def _encode(self, texts: list[str]) -> Vectors:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vecs = self._model.encode(
            texts, batch_size=self._batch_size, normalize_embeddings=True, convert_to_numpy=True
        )
        out: Vectors = np.asarray(vecs, dtype=np.float32)
        return out

    def embed_documents(self, texts: Sequence[str]) -> Vectors:
        return self._encode([f"passage: {t}" for t in texts])

    def embed_query(self, text: str) -> Vectors:
        out: Vectors = self._encode([f"query: {text}"])[0]
        return out


class HashingEmbedder:
    """Deterministic, dependency-free bag-of-words embedder for tests and offline use."""

    def __init__(self, dim: int = 256):
        self.dim = dim

    def _vector(self, text: str) -> NDArray[np.float64]:
        v = np.zeros(self.dim)
        for tok in tokenize(text):
            h = int.from_bytes(hashlib.md5(tok.encode()).digest()[:8], "little")
            v[h % self.dim] += 1.0
        return v

    def embed_documents(self, texts: Sequence[str]) -> Vectors:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return _normalize(np.stack([self._vector(t) for t in texts]))

    def embed_query(self, text: str) -> Vectors:
        out: Vectors = _normalize(self._vector(text)[None, :])[0]
        return out
