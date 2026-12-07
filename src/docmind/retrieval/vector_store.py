"""Dense vector stores: exact in-memory (numpy) and Qdrant."""

import json
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np
from qdrant_client import QdrantClient, models

from docmind.embeddings import Vectors


class VectorStore(Protocol):
    def add(self, ids: Sequence[str], vectors: Vectors) -> None: ...

    def search(self, query: Vectors, k: int) -> list[tuple[str, float]]: ...

    def count(self) -> int: ...


class InMemoryVectorStore:
    """Exact cosine search over normalized vectors; equivalent to FAISS IndexFlatIP."""

    def __init__(self, dim: int):
        self.dim = dim
        self._ids: list[str] = []
        self._matrix = np.zeros((0, dim), dtype=np.float32)

    def add(self, ids: Sequence[str], vectors: Vectors) -> None:
        if len(ids) != len(vectors):
            raise ValueError("ids and vectors length mismatch")
        self._ids.extend(ids)
        self._matrix = np.vstack([self._matrix, vectors.astype(np.float32)])

    def search(self, query: Vectors, k: int) -> list[tuple[str, float]]:
        if not self._ids:
            return []
        scores = self._matrix @ query
        top = np.argsort(-scores)[:k]
        return [(self._ids[i], float(scores[i])) for i in top]

    def count(self) -> int:
        return len(self._ids)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "vectors.npy", self._matrix)
        (directory / "vector_ids.json").write_text(json.dumps(self._ids), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path, dim: int) -> "InMemoryVectorStore":
        store = cls(dim)
        if (directory / "vectors.npy").exists():
            matrix = np.load(directory / "vectors.npy")
            if matrix.shape[1] == dim:
                store._matrix = matrix
                store._ids = json.loads((directory / "vector_ids.json").read_text("utf-8"))
        return store


class QdrantVectorStore:
    """Qdrant-backed store. Point ids are UUID5 of the chunk id; chunk id kept in payload."""

    def __init__(self, client: QdrantClient, collection: str, dim: int):
        self._client = client
        self._collection = collection
        if not client.collection_exists(collection):
            client.create_collection(
                collection,
                vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
            )

    def add(self, ids: Sequence[str], vectors: Vectors) -> None:
        points = [
            models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, cid)),
                vector=vec.tolist(),
                payload={"chunk_id": cid},
            )
            for cid, vec in zip(ids, vectors, strict=True)
        ]
        if points:
            self._client.upsert(self._collection, points=points)

    def search(self, query: Vectors, k: int) -> list[tuple[str, float]]:
        hits = self._client.query_points(self._collection, query=query.tolist(), limit=k).points
        return [(str((h.payload or {})["chunk_id"]), float(h.score)) for h in hits]

    def count(self) -> int:
        return self._client.count(self._collection).count
