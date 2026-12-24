"""Dense vector stores: exact in-memory (numpy) and Qdrant."""

import json
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from qdrant_client import QdrantClient, models

from docmind.embeddings import Vectors

Payload = dict[str, Any]


class VectorStore(Protocol):
    def add(
        self, ids: Sequence[str], vectors: Vectors, payloads: Sequence[Payload] | None = None
    ) -> None:
        """`payloads` (the chunks) are kept by stores that outlive this process."""

    def delete(self, ids: Sequence[str]) -> None: ...

    def search(self, query: Vectors, k: int) -> list[tuple[str, float]]: ...

    def count(self) -> int: ...


class InMemoryVectorStore:
    """Exact cosine search over normalized vectors; equivalent to FAISS IndexFlatIP."""

    def __init__(self, dim: int):
        self.dim = dim
        # (ids, matrix) in one attribute, swapped atomically: searches run on other threads
        # while documents are added or deleted. Writers are serialized by the service lock.
        self._rows: tuple[list[str], Vectors] = ([], np.zeros((0, dim), dtype=np.float32))

    def add(
        self, ids: Sequence[str], vectors: Vectors, payloads: Sequence[Payload] | None = None
    ) -> None:
        if len(ids) != len(vectors):
            raise ValueError("ids and vectors length mismatch")
        old_ids, matrix = self._rows
        self._rows = ([*old_ids, *ids], np.vstack([matrix, vectors.astype(np.float32)]))

    def delete(self, ids: Sequence[str]) -> None:
        gone = set(ids)
        old_ids, matrix = self._rows
        keep = [i for i, cid in enumerate(old_ids) if cid not in gone]
        self._rows = ([old_ids[i] for i in keep], matrix[keep])

    def search(self, query: Vectors, k: int) -> list[tuple[str, float]]:
        ids, matrix = self._rows
        if not ids:
            return []
        scores = matrix @ query
        top = np.argsort(-scores)[:k]
        return [(ids[i], float(scores[i])) for i in top]

    def count(self) -> int:
        return len(self._rows[0])

    @property
    def ids(self) -> list[str]:
        return list(self._rows[0])

    def save(self, directory: Path) -> None:
        ids, matrix = self._rows
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "vectors.npy", matrix)
        (directory / "vector_ids.json").write_text(json.dumps(ids), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path, dim: int) -> "InMemoryVectorStore":
        store = cls(dim)
        if (directory / "vectors.npy").exists():
            matrix = np.load(directory / "vectors.npy")
            if matrix.shape[1] == dim:
                ids = json.loads((directory / "vector_ids.json").read_text("utf-8"))
                store._rows = (ids, matrix)
        return store


class QdrantVectorStore:
    """Qdrant-backed store. Point ids are UUID5 of the chunk id. The payload holds the whole
    chunk, so the collection alone is enough to restore the index after a restart."""

    def __init__(self, client: QdrantClient, collection: str, dim: int):
        self._client = client
        self._collection = collection
        if not client.collection_exists(collection):
            client.create_collection(
                collection,
                vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
            )

    @staticmethod
    def _point_id(chunk_id: str) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))

    def delete(self, ids: Sequence[str]) -> None:
        if ids:
            self._client.delete(self._collection, points_selector=[self._point_id(i) for i in ids])

    def add(
        self, ids: Sequence[str], vectors: Vectors, payloads: Sequence[Payload] | None = None
    ) -> None:
        points = [
            models.PointStruct(
                id=self._point_id(cid),
                vector=vec.tolist(),
                payload={**payload, "chunk_id": cid},
            )
            for cid, vec, payload in zip(ids, vectors, payloads or [{}] * len(ids), strict=True)
        ]
        if points:
            self._client.upsert(self._collection, points=points)

    def search(self, query: Vectors, k: int) -> list[tuple[str, float]]:
        hits = self._client.query_points(self._collection, query=query.tolist(), limit=k).points
        return [(str((h.payload or {})["chunk_id"]), float(h.score)) for h in hits]

    def count(self) -> int:
        return self._client.count(self._collection).count

    def payloads(self) -> list[Payload]:
        """Payloads of every point in the collection."""
        out: list[Payload] = []
        offset = None
        while True:
            points, offset = self._client.scroll(self._collection, limit=256, offset=offset)
            out += [p.payload or {} for p in points]
            if offset is None:
                return out
