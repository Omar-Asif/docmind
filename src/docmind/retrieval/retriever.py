"""Dense + BM25 hybrid retrieval fused with RRF."""

from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel

from docmind.chunking import Chunk
from docmind.embeddings import Embedder
from docmind.retrieval.bm25 import BM25Index
from docmind.retrieval.fusion import reciprocal_rank_fusion
from docmind.retrieval.vector_store import VectorStore

RetrievalMode = Literal["dense", "bm25", "hybrid"]


class ScoredChunk(BaseModel):
    chunk: Chunk
    score: float


class HybridRetriever:
    def __init__(
        self,
        embedder: Embedder,
        store: VectorStore,
        rrf_k: int = 60,
        candidate_multiplier: int = 4,
    ):
        self._embedder = embedder
        self._store = store
        self._bm25 = BM25Index()
        self._chunks: dict[str, Chunk] = {}
        self._rrf_k = rrf_k
        self._candidate_multiplier = candidate_multiplier

    @property
    def chunks(self) -> list[Chunk]:
        return list(self._chunks.values())

    def has_doc(self, doc_id: str) -> bool:
        return any(c.doc_id == doc_id for c in self._chunks.values())

    def load_chunks(self, chunks: Sequence[Chunk]) -> None:
        """Register chunks whose vectors are already in the store (e.g. after restart)."""
        self._chunks.update({c.chunk_id: c for c in chunks})
        self._rebuild_bm25()

    def add(self, chunks: Sequence[Chunk]) -> None:
        new = [c for c in chunks if c.chunk_id not in self._chunks]
        if not new:
            return
        vectors = self._embedder.embed_documents([c.text for c in new])
        self._store.add([c.chunk_id for c in new], vectors)
        self.load_chunks(new)

    def _rebuild_bm25(self) -> None:
        ids = list(self._chunks)
        self._bm25.build(ids, [self._chunks[i].text for i in ids])

    def _dense(self, query: str, k: int) -> list[tuple[str, float]]:
        return self._store.search(self._embedder.embed_query(query), k)

    def retrieve(self, query: str, k: int = 5, mode: RetrievalMode = "hybrid") -> list[ScoredChunk]:
        if mode == "dense":
            ranked = self._dense(query, k)
        elif mode == "bm25":
            ranked = self._bm25.search(query, k)
        else:
            n = k * self._candidate_multiplier
            dense_ids = [i for i, _ in self._dense(query, n)]
            sparse_ids = [i for i, _ in self._bm25.search(query, n)]
            ranked = reciprocal_rank_fusion([dense_ids, sparse_ids], self._rrf_k)[:k]
        return [ScoredChunk(chunk=self._chunks[i], score=s) for i, s in ranked if i in self._chunks]
