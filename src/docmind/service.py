"""DocMind service: wires ingestion, retrieval and generation, and persists the index."""

import json
import logging
import threading
import time
from pathlib import Path

from pydantic import BaseModel
from qdrant_client import QdrantClient

from docmind.chunking import Chunk, chunk_document
from docmind.config import Settings
from docmind.embeddings import E5Embedder, Embedder, HashingEmbedder
from docmind.ingest import Document, load_bytes, load_path
from docmind.llm import AnswerGenerator, LLMClient, build_llm, cited_markers
from docmind.retrieval import (
    HybridRetriever,
    InMemoryVectorStore,
    QdrantVectorStore,
    RetrievalMode,
    VectorStore,
)

log = logging.getLogger(__name__)
CHUNKS_FILE = "chunks.jsonl"


class IngestResult(BaseModel):
    doc_id: str
    source: str
    chunks: int
    skipped: bool = False


class Citation(BaseModel):
    marker: int
    cited: bool
    chunk_id: str
    source: str
    page: int
    score: float
    snippet: str


class QueryResult(BaseModel):
    answer: str
    citations: list[Citation]
    mode: RetrievalMode
    generator: str
    latency_ms: float


class DocMindService:
    def __init__(
        self,
        embedder: Embedder,
        store: VectorStore,
        llm: LLMClient | None,
        settings: Settings,
        persist_dir: Path | None = None,
    ):
        self.settings = settings
        self._store = store
        self._persist_dir = persist_dir
        self.retriever = HybridRetriever(embedder, store, rrf_k=settings.rrf_k)
        self.generator = AnswerGenerator(llm)
        self._lock = threading.Lock()
        self._load_chunks()

    @classmethod
    def from_settings(cls, settings: Settings) -> "DocMindService":
        embedder: Embedder = (
            E5Embedder(settings.embedding_model)
            if settings.embedding_backend == "e5"
            else HashingEmbedder()
        )
        store: VectorStore
        if settings.vector_backend == "qdrant":
            client = QdrantClient(url=settings.qdrant_url or "http://localhost:6333")
            store = QdrantVectorStore(client, settings.qdrant_collection, embedder.dim)
        else:
            store = InMemoryVectorStore.load(settings.index_dir, embedder.dim)
        return cls(embedder, store, build_llm(settings), settings, settings.index_dir)

    # ---- persistence -------------------------------------------------------------------

    def _load_chunks(self) -> None:
        if self._persist_dir is None or not (self._persist_dir / CHUNKS_FILE).exists():
            return
        lines = (self._persist_dir / CHUNKS_FILE).read_text("utf-8").splitlines()
        chunks = [Chunk.model_validate_json(line) for line in lines if line.strip()]
        if self._store.count() != len(chunks):
            log.warning("Index out of sync (%d vectors, %d chunks); starting empty.",
                        self._store.count(), len(chunks))  # fmt: skip
            return
        self.retriever.load_chunks(chunks)

    def _persist(self) -> None:
        if self._persist_dir is None:
            return
        self._persist_dir.mkdir(parents=True, exist_ok=True)
        lines = (json.dumps(c.model_dump(), ensure_ascii=False) for c in self.retriever.chunks)
        (self._persist_dir / CHUNKS_FILE).write_text("\n".join(lines) + "\n", encoding="utf-8")
        if isinstance(self._store, InMemoryVectorStore):
            self._store.save(self._persist_dir)

    # ---- ingestion ---------------------------------------------------------------------

    def ingest_document(self, doc: Document) -> IngestResult:
        with self._lock:
            if self.retriever.has_doc(doc.doc_id):
                return IngestResult(doc_id=doc.doc_id, source=doc.source, chunks=0, skipped=True)
            chunks = chunk_document(doc, self.settings.chunk_size, self.settings.chunk_overlap)
            self.retriever.add(chunks)
            self._persist()
        return IngestResult(doc_id=doc.doc_id, source=doc.source, chunks=len(chunks))

    def ingest_bytes(self, data: bytes, filename: str) -> IngestResult:
        return self.ingest_document(load_bytes(data, filename))

    def ingest_path(self, path: Path) -> IngestResult:
        return self.ingest_document(load_path(path))

    # ---- query -------------------------------------------------------------------------

    def query(
        self, question: str, top_k: int | None = None, mode: RetrievalMode = "hybrid"
    ) -> QueryResult:
        start = time.perf_counter()
        contexts = self.retriever.retrieve(question, top_k or self.settings.top_k, mode)
        answer = self.generator.generate(question, contexts)
        cited = cited_markers(answer)
        citations = [
            Citation(
                marker=i,
                cited=i in cited,
                chunk_id=c.chunk.chunk_id,
                source=c.chunk.source,
                page=c.chunk.page,
                score=round(c.score, 4),
                snippet=c.chunk.text[:300],
            )
            for i, c in enumerate(contexts, 1)
        ]
        return QueryResult(
            answer=answer,
            citations=citations,
            mode=mode,
            generator=self.generator.mode,
            latency_ms=round((time.perf_counter() - start) * 1000, 1),
        )
