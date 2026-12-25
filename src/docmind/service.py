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
from docmind.grounding import GroundingChecker, GroundingReport
from docmind.ingest import Document, load_bytes, load_path
from docmind.llm import AnswerGenerator, LLMClient, QueryRewriter, build_llm, cited_markers
from docmind.retrieval import (
    CrossEncoderReranker,
    HybridRetriever,
    InMemoryVectorStore,
    QdrantVectorStore,
    Reranker,
    RetrievalMode,
    ScoredChunk,
    VectorStore,
)
from docmind.retrieval import rerank as _rerank
from docmind.telemetry import Usage, track_usage

log = logging.getLogger(__name__)
CHUNKS_FILE = "chunks.jsonl"


class IngestResult(BaseModel):
    doc_id: str
    source: str
    chunks: int
    skipped: bool = False


class DocumentInfo(BaseModel):
    doc_id: str
    source: str
    chunks: int
    pages: int  # highest page number with text
    langs: list[str]


class Citation(BaseModel):
    marker: int
    cited: bool
    chunk_id: str
    source: str
    page: int
    score: float
    snippet: str  # start of the passage
    text: str  # the whole passage, as the LLM saw it


class QueryResult(BaseModel):
    answer: str
    citations: list[Citation]
    mode: RetrievalMode
    reranked: bool
    search_queries: list[str]  # the question first, then any LLM rewrites
    generator: str
    grounding: GroundingReport | None  # None for extractive answers or when disabled
    latency_ms: float
    timings_ms: dict[str, float]
    usage: Usage = Usage()


class SearchResult(BaseModel):
    contexts: list[ScoredChunk]
    search_queries: list[str]
    reranked: bool
    timings_ms: dict[str, float]


class _Timer:
    """Collects per-stage wall-clock timings in milliseconds."""

    def __init__(self) -> None:
        self.timings: dict[str, float] = {}
        self._start = self._last = time.perf_counter()

    def lap(self, stage: str) -> None:
        now = time.perf_counter()
        self.timings[stage] = round((now - self._last) * 1000, 1)
        self._last = now

    def total(self) -> float:
        return round((time.perf_counter() - self._start) * 1000, 1)


class DocMindService:
    def __init__(
        self,
        embedder: Embedder,
        store: VectorStore,
        llm: LLMClient | None,
        settings: Settings,
        persist_dir: Path | None = None,
        reranker: Reranker | None = None,
    ):
        self.settings = settings
        self._store = store
        self._persist_dir = persist_dir
        self.retriever = HybridRetriever(embedder, store, rrf_k=settings.rrf_k)
        self.reranker = reranker
        self.rewriter = QueryRewriter(llm) if llm is not None else None
        self.generator = AnswerGenerator(llm)
        self.grounding = GroundingChecker(reranker, settings.grounding_min_support)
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
        reranker = (
            CrossEncoderReranker(settings.rerank_model)
            if settings.reranker == "cross_encoder"
            else None
        )
        return cls(embedder, store, build_llm(settings), settings, settings.index_dir, reranker)

    # ---- persistence -------------------------------------------------------------------

    def _load_chunks(self) -> None:
        if isinstance(self._store, QdrantVectorStore):
            self._load_from_qdrant(self._store)
            return
        if self._persist_dir is None or not (self._persist_dir / CHUNKS_FILE).exists():
            return
        lines = (self._persist_dir / CHUNKS_FILE).read_text("utf-8").splitlines()
        chunks = [Chunk.model_validate_json(line) for line in lines if line.strip()]
        if isinstance(self._store, InMemoryVectorStore):
            stored = self._store.ids
            if sorted(stored) != sorted(c.chunk_id for c in chunks):
                # e.g. the process died between the two writes, or the embedder changed
                log.warning("Vectors do not match the %d stored chunks: re-embedding", len(chunks))
                self._store.delete(stored)
                self.retriever.add(chunks)
                self._persist()
                return
        self.retriever.load_chunks(chunks)

    def _load_from_qdrant(self, store: QdrantVectorStore) -> None:
        payloads = store.payloads()
        chunks = [Chunk.model_validate(p) for p in payloads if "text" in p]
        if len(chunks) < len(payloads):
            log.warning(
                "%d vectors in Qdrant have no text (written by an older version); "
                "ingest those documents again",
                len(payloads) - len(chunks),
            )
        # Qdrant returns points in id order, which is random here
        self.retriever.load_chunks(
            sorted(chunks, key=lambda c: (c.source, c.doc_id, c.chunk_index))
        )

    def _persist(self) -> None:
        if self._persist_dir is None or not isinstance(self._store, InMemoryVectorStore):
            return
        self._persist_dir.mkdir(parents=True, exist_ok=True)
        lines = (json.dumps(c.model_dump(), ensure_ascii=False) for c in self.retriever.chunks)
        # Write then rename, so a crash cannot leave half a file behind
        temp = self._persist_dir / f"{CHUNKS_FILE}.tmp"
        temp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        temp.replace(self._persist_dir / CHUNKS_FILE)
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

    def documents(self) -> list[DocumentInfo]:
        """Indexed documents in ingestion order."""
        by_doc: dict[str, list[Chunk]] = {}
        for c in self.retriever.chunks:
            by_doc.setdefault(c.doc_id, []).append(c)
        return [
            DocumentInfo(
                doc_id=doc_id,
                source=chunks[0].source,
                chunks=len(chunks),
                pages=max(c.page for c in chunks),
                langs=sorted({c.lang for c in chunks}),
            )
            for doc_id, chunks in by_doc.items()
        ]

    def delete_document(self, doc_id: str) -> bool:
        with self._lock:
            removed = self.retriever.remove_doc(doc_id)
            if removed:
                self._persist()
        return removed

    # ---- query -------------------------------------------------------------------------

    def search(
        self,
        question: str,
        top_k: int | None = None,
        mode: RetrievalMode = "hybrid",
        rerank: bool | None = None,
        rewrite: bool | None = None,
        timer: _Timer | None = None,
    ) -> SearchResult:
        """Rewrite -> retrieve -> rerank, without generation. Flags as in `query`."""
        timer = timer or _Timer()
        k = top_k or self.settings.top_k
        use_rerank = self.reranker is not None and rerank is not False
        want_rewrite = self.settings.query_rewrite if rewrite is None else rewrite

        expansions: list[str] = []
        if want_rewrite and self.rewriter is not None:
            expansions = self.rewriter.rewrite(question)
            timer.lap("rewrite")

        pool = max(k, self.settings.rerank_candidates) if use_rerank else k
        contexts = self.retriever.retrieve(question, pool, mode, expansions)
        timer.lap("retrieve")
        if use_rerank and self.reranker is not None:
            contexts = _rerank(self.reranker, question, contexts, k)
            timer.lap("rerank")
        return SearchResult(
            contexts=contexts,
            search_queries=[question, *expansions],
            reranked=use_rerank,
            timings_ms=dict(timer.timings),
        )

    def query(
        self,
        question: str,
        top_k: int | None = None,
        mode: RetrievalMode = "hybrid",
        rerank: bool | None = None,
        rewrite: bool | None = None,
    ) -> QueryResult:
        """`None` flags fall back to defaults: rerank if a reranker is configured, rewrite per
        `settings.query_rewrite` (both are no-ops when the component is missing)."""
        with track_usage() as meter:
            result = self._query(question, top_k, mode, rerank, rewrite)
        result.usage = meter.summary()
        return result

    def _query(
        self,
        question: str,
        top_k: int | None,
        mode: RetrievalMode,
        rerank: bool | None,
        rewrite: bool | None,
    ) -> QueryResult:
        timer = _Timer()
        found = self.search(question, top_k, mode, rerank, rewrite, timer)
        contexts = found.contexts

        answer = self.generator.generate(question, contexts)
        timer.lap("generate")

        grounding = None
        if self.settings.grounding and self.generator.llm is not None and contexts:
            grounding = self.grounding.check(answer, contexts)
            timer.lap("grounding")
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
                text=c.chunk.text,
            )
            for i, c in enumerate(contexts, 1)
        ]
        return QueryResult(
            answer=answer,
            citations=citations,
            mode=mode,
            reranked=found.reranked,
            search_queries=found.search_queries,
            generator=self.generator.mode,
            grounding=grounding,
            latency_ms=timer.total(),
            timings_ms=timer.timings,
        )
