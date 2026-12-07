"""FastAPI application: /health, /ingest, /query."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from docmind import __version__
from docmind.config import get_settings
from docmind.ingest import SUPPORTED_EXTENSIONS
from docmind.llm import LLMError
from docmind.retrieval import RetrievalMode
from docmind.service import DocMindService, IngestResult, QueryResult

MAX_UPLOAD_BYTES = 20 * 1024 * 1024


class UTF8JSONResponse(JSONResponse):
    """Explicit charset: some clients (e.g. Windows PowerShell 5.1) otherwise decode JSON as
    Latin-1 and garble Bangla text."""

    media_type = "application/json; charset=utf-8"


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    mode: RetrievalMode = "hybrid"
    rerank: bool | None = Field(
        default=None, description="Cross-encoder reranking; null = on if a reranker is configured."
    )
    rewrite: bool | None = Field(
        default=None, description="LLM query rewriting (en+bn); null = DOCMIND_QUERY_REWRITE."
    )


def _service(request: Request) -> DocMindService:
    service: DocMindService = request.app.state.service
    return service


def create_app(service: DocMindService | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.service = service or DocMindService.from_settings(get_settings())
        yield

    app = FastAPI(
        title="DocMind",
        version=__version__,
        lifespan=lifespan,
        default_response_class=UTF8JSONResponse,
    )

    @app.get("/health")
    def health(request: Request) -> dict[str, str | int]:
        service = _service(request)
        return {
            "status": "ok",
            "version": __version__,
            "chunks": len(service.retriever.chunks),
            "reranker": service.reranker.name if service.reranker else "none",
            "generator": service.generator.mode,
        }

    @app.post("/ingest")
    def ingest(request: Request, files: Annotated[list[UploadFile], File()]) -> list[IngestResult]:
        results = []
        for f in files:
            name = f.filename or ""
            if Path(name).suffix.lower() not in SUPPORTED_EXTENSIONS:
                raise HTTPException(415, f"Unsupported file type: {name!r}")
            data = f.file.read(MAX_UPLOAD_BYTES + 1)
            if len(data) > MAX_UPLOAD_BYTES:
                raise HTTPException(413, f"File too large: {name!r}")
            results.append(_service(request).ingest_bytes(data, name))
        return results

    @app.post("/query")
    def query(request: Request, body: QueryRequest) -> QueryResult:
        try:
            return _service(request).query(
                body.question, body.top_k, body.mode, body.rerank, body.rewrite
            )
        except LLMError as e:
            raise HTTPException(502, str(e)) from e

    return app


app = create_app()
