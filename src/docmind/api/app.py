"""FastAPI application: /health, /ingest, /query, /chat."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from docmind import __version__
from docmind.agent import ChatResult, ChatService, Turn, build_chat_service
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


SESSION_ID = r"^[A-Za-z0-9_-]{1,64}$"


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    session_id: str | None = Field(
        default=None, pattern=SESSION_ID, description="Omit to start a new conversation."
    )


class ChatHistory(BaseModel):
    session_id: str
    turns: list[Turn]


def _service(request: Request) -> DocMindService:
    service: DocMindService = request.app.state.service
    return service


def _chat(request: Request) -> ChatService:
    chat: ChatService | None = request.app.state.chat
    if chat is None:
        raise HTTPException(503, "Chat needs an LLM: set DOCMIND_LLM_PROVIDER and an API key.")
    return chat


def create_app(service: DocMindService | None = None, chat: ChatService | None = None) -> FastAPI:
    """With no arguments everything is built from settings. When a `service` is injected
    (tests), chat is only enabled if a `chat` service is injected too."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if service is None:
            settings = get_settings()
            app.state.service = DocMindService.from_settings(settings)
            app.state.chat = chat or build_chat_service(app.state.service, settings)
        else:
            app.state.service, app.state.chat = service, chat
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
            "agent": request.app.state.chat.model if request.app.state.chat else "disabled",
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

    @app.post("/chat")
    def chat_turn(request: Request, body: ChatRequest) -> ChatResult:
        """One conversational turn with the tool-using agent (doc search, Wikipedia,
        calculator). Pass the returned `session_id` back to continue the conversation."""
        try:
            return _chat(request).chat(body.message, body.session_id)
        except LLMError as e:
            raise HTTPException(502, str(e)) from e

    @app.get("/chat/{session_id}")
    def chat_history(request: Request, session_id: str) -> ChatHistory:
        turns = _chat(request).history(session_id)
        if turns is None:
            raise HTTPException(404, "Unknown session")
        return ChatHistory(session_id=session_id, turns=turns)

    @app.delete("/chat/{session_id}", status_code=204)
    def chat_clear(request: Request, session_id: str) -> Response:
        if not _chat(request).memory.clear(session_id):
            raise HTTPException(404, "Unknown session")
        return Response(status_code=204)

    return app


app = create_app()
