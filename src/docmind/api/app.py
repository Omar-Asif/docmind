"""FastAPI application: /health, /stats, /ingest, /documents, /query, /chat, and the web UI."""

import json
import logging
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from docmind import __version__
from docmind.agent import ChatResult, ChatService, StepLog, ToolStart, Turn, build_chat_service
from docmind.api.middleware import RateLimiter, TelemetryMiddleware
from docmind.config import Settings, get_settings
from docmind.grounding import GroundingReport
from docmind.ingest import SUPPORTED_EXTENSIONS, DocumentError
from docmind.llm import LLMError
from docmind.retrieval import RetrievalMode
from docmind.service import DocMindService, DocumentInfo, IngestResult, QueryResult
from docmind.telemetry import RequestLog, RouteStats

log = logging.getLogger(__name__)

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


def _require_writable(request: Request) -> None:
    if request.app.state.read_only:
        raise HTTPException(403, "This demo is read-only: documents cannot be added or removed.")


def _chat(request: Request) -> ChatService:
    chat: ChatService | None = request.app.state.chat
    if chat is None:
        raise HTTPException(503, "Chat needs an LLM: set DOCMIND_LLM_PROVIDER and an API key.")
    return chat


def _log_details(request: Request, **details: object) -> None:
    """Attach fields to this request's log record. Never put user text in here."""
    request.state.log_details.update(details)


def _log_grounding(request: Request, report: GroundingReport | None) -> None:
    if report is not None:
        _log_details(request, grounded=report.grounded, flagged_claims=report.flagged)


def _sse(event: str, data: BaseModel | dict[str, str]) -> str:
    payload = data.model_dump() if isinstance(data, BaseModel) else data
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _preload(service: DocMindService, folder: Path) -> None:
    """Ingest a demo corpus at startup; already indexed files are skipped."""
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() in SUPPORTED_EXTENSIONS:
            service.ingest_path(path)
    log.info("preloaded %s: %d documents", folder, len(service.documents()))


def create_app(
    service: DocMindService | None = None,
    chat: ChatService | None = None,
    settings: Settings | None = None,
) -> FastAPI:
    """With no arguments everything is built from settings. When a `service` is injected
    (tests), chat is only enabled if a `chat` service is injected too."""
    config = settings or (service.settings if service else get_settings())
    request_log = RequestLog(config.request_log)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if service is None:
            app.state.service = DocMindService.from_settings(config)
            app.state.chat = chat or build_chat_service(app.state.service, config)
        else:
            app.state.service, app.state.chat = service, chat
        if config.preload_dir is not None:
            _preload(app.state.service, config.preload_dir)
        yield

    app = FastAPI(
        title="DocMind",
        version=__version__,
        lifespan=lifespan,
        default_response_class=UTF8JSONResponse,
    )
    app.state.read_only = config.read_only
    writable = [Depends(_require_writable)]

    app.add_middleware(
        TelemetryMiddleware,
        request_log=request_log,
        limiter=RateLimiter(config.rate_limit_per_minute),
    )

    @app.get("/health")
    def health(request: Request) -> dict[str, str | int | bool]:
        service = _service(request)
        return {
            "status": "ok",
            "version": __version__,
            "documents": len(service.documents()),
            "chunks": len(service.retriever.chunks),
            "reranker": service.reranker.name if service.reranker else "none",
            "generator": service.generator.mode,
            "agent": request.app.state.chat.model if request.app.state.chat else "disabled",
            "read_only": config.read_only,
        }

    @app.get("/stats")
    def stats() -> dict[str, RouteStats]:
        """Latency percentiles, tokens and estimated cost per route over recent requests."""
        return request_log.stats()

    @app.get("/documents")
    def documents(request: Request) -> list[DocumentInfo]:
        return _service(request).documents()

    @app.delete("/documents/{doc_id}", status_code=204, dependencies=writable)
    def delete_document(request: Request, doc_id: str) -> Response:
        if not _service(request).delete_document(doc_id):
            raise HTTPException(404, "Unknown document")
        return Response(status_code=204)

    @app.post("/ingest", dependencies=writable)
    def ingest(request: Request, files: Annotated[list[UploadFile], File()]) -> list[IngestResult]:
        results = []
        for f in files:
            name = f.filename or ""
            if Path(name).suffix.lower() not in SUPPORTED_EXTENSIONS:
                raise HTTPException(415, f"Unsupported file type: {name!r}")
            data = f.file.read(MAX_UPLOAD_BYTES + 1)
            if len(data) > MAX_UPLOAD_BYTES:
                raise HTTPException(413, f"File too large: {name!r}")
            try:
                results.append(_service(request).ingest_bytes(data, name))
            except DocumentError as e:
                raise HTTPException(422, f"{name!r}: {e}") from e
        _log_details(request, files=len(results), chunks=sum(r.chunks for r in results))
        return results

    @app.post("/query")
    def query(request: Request, body: QueryRequest) -> QueryResult:
        try:
            result = _service(request).query(
                body.question, body.top_k, body.mode, body.rerank, body.rewrite
            )
        except LLMError as e:
            raise HTTPException(502, str(e)) from e
        _log_details(request, mode=result.mode, timings_ms=result.timings_ms)
        _log_grounding(request, result.grounding)
        return result

    @app.post("/chat")
    def chat_turn(request: Request, body: ChatRequest) -> ChatResult:
        """One conversational turn with the tool-using agent (doc search, Wikipedia,
        calculator). Pass the returned `session_id` back to continue the conversation."""
        try:
            result = _chat(request).chat(body.message, body.session_id)
        except LLMError as e:
            raise HTTPException(502, str(e)) from e
        _log_details(request, tools=[s.tool for s in result.steps])
        _log_grounding(request, result.grounding)
        return result

    @app.post("/chat/stream", response_class=StreamingResponse)
    def chat_stream(request: Request, body: ChatRequest) -> StreamingResponse:
        """`/chat` as server-sent events: `tool_start` and `tool_end` while the agent works,
        then `result` (a ChatResult) or `error`."""
        chat = _chat(request)  # 503 before the stream starts

        def events() -> Iterator[str]:
            try:
                for event in chat.stream(body.message, body.session_id):
                    if isinstance(event, ToolStart):
                        yield _sse("tool_start", event)
                    elif isinstance(event, StepLog):
                        yield _sse("tool_end", event)
                    else:
                        _log_details(request, tools=[s.tool for s in event.steps])
                        _log_grounding(request, event.grounding)
                        yield _sse("result", event)
            except LLMError as e:
                _log_details(request, error="llm")  # the HTTP status is already sent as 200
                yield _sse("error", {"detail": str(e)})
            except Exception:
                log.exception("chat stream failed")
                _log_details(request, error="internal")
                yield _sse("error", {"detail": "Internal error"})

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"cache-control": "no-cache", "x-accel-buffering": "no"},
        )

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

    # Last, so it cannot shadow the API routes.
    if config.web_dir.is_dir():
        app.mount("/", StaticFiles(directory=config.web_dir, html=True), name="web")
    return app


app = create_app()
