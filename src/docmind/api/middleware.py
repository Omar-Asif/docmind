"""ASGI middleware: request ids, request logging and rate limiting for the work endpoints.

Plain ASGI rather than Starlette's BaseHTTPMiddleware, so streamed responses are timed until
their last byte and the usage meter's context reaches the endpoint.
"""

import re
import threading
import time
import uuid
from collections import OrderedDict, deque
from collections.abc import Callable
from typing import Any

from fastapi.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from docmind.telemetry import RequestLog, RequestRecord, track_usage, utc_now

TRACKED = frozenset({"/ingest", "/query", "/chat", "/chat/stream"})
_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
MAX_CLIENTS = 10_000


class RateLimiter:
    """Sliding one-minute window per client. In-process: each worker counts separately."""

    def __init__(self, per_minute: int, clock: Callable[[], float] = time.monotonic):
        self.per_minute = per_minute
        self._clock = clock
        self._hits: OrderedDict[str, deque[float]] = OrderedDict()
        self._lock = threading.Lock()

    def retry_after(self, client: str) -> int | None:
        """Count a request. None = allowed, otherwise seconds until a slot frees up."""
        if self.per_minute <= 0:
            return None
        now = self._clock()
        with self._lock:
            hits = self._hits.setdefault(client, deque())
            self._hits.move_to_end(client)
            while len(self._hits) > MAX_CLIENTS:
                self._hits.popitem(last=False)
            while hits and now - hits[0] >= 60:
                hits.popleft()
            if len(hits) >= self.per_minute:
                return max(int(60 - (now - hits[0])) + 1, 1)
            hits.append(now)
            return None


def _request_id(scope: Scope) -> str:
    """Reuse a well-formed caller id (for tracing across services), else make one."""
    for name, value in scope["headers"]:
        if name == b"x-request-id":
            candidate = value.decode("latin-1")
            if _REQUEST_ID_RE.match(candidate):
                return str(candidate)
    return uuid.uuid4().hex[:16]


class TelemetryMiddleware:
    def __init__(self, app: ASGIApp, request_log: RequestLog, limiter: RateLimiter):
        self.app = app
        self._log = request_log
        self._limiter = limiter

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] != "POST" or scope["path"] not in TRACKED:
            await self.app(scope, receive, send)
            return

        request_id = _request_id(scope)
        details: dict[str, Any] = {}
        scope.setdefault("state", {})["log_details"] = details
        status = 500  # what the client gets if the app dies before responding
        start = time.perf_counter()

        async def send_with_id(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                message = {
                    **message,
                    "headers": [*message["headers"], (b"x-request-id", request_id.encode())],
                }
            await send(message)

        with track_usage() as meter:
            try:
                client = scope["client"][0] if scope.get("client") else "unknown"
                wait = self._limiter.retry_after(client)
                if wait is not None:
                    limited = JSONResponse(
                        {"detail": f"Too many requests, retry in {wait} s"},
                        status_code=429,
                        headers={"retry-after": str(wait)},
                    )
                    await limited(scope, receive, send_with_id)
                else:
                    await self.app(scope, receive, send_with_id)
            finally:
                self._log.add(
                    RequestRecord(
                        time=utc_now(),
                        request_id=request_id,
                        route=scope["path"],
                        status=status,
                        latency_ms=round((time.perf_counter() - start) * 1000, 1),
                        usage=meter.summary(),
                        details=details,
                    )
                )
