"""Per-request telemetry: tokens, estimated cost, latency.

LLM clients report every completion through `record_call`. Any code that wants totals opens
`track_usage()`; meters nest, so one LLM call counts towards both the /query result that
contains it and the HTTP request around that. The active meters live in a ContextVar, which
keeps concurrent requests apart and lets `LLMClient.generate` stay a plain `-> str`.

The request log stores sizes, timings and costs only, never questions, answers or file names.
"""

import datetime as dt
import json
import logging
import math
import threading
from collections import deque
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any

from pydantic import BaseModel

log = logging.getLogger(__name__)


class Price(BaseModel):
    """USD per 1M tokens."""

    input: float
    output: float

    def cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (prompt_tokens * self.input + completion_tokens * self.output) / 1_000_000


FREE = Price(input=0, output=0)
# List prices from the providers' pricing pages, checked 2026-12-24. Prices change: override
# with DOCMIND_LLM_PRICE_INPUT / _OUTPUT. A model that is not listed reports cost = None.
PRICES: dict[str, Price] = {
    "openai/gpt-oss-20b": Price(input=0.17, output=0.36),
    "openai/gpt-oss-120b": Price(input=0.33, output=0.71),
    "gpt-6-luna": Price(input=0.10, output=0.50),
    "gemini-3.5-flash-lite": Price(input=0.30, output=2.50),
    "gemini-2.5-flash-lite": Price(input=0.10, output=0.40),
}


class Usage(BaseModel):
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float | None = 0.0  # None if the price of any call is unknown


class LLMCall(BaseModel):
    model: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float | None


class UsageMeter:
    def __init__(self) -> None:
        self.calls: list[LLMCall] = []

    def summary(self) -> Usage:
        prompt = sum(c.prompt_tokens for c in self.calls)
        completion = sum(c.completion_tokens for c in self.calls)
        costs = [c.cost_usd for c in self.calls]
        known = [c for c in costs if c is not None]
        return Usage(
            llm_calls=len(self.calls),
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=prompt + completion,
            cost_usd=round(sum(known), 8) if len(known) == len(costs) else None,
        )


_meters: ContextVar[tuple[UsageMeter, ...]] = ContextVar("docmind_usage_meters", default=())


@contextmanager
def track_usage() -> Iterator[UsageMeter]:
    meter = UsageMeter()
    token = _meters.set((*_meters.get(), meter))
    try:
        yield meter
    finally:
        _meters.reset(token)


def record_call(model: str, usage: dict[str, int], price: Price | None) -> None:
    """Add one completion (OpenAI-style `usage`) to every active meter."""
    prompt = usage.get("prompt_tokens", 0)
    # Thinking tokens are billed as output, but some providers only count them in the total.
    completion = max(usage.get("completion_tokens", 0), usage.get("total_tokens", 0) - prompt)
    call = LLMCall(
        model=model,
        prompt_tokens=prompt,
        completion_tokens=completion,
        cost_usd=price.cost(prompt, completion) if price and usage else None,
    )
    for meter in _meters.get():
        meter.calls.append(call)


class RequestRecord(BaseModel):
    time: str
    request_id: str
    route: str
    status: int
    latency_ms: float
    usage: Usage
    details: dict[str, Any] = {}  # e.g. timings_ms, grounded, error


class RouteStats(BaseModel):
    requests: int
    errors: int
    p50_ms: float
    p95_ms: float
    total_tokens: int
    cost_usd: float  # sum over requests whose price is known
    unpriced_requests: int


def percentile(values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile; 0.0 for no values."""
    if not values:
        return 0.0
    return sorted(values)[max(math.ceil(q * len(values)), 1) - 1]


class RequestLog:
    """Keeps the most recent requests for /stats and optionally appends them to a JSONL file."""

    def __init__(self, path: Path | None = None, window: int = 1000):
        self._path = path
        self._records: deque[RequestRecord] = deque(maxlen=window)
        self._lock = threading.Lock()

    def add(self, record: RequestRecord) -> None:
        log.info(
            "%s %s %d %.0fms llm_calls=%d tokens=%d cost=%s",
            record.request_id, record.route, record.status, record.latency_ms,
            record.usage.llm_calls, record.usage.total_tokens, record.usage.cost_usd,
        )  # fmt: skip
        with self._lock:
            self._records.append(record)
            if self._path is None:
                return
            try:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                with self._path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record.model_dump(), ensure_ascii=False) + "\n")
            except OSError:  # a full or read-only disk must not fail the user's request
                log.exception("could not write the request log")

    def stats(self) -> dict[str, RouteStats]:
        with self._lock:
            records = list(self._records)
        by_route: dict[str, list[RequestRecord]] = {}
        for r in records:
            by_route.setdefault(r.route, []).append(r)
        return {route: _route_stats(rs) for route, rs in sorted(by_route.items())}


def _route_stats(records: Sequence[RequestRecord]) -> RouteStats:
    latencies = [r.latency_ms for r in records]
    costs = [r.usage.cost_usd for r in records]
    return RouteStats(
        requests=len(records),
        errors=sum(r.status >= 400 or "error" in r.details for r in records),
        p50_ms=percentile(latencies, 0.50),
        p95_ms=percentile(latencies, 0.95),
        total_tokens=sum(r.usage.total_tokens for r in records),
        cost_usd=round(sum(c for c in costs if c is not None), 6),
        unpriced_requests=sum(c is None for c in costs),
    )


def utc_now() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="milliseconds")
