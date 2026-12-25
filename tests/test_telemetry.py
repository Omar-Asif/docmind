import json
import threading
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from docmind.api.app import create_app
from docmind.api.middleware import RateLimiter
from docmind.config import Settings
from docmind.llm import OpenAICompatibleClient, build_llm
from docmind.telemetry import (
    Price,
    RequestLog,
    RequestRecord,
    Usage,
    percentile,
    record_call,
    track_usage,
)
from tests.conftest import SAMPLE_DIR, make_service

PRICE = Price(input=1.0, output=10.0)


def _client(usage: dict[str, int], price: Price | None = PRICE) -> OpenAICompatibleClient:
    def handler(req: httpx.Request) -> httpx.Response:
        body = {"choices": [{"message": {"content": "It is secret-answer [1]."}}], "usage": usage}
        return httpx.Response(200, json=body)

    return OpenAICompatibleClient(
        "https://x.test/v1", "k", "m", transport=httpx.MockTransport(handler), price=price
    )


def test_nested_meters_both_count_a_call() -> None:
    with track_usage() as request:
        record_call("m", {"prompt_tokens": 1_000_000, "completion_tokens": 100_000}, PRICE)
        with track_usage() as query:
            record_call("m", {"prompt_tokens": 10, "completion_tokens": 5}, PRICE)
    record_call("m", {"prompt_tokens": 99}, PRICE)  # no active meter: ignored
    assert query.summary() == Usage(
        llm_calls=1, prompt_tokens=10, completion_tokens=5, total_tokens=15, cost_usd=0.00006
    )
    assert request.summary().llm_calls == 2
    assert request.summary().cost_usd == pytest.approx(2.00006)


def test_thinking_tokens_reported_only_in_the_total_are_billed_as_output() -> None:
    with track_usage() as meter:
        record_call("m", {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 115}, PRICE)
    assert meter.summary().completion_tokens == 105


@pytest.mark.parametrize(("price", "usage"), [(None, {"prompt_tokens": 5}), (PRICE, {})])
def test_unknown_price_or_usage_gives_no_cost_instead_of_zero(
    price: Price | None, usage: dict[str, int]
) -> None:
    with track_usage() as meter:
        record_call("m", {"prompt_tokens": 5, "completion_tokens": 1}, PRICE)
        record_call("m", usage, price)
    assert meter.summary().cost_usd is None
    with track_usage() as empty:
        pass
    assert empty.summary().cost_usd == 0.0  # no LLM call really is free


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"llm_provider": "ollama"}, Price(input=0, output=0)),
        ({"llm_provider": "gemini", "llm_api_key": "k"}, Price(input=0.30, output=2.50)),
        ({"llm_provider": "gemini", "llm_api_key": "k", "llm_model": "new-model"}, None),
        (
            {"llm_provider": "openai", "llm_api_key": "k", "llm_base_url": "https://other/v1"},
            None,
        ),
        (
            {
                "llm_provider": "groq",
                "llm_api_key": "k",
                "llm_price_input": 1,
                "llm_price_output": 2,
            },
            Price(input=1, output=2),
        ),
    ],
)
def test_price_selection(overrides: dict[str, object], expected: Price | None) -> None:
    llm = build_llm(Settings(_env_file=None, **overrides))  # type: ignore[arg-type]
    assert llm is not None and llm._price == expected


def test_percentile_nearest_rank() -> None:
    values = [float(i) for i in range(1, 101)]
    assert (percentile(values, 0.5), percentile(values, 0.95)) == (50.0, 95.0)
    assert percentile([7.0], 0.95) == 7.0 and percentile([], 0.5) == 0.0


def _record(**kw: object) -> RequestRecord:
    base = {"time": "t", "request_id": "r", "route": "/query", "status": 200, "latency_ms": 10.0}
    return RequestRecord.model_validate({**base, "usage": Usage(), **kw})


def test_stats_count_errors_and_unpriced_requests() -> None:
    log = RequestLog(window=4)
    log.add(_record(latency_ms=9999.0))  # falls out of the window
    log.add(_record(usage=Usage(total_tokens=5, cost_usd=0.25)))
    log.add(_record(usage=Usage(total_tokens=7, cost_usd=None)))
    log.add(_record(status=502))
    log.add(_record(route="/chat/stream", details={"error": "llm"}))  # HTTP 200, failed in-band
    stats = log.stats()
    q = stats["/query"]
    assert (q.requests, q.errors, q.total_tokens, q.cost_usd, q.unpriced_requests) == (
        3, 1, 12, 0.25, 1,
    )  # fmt: skip
    assert q.p95_ms == 10.0 and stats["/chat/stream"].errors == 1


def test_unwritable_log_file_does_not_raise(tmp_path: Path) -> None:
    (tmp_path / "file").write_text("x")
    RequestLog(tmp_path / "file" / "requests.jsonl").add(_record())


def test_rate_limiter_window() -> None:
    now = [0.0]
    limiter = RateLimiter(2, clock=lambda: now[0])
    assert limiter.retry_after("a") is None and limiter.retry_after("a") is None
    now[0] = 45.0
    assert limiter.retry_after("a") == 16
    assert limiter.retry_after("b") is None  # other clients are unaffected
    now[0] = 60.0
    assert limiter.retry_after("a") is None
    assert all(RateLimiter(0).retry_after("a") is None for _ in range(100))


@pytest.fixture
def logged(tmp_path: Path) -> Iterator[tuple[TestClient, Path]]:
    path = tmp_path / "logs" / "requests.jsonl"
    svc = make_service(
        tmp_path, llm=_client({"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110})
    )
    svc.ingest_path(SAMPLE_DIR / "en_sundarbans.md")
    settings = svc.settings.model_copy(update={"request_log": path, "rate_limit_per_minute": 3})
    with TestClient(create_app(svc, settings=settings)) as client:
        yield client, path


def test_query_is_metered_and_logged_without_user_text(logged: tuple[TestClient, Path]) -> None:
    client, path = logged
    resp = client.post(
        "/query", json={"question": "secret-question tiger"}, headers={"x-request-id": "trace-1"}
    )
    usage = resp.json()["usage"]
    assert (usage["llm_calls"], usage["total_tokens"]) == (1, 110)
    assert usage["cost_usd"] == pytest.approx(0.0002)
    assert resp.headers["x-request-id"] == "trace-1"

    raw = path.read_text("utf-8")
    row = json.loads(raw)
    assert row["request_id"] == "trace-1" and row["status"] == 200 and row["route"] == "/query"
    assert row["usage"] == usage and "generate" in row["details"]["timings_ms"]
    assert "secret" not in raw
    assert client.get("/stats").json()["/query"]["total_tokens"] == 110


def test_malformed_request_id_is_replaced(logged: tuple[TestClient, Path]) -> None:
    resp = logged[0].post("/query", json={"question": "x"}, headers={"x-request-id": "a b\t<x>"})
    assert len(resp.headers["x-request-id"]) == 16


def test_rate_limited_requests_get_429_and_are_logged(logged: tuple[TestClient, Path]) -> None:
    client, _ = logged
    codes = [client.post("/query", json={"question": "tiger"}).status_code for _ in range(4)]
    assert codes == [200, 200, 200, 429]
    resp = client.post("/ingest", files=[("files", ("a.txt", b"x", "text/plain"))])
    assert resp.status_code == 429 and int(resp.headers["retry-after"]) >= 1  # shared budget
    assert client.get("/health").status_code == 200  # cheap endpoints are not limited
    assert client.get("/stats").json()["/query"]["errors"] == 1


def test_concurrent_requests_do_not_mix_usage() -> None:
    barrier = threading.Barrier(2)
    totals: dict[int, int] = {}

    def work(n: int) -> None:
        with track_usage() as meter:
            barrier.wait()
            for _ in range(n):
                record_call("m", {"prompt_tokens": n}, PRICE)
            barrier.wait()
            totals[n] = meter.summary().prompt_tokens

    threads = [threading.Thread(target=work, args=(n,)) for n in (3, 5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert totals == {3: 9, 5: 25}
