from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from docmind.api.app import create_app
from docmind.llm import LLMError, Message
from docmind.service import DocMindService
from tests.conftest import SAMPLE_DIR, FakeReranker, make_service


@pytest.fixture
def client(service: DocMindService) -> Iterator[TestClient]:
    with TestClient(create_app(service)) as c:
        yield c


def test_health(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"
    assert resp.json()["reranker"] == "none"
    assert resp.json()["generator"] == "extractive"
    assert resp.headers["content-type"] == "application/json; charset=utf-8"


def test_query_rerank_flag(tmp_path: Path) -> None:
    svc = make_service(tmp_path, reranker=FakeReranker(("tiger",)))
    svc.ingest_path(SAMPLE_DIR / "en_sundarbans.md")
    with TestClient(create_app(svc)) as c:
        on = c.post("/query", json={"question": "Sundarbans"}).json()
        off = c.post("/query", json={"question": "Sundarbans", "rerank": False}).json()
    assert on["reranked"] and "rerank" in on["timings_ms"]
    assert not off["reranked"]


def test_ingest_then_query(client: TestClient) -> None:
    path = SAMPLE_DIR / "bn_rabindranath.txt"
    resp = client.post("/ingest", files=[("files", (path.name, path.read_bytes(), "text/plain"))])
    assert resp.status_code == 200
    assert resp.json()[0]["chunks"] > 0
    assert client.get("/health").json()["chunks"] > 0

    resp = client.post("/query", json={"question": "রবীন্দ্রনাথ নোবেল পুরস্কার", "top_k": 2})
    body = resp.json()
    assert resp.status_code == 200
    assert body["citations"][0]["source"] == "bn_rabindranath.txt"
    assert body["mode"] == "hybrid"
    assert "[1]" in body["answer"]


def test_ingest_rejects_unsupported(client: TestClient) -> None:
    resp = client.post("/ingest", files=[("files", ("x.docx", b"data", "application/x"))])
    assert resp.status_code == 415


@pytest.mark.parametrize("payload", [{"question": ""}, {"question": "q", "top_k": 0}])
def test_query_validation(client: TestClient, payload: dict[str, object]) -> None:
    assert client.post("/query", json=payload).status_code == 422


class _FailingLLM:
    model = "broken"

    def generate(self, messages: list[Message]) -> str:
        raise LLMError("provider down")


def test_llm_failure_is_502(service: DocMindService) -> None:
    service.generator.llm = _FailingLLM()
    service.ingest_path(SAMPLE_DIR / "en_sundarbans.md")
    with TestClient(create_app(service)) as c:
        assert c.post("/query", json={"question": "tiger"}).status_code == 502
