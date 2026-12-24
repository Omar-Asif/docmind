"""Document management: list, delete, unreadable files, start-up corpus, concurrency."""

import threading
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from docmind.api.app import create_app
from docmind.config import Settings
from docmind.ingest import DocumentError, load_bytes
from docmind.retrieval import InMemoryVectorStore, QdrantVectorStore, VectorStore
from docmind.service import DocMindService
from tests.conftest import SAMPLE_DIR, make_service


@pytest.mark.parametrize(
    "make",
    [
        lambda: InMemoryVectorStore(4),
        lambda: QdrantVectorStore(QdrantClient(":memory:"), "t", 4),
    ],
)
def test_vector_store_delete(make: Callable[[], VectorStore]) -> None:
    store = make()
    store.add(["a", "b", "c"], np.eye(4, dtype=np.float32)[:3])
    store.delete(["b", "unknown"])
    store.delete([])
    assert store.count() == 2
    hits = store.search(np.eye(4, dtype=np.float32)[1], 5)
    assert {i for i, _ in hits} == {"a", "c"}


def test_list_and_delete_documents(service: DocMindService, tmp_path: Path) -> None:
    for name in ("en_python_history.pdf", "bn_padma_bridge.md"):
        service.ingest_path(SAMPLE_DIR / name)
    with TestClient(create_app(service)) as client:
        docs = client.get("/documents").json()
        assert [d["source"] for d in docs] == ["en_python_history.pdf", "bn_padma_bridge.md"]
        assert docs[0]["pages"] == 2 and docs[1]["langs"] == ["bn"]

        assert client.delete(f"/documents/{docs[1]['doc_id']}").status_code == 204
        assert client.delete(f"/documents/{docs[1]['doc_id']}").status_code == 404
        for mode in ("dense", "bm25", "hybrid"):
            body = client.post("/query", json={"question": "পদ্মা সেতু Python", "mode": mode}).json()
            assert {c["source"] for c in body["citations"]} <= {"en_python_history.pdf"}

    restarted = make_service(tmp_path)
    assert [d.source for d in restarted.documents()] == ["en_python_history.pdf"]
    # a deleted document can be ingested again
    assert not restarted.ingest_path(SAMPLE_DIR / "bn_padma_bridge.md").skipped


def test_citation_carries_the_whole_passage(service: DocMindService) -> None:
    service.ingest_path(SAMPLE_DIR / "en_sundarbans.md")
    citation = service.query("Sundarbans tiger").citations[0]
    assert citation.text.startswith(citation.snippet)
    assert citation.text in {c.text for c in service.retriever.chunks}


@pytest.mark.parametrize("data", [b"not a pdf", b"%PDF-1.7\ngarbage", b""])
def test_unreadable_pdf_is_a_client_error(service: DocMindService, data: bytes) -> None:
    with pytest.raises(DocumentError):
        load_bytes(data, "broken.pdf")
    with TestClient(create_app(service)) as client:
        resp = client.post("/ingest", files=[("files", ("broken.pdf", data, "application/pdf"))])
        assert resp.status_code == 422 and "broken.pdf" in resp.json()["detail"]


def test_preload_dir_is_ingested_once(service: DocMindService) -> None:
    settings: Settings = service.settings.model_copy(update={"preload_dir": SAMPLE_DIR})
    for _ in range(2):  # second start: everything is already indexed
        with TestClient(create_app(service, settings=settings)) as client:
            assert client.get("/health").json()["documents"] == 7


def test_web_ui_is_served_without_shadowing_the_api(
    service: DocMindService, tmp_path: Path
) -> None:
    web = tmp_path / "web"
    web.mkdir()
    (web / "index.html").write_text("<title>DocMind</title>")
    settings = service.settings.model_copy(update={"web_dir": web})
    with TestClient(create_app(service, settings=settings)) as client:
        assert "DocMind" in client.get("/").text
        assert client.get("/health").json()["status"] == "ok"
    with TestClient(create_app(service)) as client:  # not built: API only
        assert client.get("/").status_code == 404


def test_search_while_documents_change(service: DocMindService) -> None:
    service.ingest_path(SAMPLE_DIR / "en_sundarbans.md")
    path = SAMPLE_DIR / "bn_padma_bridge.md"
    errors: list[Exception] = []
    stop = threading.Event()

    def search() -> None:
        while not stop.is_set():
            try:
                service.search("Sundarbans tiger পদ্মা সেতু")
            except Exception as e:
                errors.append(e)
                return

    threads = [threading.Thread(target=search) for _ in range(3)]
    for t in threads:
        t.start()
    for _ in range(8):
        service.delete_document(service.ingest_path(path).doc_id)
    stop.set()
    for t in threads:
        t.join()
    assert errors == []
