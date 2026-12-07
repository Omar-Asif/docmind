from pathlib import Path

import pytest

from docmind.config import Settings
from docmind.retrieval import InMemoryVectorStore
from docmind.service import DocMindService
from tests.conftest import SAMPLE_DIR, FakeLLM, make_service


def test_ingest_sample_corpus_and_query(service: DocMindService) -> None:
    results = [service.ingest_path(p) for p in sorted(SAMPLE_DIR.iterdir())]
    assert len(results) >= 5
    assert all(r.chunks > 0 for r in results)

    res = service.query("পদ্মা সেতু মাওয়া জাজিরা", mode="bm25")
    assert res.citations[0].source == "bn_padma_bridge.md"
    assert res.generator == "extractive"
    assert res.citations[0].cited


def test_reingest_is_skipped(service: DocMindService) -> None:
    path = SAMPLE_DIR / "en_sundarbans.md"
    assert not service.ingest_path(path).skipped
    again = service.ingest_path(path)
    assert again.skipped and again.chunks == 0


def test_index_persists_across_restarts(tmp_path: Path) -> None:
    first = make_service(tmp_path)
    first.ingest_path(SAMPLE_DIR / "en_sundarbans.md")
    n = len(first.retriever.chunks)

    second = make_service(tmp_path)
    assert len(second.retriever.chunks) == n
    assert second.query("mangrove tiger", mode="dense").citations


def test_citations_flag_what_llm_cited(tmp_path: Path) -> None:
    svc = make_service(tmp_path, llm=FakeLLM("Answer [2]."))
    svc.ingest_path(SAMPLE_DIR / "en_sundarbans.md")
    res = svc.query("Sundarbans tiger", top_k=3)
    assert [c.cited for c in res.citations][:2] == [False, True]
    assert res.generator == "fake-llm"


@pytest.mark.slow
@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("When did the Padma Bridge open?", "bn_padma_bridge.md"),  # en -> bn
        ("সুন্দরবনের কত অংশ বাংলাদেশে?", "en_sundarbans.md"),  # bn -> en
        ("রবীন্দ্রনাথ কবে নোবেল পুরস্কার পান?", "bn_rabindranath.txt"),
    ],
)
def test_e5_hybrid_cross_lingual(tmp_path: Path, question: str, expected: str) -> None:
    from docmind.embeddings import E5Embedder

    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    svc = DocMindService(E5Embedder(), InMemoryVectorStore(384), None, settings, None)
    for p in sorted(SAMPLE_DIR.iterdir()):
        svc.ingest_path(p)
    # hit@3: the bn->en case ranks 2nd because a lexical BM25 hit wins RRF (Phase 2 reranker).
    assert expected in [c.source for c in svc.query(question, mode="hybrid").citations[:3]]


def test_query_empty_index(service: DocMindService) -> None:
    res = service.query("anything?")
    assert res.citations == []
    assert "couldn't find" in res.answer
