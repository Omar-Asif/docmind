from collections.abc import Sequence
from pathlib import Path

from docmind.chunking import Chunk
from docmind.retrieval import ScoredChunk, rerank
from tests.conftest import SAMPLE_DIR, FakeReranker, make_service


def _hit(cid: str, text: str, score: float) -> ScoredChunk:
    chunk = Chunk(
        chunk_id=cid, doc_id="d", text=text, source="s.md", page=1, chunk_index=0, lang="en"
    )
    return ScoredChunk(chunk=chunk, score=score)


def test_rerank_reorders_and_truncates() -> None:
    hits = [_hit("a", "bridge river", 0.9), _hit("b", "mangrove tiger", 0.5), _hit("c", "x", 0.1)]
    out = rerank(FakeReranker(("mangrove", "tiger")), "q", hits, k=2)
    assert [h.chunk.chunk_id for h in out] == ["b", "a"]  # ties keep first-stage order
    assert out[0].score == 2.0


def test_rerank_empty() -> None:
    assert rerank(FakeReranker(), "q", [], k=3) == []


class _PreferLast(FakeReranker):
    """Scores passages by position, so the last first-stage candidate wins."""

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        super().score(query, passages)
        return [float(i) for i in range(len(passages))]


def test_service_reranks_a_larger_candidate_pool(tmp_path: Path) -> None:
    fake = _PreferLast()
    svc = make_service(tmp_path, reranker=fake)
    for p in sorted(SAMPLE_DIR.iterdir()):
        svc.ingest_path(p)
    q, pool_size = "Python Guido van Rossum", svc.settings.rerank_candidates
    pool = svc.retriever.retrieve(q, pool_size, "hybrid")

    plain = svc.query(q, top_k=1, rerank=False)
    assert not plain.reranked and "rerank" not in plain.timings_ms
    assert plain.citations[0].chunk_id == pool[0].chunk.chunk_id
    assert fake.calls == []

    res = svc.query(q, top_k=1)
    assert res.reranked and "rerank" in res.timings_ms
    assert res.citations[0].chunk_id == pool[-1].chunk.chunk_id  # promoted from the pool's end
    assert fake.calls == [(q, pool_size)]


def test_rerank_flag_is_noop_without_reranker(tmp_path: Path) -> None:
    svc = make_service(tmp_path)
    svc.ingest_path(SAMPLE_DIR / "en_sundarbans.md")
    res = svc.query("tiger", rerank=True)
    assert not res.reranked
    assert set(res.timings_ms) == {"retrieve", "generate"}
