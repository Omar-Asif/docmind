from pathlib import Path

import pytest

from docmind.chunking import Chunk
from docmind.eval import GoldenItem
from docmind.eval.metrics import first_relevant_rank, hit_at_k, mrr
from docmind.eval.retrieval import CONFIGS, RetrievalConfig, evaluate_retrieval
from tests.conftest import SAMPLE_DIR, make_service
from tests.test_golden import GOLDEN


def test_hit_at_k_and_mrr() -> None:
    ranks = [1, 3, None, 12]
    assert hit_at_k(ranks, 1) == 0.25
    assert hit_at_k(ranks, 3) == 0.5
    assert mrr(ranks, cutoff=10) == pytest.approx((1 + 1 / 3) / 4)
    assert mrr(ranks, cutoff=20) == pytest.approx((1 + 1 / 3 + 1 / 12) / 4)
    assert hit_at_k([], 1) == 0.0 and mrr([]) == 0.0


def _chunk(cid: str, text: str, source: str = "a.md") -> Chunk:
    return Chunk(
        chunk_id=cid, doc_id="d", text=text, source=source, page=1, chunk_index=0, lang="en"
    )


def test_first_relevant_rank() -> None:
    item = GoldenItem(
        id="x", question="q", lang="en", cross_lingual=False, source="a.md",
        evidence="the answer", answer="a",
    )  # fmt: skip
    chunks = [_chunk("1", "nothing"), _chunk("2", "the answer", "b.md"), _chunk("3", "the answer")]
    assert first_relevant_rank(chunks, item) == 3
    assert first_relevant_rank(chunks[:2], item) is None


def test_configs_cover_the_ablation() -> None:
    names = [c.name for c in CONFIGS]
    assert names[:5] == [
        "BM25", "Dense (E5)", "Hybrid (RRF)", "Dense + rerank", "Hybrid + rerank"
    ]  # fmt: skip
    assert [c.name for c in CONFIGS if c.needs_llm] == names[5:]


def test_evaluate_retrieval_end_to_end(tmp_path: Path) -> None:
    svc = make_service(tmp_path)
    for p in sorted(SAMPLE_DIR.iterdir()):
        svc.ingest_path(p)
    items = [g for g in GOLDEN if g.smoke]
    report = evaluate_retrieval(svc, items, RetrievalConfig(name="BM25", mode="bm25"))

    assert report.overall.n == len(items) == len(report.items)
    assert report.groups["cross-lingual"].n + report.groups["same-language"].n == len(items)
    assert report.groups["en questions"].n + report.groups["bn questions"].n == len(items)
    assert 0.0 <= report.overall.hit_at_1 <= report.overall.hit_at_5 <= 1.0
    # lexical BM25 finds same-language questions but misses cross-lingual ones
    assert report.groups["same-language"].hit_at_5 > report.groups["cross-lingual"].hit_at_5
    for result, item in zip(report.items, items, strict=True):
        assert result.search_queries == [item.question]
