from pathlib import Path

import pytest

from docmind.config import Settings
from docmind.embeddings import HashingEmbedder
from docmind.eval.judge import Judge
from docmind.eval.report import (
    DEFAULT_FINDINGS,
    FINDINGS_END,
    FINDINGS_START,
    existing_findings,
    render,
)
from docmind.eval.runner import EvalRun, build_service, check_gates, run_eval
from docmind.llm import LLMError
from tests.conftest import SAMPLE_DIR, FakeLLM, FakeReranker
from tests.test_eval_judge import JudgeLLM
from tests.test_golden import DISTRACTOR_DIR, GOLDEN

SMOKE = [g for g in GOLDEN if g.smoke]
SETTINGS = Settings(_env_file=None, chunk_size=300, chunk_overlap=50)  # type: ignore[call-arg]
ALL_TRUE = '{"claims": [{"claim": "a", "supported": true}]}'


def _run(with_llm: bool) -> EvalRun:
    llm = FakeLLM("Answer [1].") if with_llm else None
    service = build_service(
        [SAMPLE_DIR, DISTRACTOR_DIR], HashingEmbedder(256), FakeReranker(), llm, SETTINGS
    )
    judge = Judge(JudgeLLM(ALL_TRUE)) if with_llm else None
    return run_eval(service, SMOKE, subset="smoke", embedder_name="hashing", judge=judge)


@pytest.fixture(scope="module")
def offline_run() -> EvalRun:
    return _run(with_llm=False)


def test_run_without_llm_skips_llm_parts(offline_run: EvalRun) -> None:
    names = [r.config.name for r in offline_run.retrieval]
    assert names == ["BM25", "Dense (E5)", "Hybrid (RRF)", "Dense + rerank", "Hybrid + rerank"]
    assert len(offline_run.skipped) == 3 and all("needs an LLM" in s for s in offline_run.skipped)
    assert offline_run.generation == [] and offline_run.llm is None
    assert (offline_run.n_items, offline_run.corpus_docs) == (10, 17)
    # smoke questions cover 7 docs, so the 10 distractors are the only unused documents
    assert offline_run.distractor_docs == 10
    assert offline_run.n_cross_lingual == 6


def test_run_with_llm_covers_everything() -> None:
    run = _run(with_llm=True)
    assert len(run.retrieval) == 8 and run.skipped == []
    assert [g.name for g in run.generation] == ["Hybrid + rerank"]
    assert run.generation[0].judged == 10 and run.llm == "fake-llm"


def test_render_lists_imperfect_answers() -> None:
    run = _run(with_llm=True)  # English answers, judged 50% correct, also for Bangla questions
    items = run.generation[0].items
    items[0].answer = "first | line\nsecond"
    items[1].judge_error, items[1].correctness = "quota", None
    items[2].correctness, items[2].language_match = 1.0, True  # perfect: not listed
    md = render(run, SMOKE)
    assert "same language % (all / cross-lingual)" in md
    table = md.split("answers below full marks (9)")[1]
    assert "first \\| line second" in table and "judge failed" in table
    assert f"| {items[2].id} |" not in table


def test_render_and_findings_roundtrip(offline_run: EvalRun, tmp_path: Path) -> None:
    md = render(offline_run, SMOKE)
    assert "| BM25 |" in md and "### By question type" in md
    assert "Not run: no LLM configured" in md
    assert "Hybrid + rewrite: needs an LLM" in md

    path = tmp_path / "RESULTS.md"
    assert existing_findings(path) == DEFAULT_FINDINGS
    path.write_text(render(offline_run, SMOKE, "Reranking helps most on cross-lingual."), "utf-8")
    assert existing_findings(path) == "Reranking helps most on cross-lingual."
    assert md.count(FINDINGS_START) == md.count(FINDINGS_END) == 1


def test_rewrite_failures_abort_the_run_instead_of_skewing_it() -> None:
    llm = FakeLLM("Answer [1].", rewrite_reply=LLMError("quota exceeded"))
    service = build_service([SAMPLE_DIR], HashingEmbedder(256), FakeReranker(), llm, SETTINGS)
    with pytest.raises(LLMError, match="quota"):
        run_eval(service, SMOKE, subset="smoke", embedder_name="hashing", judge=None)


def test_gates(offline_run: EvalRun) -> None:
    bm25 = offline_run.retrieval[0].overall.hit_at_1
    assert check_gates(offline_run, [f"BM25={bm25}"]) == []
    failures = check_gates(offline_run, [f"BM25={bm25 + 0.01}", "Nope=0.5"])
    assert "hit@1" in failures[0] and "was not run" in failures[1]
