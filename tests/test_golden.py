"""Validates data/eval/golden.jsonl against the sample corpus (no models needed)."""

from collections import Counter
from pathlib import Path

import pytest

from docmind.chunking import Chunk, chunk_document
from docmind.config import Settings
from docmind.eval import GoldenItem, is_relevant, load_golden
from docmind.ingest import load_path
from docmind.textutils import detect_lang
from tests.conftest import SAMPLE_DIR
from tests.test_model_quality import QUERIES

EVAL_DIR = Path(__file__).resolve().parents[1] / "data" / "eval"
GOLDEN = load_golden(EVAL_DIR / "golden.jsonl")
DISTRACTOR_DIR = EVAL_DIR / "distractors"


def _chunks_of(directory: Path) -> list[Chunk]:
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    return [
        c
        for p in sorted(directory.iterdir())
        for c in chunk_document(load_path(p), s.chunk_size, s.chunk_overlap)
    ]


@pytest.fixture(scope="module")
def chunks() -> list[Chunk]:
    return _chunks_of(SAMPLE_DIR)


def test_distractors_never_contain_an_answer() -> None:
    """Hard negatives must look relevant without holding any golden evidence span, or a
    correct retriever would be penalised for finding a legitimate answer elsewhere."""
    distractors = _chunks_of(DISTRACTOR_DIR)
    assert len({c.source for c in distractors}) >= 10
    assert not {c.source for c in distractors} & {g.source for g in GOLDEN}
    normalized = [" ".join(c.text.split()) for c in distractors]
    for item in GOLDEN:
        span = " ".join(item.evidence.split())
        assert not any(span in text for text in normalized), item.id


def test_size_and_mix() -> None:
    assert len(GOLDEN) >= 50
    assert len({g.id for g in GOLDEN}) == len(GOLDEN)
    assert sum(g.cross_lingual for g in GOLDEN) >= 15
    langs = Counter(g.lang for g in GOLDEN)
    assert langs["en"] >= 15 and langs["bn"] >= 15
    assert {g.source for g in GOLDEN} == {p.name for p in SAMPLE_DIR.iterdir()}


def test_smoke_subset_is_the_regression_queries() -> None:
    assert {(g.question, g.source) for g in GOLDEN if g.smoke} == set(QUERIES)


@pytest.mark.parametrize("item", GOLDEN, ids=lambda g: g.id)
def test_item_is_consistent(item: GoldenItem, chunks: list[Chunk]) -> None:
    assert detect_lang(item.question) == item.lang
    source_lang = "bn" if item.source.startswith("bn_") else "en"
    assert item.cross_lingual == (item.lang != source_lang)
    assert detect_lang(item.answer) == item.lang
    assert any(is_relevant(c, item) for c in chunks), "evidence span not inside any chunk"


def test_relevance_normalizes_whitespace() -> None:
    item = GOLDEN[0].model_copy(update={"source": "x.pdf", "evidence": "Guido van Rossum"})
    chunk = Chunk(
        chunk_id="c", doc_id="d", text="by Guido\nvan  Rossum.", source="x.pdf", page=1,
        chunk_index=0, lang="en",
    )  # fmt: skip
    assert is_relevant(chunk, item)
    assert not is_relevant(chunk.model_copy(update={"source": "y.pdf"}), item)
