from pathlib import Path

import pytest

from docmind.llm import LLMError, QueryRewriter, parse_rewrites
from tests.conftest import SAMPLE_DIR, FakeLLM, make_service

Q = "How long is the Padma Bridge?"
REWRITE = '{"en": "Padma Bridge length", "bn": "পদ্মা সেতু দৈর্ঘ্য"}'


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (REWRITE, ["Padma Bridge length", "পদ্মা সেতু দৈর্ঘ্য"]),
        (f"Sure! Here you go:\n```json\n{REWRITE}\n```", ["Padma Bridge length", "পদ্মা সেতু দৈর্ঘ্য"]),
        ('{"en": "  Padma   Bridge  ", "bn": ""}', ["Padma Bridge"]),
        ('{"en": "how long is the padma bridge?", "bn": "x"}', ["x"]),  # copy of question dropped
        ('{"en": "same", "bn": "SAME"}', ["same"]),
        ('{"en": 42, "bn": null}', []),
        ("not json at all", []),
        ("{broken json", []),
        ("[1, 2]", []),
    ],
)
def test_parse_rewrites(raw: str, expected: list[str]) -> None:
    assert parse_rewrites(raw, Q) == expected


def test_parse_rewrites_truncates() -> None:
    assert parse_rewrites('{"en": "' + "a" * 500 + '"}', Q, max_chars=10) == ["a" * 10]


def test_rewriter_sends_system_prompt_and_parses() -> None:
    llm = FakeLLM(rewrite_reply=REWRITE)
    assert QueryRewriter(llm).rewrite(Q) == ["Padma Bridge length", "পদ্মা সেতু দৈর্ঘ্য"]
    assert llm.calls[0][1] == {"role": "user", "content": Q}


def test_rewriter_degrades_on_llm_error() -> None:
    assert QueryRewriter(FakeLLM(rewrite_reply=LLMError("down"))).rewrite(Q) == []


def test_strict_rewriter_raises() -> None:
    with pytest.raises(LLMError):
        QueryRewriter(FakeLLM(rewrite_reply=LLMError("quota")), strict=True).rewrite(Q)


def test_bangla_rewrite_lets_bm25_find_bangla_doc(tmp_path: Path) -> None:
    svc = make_service(tmp_path, llm=FakeLLM(rewrite_reply=REWRITE))
    for p in sorted(SAMPLE_DIR.iterdir()):
        svc.ingest_path(p)

    plain = svc.query(Q, mode="bm25")  # rewriting is off by default
    assert plain.search_queries == [Q] and "rewrite" not in plain.timings_ms
    assert all(c.source != "bn_padma_bridge.md" for c in plain.citations)

    res = svc.query(Q, mode="bm25", rewrite=True)
    assert res.search_queries == [Q, "Padma Bridge length", "পদ্মা সেতু দৈর্ঘ্য"]
    assert "rewrite" in res.timings_ms
    assert res.citations[0].source == "bn_padma_bridge.md"


def test_rewrite_failure_still_answers(tmp_path: Path) -> None:
    svc = make_service(tmp_path, llm=FakeLLM(rewrite_reply=LLMError("rate limited")))
    svc.ingest_path(SAMPLE_DIR / "en_sundarbans.md")
    res = svc.query("Sundarbans tiger", rewrite=True)
    assert res.search_queries == ["Sundarbans tiger"]
    assert res.answer == FakeLLM().reply


def test_rewrite_is_noop_without_llm(tmp_path: Path) -> None:
    svc = make_service(tmp_path)
    svc.ingest_path(SAMPLE_DIR / "en_sundarbans.md")
    assert svc.query("tiger", rewrite=True).search_queries == ["tiger"]
