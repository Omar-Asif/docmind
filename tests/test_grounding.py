import unicodedata
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path

import pytest

from docmind.chunking import Chunk
from docmind.grounding import GroundingChecker
from docmind.retrieval import ScoredChunk
from docmind.textutils import tokenize
from tests.conftest import SAMPLE_DIR, FakeLLM, make_service


class OverlapScorer:
    """Fake cross-encoder: logit +5 if claim and passage share a content word, else -5."""

    name = "overlap"

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        words = {t for t in tokenize(query, drop_stopwords=True) if len(t) > 3}
        return [5.0 if words & set(tokenize(p)) else -5.0 for p in passages]


def _ctx(*texts: str) -> list[ScoredChunk]:
    return [
        ScoredChunk(
            chunk=Chunk(
                chunk_id=f"c{i}", doc_id="d", text=t, source="s", page=1, chunk_index=i, lang="en"
            ),
            score=1.0,
        )
        for i, t in enumerate(texts)
    ]


CTX = _ctx(
    "The Sundarbans is a mangrove forest with Bengal tigers.",
    "Python was created by Guido van Rossum.",
)
CHECK = GroundingChecker(OverlapScorer())


def test_fully_grounded_answer() -> None:
    report = CHECK.check(
        "The Sundarbans is a mangrove forest [1]. Python was created by Guido [2].", CTX
    )
    assert report.grounded and report.flagged == 0 and report.citation_coverage == 1.0
    assert [c.citations for c in report.claims] == [[1], [2]]
    assert all(c.support is not None and c.support > 0.99 for c in report.claims)
    assert report.claims[0].text == "The Sundarbans is a mangrove forest."


@pytest.mark.parametrize(
    ("answer", "issue"),
    [
        ("The Sundarbans is a mangrove forest [2].", "weak_support"),  # wrong passage cited
        ("Bengal tigers live in that forest.", "uncited"),
        ("Python was created by Guido [7].", "invalid_citation"),
    ],
)
def test_flagged_claims(answer: str, issue: str) -> None:
    report = CHECK.check(answer, CTX)
    assert not report.grounded and report.flagged == 1
    assert report.claims[0].issue == issue


def test_mixed_answer_coverage() -> None:
    report = CHECK.check("Python was created by Guido [2]. Tigers also write Python code.", CTX)
    assert report.flagged == 1 and report.citation_coverage == 0.5


def test_marker_after_period_counts() -> None:
    report = CHECK.check("Python was created by Guido van Rossum. [2]", CTX)
    assert report.grounded and report.claims[0].citations == [2]


def test_refusals_fillers_and_headings_are_not_claims() -> None:
    for answer in [
        "## The Sundarbans mangrove forest",
        "Sure!",
        "I don't know the exact cost of the bridge.",
        "উত্তরটি নথিতে উল্লেখ নেই।",
    ]:
        report = CHECK.check(answer, CTX)
        assert report.claims == [] and report.grounded and report.citation_coverage == 1.0


def test_bangla_claims() -> None:
    report = CHECK.check("সুন্দরবন একটি ম্যানগ্রোভ বন। [1] এখানে বাঘ বাস করে।", CTX)
    assert [c.issue for c in report.claims] == ["weak_support", "uncited"]  # fake is en-only


def test_without_scorer_only_citations_are_checked() -> None:
    report = GroundingChecker(None).check("The Sundarbans is a mangrove forest [2].", CTX)
    assert report.grounded and report.claims[0].support is None


def test_service_attaches_grounding_to_llm_answers(tmp_path: Path) -> None:
    answer = "The Sundarbans is a mangrove forest [1]. Tigers swim between islands."
    svc = make_service(tmp_path, llm=FakeLLM(answer))
    svc.ingest_path(SAMPLE_DIR / "en_sundarbans.md")
    res = svc.query("What is the Sundarbans?")
    assert res.grounding is not None and "grounding" in res.timings_ms
    assert [c.issue for c in res.grounding.claims] == ["ok", "uncited"]  # no scorer -> citations

    svc.settings.grounding = False
    assert svc.query("What is the Sundarbans?").grounding is None


def test_no_grounding_for_extractive_answers(tmp_path: Path) -> None:
    svc = make_service(tmp_path)
    svc.ingest_path(SAMPLE_DIR / "en_sundarbans.md")
    assert svc.query("tiger").grounding is None


def test_refusal_with_an_offer_is_not_flagged() -> None:
    """Seen live: both sentences were reported as unsupported claims."""
    answer = (
        "I do not have information about the capital of Japan in my documents. "
        "Would you like me to search Wikipedia for that information?"
    )
    report = GroundingChecker(None).check(answer, [])
    assert report.grounded and report.claims == []


def _other_spelling(text: str) -> str:
    """Two-part Bangla letters (base + nukta) -> the single characters many keyboards type."""
    for two, one in (
        ("\u09af\u09bc", "\u09df"),
        ("\u09a1\u09bc", "\u09dc"),
        ("\u09a2\u09bc", "\u09dd"),
    ):
        text = text.replace(two, one)
    return text


@pytest.mark.parametrize("spell", [partial(unicodedata.normalize, "NFC"), _other_spelling])
def test_bangla_refusal_is_recognized_in_both_spellings(spell: Callable[[str], str]) -> None:
    """Seen live with Gemini, which used the spelling the pattern did not have."""
    answer = spell("নথিপত্রে বাংলাদেশের সবচেয়ে বড় কোম্পানি সম্পর্কিত কোনো তথ্য পাওয়া যায়নি।")
    assert GroundingChecker(None).check(answer, []).claims == []


@pytest.mark.parametrize(
    ("answer", "claim", "issue"),
    [
        ("নথিপত্রে কোনো তথ্য নেই, তবে রাঙ্গামাটি বাংলাদেশের বৃহত্তম জেলা [1]।", "রাঙ্গামাটি", "ok"),
        ("I don't know the date, but the bridge is painted purple.", "the bridge is", "uncited"),
        (
            "The bridge is painted purple, but the cost is not mentioned.",
            "The bridge is",
            "uncited",
        ),
    ],
)
def test_claim_beside_a_refusal_is_still_checked(answer: str, claim: str, issue: str) -> None:
    """Seen live: 'no information in your documents, but X is Y' was skipped as a refusal."""
    claims = GroundingChecker(None).check(answer, _ctx("text")).claims
    assert [c.issue for c in claims] == [issue]
    assert claims[0].text.startswith(claim)
