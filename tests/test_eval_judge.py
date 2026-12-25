from pathlib import Path

import pytest

from docmind.chunking import Chunk
from docmind.eval.generation import evaluate_generation
from docmind.eval.judge import FAITHFULNESS_PROMPT, RELEVANCE_PROMPT, Judge, JudgeError
from docmind.eval.llm_cache import CachingLLM, Throttle, ThrottledLLM
from docmind.llm import LLMError, Message
from docmind.retrieval import ScoredChunk
from tests.conftest import SAMPLE_DIR, FakeLLM, make_service
from tests.test_golden import GOLDEN

CTX = [
    ScoredChunk(
        chunk=Chunk(
            chunk_id="c", doc_id="d", text="Python was created by Guido van Rossum.",
            source="s", page=1, chunk_index=0, lang="en",
        ),
        score=1.0,
    )
]  # fmt: skip


class JudgeLLM:
    """Replies to the two judge prompts with canned JSON (or raises)."""

    model = "judge"

    def __init__(self, faith: str, rel: str = '{"relevance": 5, "correctness": 3}') -> None:
        self.faith, self.rel = faith, rel
        self.calls = 0

    def generate(self, messages: list[Message]) -> str:
        self.calls += 1
        system = messages[0]["content"]
        if system == FAITHFULNESS_PROMPT:
            return self.faith
        if system == RELEVANCE_PROMPT:
            if self.rel == "raise":
                raise LLMError("quota")
            return self.rel
        raise AssertionError("unexpected prompt")


def test_faithfulness_score() -> None:
    claims = '[{"claim": "a", "supported": true}, {"claim": "b", "supported": false}]'
    faith = f'```json\n{{"claims": {claims}}}\n```'
    result = Judge(JudgeLLM(faith)).faithfulness("answer", CTX)
    assert result.score == 0.5 and len(result.claims) == 2


def test_faithfulness_without_claims_is_perfect() -> None:
    assert Judge(JudgeLLM('{"claims": []}')).faithfulness("I don't know.", CTX).score == 1.0


@pytest.mark.parametrize(
    "faith", ["no json", '{"claims": "nope"}', '{"claims": [{"claim": "a"}]}', "[1]"]
)
def test_faithfulness_parse_errors(faith: str) -> None:
    with pytest.raises(JudgeError):
        Judge(JudgeLLM(faith)).faithfulness("answer", CTX)


@pytest.mark.parametrize(
    ("rel", "expected"),
    [
        ('{"relevance": 5, "correctness": 1}', (1.0, 0.0)),
        ('{"relevance": 3, "correctness": 4.0}', (0.5, 0.75)),
        ('{"relevance": 9, "correctness": 0}', (1.0, 0.0)),  # clamped to 1-5
    ],
)
def test_relevance_scaling(rel: str, expected: tuple[float, float]) -> None:
    r = Judge(JudgeLLM("{}", rel)).relevance("q", "a", "ref")
    assert (r.relevance, r.correctness) == expected


@pytest.mark.parametrize("rel", ['{"relevance": "high", "correctness": 3}', '{"relevance": true}'])
def test_relevance_parse_errors(rel: str) -> None:
    with pytest.raises(JudgeError):
        Judge(JudgeLLM("{}", rel)).relevance("q", "a", "ref")


def test_caching_llm_persists_and_keys_on_messages(tmp_path: Path) -> None:
    inner = FakeLLM("cached answer")
    path = tmp_path / "cache.jsonl"
    msg: list[Message] = [{"role": "user", "content": "hello"}]

    first = CachingLLM(inner, path)
    assert first.generate(msg) == first.generate(msg) == "cached answer"
    assert (first.hits, first.misses, len(inner.calls)) == (1, 1, 1)

    second = CachingLLM(inner, path)  # new process, same file
    assert second.generate(msg) == "cached answer" and len(inner.calls) == 1
    second.generate([{"role": "user", "content": "different"}])
    assert len(inner.calls) == 2


def test_shared_throttle_spaces_calls_across_clients() -> None:
    now = [100.0]
    sleeps: list[float] = []

    def sleep(s: float) -> None:
        sleeps.append(s)
        now[0] += s

    throttle = Throttle(4.0, clock=lambda: now[0], sleep=sleep)
    gen, judge = ThrottledLLM(FakeLLM(), throttle), ThrottledLLM(FakeLLM(), throttle)
    msg: list[Message] = [{"role": "user", "content": "x"}]
    gen.generate(msg)
    now[0] += 1.0
    judge.generate(msg)  # different client, same throttle -> waits 3 s
    now[0] += 10.0
    gen.generate(msg)
    assert sleeps == [3.0]


def test_evaluate_generation_with_fakes(tmp_path: Path) -> None:
    svc = make_service(tmp_path, llm=FakeLLM("Python was created by Guido van Rossum [1]."))
    for p in sorted(SAMPLE_DIR.iterdir()):
        svc.ingest_path(p)
    items = [g for g in GOLDEN if g.id in ("q26", "q28", "q27")]  # en, en, bn question
    judge = Judge(JudgeLLM('{"claims": [{"claim": "a", "supported": true}]}'))

    report = evaluate_generation(svc, items, judge, name="test")
    assert (report.n, report.judged) == (3, 3)
    assert report.faithfulness == 1.0
    assert report.answer_relevance == 1.0 and report.correctness == 0.5
    assert report.language_match == pytest.approx(2 / 3)  # English answer to the bn question
    crossing = [r for r in report.items if r.cross_lingual]
    assert report.language_match_cross_lingual == pytest.approx(
        sum(r.language_match for r in crossing) / len(crossing)
    )
    assert report.grounding_pass_rate == 1.0 and report.grounding_agreement == 1.0

    failing = evaluate_generation(
        svc, items[:1], Judge(JudgeLLM('{"claims": []}', "raise")), name="err"
    )
    assert failing.judged == 0 and failing.items[0].judge_error == "quota"


def test_all_answers_are_generated_before_judging(tmp_path: Path) -> None:
    """Interleaving would make a local server swap models twice per question."""
    order: list[str] = []

    class Generator(FakeLLM):
        def generate(self, messages: list[Message]) -> str:
            order.append("answer")
            return super().generate(messages)

    class Grader(JudgeLLM):
        def generate(self, messages: list[Message]) -> str:
            order.append("judge")
            return super().generate(messages)

    svc = make_service(tmp_path, llm=Generator())
    svc.ingest_path(SAMPLE_DIR / "en_sundarbans.md")
    evaluate_generation(svc, GOLDEN[:2], Judge(Grader('{"claims": []}')), name="order")
    assert order == ["answer"] * 2 + ["judge"] * 4


def test_evaluate_generation_requires_llm(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="needs an LLM"):
        evaluate_generation(make_service(tmp_path), GOLDEN[:1], Judge(FakeLLM()), name="x")
