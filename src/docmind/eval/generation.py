"""Generation eval: answer each golden question with the full pipeline, then judge it."""

from collections.abc import Sequence

from pydantic import BaseModel

from docmind.eval.golden import GoldenItem
from docmind.eval.judge import Judge, JudgeError
from docmind.llm import LLMError
from docmind.service import DocMindService
from docmind.textutils import detect_lang


class GenerationItem(BaseModel):
    id: str
    cross_lingual: bool
    answer: str
    language_match: bool  # answer is in the question's language
    grounded: bool | None  # Phase 2 cross-encoder grounding check
    faithfulness: float | None = None
    n_claims: int | None = None
    relevance: float | None = None
    correctness: float | None = None
    judge_error: str | None = None


class GenerationReport(BaseModel):
    name: str
    n: int
    judged: int
    faithfulness: float
    answer_relevance: float
    correctness: float
    language_match: float
    grounding_pass_rate: float
    # share of judged answers where the cheap grounding check and the LLM judge agree on
    # "fully supported" (grounded == faithfulness 1.0)
    grounding_agreement: float | None
    items: list[GenerationItem]


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _answer_one(
    service: DocMindService, judge: Judge, item: GoldenItem, rewrite: bool
) -> GenerationItem:
    found = service.search(item.question, rewrite=rewrite)
    answer = service.generator.generate(item.question, found.contexts)
    report = service.grounding.check(answer, found.contexts) if found.contexts else None
    result = GenerationItem(
        id=item.id,
        cross_lingual=item.cross_lingual,
        answer=answer,
        language_match=detect_lang(answer) == item.lang,
        grounded=report.grounded if report else None,
    )
    try:
        faith = judge.faithfulness(answer, found.contexts)
        rel = judge.relevance(item.question, answer, item.answer)
    except (JudgeError, LLMError) as e:
        result.judge_error = str(e)[:200]
        return result
    result.faithfulness = faith.score
    result.n_claims = len(faith.claims)
    result.relevance = rel.relevance
    result.correctness = rel.correctness
    return result


def evaluate_generation(
    service: DocMindService,
    items: Sequence[GoldenItem],
    judge: Judge,
    name: str,
    rewrite: bool = False,
) -> GenerationReport:
    if service.generator.llm is None:
        raise ValueError("generation eval needs an LLM (set DOCMIND_LLM_PROVIDER and a key)")
    results = [_answer_one(service, judge, item, rewrite) for item in items]
    judged = [r for r in results if r.judge_error is None]
    with_grounding = [r for r in results if r.grounded is not None]
    both = [r for r in judged if r.grounded is not None]
    return GenerationReport(
        name=name,
        n=len(results),
        judged=len(judged),
        faithfulness=_mean([r.faithfulness for r in judged if r.faithfulness is not None]),
        answer_relevance=_mean([r.relevance for r in judged if r.relevance is not None]),
        correctness=_mean([r.correctness for r in judged if r.correctness is not None]),
        language_match=_mean([float(r.language_match) for r in results]),
        grounding_pass_rate=_mean([float(bool(r.grounded)) for r in with_grounding]),
        grounding_agreement=(
            _mean([float(r.grounded == (r.faithfulness == 1.0)) for r in both]) if both else None
        ),
        items=results,
    )
