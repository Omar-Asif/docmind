"""LLM-as-judge: faithfulness (claim-level) and answer relevance / correctness (1-5 scales).

Prompts are fixed constants so scores stay comparable across runs; run the judge at
temperature 0. Language may differ between question, answer and context (bn/en).
"""

from collections.abc import Sequence

from pydantic import BaseModel

from docmind.llm import LLMClient, Message
from docmind.llm.jsonparse import extract_json_object
from docmind.llm.prompts import format_context
from docmind.retrieval import ScoredChunk

FAITHFULNESS_PROMPT = (
    "You are a strict evaluator of a question-answering system. Check whether the ANSWER is "
    "supported by the CONTEXT passages. Split the answer into its factual claims; ignore "
    "filler, citation markers like [1], and statements that the answer is unknown. For each "
    "claim decide whether the context explicitly supports it; do not use outside knowledge. "
    "Context and answer may be in Bangla or English, and a claim in one language can be "
    "supported by a passage in the other. Reply with ONLY a JSON object: "
    '{"claims": [{"claim": "<claim>", "supported": true}]}'
)

RELEVANCE_PROMPT = (
    "You grade an answer to a question on two 1-5 scales. "
    "relevance: does the answer directly address the question that was asked? "
    "(5 = fully, 3 = partly, 1 = off-topic or refuses). "
    "correctness: compared with the REFERENCE answer, are the key facts right? "
    "(5 = all key facts match, 3 = partly right or incomplete, 1 = wrong or missing). "
    "Question, answer and reference may be in different languages (Bangla/English); judge "
    'meaning, not language. Reply with ONLY a JSON object: {"relevance": 1, "correctness": 1}'
)


class JudgeError(ValueError):
    """The judge's reply could not be parsed."""


class JudgedClaim(BaseModel):
    claim: str
    supported: bool


class Faithfulness(BaseModel):
    claims: list[JudgedClaim]

    @property
    def score(self) -> float:
        """Supported share of claims; 1.0 when the answer makes no factual claim."""
        if not self.claims:
            return 1.0
        return sum(c.supported for c in self.claims) / len(self.claims)


class Relevance(BaseModel):
    relevance: float  # normalized to 0-1 from the 1-5 scale
    correctness: float


def _scale(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise JudgeError(f"{field} is not a number: {value!r}")
    return (min(max(float(value), 1.0), 5.0) - 1.0) / 4.0


class Judge:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    def _ask(self, system: str, user: str) -> dict[str, object]:
        messages: list[Message] = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        data = extract_json_object(self.llm.generate(messages))
        if data is None:
            raise JudgeError("judge reply is not a JSON object")
        return data

    def faithfulness(self, answer: str, contexts: Sequence[ScoredChunk]) -> Faithfulness:
        data = self._ask(
            FAITHFULNESS_PROMPT, f"CONTEXT:\n\n{format_context(contexts)}\n\nANSWER:\n{answer}"
        )
        raw_claims = data.get("claims")
        if not isinstance(raw_claims, list):
            raise JudgeError("'claims' is not a list")
        try:
            return Faithfulness(claims=[JudgedClaim.model_validate(c) for c in raw_claims])
        except ValueError as e:
            raise JudgeError(f"malformed claim: {e}") from e

    def relevance(self, question: str, answer: str, reference: str) -> Relevance:
        data = self._ask(
            RELEVANCE_PROMPT,
            f"QUESTION:\n{question}\n\nREFERENCE:\n{reference}\n\nANSWER:\n{answer}",
        )
        return Relevance(
            relevance=_scale(data.get("relevance"), "relevance"),
            correctness=_scale(data.get("correctness"), "correctness"),
        )
