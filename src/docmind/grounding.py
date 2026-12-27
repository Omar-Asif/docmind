"""Answer grounding check: is every claim in a generated answer cited and supported?

Each sentence of the answer is a claim. A claim is flagged when it
  - cites nothing ("uncited"),
  - cites a passage number that was not in the context ("invalid_citation"), or
  - cites passages that a cross-encoder scores as not supporting it ("weak_support").

Support = max over cited passages of sigmoid(cross-encoder logit). The cross-encoder measures
relevance, not entailment: it catches citations of the wrong passage and many invented facts,
but not a wrong detail stated in an on-topic sentence. See docs/PROGRESS.md for calibration.
"""

import math
import re
from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel

from docmind.llm import cited_markers
from docmind.retrieval import Reranker, ScoredChunk
from docmind.textutils import normalize, split_sentences, tokenize

Issue = Literal["ok", "uncited", "invalid_citation", "weak_support"]

_MARKER_RE = re.compile(r"\s*\[\d+\]")
# Statements that the context lacks the answer are not factual claims; don't flag them.
# Matched against normalized text, so the pattern is normalized too.
_REFUSAL_RE = re.compile(
    normalize(
        r"don't know|do not know|not (?:mentioned|stated|specified|provided|contain)|"
        r"no information|do(?:es)? not have (?:any )?information|"
        r"cannot (?:find|answer)|জানি না|জানা নেই|উল্লেখ নেই|তথ্য নেই|পাওয়া যায়নি"
    ),
    re.IGNORECASE,
)
_CONTRAST_RE = re.compile(
    r",?\s*(?:\b(?:but|however)\b|(?<!\S)(?:তবে|কিন্তু)(?=[\s,])),?\s*", re.IGNORECASE
)


class Claim(BaseModel):
    text: str
    citations: list[int]
    support: float | None  # None when no scorer is configured or the citation is invalid
    issue: Issue


class GroundingReport(BaseModel):
    grounded: bool  # no flagged claims (an answer with no factual claims is trivially grounded)
    citation_coverage: float  # share of claims with valid citations (1.0 when there are none)
    flagged: int
    claims: list[Claim]


def _assertion(sentence: str) -> str:
    """The part of a sentence that states something. "The documents don't say, but X is Y"
    refuses and claims at once: only "X is Y" is left. A plain refusal leaves nothing."""
    text = normalize(sentence)
    if not _REFUSAL_RE.search(text):
        return sentence
    return ", ".join(c for c in _CONTRAST_RE.split(text) if c and not _REFUSAL_RE.search(c))


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


class GroundingChecker:
    def __init__(self, scorer: Reranker | None, min_support: float = 0.5, min_tokens: int = 3):
        self._scorer = scorer
        self._min_support = min_support
        self._min_tokens = min_tokens

    def _is_claim(self, text: str) -> bool:
        return (
            len(tokenize(text)) >= self._min_tokens
            and not text.lstrip().startswith("#")  # markdown heading
            and not text.rstrip().endswith("?")  # asking the user something states nothing
        )

    def _support(self, text: str, passages: list[str]) -> float | None:
        if self._scorer is None:
            return None
        return round(max(_sigmoid(s) for s in self._scorer.score(text, passages)), 4)

    def _claim(self, sentence: str, contexts: Sequence[ScoredChunk]) -> Claim:
        markers = sorted(cited_markers(sentence))
        text = _MARKER_RE.sub("", sentence).strip()
        if not markers:
            return Claim(text=text, citations=[], support=None, issue="uncited")
        if any(m < 1 or m > len(contexts) for m in markers):
            return Claim(text=text, citations=markers, support=None, issue="invalid_citation")
        support = self._support(text, [contexts[m - 1].chunk.text for m in markers])
        weak = support is not None and support < self._min_support
        return Claim(
            text=text, citations=markers, support=support, issue="weak_support" if weak else "ok"
        )

    def check(self, answer: str, contexts: Sequence[ScoredChunk]) -> GroundingReport:
        return summarize(
            [
                self._claim(s, contexts)
                for s in map(_assertion, split_sentences(answer))
                if self._is_claim(_MARKER_RE.sub("", s))
            ]
        )


def summarize(claims: list[Claim]) -> GroundingReport:
    flagged = sum(c.issue != "ok" for c in claims)
    valid = sum(c.issue in ("ok", "weak_support") for c in claims)
    return GroundingReport(
        grounded=flagged == 0,
        citation_coverage=round(valid / len(claims), 3) if claims else 1.0,
        flagged=flagged,
        claims=claims,
    )
