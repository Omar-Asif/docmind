"""Turn retrieved passages into an answer, with or without an LLM."""

import re
from collections.abc import Sequence

from docmind.llm.base import LLMClient
from docmind.llm.prompts import build_messages
from docmind.retrieval import ScoredChunk
from docmind.textutils import detect_lang

_MARKER_RE = re.compile(r"\[(\d+)\]")

NO_CONTEXT = {
    "en": "I couldn't find anything relevant in the ingested documents.",
    "bn": "আপলোড করা নথিতে প্রাসঙ্গিক কোনো তথ্য পাওয়া যায়নি।",
}


def cited_markers(answer: str) -> set[int]:
    return {int(m) for m in _MARKER_RE.findall(answer)}


def extractive_answer(contexts: Sequence[ScoredChunk], max_chars: int = 1000) -> str:
    """Fallback when no LLM is configured: quote the top passage. The limit exceeds the default
    chunk size, so the sentence that made the passage rank first is not cut off."""
    text = contexts[0].chunk.text
    snippet = text if len(text) <= max_chars else text[:max_chars].rsplit(" ", 1)[0] + " …"
    return f"(Extractive mode: no LLM configured.) {snippet} [1]"


class AnswerGenerator:
    def __init__(self, llm: LLMClient | None):
        self.llm = llm

    @property
    def mode(self) -> str:
        return self.llm.model if self.llm else "extractive"

    def generate(self, question: str, contexts: Sequence[ScoredChunk]) -> str:
        if not contexts:
            return NO_CONTEXT[detect_lang(question)]
        if self.llm is None:
            return extractive_answer(contexts)
        return self.llm.generate(build_messages(question, contexts))
