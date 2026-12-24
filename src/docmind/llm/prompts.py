"""Grounded-answer prompt with numbered context passages."""

from collections.abc import Sequence

from docmind.llm.base import Message
from docmind.retrieval import ScoredChunk
from docmind.textutils import detect_lang

SYSTEM_PROMPT = (
    "You are DocMind, a careful assistant that answers questions using ONLY the numbered "
    "context passages provided. Cite every claim with its passage number in square brackets, "
    "e.g. [1] or [2][3]. If the passages do not contain the answer, say that you don't know. "
    "Answer in the same language as the question (Bangla or English). Be concise."
)


LANGUAGE_NAMES = {"en": "English", "bn": "Bangla"}


def answer_language(question: str) -> str:
    """Name of the language to answer in. Stated explicitly because small models told to use
    "the language of the question" tend to copy the language of the passages instead."""
    return LANGUAGE_NAMES[detect_lang(question)]


def format_context(contexts: Sequence[ScoredChunk]) -> str:
    return "\n\n".join(
        f"[{i}] (source: {c.chunk.source}, page {c.chunk.page})\n{c.chunk.text}"
        for i, c in enumerate(contexts, 1)
    )


def build_messages(question: str, contexts: Sequence[ScoredChunk]) -> list[Message]:
    user = (
        f"Context passages:\n\n{format_context(contexts)}\n\nQuestion: {question}\n\n"
        f"Answer in {answer_language(question)}."
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
