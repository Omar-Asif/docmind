"""LLM query rewriting: turn a question into English + Bangla keyword search queries.

The rewrites are extra queries fused with the original (multi-query RRF), which gives the
BM25 leg a same-language query for cross-lingual questions. Any failure degrades to
"no rewrites" rather than failing the request.
"""

import logging

from docmind.llm.base import LLMClient, LLMError, Message
from docmind.llm.jsonparse import extract_json_object

log = logging.getLogger(__name__)

REWRITE_SYSTEM_PROMPT = (
    "You turn a user's question into search queries for a bilingual Bangla/English document "
    'search engine. Reply with ONLY a JSON object: {"en": "<English search query>", '
    '"bn": "<Bangla search query>"}. Keep names, numbers and key terms, drop filler words, '
    "and do not answer the question."
)


def parse_rewrites(raw: str, question: str, max_chars: int = 300) -> list[str]:
    """Extract the en/bn queries, dropping empties and duplicates of the question."""
    data = extract_json_object(raw)
    if data is None:
        return []
    seen = {" ".join(question.split()).casefold()}
    out: list[str] = []
    for key in ("en", "bn"):
        value = data.get(key)
        if not isinstance(value, str):
            continue
        query = " ".join(value.split())[:max_chars]
        if query and query.casefold() not in seen:
            seen.add(query.casefold())
            out.append(query)
    return out


class QueryRewriter:
    """`strict=False` (serving): LLM failures degrade to no rewrites. `strict=True` (evals):
    failures raise, so a rate-limited run cannot silently measure "rewrite" without rewrites."""

    def __init__(self, llm: LLMClient, strict: bool = False):
        self._llm = llm
        self.strict = strict

    def rewrite(self, question: str) -> list[str]:
        messages: list[Message] = [
            {"role": "system", "content": REWRITE_SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]
        try:
            raw = self._llm.generate(messages)
        except LLMError as e:
            if self.strict:
                raise
            log.warning("Query rewrite failed, using the original question only: %s", e)
            return []
        return parse_rewrites(raw, question)
