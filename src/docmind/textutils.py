"""Language-aware text helpers shared by chunking and BM25."""

import re
from typing import Literal

# Bangla Unicode block (U+0980–U+09FF) includes vowel signs and the hasanta, which
# `\w` alone would treat as word breaks.
_TOKEN_RE = re.compile(r"[\wঀ-৿]+", re.UNICODE)
_BANGLA_RE = re.compile(r"[ঀ-৿]")
_LETTER_RE = re.compile(r"[^\W\d_]", re.UNICODE)

Lang = Literal["bn", "en"]


def tokenize(text: str) -> list[str]:
    """Lowercased word tokens; keeps Bangla words intact."""
    return _TOKEN_RE.findall(text.lower())


def detect_lang(text: str, threshold: float = 0.3) -> Lang:
    """'bn' if at least `threshold` of letters are Bangla, else 'en'."""
    letters = len(_LETTER_RE.findall(text)) + len(_BANGLA_RE.findall(text))
    if letters == 0:
        return "en"
    return "bn" if len(_BANGLA_RE.findall(text)) / letters >= threshold else "en"
