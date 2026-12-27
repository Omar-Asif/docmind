"""Language-aware text helpers shared by chunking and BM25."""

import re
import unicodedata
from typing import Literal

# Bangla Unicode block (U+0980–U+09FF) includes vowel signs and the hasanta, which
# `\w` alone would treat as word breaks.
_TOKEN_RE = re.compile(r"[\wঀ-৿]+", re.UNICODE)
_BANGLA_RE = re.compile(r"[ঀ-৿]")
_LETTER_RE = re.compile(r"[^\W\d_]", re.UNICODE)

Lang = Literal["bn", "en"]
_BANGLA_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")


def normalize(text: str) -> str:
    """One spelling per letter. Bangla \u09df, \u09dc and \u09dd also exist as base letter + nukta;
    the two look identical but compare as different. Keyboards, PDFs and LLMs use both. NFC
    always gives the two-part form (Unicode excludes these letters from composition)."""
    return unicodedata.normalize("NFC", text)


def ascii_digits(text: str) -> str:
    """Bangla digits (০-৯) -> ASCII digits; everything else unchanged."""
    return text.translate(_BANGLA_DIGITS)


# Function words only. Without this, BM25 "matches" questions on words like "the"/"when"
# and that noise can outvote the dense retriever inside RRF.
STOPWORDS = frozenset(
    normalize(
        """a an the and or but of to in on at by for with from as is are was were be been being
    do does did what when where which who whom whose why how this that these those it its
    i you he she we they me my your our their there here not no can could will would should
    has have had about into than then so if
    এবং ও বা কি কী কে কবে কোথায় কেন কিভাবে কীভাবে কোন কোনো এই ঐ সেই যে যা এ এর তার তাঁর
    তিনি তারা হয় হয়ে হয়েছে ছিল ছিলেন করে করেন জন্য থেকে সাথে সঙ্গে একটি না নয় আছে"""
    ).split()
)


def tokenize(text: str, drop_stopwords: bool = False) -> list[str]:
    """Lowercased word tokens; keeps Bangla words intact."""
    tokens: list[str] = _TOKEN_RE.findall(normalize(text).lower())
    return [t for t in tokens if t not in STOPWORDS] if drop_stopwords else tokens


_SENTENCE_BREAK_RE = re.compile(r"(?<=[.!?।])\s+|\n+")
_LEADING_CITATIONS_RE = re.compile(r"(?:\[\d+\]\s*)+")


def split_sentences(text: str) -> list[str]:
    """Split on . ! ? । followed by whitespace, and on newlines. Citation markers that open a
    fragment ("... 2022. [1] Next ...") belong to the previous sentence and are moved there."""
    sentences: list[str] = []
    for part in (p.strip() for p in _SENTENCE_BREAK_RE.split(text)):
        lead = _LEADING_CITATIONS_RE.match(part)
        if lead and sentences:
            sentences[-1] = f"{sentences[-1]} {lead.group(0).strip()}"
            part = part[lead.end() :].lstrip(" .!?।")
        if part:
            sentences.append(part)
    return sentences


def detect_lang(text: str, threshold: float = 0.3) -> Lang:
    """'bn' if at least `threshold` of letters are Bangla, else 'en'."""
    letters = len(_LETTER_RE.findall(text)) + len(_BANGLA_RE.findall(text))
    if letters == 0:
        return "en"
    return "bn" if len(_BANGLA_RE.findall(text)) / letters >= threshold else "en"
