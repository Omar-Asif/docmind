"""Golden Q&A set: questions with a source document, an evidence span and a reference answer.

A retrieved chunk is *relevant* to an item when it comes from the item's source document and
contains the evidence span (whitespace-normalized, so PDF line breaks don't matter). This is
stricter than document-level matching: the chunk must hold the actual answer.
"""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from docmind.chunking import Chunk


class GoldenItem(BaseModel):
    id: str
    question: str
    lang: Literal["en", "bn"]
    cross_lingual: bool  # question language differs from the source document's language
    smoke: bool = False  # part of the small CI smoke subset
    source: str
    evidence: str
    answer: str  # reference answer, in the question's language


def _normalize(text: str) -> str:
    return " ".join(text.split())


def is_relevant(chunk: Chunk, item: GoldenItem) -> bool:
    return chunk.source == item.source and _normalize(item.evidence) in _normalize(chunk.text)


def load_golden(path: Path) -> list[GoldenItem]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [GoldenItem.model_validate_json(line) for line in lines if line.strip()]
