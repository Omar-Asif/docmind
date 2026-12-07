"""Recursive character splitter with overlap, aware of Bangla sentence ends (danda)."""

from pydantic import BaseModel

from docmind.ingest.loaders import Document
from docmind.textutils import detect_lang

# Coarse to fine. "।" is the Bangla full stop (danda).
SEPARATORS: tuple[str, ...] = ("\n\n", "\n", "। ", ". ", "? ", "! ", "; ", ", ", " ", "")


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    text: str
    source: str
    page: int
    chunk_index: int
    lang: str


def _split_on(text: str, sep: str) -> list[str]:
    """Split keeping the separator attached to the left piece."""
    if sep == "":
        return list(text)
    parts = text.split(sep)
    return [p + sep for p in parts[:-1]] + [parts[-1]]


def _atomize(text: str, size: int, separators: tuple[str, ...]) -> list[str]:
    """Break text into pieces no longer than `size`, using the coarsest separator possible."""
    if len(text) <= size:
        return [text]
    sep, *rest = separators
    if sep and sep not in text:
        return _atomize(text, size, tuple(rest))
    pieces: list[str] = []
    for part in _split_on(text, sep):
        pieces.extend(_atomize(part, size, tuple(rest)) if len(part) > size else [part])
    return pieces


def _merge(pieces: list[str], size: int, overlap: int) -> list[str]:
    """Greedily pack pieces into chunks; start each new chunk with ~`overlap` trailing chars."""
    chunks: list[str] = []
    window: list[str] = []
    length = 0
    for piece in pieces:
        if window and length + len(piece) > size:
            chunks.append("".join(window))
            while window and (length > overlap or length + len(piece) > size):
                length -= len(window.pop(0))
        window.append(piece)
        length += len(piece)
    if window:
        chunks.append("".join(window))
    return [c.strip() for c in chunks if c.strip()]


def split_text(text: str, size: int = 800, overlap: int = 120) -> list[str]:
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    return _merge(_atomize(text, size, SEPARATORS), size, overlap)


def chunk_document(doc: Document, size: int = 800, overlap: int = 120) -> list[Chunk]:
    chunks: list[Chunk] = []
    for page in doc.pages:
        for text in split_text(page.text, size, overlap):
            idx = len(chunks)
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}-{idx}",
                    doc_id=doc.doc_id,
                    text=text,
                    source=doc.source,
                    page=page.number,
                    chunk_index=idx,
                    lang=detect_lang(text),
                )
            )
    return chunks
