"""Load PDF / TXT / MD files into page-level text."""

import hashlib
import io
from pathlib import Path

from pydantic import BaseModel
from pypdf import PdfReader
from pypdf.errors import PyPdfError

SUPPORTED_EXTENSIONS = frozenset({".pdf", ".txt", ".md"})


class DocumentError(ValueError):
    """The file cannot be read (corrupt, encrypted or not really a PDF)."""


class Page(BaseModel):
    number: int  # 1-based; text files are a single page
    text: str


class Document(BaseModel):
    doc_id: str
    source: str
    pages: list[Page]


def _doc_id(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def _pdf_pages(data: bytes) -> list[Page]:
    try:
        reader = PdfReader(io.BytesIO(data))
        return [Page(number=i, text=p.extract_text() or "") for i, p in enumerate(reader.pages, 1)]
    except (PyPdfError, ValueError, KeyError, TypeError, AttributeError) as e:
        # pypdf lets low-level errors escape on malformed files
        raise DocumentError(f"cannot read PDF: {e}") from e


def _text_pages(data: bytes) -> list[Page]:
    return [Page(number=1, text=data.decode("utf-8-sig", errors="replace"))]


def load_bytes(data: bytes, source: str) -> Document:
    """Parse raw file bytes; `source` (a filename) decides the format."""
    ext = Path(source).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type {ext!r}; expected one of {sorted(SUPPORTED_EXTENSIONS)}"
        )
    pages = _pdf_pages(data) if ext == ".pdf" else _text_pages(data)
    pages = [p for p in pages if p.text.strip()]
    return Document(doc_id=_doc_id(data), source=Path(source).name, pages=pages)


def load_path(path: Path) -> Document:
    return load_bytes(path.read_bytes(), path.name)
