from pathlib import Path

import pytest

from docmind.ingest import load_bytes, load_path

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "data" / "sample"


def test_load_markdown_utf8_bangla() -> None:
    doc = load_bytes("# শিরোনাম\n\nবাংলা লেখা।".encode(), "note.md")
    assert doc.source == "note.md"
    assert len(doc.pages) == 1
    assert "বাংলা" in doc.pages[0].text


def test_doc_id_is_content_hash() -> None:
    assert load_bytes(b"same", "a.txt").doc_id == load_bytes(b"same", "b.txt").doc_id
    assert load_bytes(b"one", "a.txt").doc_id != load_bytes(b"two", "a.txt").doc_id


def test_empty_pages_dropped() -> None:
    assert load_bytes(b"   \n", "blank.txt").pages == []


def test_unsupported_extension() -> None:
    with pytest.raises(ValueError, match="Unsupported"):
        load_bytes(b"x", "file.docx")


def test_load_sample_pdf_pages() -> None:
    doc = load_path(SAMPLE_DIR / "en_python_history.pdf")
    assert [p.number for p in doc.pages] == [1, 2]
    assert "Guido van Rossum" in " ".join(doc.pages[0].text.split())
    assert "2008" in doc.pages[1].text
