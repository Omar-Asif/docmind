import itertools

import pytest

from docmind.chunking import chunk_document, split_text
from docmind.ingest import Document, Page


def test_short_text_is_single_chunk() -> None:
    assert split_text("Hello world.", size=100, overlap=10) == ["Hello world."]


def test_chunks_respect_size_and_overlap() -> None:
    text = " ".join(f"Sentence number {i} is here." for i in range(200))
    chunks = split_text(text, size=200, overlap=50)
    assert len(chunks) > 5
    assert all(len(c) <= 200 for c in chunks)
    # consecutive chunks share text (overlap)
    for a, b in itertools.pairwise(chunks):
        assert b.split()[0] in a


def test_prefers_paragraph_boundaries() -> None:
    text = "A" * 90 + "\n\n" + "B" * 90
    assert split_text(text, size=100, overlap=0) == ["A" * 90, "B" * 90]


def test_bangla_splits_on_danda() -> None:
    sentence = "বাংলাদেশ একটি সুন্দর দেশ। "
    chunks = split_text(sentence * 20, size=80, overlap=0)
    assert all(c.endswith("।") for c in chunks)


def test_long_word_is_hard_split() -> None:
    assert all(len(c) <= 10 for c in split_text("x" * 35, size=10, overlap=0))


def test_invalid_overlap() -> None:
    with pytest.raises(ValueError):
        split_text("abc", size=10, overlap=10)


def test_chunk_document_metadata() -> None:
    doc = Document(
        doc_id="d1",
        source="x.pdf",
        pages=[Page(number=1, text="Intro text."), Page(number=2, text="সেতুটি ২০২২ সালে খোলা হয়।")],
    )
    chunks = chunk_document(doc, size=100, overlap=10)
    assert [(c.chunk_id, c.page, c.lang) for c in chunks] == [("d1-0", 1, "en"), ("d1-1", 2, "bn")]
    assert all(c.source == "x.pdf" for c in chunks)
