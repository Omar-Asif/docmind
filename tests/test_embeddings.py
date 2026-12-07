import numpy as np
import pytest

from docmind.embeddings import HashingEmbedder


def test_hashing_embedder_shape_and_norm() -> None:
    emb = HashingEmbedder(32)
    m = emb.embed_documents(["hello world", "বাংলা ভাষা"])
    assert m.shape == (2, 32)
    assert m.dtype == np.float32
    assert np.allclose(np.linalg.norm(m, axis=1), 1.0)
    assert emb.embed_documents([]).shape == (0, 32)


def test_hashing_embedder_deterministic() -> None:
    a = HashingEmbedder(32).embed_query("same text")
    b = HashingEmbedder(32).embed_query("same text")
    assert np.array_equal(a, b)


@pytest.mark.slow
def test_e5_cross_lingual_similarity() -> None:
    from docmind.embeddings import E5Embedder

    emb = E5Embedder()
    docs = emb.embed_documents(["পদ্মা সেতু ২০২২ সালে চালু হয়।", "Python is a programming language."])
    q = emb.embed_query("When did the Padma Bridge open?")
    assert docs.shape == (2, emb.dim)
    assert float(docs[0] @ q) > float(docs[1] @ q)
