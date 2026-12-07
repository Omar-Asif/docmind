from pathlib import Path

import numpy as np
import pytest
from qdrant_client import QdrantClient

from docmind.chunking import Chunk
from docmind.embeddings import HashingEmbedder
from docmind.retrieval import (
    BM25Index,
    HybridRetriever,
    InMemoryVectorStore,
    QdrantVectorStore,
    reciprocal_rank_fusion,
)

TEXTS = {
    "c0": "The Padma Bridge opened in June 2022 and connects Mawa and Janjira.",
    "c1": "রবীন্দ্রনাথ ঠাকুর ১৯১৩ সালে সাহিত্যে নোবেল পুরস্কার পান।",
    "c2": "BM25 is a lexical ranking function based on term frequency.",
    "c3": "The Sundarbans is the largest mangrove forest in the world.",
}


def _chunks() -> list[Chunk]:
    return [
        Chunk(chunk_id=cid, doc_id="d", text=t, source="s.md", page=1, chunk_index=i, lang="en")
        for i, (cid, t) in enumerate(TEXTS.items())
    ]


def test_rrf_known_scores() -> None:
    fused = reciprocal_rank_fusion([["a", "b"], ["b", "c"]], k=60)
    assert [d for d, _ in fused] == ["b", "a", "c"]
    assert fused[0][1] == pytest.approx(1 / 62 + 1 / 61)


def test_bm25_ranks_lexical_match_first() -> None:
    idx = BM25Index()
    idx.build(list(TEXTS), list(TEXTS.values()))
    assert idx.search("mangrove forest", k=2)[0][0] == "c3"
    assert idx.search("নোবেল পুরস্কার", k=2)[0][0] == "c1"
    assert idx.search("zzz", k=2) == []


def test_bm25_ignores_stopword_only_matches() -> None:
    idx = BM25Index()
    idx.build(list(TEXTS), list(TEXTS.values()))
    assert idx.search("what is the", k=3) == []


def test_bm25_empty() -> None:
    idx = BM25Index()
    idx.build([], [])
    assert idx.search("anything", k=3) == []


def test_in_memory_store_roundtrip(tmp_path: Path) -> None:
    emb = HashingEmbedder(64)
    store = InMemoryVectorStore(64)
    store.add(list(TEXTS), emb.embed_documents(list(TEXTS.values())))
    store.save(tmp_path)
    loaded = InMemoryVectorStore.load(tmp_path, 64)
    assert loaded.count() == 4
    top = loaded.search(emb.embed_query("Padma Bridge Mawa"), 1)
    assert top[0][0] == "c0"


def test_in_memory_store_length_mismatch() -> None:
    with pytest.raises(ValueError):
        InMemoryVectorStore(4).add(["a"], np.zeros((2, 4), dtype=np.float32))


def test_qdrant_store_local_mode() -> None:
    emb = HashingEmbedder(64)
    store = QdrantVectorStore(QdrantClient(":memory:"), "test", 64)
    store.add(list(TEXTS), emb.embed_documents(list(TEXTS.values())))
    assert store.count() == 4
    assert store.search(emb.embed_query("largest mangrove forest"), 1)[0][0] == "c3"


@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid"])
def test_retriever_modes(mode: str) -> None:
    emb = HashingEmbedder(128)
    r = HybridRetriever(emb, InMemoryVectorStore(128))
    r.add(_chunks())
    r.add(_chunks())  # idempotent
    assert len(r.chunks) == 4
    hits = r.retrieve("Padma Bridge Janjira", k=2, mode=mode)  # type: ignore[arg-type]
    assert hits[0].chunk.chunk_id == "c0"
    assert len(hits) <= 2


def test_retriever_has_doc() -> None:
    r = HybridRetriever(HashingEmbedder(32), InMemoryVectorStore(32))
    r.add(_chunks())
    assert r.has_doc("d")
    assert not r.has_doc("other")
