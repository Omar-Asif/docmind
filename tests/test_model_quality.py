"""Slow regression tests with the real E5 embedder and the real cross-encoder reranker."""

import pytest

from docmind.config import Settings
from docmind.embeddings import E5Embedder
from docmind.retrieval import CrossEncoderReranker, InMemoryVectorStore
from docmind.service import DocMindService
from tests.conftest import SAMPLE_DIR

pytestmark = pytest.mark.slow

# (question, expected top-1 source). Cross-lingual pairs are marked.
QUERIES = [
    ("When did the Padma Bridge open?", "bn_padma_bridge.md"),  # en -> bn
    ("সুন্দরবনের কত অংশ বাংলাদেশে?", "en_sundarbans.md"),  # bn -> en
    ("রবীন্দ্রনাথ কবে নোবেল পুরস্কার পান?", "bn_rabindranath.txt"),
    ("Who created Python?", "en_python_history.pdf"),
    ("আন্তর্জাতিক মাতৃভাষা দিবস কবে ঘোষণা করা হয়?", "bn_language_movement.md"),
    ("What is reciprocal rank fusion?", "en_rag_overview.md"),
    ("Who wrote Bangladesh's national anthem?", "bn_rabindranath.txt"),  # en -> bn
    ("ট্রান্সফরমার মডেল কোন পেপারে প্রথম প্রস্তাব করা হয়?", "en_transformers.txt"),  # bn -> en
    ("How long is the Padma Bridge?", "bn_padma_bridge.md"),  # en -> bn
    ("সুন্দরবনে কোন বাঘ পাওয়া যায়?", "en_sundarbans.md"),  # bn -> en
]


@pytest.fixture(scope="module")
def service() -> DocMindService:
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    svc = DocMindService(
        E5Embedder(), InMemoryVectorStore(384), None, settings, None, CrossEncoderReranker()
    )
    for p in sorted(SAMPLE_DIR.iterdir()):
        svc.ingest_path(p)
    return svc


@pytest.mark.parametrize(("question", "expected"), QUERIES)
def test_reranked_top1(service: DocMindService, question: str, expected: str) -> None:
    assert service.query(question).citations[0].source == expected


@pytest.mark.parametrize(("question", "expected"), QUERIES[:3])
def test_hybrid_without_rerank_hit_at_3(
    service: DocMindService, question: str, expected: str
) -> None:
    sources = [c.source for c in service.query(question, rerank=False).citations[:3]]
    assert expected in sources
