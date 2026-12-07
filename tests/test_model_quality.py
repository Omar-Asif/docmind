"""Slow regression tests with the real E5 embedder and the real cross-encoder reranker."""

import pytest

from docmind.config import Settings
from docmind.embeddings import E5Embedder
from docmind.retrieval import CrossEncoderReranker, InMemoryVectorStore, ScoredChunk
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


@pytest.mark.parametrize(
    ("claim", "source", "grounded"),
    [
        ("The Padma Bridge is 6.15 kilometres long.", "bn_padma_bridge.md", True),  # en -> bn
        ("সুন্দরবনের প্রায় ৬০ শতাংশ বাংলাদেশে অবস্থিত।", "en_sundarbans.md", True),  # bn -> en
        ("Python was created by Guido van Rossum.", "en_python_history.pdf", True),
        ("The Padma Bridge is 6.15 kilometres long.", "en_sundarbans.md", False),  # wrong source
        ("Python was created by Guido van Rossum.", "bn_rabindranath.txt", False),  # wrong source
        ("The Padma Bridge cost 50 billion US dollars to build.", "bn_padma_bridge.md", False),
    ],
)
def test_grounding_with_real_cross_encoder(
    service: DocMindService, claim: str, source: str, grounded: bool
) -> None:
    contexts = [
        ScoredChunk(chunk=c, score=0.0) for c in service.retriever.chunks if c.source == source
    ]
    answer = claim + " " + "".join(f"[{i}]" for i in range(1, len(contexts) + 1))
    report = service.grounding.check(answer, contexts)
    assert report.grounded is grounded
    assert report.claims[0].issue == ("ok" if grounded else "weak_support")


@pytest.mark.parametrize(("question", "expected"), QUERIES[:3])
def test_hybrid_without_rerank_hit_at_3(
    service: DocMindService, question: str, expected: str
) -> None:
    sources = [c.source for c in service.query(question, rerank=False).citations[:3]]
    assert expected in sources
