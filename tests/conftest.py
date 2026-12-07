from collections.abc import Sequence
from pathlib import Path

import pytest

from docmind.config import Settings
from docmind.embeddings import HashingEmbedder
from docmind.llm import REWRITE_SYSTEM_PROMPT, LLMClient, Message
from docmind.retrieval import InMemoryVectorStore, Reranker
from docmind.service import DocMindService

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "data" / "sample"


class FakeLLM:
    """Answers with `reply`; query-rewrite calls get `rewrite_reply` (or raise it)."""

    model = "fake-llm"

    def __init__(
        self,
        reply: str = "The bridge opened in 2022 [1].",
        rewrite_reply: str | Exception = "{}",
    ) -> None:
        self.reply = reply
        self.rewrite_reply = rewrite_reply
        self.calls: list[list[Message]] = []

    def generate(self, messages: list[Message]) -> str:
        self.calls.append(messages)
        if messages[0]["content"] == REWRITE_SYSTEM_PROMPT:
            if isinstance(self.rewrite_reply, Exception):
                raise self.rewrite_reply
            return self.rewrite_reply
        return self.reply


class FakeReranker:
    """Scores a passage by how many `favoured` words it contains; records each call."""

    name = "fake-reranker"

    def __init__(self, favoured: tuple[str, ...] = ()) -> None:
        self.favoured = favoured
        self.calls: list[tuple[str, int]] = []

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        self.calls.append((query, len(passages)))
        return [float(sum(w in p.lower() for w in self.favoured)) for p in passages]


def make_service(
    tmp_path: Path, llm: LLMClient | None = None, reranker: Reranker | None = None
) -> DocMindService:
    settings = Settings(_env_file=None, chunk_size=300, chunk_overlap=50, top_k=3)  # type: ignore[call-arg]
    store = InMemoryVectorStore.load(tmp_path, 256)
    return DocMindService(
        HashingEmbedder(256), store, llm, settings, persist_dir=tmp_path, reranker=reranker
    )


@pytest.fixture
def service(tmp_path: Path) -> DocMindService:
    return make_service(tmp_path)
