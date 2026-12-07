from pathlib import Path

import pytest

from docmind.config import Settings
from docmind.embeddings import HashingEmbedder
from docmind.llm import LLMClient, Message
from docmind.retrieval import InMemoryVectorStore
from docmind.service import DocMindService

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "data" / "sample"


class FakeLLM:
    model = "fake-llm"

    def __init__(self, reply: str = "The bridge opened in 2022 [1].") -> None:
        self.reply = reply
        self.calls: list[list[Message]] = []

    def generate(self, messages: list[Message]) -> str:
        self.calls.append(messages)
        return self.reply


def make_service(tmp_path: Path, llm: LLMClient | None = None) -> DocMindService:
    settings = Settings(_env_file=None, chunk_size=300, chunk_overlap=50, top_k=3)  # type: ignore[call-arg]
    store = InMemoryVectorStore.load(tmp_path, 256)
    return DocMindService(HashingEmbedder(256), store, llm, settings, persist_dir=tmp_path)


@pytest.fixture
def service(tmp_path: Path) -> DocMindService:
    return make_service(tmp_path)
