import copy
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from docmind.config import Settings
from docmind.embeddings import HashingEmbedder
from docmind.llm import (
    REWRITE_SYSTEM_PROMPT,
    ChatMessage,
    ChatResponse,
    LLMClient,
    Message,
    ToolCall,
)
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


def reply(text: str, usage: dict[str, int] | None = None) -> ChatResponse:
    """A final assistant turn."""
    return ChatResponse(
        content=text,
        tool_calls=[],
        raw_message={"role": "assistant", "content": text},
        usage=usage or {},
    )


def calls(*calls_: tuple[str, dict[str, Any]]) -> ChatResponse:
    """An assistant turn requesting tool calls. The raw message carries a provider-specific
    field so tests can check it is echoed back verbatim."""
    tool_calls = [
        ToolCall(id=f"call_{i}", name=name, arguments=args) for i, (name, args) in enumerate(calls_)
    ]
    raw = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": "{}"}}
            for c in tool_calls
        ],
        "extra_content": {"provider": "signature"},
    }
    return ChatResponse(content=None, tool_calls=tool_calls, raw_message=raw, usage={})


class ScriptedChatLLM:
    """Replays a fixed sequence of assistant turns; records what it was sent."""

    model = "scripted-llm"

    def __init__(self, *responses: ChatResponse | Exception) -> None:
        self.responses = list(responses)
        self.requests: list[tuple[list[ChatMessage], list[dict[str, Any]]]] = []

    def chat(self, messages: list[ChatMessage], tools: list[dict[str, Any]]) -> ChatResponse:
        self.requests.append((copy.deepcopy(messages), tools))
        nxt = self.responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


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
    settings = Settings(  # type: ignore[call-arg]
        _env_file=None,
        chunk_size=300,
        chunk_overlap=50,
        top_k=3,
        web_dir=tmp_path / "no-web",  # don't depend on whether the UI was built locally
    )
    store = InMemoryVectorStore.load(tmp_path, 256)
    return DocMindService(
        HashingEmbedder(256), store, llm, settings, persist_dir=tmp_path, reranker=reranker
    )


@pytest.fixture
def service(tmp_path: Path) -> DocMindService:
    return make_service(tmp_path)
