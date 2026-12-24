import datetime as dt
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from docmind.agent import (
    Agent,
    CalculatorTool,
    ChatService,
    ConversationStore,
    DocSearchTool,
    SourceRegistry,
    Turn,
)
from docmind.agent.agent import EMPTY_NUDGE, FINAL_NUDGE
from docmind.api.app import create_app
from docmind.grounding import GroundingChecker
from docmind.llm import LLMError, OpenAICompatibleClient
from docmind.service import DocMindService
from tests.conftest import SAMPLE_DIR, ScriptedChatLLM, calls, make_service, reply

TODAY = dt.date(2026, 12, 9)


@pytest.fixture
def docs(tmp_path: Path) -> DocMindService:
    svc = make_service(tmp_path)
    for p in sorted(SAMPLE_DIR.iterdir()):
        svc.ingest_path(p)
    return svc


def _agent(llm: ScriptedChatLLM, docs: DocMindService, max_steps: int = 4) -> Agent:
    tools = [DocSearchTool(docs, top_k=2), CalculatorTool()]
    return Agent(llm, tools, max_steps=max_steps, today=lambda: TODAY)


def test_direct_answer_without_tools(docs: DocMindService) -> None:
    llm = ScriptedChatLLM(reply("Hello! Ask me about your documents.", {"total_tokens": 12}))
    result = _agent(llm, docs).run("hi")
    assert result.answer.startswith("Hello") and result.steps == [] and result.sources == []
    assert (result.llm_calls, result.usage, result.hit_step_limit) == (
        1,
        {"total_tokens": 12},
        False,
    )

    messages, tools = llm.requests[0]
    assert "Today is 2026-12-09" in messages[0]["content"]
    assert "- doc_search:" in messages[0]["content"] and "- calculator:" in messages[0]["content"]
    assert [t["name"] for t in tools] == ["doc_search", "calculator"]
    assert messages[-1] == {"role": "user", "content": "hi"}
    assert "Answer in English" in messages[0]["content"]


def test_agent_is_told_the_language_of_the_latest_message(docs: DocMindService) -> None:
    llm = ScriptedChatLLM(reply("ঠিক আছে।"))
    history = [Turn(question="When did the Padma Bridge open?", answer="In June 2022.")]
    _agent(llm, docs).run("এটি কত লম্বা?", history)
    assert "Answer in Bangla" in llm.requests[0][0][0]["content"]


def test_tool_round_trip_with_citations(docs: DocMindService) -> None:
    llm = ScriptedChatLLM(
        calls(
            ("doc_search", {"query": "Python creator"}), ("calculator", {"expression": "2026-1991"})
        ),
        reply("Guido van Rossum created Python [1], released 35 years ago [3]."),
    )
    result = _agent(llm, docs).run("Who created Python and how long ago was it released?")

    assert [s.tool for s in result.steps] == ["doc_search", "calculator"]
    assert all(s.ok for s in result.steps)
    assert [s.kind for s in result.sources] == ["doc", "doc", "calc"]
    assert result.sources[2].text == "2026-1991 = 35"

    second_request = llm.requests[1][0]
    assistant, tool_1, tool_2 = second_request[-3:]
    assert assistant["extra_content"] == {"provider": "signature"}  # echoed verbatim
    assert tool_1["tool_call_id"] == "call_0" and tool_1["content"].startswith("[1] (")
    assert tool_2 == {"role": "tool", "tool_call_id": "call_1", "content": "[3] 2026-1991 = 35"}


def test_tool_errors_are_returned_to_the_model(docs: DocMindService) -> None:
    class Exploding(CalculatorTool):
        name = "exploding"

        def run(self, args: dict[str, Any], sources: SourceRegistry) -> str:
            raise RuntimeError("bug")

    llm = ScriptedChatLLM(
        calls(
            ("nonexistent", {}),
            ("calculator", {"expression": "1/0"}),
            ("calculator", {"_unparsed": "{bad"}),
            ("exploding", {}),
        ),
        reply("Sorry, I could not compute that."),
    )
    agent = Agent(llm, [CalculatorTool(), Exploding()], today=lambda: TODAY)
    result = agent.run("compute")
    assert [s.ok for s in result.steps] == [False, False, False, False]
    outputs = [m["content"] for m in llm.requests[1][0] if m["role"] == "tool"]
    assert "unknown tool 'nonexistent'" in outputs[0]
    assert "division by zero" in outputs[1]
    assert "not valid JSON" in outputs[2]
    assert outputs[3] == "ERROR: tool 'exploding' failed unexpectedly"
    assert result.answer.startswith("Sorry")


def test_step_limit_forces_a_final_answer(docs: DocMindService) -> None:
    llm = ScriptedChatLLM(
        calls(("calculator", {"expression": "1+1"})),
        calls(("calculator", {"expression": "2+2"})),
        reply("Here is what I found [1][2]."),
    )
    result = _agent(llm, docs, max_steps=2).run("loop forever")
    assert result.hit_step_limit and result.llm_calls == 3
    final_messages, final_tools = llm.requests[2]
    assert final_tools == [] and final_messages[-1] == {"role": "user", "content": FINAL_NUDGE}
    assert result.answer == "Here is what I found [1][2]."


def test_history_is_sent_before_the_question(docs: DocMindService) -> None:
    llm = ScriptedChatLLM(reply("6.15 km."))
    history = [Turn(question="When did the Padma Bridge open?", answer="In June 2022.")]
    _agent(llm, docs).run("How long is it?", history)
    roles = [(m["role"], m["content"]) for m in llm.requests[0][0][1:]]
    assert roles == [
        ("user", "When did the Padma Bridge open?"),
        ("assistant", "In June 2022."),
        ("user", "How long is it?"),
    ]


def test_llm_errors_propagate(docs: DocMindService) -> None:
    with pytest.raises(LLMError):
        _agent(ScriptedChatLLM(LLMError("quota")), docs).run("hi")


def test_memory_window_strip_and_eviction() -> None:
    store = ConversationStore(max_turns=2, max_sessions=2)
    for i in range(3):
        store.append("a", f"q{i}", f"answer {i} [1][2].")
    assert [t.question for t in store.history("a")] == ["q1", "q2"]
    assert store.history("a")[-1].answer == "answer 2."
    store.append("b", "q", "a")
    store.history("a")  # touch "a": "b" becomes least recently used
    store.append("c", "q", "a")
    assert store.exists("a") and store.exists("c") and not store.exists("b")
    assert store.clear("a") and not store.clear("a") and store.history("a") == []
    assert len(ConversationStore.new_session_id()) == 32


def test_chat_service_keeps_sessions_and_grounds_answers(docs: DocMindService) -> None:
    llm = ScriptedChatLLM(
        calls(("doc_search", {"query": "Padma Bridge opening"})),
        reply("It opened in June 2022 [1]. It is purple."),
        reply("6.15 km [1]."),
    )
    chat = ChatService(_agent(llm, docs), ConversationStore(), GroundingChecker(None))
    first = chat.chat("When did the Padma Bridge open?")
    assert len(first.session_id) == 32 and first.sources and first.steps
    assert first.grounding is not None
    assert [c.issue for c in first.grounding.claims] == ["ok", "uncited"]

    second = chat.chat("How long is it?", first.session_id)
    assert second.session_id == first.session_id
    assert second.grounding is None  # no tool was used, so there is nothing to ground against
    history = chat.history(first.session_id)
    assert history is not None and history[0].answer == "It opened in June 2022. It is purple."
    assert chat.history("unknown") is None


def test_openai_client_parses_tool_calls() -> None:
    message = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": "c1", "type": "function",
             "function": {"name": "doc_search", "arguments": '{"query": "Padma"}'}},
            {"id": "c2", "type": "function",
             "function": {"name": "calculator", "arguments": "{not json"}},
        ],
    }  # fmt: skip

    bodies: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(req.content))
        return httpx.Response(
            200, json={"choices": [{"message": message}], "usage": {"total_tokens": 7}}
        )

    client = OpenAICompatibleClient(
        "https://x.test/v1", "k", "m", transport=httpx.MockTransport(handler)
    )
    spec = {"name": "doc_search", "description": "d", "parameters": {"type": "object"}}
    out = client.chat([{"role": "user", "content": "q"}], [spec])

    assert bodies[0]["tools"] == [{"type": "function", "function": spec}]
    assert bodies[0]["model"] == "m"
    assert out.content is None and out.usage == {"total_tokens": 7}
    assert out.tool_calls[0].arguments == {"query": "Padma"}
    assert out.tool_calls[1].arguments == {"_unparsed": "{not json"}
    assert out.raw_message == message

    client.chat([{"role": "user", "content": "q"}], [])
    assert "tools" not in bodies[1]  # no tools: the forced final answer


@pytest.fixture
def api(docs: DocMindService) -> Iterator[tuple[TestClient, ScriptedChatLLM]]:
    llm = ScriptedChatLLM(
        calls(("doc_search", {"query": "Padma Bridge"})),
        reply("It opened in 2022 [1]."),
        reply("Follow-up answer."),
        LLMError("provider down"),
    )
    chat = ChatService(_agent(llm, docs), ConversationStore())
    with TestClient(create_app(docs, chat)) as client:
        yield client, llm


def test_chat_api_session_lifecycle(api: tuple[TestClient, ScriptedChatLLM]) -> None:
    client, _ = api
    assert client.get("/health").json()["agent"] == "scripted-llm"

    first = client.post("/chat", json={"message": "When did the Padma Bridge open?"}).json()
    sid = first["session_id"]
    assert first["answer"] == "It opened in 2022 [1]." and first["steps"][0]["tool"] == "doc_search"
    second = client.post("/chat", json={"message": "And then?", "session_id": sid})
    assert second.json()["session_id"] == sid

    history = client.get(f"/chat/{sid}").json()
    assert [t["question"] for t in history["turns"]] == [
        "When did the Padma Bridge open?",
        "And then?",
    ]

    assert client.post("/chat", json={"message": "x", "session_id": sid}).status_code == 502
    assert client.delete(f"/chat/{sid}").status_code == 204
    assert client.get(f"/chat/{sid}").status_code == 404
    assert client.delete(f"/chat/{sid}").status_code == 404


@pytest.mark.parametrize(
    "body", [{"message": ""}, {"message": "hi", "session_id": "../etc"}, {"session_id": "a"}]
)
def test_chat_api_validation(api: tuple[TestClient, ScriptedChatLLM], body: dict[str, str]) -> None:
    assert api[0].post("/chat", json=body).status_code == 422


def test_chat_api_without_llm(docs: DocMindService) -> None:
    with TestClient(create_app(docs)) as client:
        assert client.get("/health").json()["agent"] == "disabled"
        resp = client.post("/chat", json={"message": "hi"})
        assert resp.status_code == 503 and "needs an LLM" in resp.json()["detail"]


def _events(body: str) -> list[tuple[str, dict[str, Any]]]:
    out = []
    for block in body.strip().split("\n\n"):
        event, data = block.split("\n", 1)
        out.append((event.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return out


def test_chat_stream_reports_tools_then_the_result(docs: DocMindService) -> None:
    llm = ScriptedChatLLM(
        calls(("doc_search", {"query": "পদ্মা সেতু"}), ("calculator", {"expression": "1/0"})),
        reply("It opened in 2022 [1]."),
        LLMError("provider down"),
        RuntimeError("bug with internals"),
    )
    chat = ChatService(_agent(llm, docs), ConversationStore())
    with TestClient(create_app(docs, chat)) as client:
        resp = client.post("/chat/stream", json={"message": "When did it open?"})
        assert resp.headers["content-type"].startswith("text/event-stream")
        assert "পদ্মা" in resp.text  # readable UTF-8, not \u escapes
        events = _events(resp.text)
        assert [e for e, _ in events] == [
            "tool_start", "tool_end", "tool_start", "tool_end", "result",
        ]  # fmt: skip
        assert events[0][1]["tool"] == "doc_search" and events[1][1]["ok"]
        assert not events[3][1]["ok"]
        sid = events[-1][1]["session_id"]
        assert len(client.get(f"/chat/{sid}").json()["turns"]) == 1  # same memory as /chat

        failed = _events(client.post("/chat/stream", json={"message": "x"}).text)
        assert failed == [("error", {"detail": "provider down"})]
        crashed = _events(client.post("/chat/stream", json={"message": "x"}).text)
        assert crashed == [("error", {"detail": "Internal error"})]  # no internals leaked
        stats = client.get("/stats").json()["/chat/stream"]
        assert (stats["requests"], stats["errors"]) == (3, 2)


def test_streamed_chat_is_metered(docs: DocMindService) -> None:
    """The agent runs on a worker thread; its tokens must still reach the request log."""

    def handler(req: httpx.Request) -> httpx.Response:
        usage = {"prompt_tokens": 20, "completion_tokens": 4, "total_tokens": 24}
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "Hi."}}], "usage": usage}
        )

    llm = OpenAICompatibleClient(
        "https://x.test/v1", "k", "m", transport=httpx.MockTransport(handler)
    )
    chat = ChatService(Agent(llm, [CalculatorTool()]), ConversationStore())
    with TestClient(create_app(docs, chat)) as client:
        events = _events(client.post("/chat/stream", json={"message": "hi"}).text)
        assert events[-1][1]["usage"]["total_tokens"] == 24
        assert client.get("/stats").json()["/chat/stream"]["total_tokens"] == 24


def test_chat_stream_without_llm_is_503(docs: DocMindService) -> None:
    with TestClient(create_app(docs)) as client:
        assert client.post("/chat/stream", json={"message": "hi"}).status_code == 503


def test_empty_answer_is_asked_for_once_more(docs: DocMindService) -> None:
    llm = ScriptedChatLLM(
        calls(("calculator", {"expression": "6.15 * 0.621371"})),
        reply(""),
        reply("About 3.82 miles [1]."),
    )
    result = _agent(llm, docs).run("How long is it in miles?")
    assert result.answer == "About 3.82 miles [1]." and result.llm_calls == 3
    assert not result.hit_step_limit
    messages, tools = llm.requests[2]
    assert messages[-1] == {"role": "user", "content": EMPTY_NUDGE} and tools == []


def test_a_blank_answer_is_an_error_and_is_not_remembered(docs: DocMindService) -> None:
    llm = ScriptedChatLLM(reply("ok"), reply(" "), reply(""))
    chat = ChatService(_agent(llm, docs), ConversationStore())
    sid = chat.chat("hi").session_id
    with pytest.raises(LLMError, match="empty answer"):
        chat.chat("again", sid)
    assert len(chat.history(sid) or []) == 1
