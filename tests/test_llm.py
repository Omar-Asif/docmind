import json

import httpx
import pytest
from pydantic import SecretStr

from docmind.chunking import Chunk
from docmind.config import Settings
from docmind.llm import (
    PROVIDERS,
    AnswerGenerator,
    LLMError,
    OpenAICompatibleClient,
    build_llm,
    build_messages,
    cited_markers,
)
from docmind.llm.openai_compat import LOCAL_TIMEOUT_S
from docmind.retrieval import ScoredChunk
from tests.conftest import FakeLLM


def _ctx(text: str = "Padma Bridge opened in 2022.") -> list[ScoredChunk]:
    chunk = Chunk(
        chunk_id="d-0", doc_id="d", text=text, source="a.md", page=1, chunk_index=0, lang="en"
    )
    return [ScoredChunk(chunk=chunk, score=0.9)]


def test_build_messages_numbers_passages() -> None:
    msgs = build_messages("When?", _ctx())
    assert msgs[0]["role"] == "system"
    assert "[1] (source: a.md, page 1)" in msgs[1]["content"]
    assert msgs[1]["content"].endswith("Question: When?\n\nAnswer in English.")


@pytest.mark.parametrize(
    ("question", "language"), [("When did it open?", "English"), ("কবে উদ্বোধন হয়?", "Bangla")]
)
def test_answer_language_follows_the_question_not_the_passages(
    question: str, language: str
) -> None:
    context = _ctx("Padma Bridge") + _ctx("২০২২ সালের ২৫ জুন সেতুটি উদ্বোধন করা হয়")
    user = build_messages(question, context)[1]["content"]
    assert user.endswith(f"Answer in {language}.")


def test_cited_markers() -> None:
    assert cited_markers("A [1] and B [2][3], not [x].") == {1, 2, 3}


def test_generator_fallbacks() -> None:
    gen = AnswerGenerator(None)
    assert gen.mode == "extractive"
    assert gen.generate("q", _ctx()).endswith("[1]")
    assert "নথিতে" in gen.generate("পদ্মা সেতু কবে চালু হয়?", [])


def test_generator_uses_llm() -> None:
    llm = FakeLLM()
    assert AnswerGenerator(llm).generate("q", _ctx()) == llm.reply
    assert len(llm.calls) == 1


def _client(
    handler: httpx.MockTransport, sleeps: list[float] | None = None
) -> OpenAICompatibleClient:
    record = sleeps if sleeps is not None else []
    return OpenAICompatibleClient(
        "https://example.test/v1", "key", "m", transport=handler, sleep=record.append
    )


OK = {"choices": [{"message": {"content": "fine"}}]}


def _scripted(*responses: httpx.Response | Exception) -> httpx.MockTransport:
    queue = list(responses)

    def handler(req: httpx.Request) -> httpx.Response:
        nxt = queue.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    return httpx.MockTransport(handler)


def test_retries_rate_limits_honouring_retry_after() -> None:
    sleeps: list[float] = []
    transport = _scripted(
        httpx.Response(429, headers={"retry-after": "7"}),
        httpx.Response(503),
        httpx.ConnectTimeout("slow"),
        httpx.Response(200, json=OK),
    )
    assert _client(transport, sleeps).generate([{"role": "user", "content": "x"}]) == "fine"
    assert sleeps == [7.0, 4.0, 8.0]  # Retry-After, then backoff 2 * 2**attempt


def test_gives_up_after_max_retries() -> None:
    sleeps: list[float] = []
    transport = _scripted(*[httpx.Response(429, text="quota")] * 4)
    with pytest.raises(LLMError, match="HTTP 429: quota"):
        _client(transport, sleeps).generate([{"role": "user", "content": "x"}])
    assert len(sleeps) == 3


def _google_429(retry_delay: str) -> httpx.Response:
    body = [
        {
            "error": {
                "code": 429,
                "message": "You exceeded your current quota.\n* Quota exceeded for metric ...",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [
                            {
                                "quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier",
                                "quotaValue": "20",
                            }
                        ],
                    },
                    {
                        "@type": "type.googleapis.com/google.rpc.RetryInfo",
                        "retryDelay": retry_delay,
                    },
                ],
            }
        }
    ]
    return httpx.Response(429, json=body)


def test_daily_quota_fails_fast_with_a_readable_error() -> None:
    sleeps: list[float] = []
    with pytest.raises(LLMError) as info:
        _client(_scripted(_google_429("60107s")), sleeps).generate(
            [{"role": "user", "content": "x"}]
        )
    assert sleeps == []  # a 16-hour wait is not worth retrying
    msg = str(info.value)
    assert "You exceeded your current quota." in msg and "Quota exceeded for metric" not in msg
    assert "GenerateRequestsPerDayPerProjectPerModel-FreeTier, limit 20" in msg
    assert "retry after 60107s" in msg


def test_short_google_retry_delay_is_honoured() -> None:
    sleeps: list[float] = []
    transport = _scripted(_google_429("12s"), httpx.Response(200, json=OK))
    assert _client(transport, sleeps).generate([{"role": "user", "content": "x"}]) == "fine"
    assert sleeps == [12.0]


def test_client_errors_are_not_retried() -> None:
    sleeps: list[float] = []
    with pytest.raises(LLMError, match="HTTP 400"):
        _client(_scripted(httpx.Response(400, text="bad")), sleeps).generate(
            [{"role": "user", "content": "x"}]
        )
    assert sleeps == []


def test_openai_compatible_client_request_and_parse() -> None:
    seen: dict[str, object] = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen["url"] = str(req.url)
        seen["auth"] = req.headers["authorization"]
        seen["body"] = json.loads(req.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": " hi [1] "}}]})

    out = _client(httpx.MockTransport(handler)).generate([{"role": "user", "content": "x"}])
    assert out == "hi [1]"
    assert seen["url"] == "https://example.test/v1/chat/completions"
    assert seen["auth"] == "Bearer key"
    assert seen["body"]["model"] == "m"  # type: ignore[index]


@pytest.mark.parametrize(
    "response",
    [httpx.Response(500, text="boom"), httpx.Response(200, json={"unexpected": True})],
)
def test_openai_compatible_client_errors(response: httpx.Response) -> None:
    client = _client(httpx.MockTransport(lambda _: response))
    with pytest.raises(LLMError):
        client.generate([{"role": "user", "content": "x"}])


def test_build_llm_from_settings() -> None:
    assert build_llm(Settings(_env_file=None)) is None  # type: ignore[call-arg]
    # an empty key (e.g. an unfilled .env line) means "no LLM", not an invalid header
    assert (
        build_llm(Settings(_env_file=None, llm_provider="gemini", llm_api_key=SecretStr(" ")))  # type: ignore[call-arg]
        is None
    )
    llm = build_llm(
        Settings(_env_file=None, llm_provider="groq", llm_api_key=SecretStr("k"))  # type: ignore[call-arg]
    )
    assert llm is not None and llm.model == PROVIDERS["groq"][1]
    assert str(llm._http.base_url) == "https://api.groq.com/openai/v1/"

    local = build_llm(
        Settings(  # type: ignore[call-arg]
            _env_file=None,
            llm_provider="openai",
            llm_api_key=SecretStr("k"),
            llm_base_url="http://localhost:11434/v1",
            llm_model="qwen2.5:3b",
        )
    )
    assert local is not None and local.model == "qwen2.5:3b"
    assert str(local._http.base_url) == "http://localhost:11434/v1/"


def test_ollama_needs_no_key_and_gets_a_long_timeout() -> None:
    llm = build_llm(Settings(_env_file=None, llm_provider="ollama"))  # type: ignore[call-arg]
    assert llm is not None and llm.model == PROVIDERS["ollama"][1]
    assert str(llm._http.base_url) == "http://localhost:11434/v1/"
    assert llm._http.timeout.read == LOCAL_TIMEOUT_S


@pytest.mark.parametrize("effort", [None, "none"])
def test_reasoning_effort_is_sent_only_when_set(effort: str | None) -> None:
    bodies: list[dict[str, object]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(req.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    client = OpenAICompatibleClient(
        "https://x.test/v1",
        "k",
        "m",
        transport=httpx.MockTransport(handler),
        reasoning_effort=effort,
    )
    client.generate([{"role": "user", "content": "q"}])
    assert bodies[0].get("reasoning_effort") == effort
    assert ("reasoning_effort" in bodies[0]) == (effort is not None)
