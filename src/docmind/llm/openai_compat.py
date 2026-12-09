"""One client for every OpenAI-compatible chat API (Groq, OpenAI, Gemini's compat endpoint)."""

import json
import time
from collections.abc import Callable
from typing import Any

import httpx

from docmind.config import Settings
from docmind.llm.base import ChatMessage, ChatResponse, LLMError, Message, ToolCall

# provider -> (base_url, default model). Override the model with DOCMIND_LLM_MODEL.
PROVIDERS: dict[str, tuple[str, str]] = {
    "groq": ("https://api.groq.com/openai/v1", "llama-3.1-8b-instant"),
    "openai": ("https://api.openai.com/v1", "gpt-4o-mini"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "gemini-2.5-flash-lite"),
}
# Rate limits and transient server errors are retried; other 4xx fail immediately.
RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
MAX_RETRY_AFTER_S = 60.0


class OpenAICompatibleClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout_s: float = 30.0,
        temperature: float = 0.1,
        transport: httpx.BaseTransport | None = None,
        max_retries: int = 3,
        backoff_s: float = 2.0,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.model = model
        self._temperature = temperature
        self._max_retries = max_retries
        self._backoff_s = backoff_s
        self._sleep = sleep
        self._http = httpx.Client(
            base_url=base_url.rstrip("/") + "/",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout_s,
            transport=transport,
        )

    def _delay(self, attempt: int, retry_after: str | None) -> float:
        """Honour a numeric Retry-After header (capped), else exponential backoff."""
        if retry_after:
            try:
                return min(float(retry_after), MAX_RETRY_AFTER_S)
            except ValueError:
                pass
        return float(self._backoff_s * 2**attempt)

    def generate(self, messages: list[Message]) -> str:
        message, _ = self._complete({"messages": messages})
        content = message.get("content")
        if not isinstance(content, str):
            raise LLMError("Unexpected LLM response: no text content")
        return content.strip()

    def chat(self, messages: list[ChatMessage], tools: list[dict[str, Any]]) -> ChatResponse:
        """One assistant turn with native function calling (OpenAI `tools` format)."""
        payload: dict[str, Any] = {"messages": messages}
        if tools:
            payload["tools"] = [{"type": "function", "function": spec} for spec in tools]
        message, usage = self._complete(payload)
        try:
            calls = [_parse_tool_call(c) for c in message.get("tool_calls") or []]
        except (KeyError, TypeError) as e:
            raise LLMError(f"Unexpected tool call format: {e}") from e
        content = message.get("content")
        return ChatResponse(
            content=content.strip() if isinstance(content, str) else None,
            tool_calls=calls,
            raw_message=message,
            usage=usage,
        )

    def _complete(self, extra: dict[str, Any]) -> tuple[dict[str, Any], dict[str, int]]:
        """POST chat/completions with retries; returns (choices[0].message, usage)."""
        payload = {"model": self.model, "temperature": self._temperature, **extra}
        for attempt in range(self._max_retries + 1):
            last = attempt == self._max_retries
            try:
                resp = self._http.post("chat/completions", json=payload)
            except httpx.TransportError as e:  # timeouts, connection resets
                if last:
                    raise LLMError(f"LLM request failed: {e}") from e
                self._sleep(self._delay(attempt, None))
                continue
            if resp.status_code in RETRY_STATUSES and not last:
                self._sleep(self._delay(attempt, resp.headers.get("retry-after")))
                continue
            return self._parse(resp)
        raise AssertionError("unreachable")  # pragma: no cover

    @staticmethod
    def _parse(resp: httpx.Response) -> tuple[dict[str, Any], dict[str, int]]:
        if resp.is_error:
            raise LLMError(f"LLM request failed: HTTP {resp.status_code}: {resp.text[:300]}")
        try:
            body = resp.json()
            message = body["choices"][0]["message"]
        except (KeyError, IndexError, TypeError, ValueError) as e:
            raise LLMError(f"Unexpected LLM response: {e}") from e
        if not isinstance(message, dict):
            raise LLMError("Unexpected LLM response: message is not an object")
        usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
        return message, {k: v for k, v in usage.items() if isinstance(v, int)}


def _parse_tool_call(raw: dict[str, Any]) -> ToolCall:
    """Arguments arrive as a JSON string; keep unparseable ones so the agent can report it."""
    fn = raw["function"]
    args_raw = fn.get("arguments") or "{}"
    try:
        args = json.loads(args_raw) if isinstance(args_raw, str) else dict(args_raw)
    except (json.JSONDecodeError, TypeError, ValueError):
        args = {"_unparsed": str(args_raw)}
    if not isinstance(args, dict):
        args = {"_unparsed": str(args_raw)}
    return ToolCall(id=str(raw.get("id") or fn["name"]), name=str(fn["name"]), arguments=args)


def build_llm(
    settings: Settings, temperature: float | None = None
) -> OpenAICompatibleClient | None:
    """None means 'no LLM configured' (no provider or an empty key): extractive fallback."""
    key = settings.llm_api_key.get_secret_value().strip() if settings.llm_api_key else ""
    if settings.llm_provider == "none" or not key:
        return None
    base_url, default_model = PROVIDERS[settings.llm_provider]
    return OpenAICompatibleClient(
        settings.llm_base_url or base_url,
        key,
        settings.llm_model or default_model,
        settings.llm_timeout_s,
        temperature=0.1 if temperature is None else temperature,
        max_retries=settings.llm_max_retries,
    )
