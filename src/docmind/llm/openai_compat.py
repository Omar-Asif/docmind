"""One client for every OpenAI-compatible chat API (Groq, OpenAI, Gemini's compat endpoint)."""

import json
import time
from collections.abc import Callable
from typing import Any

import httpx

from docmind.config import Settings
from docmind.llm.base import ChatMessage, ChatResponse, LLMError, Message, ToolCall
from docmind.telemetry import FREE, PRICES, Price, record_call

# provider -> (base_url, default model). Override the model with DOCMIND_LLM_MODEL.
PROVIDERS: dict[str, tuple[str, str]] = {
    "groq": ("https://api.groq.com/openai/v1", "openai/gpt-oss-20b"),
    "openai": ("https://api.openai.com/v1", "gpt-6-luna"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "gemini-3.5-flash-lite"),
    "ollama": ("http://localhost:11434/v1", "gemma4:e2b"),  # local; needs no key
}
# gpt-6 models only accept function calling on chat/completions with reasoning off.
DEFAULT_REASONING_EFFORT = {"openai": "none"}
DEFAULT_TIMEOUT_S = 30.0
LOCAL_TIMEOUT_S = 300.0  # CPU inference: a long prompt alone can take a minute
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
        reasoning_effort: str | None = None,
        price: Price | None = None,
    ):
        self.model = model
        self._price = price
        self._defaults: dict[str, Any] = {"model": model, "temperature": temperature}
        if reasoning_effort is not None:
            self._defaults["reasoning_effort"] = reasoning_effort
        self._max_retries = max_retries
        self._backoff_s = backoff_s
        self._sleep = sleep
        self._http = httpx.Client(
            base_url=base_url.rstrip("/") + "/",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout_s,
            transport=transport,
        )

    def _delay(self, attempt: int, resp: httpx.Response | None) -> float | None:
        """Seconds to wait before retrying, or None when the server asks for longer than
        MAX_RETRY_AFTER_S (e.g. a per-day quota): retrying would only burn time."""
        wanted = _retry_after_s(resp) if resp is not None else None
        if wanted is None:
            return float(self._backoff_s * 2**attempt)
        return wanted if wanted <= MAX_RETRY_AFTER_S else None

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
        payload = {**self._defaults, **extra}
        for attempt in range(self._max_retries + 1):
            last = attempt == self._max_retries
            try:
                resp = self._http.post("chat/completions", json=payload)
            except httpx.TransportError as e:  # timeouts, connection resets
                if last:
                    raise LLMError(f"LLM request failed: {e}") from e
                self._sleep(float(self._backoff_s * 2**attempt))
                continue
            if resp.status_code in RETRY_STATUSES and not last:
                delay = self._delay(attempt, resp)
                if delay is not None:
                    self._sleep(delay)
                    continue
            message, usage = self._parse(resp)
            record_call(self.model, usage, self._price)
            return message, usage
        raise AssertionError("unreachable")  # pragma: no cover

    @staticmethod
    def _parse(resp: httpx.Response) -> tuple[dict[str, Any], dict[str, int]]:
        if resp.is_error:
            raise LLMError(f"LLM request failed: {_error_summary(resp)}")
        try:
            body = resp.json()
            message = body["choices"][0]["message"]
        except (KeyError, IndexError, TypeError, ValueError) as e:
            raise LLMError(f"Unexpected LLM response: {e}") from e
        if not isinstance(message, dict):
            raise LLMError("Unexpected LLM response: message is not an object")
        usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
        return message, {k: v for k, v in usage.items() if isinstance(v, int)}


def _error_body(resp: httpx.Response) -> dict[str, Any]:
    """The `error` object of an OpenAI- or Google-style error body ({} if absent)."""
    try:
        body = resp.json()
    except ValueError:
        return {}
    if isinstance(body, list) and body:  # Google wraps the error in a list
        body = body[0]
    err = body.get("error") if isinstance(body, dict) else None
    return err if isinstance(err, dict) else {}


def _retry_after_s(resp: httpx.Response) -> float | None:
    """Server-requested wait: Retry-After header, or Google's RetryInfo.retryDelay ('41s')."""
    header = resp.headers.get("retry-after")
    if header:
        try:
            return float(header)
        except ValueError:
            pass
    for detail in _error_body(resp).get("details") or []:
        delay = detail.get("retryDelay") if isinstance(detail, dict) else None
        if isinstance(delay, str) and delay.endswith("s"):
            try:
                return float(delay[:-1])
            except ValueError:
                pass
    return None


def _error_summary(resp: httpx.Response) -> str:
    """'HTTP 429: <first line of message> [quota <id>, limit <n>; retry after <s>s]'."""
    err = _error_body(resp)
    if not err:
        return f"HTTP {resp.status_code}: {resp.text[:300]}"
    message = str(err.get("message", "")).split("\n")[0][:200]
    notes = []
    for detail in err.get("details") or []:
        for v in (detail.get("violations") or []) if isinstance(detail, dict) else []:
            if v.get("quotaId"):
                notes.append(f"quota {v['quotaId']}, limit {v.get('quotaValue', '?')}")
    wait = _retry_after_s(resp)
    if wait is not None:
        notes.append(f"retry after {wait:.0f}s")
    return f"HTTP {resp.status_code}: {message}" + (f" [{'; '.join(notes)}]" if notes else "")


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
    """None means 'no LLM configured' (no provider, or a hosted one without a key):
    extractive fallback."""
    key = settings.llm_api_key.get_secret_value().strip() if settings.llm_api_key else ""
    local = settings.llm_provider == "ollama"
    if local:
        key = key or "ollama"  # ignored by the server, but the header must not be empty
    if settings.llm_provider == "none" or not key:
        return None
    base_url, default_model = PROVIDERS[settings.llm_provider]
    model = settings.llm_model or default_model
    return OpenAICompatibleClient(
        settings.llm_base_url or base_url,
        key,
        model,
        settings.llm_timeout_s or (LOCAL_TIMEOUT_S if local else DEFAULT_TIMEOUT_S),
        temperature=0.1 if temperature is None else temperature,
        max_retries=settings.llm_max_retries,
        reasoning_effort=settings.llm_reasoning_effort
        or DEFAULT_REASONING_EFFORT.get("" if settings.llm_base_url else settings.llm_provider),
        price=_price(settings, model),
    )


def _price(settings: Settings, model: str) -> Price | None:
    if settings.llm_price_input is not None and settings.llm_price_output is not None:
        return Price(input=settings.llm_price_input, output=settings.llm_price_output)
    if settings.llm_provider == "ollama":
        return FREE
    # A custom endpoint may resell the same model id at another price.
    return None if settings.llm_base_url else PRICES.get(model)
