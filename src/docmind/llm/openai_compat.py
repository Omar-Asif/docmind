"""One client for every OpenAI-compatible chat API (Groq, OpenAI, Gemini's compat endpoint)."""

import time
from collections.abc import Callable

import httpx

from docmind.config import Settings
from docmind.llm.base import LLMError, Message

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
        payload = {"model": self.model, "messages": messages, "temperature": self._temperature}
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
    def _parse(resp: httpx.Response) -> str:
        if resp.is_error:
            raise LLMError(f"LLM request failed: HTTP {resp.status_code}: {resp.text[:300]}")
        try:
            return str(resp.json()["choices"][0]["message"]["content"]).strip()
        except (KeyError, IndexError, TypeError, ValueError) as e:
            raise LLMError(f"Unexpected LLM response: {e}") from e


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
