"""One client for every OpenAI-compatible chat API (Groq, OpenAI, Gemini's compat endpoint)."""

import httpx

from docmind.config import Settings
from docmind.llm.base import LLMError, Message

# provider -> (base_url, default model). Override the model with DOCMIND_LLM_MODEL.
PROVIDERS: dict[str, tuple[str, str]] = {
    "groq": ("https://api.groq.com/openai/v1", "llama-3.1-8b-instant"),
    "openai": ("https://api.openai.com/v1", "gpt-4o-mini"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "gemini-2.0-flash"),
}


class OpenAICompatibleClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout_s: float = 30.0,
        temperature: float = 0.1,
        transport: httpx.BaseTransport | None = None,
    ):
        self.model = model
        self._temperature = temperature
        self._http = httpx.Client(
            base_url=base_url.rstrip("/") + "/",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout_s,
            transport=transport,
        )

    def generate(self, messages: list[Message]) -> str:
        payload = {"model": self.model, "messages": messages, "temperature": self._temperature}
        try:
            resp = self._http.post("chat/completions", json=payload)
            resp.raise_for_status()
            return str(resp.json()["choices"][0]["message"]["content"]).strip()
        except httpx.HTTPError as e:
            raise LLMError(f"LLM request failed: {e}") from e
        except (KeyError, IndexError, TypeError, ValueError) as e:
            raise LLMError(f"Unexpected LLM response: {e}") from e


def build_llm(settings: Settings) -> OpenAICompatibleClient | None:
    """None means 'no LLM configured' and triggers the extractive fallback."""
    if settings.llm_provider == "none" or settings.llm_api_key is None:
        return None
    base_url, default_model = PROVIDERS[settings.llm_provider]
    return OpenAICompatibleClient(
        settings.llm_base_url or base_url,
        settings.llm_api_key.get_secret_value(),
        settings.llm_model or default_model,
        settings.llm_timeout_s,
    )
