"""Provider-agnostic LLM interfaces: plain text generation and native tool calling."""

from typing import Any, Protocol, TypedDict

from pydantic import BaseModel


class Message(TypedDict):
    role: str
    content: str


# Tool-calling conversations need assistant messages with `tool_calls` and `tool` messages
# with `tool_call_id`, so they are plain dicts in the OpenAI chat format.
ChatMessage = dict[str, Any]


class LLMError(RuntimeError):
    """The LLM provider failed or returned an unexpected payload."""


class LLMClient(Protocol):
    model: str

    def generate(self, messages: list[Message]) -> str: ...


class ToolCall(BaseModel):
    id: str
    name: str
    arguments: dict[str, Any]


class ChatResponse(BaseModel):
    content: str | None
    tool_calls: list[ToolCall]
    # The provider's assistant message, echoed back verbatim in the next request so
    # provider-specific fields (e.g. Gemini thought signatures) survive the round trip.
    raw_message: dict[str, Any]
    usage: dict[str, int] = {}


class ToolChatClient(Protocol):
    model: str

    def chat(self, messages: list[ChatMessage], tools: list[dict[str, Any]]) -> ChatResponse: ...
