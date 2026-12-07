"""Provider-agnostic LLM interface."""

from typing import Protocol, TypedDict


class Message(TypedDict):
    role: str
    content: str


class LLMError(RuntimeError):
    """The LLM provider failed or returned an unexpected payload."""


class LLMClient(Protocol):
    model: str

    def generate(self, messages: list[Message]) -> str: ...
