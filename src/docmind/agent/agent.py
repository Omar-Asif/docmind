"""Tool-using agent loop over native function calling."""

import datetime as dt
import logging
import time
from collections.abc import Callable, Sequence
from typing import Any

from pydantic import BaseModel

from docmind.agent.memory import Turn
from docmind.agent.sources import Source, SourceRegistry
from docmind.agent.tools import Tool, ToolError, spec
from docmind.llm import (
    ChatMessage,
    ChatResponse,
    LLMError,
    ToolCall,
    ToolChatClient,
    answer_language,
)

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
You are DocMind, a bilingual (Bangla/English) assistant that answers questions about the \
user's documents. Today is {today}.

Tools:
{tools}

Rules:
- For any factual question, call doc_search first, even if you think you know the answer: \
the user's documents take priority over general knowledge.
- Every tool result is numbered [n]. After each sentence, cite the results it relies on, \
e.g. [2] or [1][3].
- Base factual statements only on tool results. If they do not contain the answer, say so.
- Answer in {language}, the language of the user's latest message, even when the tool results \
are in another language. Be concise."""

FINAL_NUDGE = (
    "Tool budget exhausted. Answer now using only the tool results above, with citations, "
    "or say what you could not find."
)
EMPTY_NUDGE = (
    "Your last message was empty. Answer the user's question now from the tool results above, "
    "with citations, or say what you could not find."
)
PREVIEW_CHARS = 300


class StepLog(BaseModel):
    tool: str
    arguments: dict[str, Any]
    ok: bool
    output_preview: str
    latency_ms: float


class ToolStart(BaseModel):
    """Emitted before a tool runs; a StepLog follows when it finishes."""

    tool: str
    arguments: dict[str, Any]


Observer = Callable[[ToolStart | StepLog], None]


class AgentResult(BaseModel):
    answer: str
    sources: list[Source]
    steps: list[StepLog]
    llm_calls: int
    usage: dict[str, int]
    hit_step_limit: bool


class Agent:
    def __init__(
        self,
        llm: ToolChatClient,
        tools: Sequence[Tool],
        max_steps: int = 4,
        today: Callable[[], dt.date] = dt.date.today,
    ):
        self.llm = llm
        self.tools = {t.name: t for t in tools}
        self._max_steps = max_steps
        self._today = today

    def _available(self, done: set[str]) -> list[dict[str, Any]]:
        """Specs of the tools whose prerequisite (if any) already succeeded this turn."""
        return [
            spec(t)
            for t in self.tools.values()
            if t.requires is None or t.requires in done or t.requires not in self.tools
        ]

    def _system(self, question: str) -> ChatMessage:
        tools = "\n".join(f"- {t.name}: {t.description}" for t in self.tools.values())
        return {
            "role": "system",
            "content": SYSTEM_PROMPT.format(
                today=self._today().isoformat(),
                tools=tools,
                language=answer_language(question),
            ),
        }

    def _run_tool(
        self, call: ToolCall, sources: SourceRegistry, done: set[str]
    ) -> tuple[StepLog, str]:
        """Run one call; the full output goes to the model, a preview into the step log."""
        start = time.perf_counter()
        tool = self.tools.get(call.name)
        try:
            if tool is None:
                raise ToolError(f"unknown tool '{call.name}'; available: {sorted(self.tools)}")
            if tool.requires in self.tools and tool.requires not in done:
                raise ToolError(f"call {tool.requires} first; {tool.name} is a fallback")
            if "_unparsed" in call.arguments:
                raise ToolError("arguments were not valid JSON")
            output, ok = tool.run(call.arguments, sources), True
        except ToolError as e:
            output, ok = f"ERROR: {e}", False
        except Exception:  # a tool bug must not kill the conversation
            log.exception("tool %s failed", call.name)
            output, ok = f"ERROR: tool '{call.name}' failed unexpectedly", False
        step = StepLog(
            tool=call.name,
            arguments=call.arguments,
            ok=ok,
            output_preview=output[:PREVIEW_CHARS],
            latency_ms=round((time.perf_counter() - start) * 1000, 1),
        )
        return step, output

    def run(
        self,
        question: str,
        history: Sequence[Turn] = (),
        observer: Observer | None = None,
    ) -> AgentResult:
        messages: list[ChatMessage] = [self._system(question)]
        for turn in history:
            messages += [
                {"role": "user", "content": turn.question},
                {"role": "assistant", "content": turn.answer},
            ]
        messages.append({"role": "user", "content": question})

        sources = SourceRegistry()
        steps: list[StepLog] = []
        usage: dict[str, int] = {}
        llm_calls = 0

        def call_llm(tools: list[dict[str, Any]]) -> ChatResponse:
            nonlocal llm_calls
            llm_calls += 1
            response = self.llm.chat(messages, tools)
            for key, value in response.usage.items():
                usage[key] = usage.get(key, 0) + value
            return response

        def finish(response: ChatResponse, hit_limit: bool) -> AgentResult:
            answer = (response.content or "").strip()
            if not answer:  # seen with small models after a tool call
                messages.append({"role": "user", "content": EMPTY_NUDGE})
                answer = (call_llm([]).content or "").strip()
            if not answer:
                raise LLMError(f"{self.llm.model} returned an empty answer twice")
            return AgentResult(
                answer=answer,
                sources=sources.sources,
                steps=steps,
                llm_calls=llm_calls,
                usage=usage,
                hit_step_limit=hit_limit,
            )

        done: set[str] = set()  # tools that succeeded this turn
        for _ in range(self._max_steps):
            response = call_llm(self._available(done))
            if not response.tool_calls:
                return finish(response, hit_limit=False)
            messages.append(response.raw_message)
            for call in response.tool_calls:
                if observer is not None:
                    observer(ToolStart(tool=call.name, arguments=call.arguments))
                step, output = self._run_tool(call, sources, done)
                steps.append(step)
                if observer is not None:
                    observer(step)
                if step.ok:
                    done.add(call.name)
                messages.append({"role": "tool", "tool_call_id": call.id, "content": output})

        messages.append({"role": "user", "content": FINAL_NUDGE})
        return finish(call_llm([]), hit_limit=True)
