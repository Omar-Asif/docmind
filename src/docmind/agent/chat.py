"""Chat service: agent + conversation memory + grounding check over the cited sources."""

import contextvars
import queue
import threading
import time
from collections.abc import Iterator

from pydantic import BaseModel

from docmind.agent.agent import Agent, Observer, StepLog, ToolStart
from docmind.agent.memory import ConversationStore, Turn
from docmind.agent.numeric import verify_calculations
from docmind.agent.sources import Source
from docmind.agent.tools import CalculatorTool, DocSearchTool, Tool, WebSearchTool
from docmind.agent.web import WikipediaClient
from docmind.config import Settings
from docmind.grounding import GroundingChecker, GroundingReport
from docmind.llm import build_llm
from docmind.service import DocMindService
from docmind.telemetry import Usage, track_usage


class ChatResult(BaseModel):
    session_id: str
    answer: str
    sources: list[Source]
    steps: list[StepLog]
    grounding: GroundingReport | None
    hit_step_limit: bool
    llm_calls: int
    usage: Usage
    latency_ms: float


class ChatService:
    def __init__(
        self,
        agent: Agent,
        memory: ConversationStore,
        grounding: GroundingChecker | None = None,
    ):
        self.agent = agent
        self.memory = memory
        self._grounding = grounding

    @property
    def model(self) -> str:
        return self.agent.llm.model

    def chat(
        self, message: str, session_id: str | None = None, observer: Observer | None = None
    ) -> ChatResult:
        start = time.perf_counter()
        sid = session_id or self.memory.new_session_id()
        with track_usage() as meter:
            result = self.agent.run(message, self.memory.history(sid), observer)
        contexts = [s.as_context() for s in result.sources]
        grounding = (
            verify_calculations(self._grounding.check(result.answer, contexts), result.sources)
            if self._grounding is not None and contexts
            else None
        )
        self.memory.append(sid, message, result.answer)
        return ChatResult(
            session_id=sid,
            answer=result.answer,
            sources=result.sources,
            steps=result.steps,
            grounding=grounding,
            hit_step_limit=result.hit_step_limit,
            llm_calls=result.llm_calls,
            usage=meter.summary(),
            latency_ms=round((time.perf_counter() - start) * 1000, 1),
        )

    def stream(
        self, message: str, session_id: str | None = None
    ) -> Iterator[ToolStart | StepLog | ChatResult]:
        """Like `chat`, but yields tool activity as it happens and the ChatResult last.
        The turn runs on a worker thread; its exceptions are re-raised here."""
        events: queue.Queue[ToolStart | StepLog | ChatResult | Exception] = queue.Queue()

        def work() -> None:
            try:
                events.put(self.chat(message, session_id, events.put))
            except Exception as e:
                events.put(e)

        # Run in a copy of this context so the request's usage meter sees the LLM calls.
        threading.Thread(target=contextvars.copy_context().run, args=(work,), daemon=True).start()
        while True:
            event = events.get()
            if isinstance(event, Exception):
                raise event
            yield event
            if isinstance(event, ChatResult):
                return

    def history(self, session_id: str) -> list[Turn] | None:
        return self.memory.history(session_id) if self.memory.exists(session_id) else None


def build_chat_service(service: DocMindService, settings: Settings) -> ChatService | None:
    """None when no LLM is configured: the agent cannot run in extractive mode."""
    llm = build_llm(settings)
    if llm is None:
        return None
    tools: list[Tool] = [DocSearchTool(service, settings.agent_doc_top_k), CalculatorTool()]
    if settings.agent_web_search:
        tools.append(WebSearchTool(WikipediaClient()))
    agent = Agent(llm, tools, settings.agent_max_steps)
    memory = ConversationStore(settings.chat_memory_turns, settings.chat_max_sessions)
    return ChatService(agent, memory, service.grounding)
