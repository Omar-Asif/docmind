"""Chat service: agent + conversation memory + grounding check over the cited sources."""

import time

from pydantic import BaseModel

from docmind.agent.agent import Agent, StepLog
from docmind.agent.memory import ConversationStore, Turn
from docmind.agent.numeric import verify_calculations
from docmind.agent.sources import Source
from docmind.agent.tools import CalculatorTool, DocSearchTool, Tool, WebSearchTool
from docmind.agent.web import WikipediaClient
from docmind.config import Settings
from docmind.grounding import GroundingChecker, GroundingReport
from docmind.llm import build_llm
from docmind.service import DocMindService


class ChatResult(BaseModel):
    session_id: str
    answer: str
    sources: list[Source]
    steps: list[StepLog]
    grounding: GroundingReport | None
    hit_step_limit: bool
    llm_calls: int
    usage: dict[str, int]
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

    def chat(self, message: str, session_id: str | None = None) -> ChatResult:
        start = time.perf_counter()
        sid = session_id or self.memory.new_session_id()
        result = self.agent.run(message, self.memory.history(sid))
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
            usage=result.usage,
            latency_ms=round((time.perf_counter() - start) * 1000, 1),
        )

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
