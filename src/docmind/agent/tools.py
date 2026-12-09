"""Agent tools. Each exposes an OpenAI function-calling schema and registers its results
as numbered sources, returning text that shows the [n] markers to cite."""

from typing import Any, Protocol

from docmind.agent.calculator import CalculatorError, evaluate, format_number
from docmind.agent.sources import SourceRegistry
from docmind.agent.web import WebSearchError, WikipediaClient
from docmind.service import DocMindService


class ToolError(RuntimeError):
    """A problem the model should see and can react to (bad input, no results...)."""


class Tool(Protocol):
    name: str
    description: str
    parameters: dict[str, Any]
    # Name of a tool that must have run successfully earlier in the same turn before this
    # one is offered (e.g. web search only after the user's documents were searched).
    requires: str | None

    def run(self, args: dict[str, Any], sources: SourceRegistry) -> str: ...


def spec(tool: Tool) -> dict[str, Any]:
    return {"name": tool.name, "description": tool.description, "parameters": tool.parameters}


def _string_arg(args: dict[str, Any], key: str) -> str:
    value = args.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ToolError(f"missing required string argument '{key}'")
    return value.strip()


_CALCULATOR_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {"expression": {"type": "string", "description": "e.g. '6.15 * 0.621371'"}},
    "required": ["expression"],
}


def _query_schema(description: str) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {"query": {"type": "string", "description": description}},
        "required": ["query"],
    }


class DocSearchTool:
    name = "doc_search"
    requires: str | None = None
    description = (
        "Search the user's documents (Bangla and English; hybrid retrieval + reranking). "
        "Use it for any question their content could answer, before saying you don't know."
    )
    parameters = _query_schema(
        "A standalone search query in Bangla or English. Resolve pronouns and references "
        "from the conversation: after a question about the Padma Bridge, 'How long is it?' "
        "becomes 'Padma Bridge length'."
    )

    def __init__(self, service: DocMindService, top_k: int = 4):
        self._service = service
        self._top_k = top_k

    def run(self, args: dict[str, Any], sources: SourceRegistry) -> str:
        found = self._service.search(_string_arg(args, "query"), self._top_k)
        if not found.contexts:
            return "No matching passages in the documents."
        blocks = []
        for hit in found.contexts:
            c = hit.chunk
            n = sources.add("doc", c.source, c.chunk_id, c.text, c.page)
            blocks.append(f"[{n}] ({c.source}, page {c.page})\n{c.text}")
        return "\n\n".join(blocks)


class WebSearchTool:
    name = "web_search"
    requires: str | None = DocSearchTool.name  # documents first, the web as a fallback
    description = (
        "Search Wikipedia (Bangla or English edition, chosen from the query's language). "
        "Only available after doc_search; use it only when the documents do not answer."
    )
    parameters = _query_schema("A short, standalone search query, e.g. 'Bangladesh population'.")

    def __init__(self, client: WikipediaClient, limit: int = 3):
        self._client = client
        self._limit = limit

    def run(self, args: dict[str, Any], sources: SourceRegistry) -> str:
        try:
            pages = self._client.search(_string_arg(args, "query"), self._limit)
        except WebSearchError as e:
            raise ToolError(str(e)) from e
        if not pages:
            return "No Wikipedia results."
        blocks = []
        for page in pages:
            n = sources.add("web", f"Wikipedia: {page.title}", page.url, page.extract)
            blocks.append(f"[{n}] (Wikipedia: {page.title}, {page.url})\n{page.extract}")
        return "\n\n".join(blocks)


class CalculatorTool:
    name = "calculator"
    requires: str | None = None
    description = (
        "Evaluate an arithmetic expression exactly. Use it for every calculation instead of "
        "computing in your head. Supports + - * / // % ** ( ), sqrt, log, log10, exp, abs, "
        "round, min, max, floor, ceil, pi, e; Bangla digits are accepted."
    )
    parameters = _CALCULATOR_PARAMETERS

    def run(self, args: dict[str, Any], sources: SourceRegistry) -> str:
        expression = _string_arg(args, "expression")
        try:
            result = format_number(evaluate(expression))
        except CalculatorError as e:
            raise ToolError(f"cannot evaluate '{expression}': {e}") from e
        text = f"{expression} = {result}"
        n = sources.add("calc", "calculator", expression, text)
        return f"[{n}] {text}"
