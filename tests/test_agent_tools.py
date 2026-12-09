import json
import math
from pathlib import Path

import httpx
import pytest

from docmind.agent import CalculatorTool, DocSearchTool, SourceRegistry, ToolError, WebSearchTool
from docmind.agent.calculator import CalculatorError, evaluate, format_number
from docmind.agent.web import USER_AGENT, WikipediaClient
from tests.conftest import SAMPLE_DIR, make_service


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        ("2 + 3 * 4", 14),
        ("(2 + 3) * 4", 20),
        ("2 ^ 10", 1024),
        ("7 // 2 + 7 % 2", 4),
        ("-3 ** 2", -9),
        ("sqrt(16) + abs(-2)", 6.0),
        ("round(6.15 * 0.621371, 2)", 3.82),
        ("max(1, 5, 3) - min(4, 2)", 3),
        ("৬.১৫ × ১০০০", 6150.0),  # Bangla digits and ×
        ("10 ÷ 4", 2.5),
    ],
)
def test_calculator_evaluates(expr: str, expected: float) -> None:
    assert evaluate(expr) == pytest.approx(expected)


def test_calculator_constants() -> None:
    assert evaluate("2 * pi") == pytest.approx(2 * math.pi)


@pytest.mark.parametrize(
    "expr",
    [
        "__import__('os').system('echo hi')",  # calls outside the whitelist
        "().__class__",  # attribute access
        "x + 1",  # unknown names
        "'a' * 3",  # string constants
        "True + 1",  # bools are not numbers here
        "9 ** 10 ** 8",  # exponent cap: would exhaust memory
        "1 / 0",
        "sqrt(-1)",
        "1 +",
        "",
        "1" * 300,
    ],
)
def test_calculator_rejects(expr: str) -> None:
    with pytest.raises(CalculatorError):
        evaluate(expr)


def test_format_number() -> None:
    assert format_number(6150.0) == "6150"
    assert format_number(1 / 3) == "0.3333333333"
    assert format_number(2**70) == str(2**70)


def test_calculator_tool_registers_a_source() -> None:
    sources = SourceRegistry()
    out = CalculatorTool().run({"expression": "6.15 * 0.621371"}, sources)
    assert out == "[1] 6.15 * 0.621371 = 3.82143165"
    assert sources.sources[0].kind == "calc"
    with pytest.raises(ToolError, match="cannot evaluate"):
        CalculatorTool().run({"expression": "1/0"}, sources)
    with pytest.raises(ToolError, match="missing required"):
        CalculatorTool().run({}, sources)


def test_source_registry_dedups_and_orders() -> None:
    reg = SourceRegistry()
    assert reg.add("doc", "a.md", "c1", "text one") == 1
    assert reg.add("web", "Wikipedia: X", "https://x", "text two") == 2
    assert reg.add("doc", "a.md", "c1", "text one") == 1  # same chunk keeps its marker
    assert [s.marker for s in reg.sources] == [1, 2]
    ctx = reg.sources[1].as_context()
    assert ctx.chunk.source == "Wikipedia: X" and ctx.chunk.text == "text two"


def test_doc_search_tool(tmp_path: Path) -> None:
    svc = make_service(tmp_path)
    for p in sorted(SAMPLE_DIR.iterdir()):
        svc.ingest_path(p)
    sources = SourceRegistry()
    out = DocSearchTool(svc, top_k=2).run({"query": "Guido van Rossum Python"}, sources)
    assert out.startswith("[1] (en_python_history.pdf, page 1)")
    assert len(sources.sources) == 2 and all(s.kind == "doc" for s in sources.sources)
    # a second search returning an already-seen chunk reuses its marker
    DocSearchTool(svc, top_k=1).run({"query": "Guido van Rossum Python"}, sources)
    assert len(sources.sources) == 2


def test_doc_search_tool_empty_index(tmp_path: Path) -> None:
    assert "No matching" in DocSearchTool(make_service(tmp_path)).run(
        {"query": "anything"}, SourceRegistry()
    )


def _wiki(pages: list[dict[str, object]], seen: list[httpx.Request]) -> WikipediaClient:
    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(200, json={"query": {"pages": pages}})

    return WikipediaClient(transport=httpx.MockTransport(handler))


def test_wikipedia_search_routes_by_language_and_orders_results() -> None:
    seen: list[httpx.Request] = []
    pages = [
        {"title": "Dhaka", "index": 2, "extract": "Capital of Bangladesh."},
        {"title": "Padma Bridge", "index": 1, "extract": "A bridge over the Padma."},
        {"title": "Empty", "index": 3, "extract": ""},
    ]
    results = _wiki(pages, seen).search("Padma Bridge")
    assert [r.title for r in results] == ["Padma Bridge", "Dhaka"]  # by index, empty dropped
    assert results[0].url == "https://en.wikipedia.org/wiki/Padma_Bridge"
    assert seen[0].url.host == "en.wikipedia.org"
    assert seen[0].headers["user-agent"] == USER_AGENT

    _wiki([], seen).search("পদ্মা সেতু")
    assert seen[1].url.host == "bn.wikipedia.org"


def test_web_search_tool_sources_and_errors() -> None:
    pages = [{"title": "Bangladesh", "index": 1, "extract": "A country in South Asia."}]
    sources = SourceRegistry()
    out = WebSearchTool(_wiki(pages, [])).run({"query": "Bangladesh"}, sources)
    assert out.startswith("[1] (Wikipedia: Bangladesh, https://en.wikipedia.org/wiki/Bangladesh)")
    assert sources.sources[0].kind == "web"

    assert "No Wikipedia results" in WebSearchTool(_wiki([], [])).run({"query": "x"}, sources)

    broken = WikipediaClient(transport=httpx.MockTransport(lambda _: httpx.Response(503)))
    with pytest.raises(ToolError, match="Wikipedia search failed"):
        WebSearchTool(broken).run({"query": "x"}, sources)


def test_tool_schemas_are_valid_json_schema_objects() -> None:
    svc_free = [CalculatorTool(), WebSearchTool(WikipediaClient())]
    for tool in [*svc_free, DocSearchTool.__new__(DocSearchTool)]:
        schema = tool.parameters
        assert schema["type"] == "object" and schema["required"]
        json.dumps(schema)  # serializable for the API
