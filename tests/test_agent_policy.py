"""Docs-first tool gating and numeric verification of calculator citations."""

import datetime as dt
from pathlib import Path

import httpx
import pytest

from docmind.agent import Agent, CalculatorTool, DocSearchTool, SourceRegistry, WebSearchTool
from docmind.agent.numeric import calc_result, numbers_in, states_result, verify_calculations
from docmind.agent.web import WikipediaClient
from docmind.grounding import Claim, summarize
from docmind.service import DocMindService
from tests.conftest import SAMPLE_DIR, ScriptedChatLLM, calls, make_service, reply

WIKI_PAGE = {"title": "Tokyo", "index": 1, "extract": "Tokyo is the capital of Japan."}


def _wiki() -> WebSearchTool:
    transport = httpx.MockTransport(
        lambda _: httpx.Response(200, json={"query": {"pages": [WIKI_PAGE]}})
    )
    return WebSearchTool(WikipediaClient(transport=transport))


@pytest.fixture
def docs(tmp_path: Path) -> DocMindService:
    svc = make_service(tmp_path)
    for p in sorted(SAMPLE_DIR.iterdir()):
        svc.ingest_path(p)
    return svc


def _agent(llm: ScriptedChatLLM, docs: DocMindService) -> Agent:
    tools = [DocSearchTool(docs, top_k=1), CalculatorTool(), _wiki()]
    return Agent(llm, tools, today=lambda: dt.date(2026, 12, 9))


def _offered(llm: ScriptedChatLLM, request: int) -> list[str]:
    return [t["name"] for t in llm.requests[request][1]]


def test_web_search_is_offered_only_after_doc_search(docs: DocMindService) -> None:
    llm = ScriptedChatLLM(
        calls(("doc_search", {"query": "capital of Japan"})),
        calls(("web_search", {"query": "capital of Japan"})),
        reply("Tokyo [2]."),
    )
    result = _agent(llm, docs).run("What is the capital of Japan?")
    assert _offered(llm, 0) == ["doc_search", "calculator"]
    assert _offered(llm, 1) == ["doc_search", "calculator", "web_search"]
    assert [s.tool for s in result.steps] == ["doc_search", "web_search"]
    assert all(s.ok for s in result.steps)
    assert "doc_search first" in _agent_prompt(llm)


def _agent_prompt(llm: ScriptedChatLLM) -> str:
    content: str = llm.requests[0][0][0]["content"]
    return content


def test_premature_web_search_is_refused(docs: DocMindService) -> None:
    llm = ScriptedChatLLM(
        calls(("web_search", {"query": "Padma Bridge opening"})),
        calls(("doc_search", {"query": "Padma Bridge opening"})),
        reply("June 2022 [1]."),
    )
    result = _agent(llm, docs).run("When did the Padma Bridge open?")
    assert [(s.tool, s.ok) for s in result.steps] == [("web_search", False), ("doc_search", True)]
    assert "call doc_search first" in result.steps[0].output_preview
    assert _offered(llm, 1) == ["doc_search", "calculator"]  # the failed call unlocks nothing


def test_web_search_is_free_without_a_doc_search_tool() -> None:
    llm = ScriptedChatLLM(reply("ok"))
    Agent(llm, [_wiki(), CalculatorTool()]).run("hi")
    assert _offered(llm, 0) == ["web_search", "calculator"]


def test_numbers_in_handles_bangla_digits_and_separators() -> None:
    assert numbers_in("৬.১৫ km and 1,250.5 m, -3") == [6.15, 1250.5, -3.0]
    assert numbers_in("no numbers") == []


@pytest.mark.parametrize(
    ("claim", "result", "ok"),
    [
        ("It is about 3.82 miles long.", 3.82143165, True),
        ("That was ১১৩ বছর আগে।", 113, True),
        ("Roughly 1,000 people.", 1000.4, True),
        ("It is about 3.9 miles long.", 3.82143165, False),
        ("It is long.", 3.82, False),
    ],
)
def test_states_result(claim: str, result: float, ok: bool) -> None:
    assert states_result(claim, [result]) is ok


def test_verify_calculations_rechecks_only_calculator_only_claims() -> None:
    reg = SourceRegistry()
    reg.add("doc", "a.md", "c1", "The bridge is 6.15 kilometres long.")
    reg.add("calc", "calculator", "6.15 * 0.621371", "6.15 * 0.621371 = 3.82143165")
    assert calc_result(reg.sources[1]) == pytest.approx(3.82143165)

    report = summarize(
        [
            Claim(text="It is 6.15 km.", citations=[1], support=0.9, issue="ok"),
            Claim(text="That is 3.82 miles.", citations=[2], support=0.1, issue="weak_support"),
            Claim(text="Or 5 miles.", citations=[2], support=0.9, issue="ok"),
            Claim(text="Mixed: 3.82 miles.", citations=[1, 2], support=0.2, issue="weak_support"),
            Claim(text="Mixed: 4 miles.", citations=[1, 2], support=0.2, issue="weak_support"),
            Claim(text="No source.", citations=[], support=None, issue="uncited"),
        ]
    )
    checked = verify_calculations(report, reg.sources)
    assert [c.issue for c in checked.claims] == [
        "ok",  # document citation only: untouched
        "ok",  # calculator only, states 3.82: verified
        "weak_support",  # calculator only, wrong number
        "ok",  # document + calculator, states the result
        "weak_support",  # document + calculator, wrong number: stays weak
        "uncited",
    ]
    assert checked.claims[1].support == 1.0 and checked.flagged == 3
