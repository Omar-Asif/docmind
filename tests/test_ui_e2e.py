"""The built web UI in a real browser, against the real API with a scripted agent.

Type checks and unit tests cannot see a crash inside React's effects, so this drives Chrome.
Needs `npm run build` in web/ and `playwright install chromium`; skipped otherwise.
Run with: uv run --group e2e pytest -m e2e
"""

import os
import socket
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
import uvicorn

from docmind.agent import Agent, CalculatorTool, ChatService, ConversationStore, DocSearchTool
from docmind.api.app import create_app
from docmind.grounding import GroundingChecker
from docmind.llm import ChatResponse, LLMError
from docmind.service import DocMindService
from tests.conftest import SAMPLE_DIR, ScriptedChatLLM, calls, make_service, reply

playwright = pytest.importorskip("playwright.sync_api")
WEB = Path(__file__).resolve().parents[1] / "web" / "out"
pytestmark = [
    pytest.mark.e2e,
    pytest.mark.skipif(not WEB.is_dir(), reason="web UI not built (npm run build in web/)"),
]


@pytest.fixture(scope="module")
def browser() -> Iterator["playwright.Browser"]:
    with playwright.sync_playwright() as p:
        # DOCMIND_E2E_CHROME: use an installed Chrome instead of Playwright's download
        yield p.chromium.launch(executable_path=os.environ.get("DOCMIND_E2E_CHROME"))


@pytest.fixture
def page(browser: "playwright.Browser") -> Iterator["playwright.Page"]:
    page = browser.new_page(viewport={"width": 1280, "height": 800})
    page.set_default_timeout(10_000)
    crashes: list[str] = []
    page.on("pageerror", lambda e: crashes.append(str(e)))
    yield page
    page.close()
    assert crashes == []


class _Server:
    def __init__(
        self, service: DocMindService, *turns: ChatResponse | Exception, read_only: bool = False
    ):
        chat = None
        if turns:
            tools = [DocSearchTool(service, top_k=2), CalculatorTool()]
            chat = ChatService(
                Agent(ScriptedChatLLM(*turns), tools), ConversationStore(), GroundingChecker(None)
            )
        settings = service.settings.model_copy(update={"web_dir": WEB, "read_only": read_only})
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}/"
        config = uvicorn.Config(create_app(service, chat, settings), port=port, log_level="warning")
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self._server.run, daemon=True)

    def __enter__(self) -> str:
        self._thread.start()
        deadline = time.monotonic() + 10
        while not self._server.started and time.monotonic() < deadline:
            time.sleep(0.02)
        return self.url

    def __exit__(self, *_: object) -> None:
        self._server.should_exit = True
        self._thread.join(timeout=10)


def test_chat_with_citations_and_flagged_claims(
    page: "playwright.Page", service: DocMindService
) -> None:
    service.ingest_path(SAMPLE_DIR / "bn_padma_bridge.md")
    turns = (
        calls(("doc_search", {"query": "Padma Bridge opening"})),
        reply("It opened on **25 June 2022** [1]. <img src=x onerror=alert(1)> is purple today."),
        LLMError("provider down"),
        reply("Second answer."),
    )
    with _Server(service, *turns) as url:
        page.goto(url)
        page.get_by_role("button", name="When did the Padma Bridge open?").click()
        answer = page.locator(".answer")
        playwright.expect(answer).to_contain_text("25 June 2022")
        assert page.locator(".answer img").count() == 0  # model output is text, not HTML

        page.get_by_role("button", name="Source 1: bn_padma_bridge.md").click()
        reader = page.get_by_role("complementary", name="Sources")
        playwright.expect(reader.locator("mark").first).to_have_text("নির্মাণ ও উদ্বোধন")
        page.keyboard.press("Escape")
        playwright.expect(reader).to_have_count(0)

        page.get_by_text("Check 1 of 2 statements yourself").click()
        playwright.expect(page.get_by_text("No source given")).to_be_visible()
        page.get_by_text("How this was answered").click()
        playwright.expect(page.get_by_text("Searched your documents for")).to_be_visible()

        # a provider failure is explained and can be retried in place
        page.get_by_label("Question").fill("আর কত লম্বা?")
        page.keyboard.press("Enter")
        playwright.expect(page.get_by_text("No answer: provider down")).to_be_visible()
        page.get_by_role("button", name="Ask again").click()
        playwright.expect(answer.nth(1)).to_have_text("Second answer.")

        page.get_by_role("button", name="New conversation").click()
        playwright.expect(answer).to_have_count(0)


def test_upload_and_remove_documents(page: "playwright.Page", service: DocMindService) -> None:
    with _Server(service) as url:
        page.goto(url)
        playwright.expect(page.get_by_placeholder("Add a document first")).to_be_disabled()
        page.get_by_label("Add documents").set_input_files(
            [
                {"name": "note.md", "mimeType": "text/markdown", "buffer": b"Tigers swim well."},
                {"name": "broken.pdf", "mimeType": "application/pdf", "buffer": b"not a pdf"},
                {"name": "blank.txt", "mimeType": "text/plain", "buffer": b"  "},
                {"name": "old.docx", "mimeType": "application/x", "buffer": b"x"},
            ]
        )
        uploads = page.locator(".uploads li")
        playwright.expect(uploads).to_have_count(3)  # the good file moves to the list
        playwright.expect(uploads.nth(0)).to_contain_text("cannot read PDF")
        playwright.expect(uploads.nth(1)).to_contain_text("No text found")
        playwright.expect(uploads.nth(2)).to_contain_text("Use a PDF, .txt or .md file")
        playwright.expect(page.locator(".document-list li")).to_have_count(1)

        # without a language model the best passage is quoted
        page.get_by_label("Question").fill("Can tigers swim?")
        page.get_by_role("button", name="Ask", exact=True).click()
        playwright.expect(page.locator(".answer")).to_contain_text("Tigers swim well.")

        page.get_by_role("button", name="Remove note.md").click()
        page.get_by_role("button", name="Remove", exact=True).click()
        playwright.expect(page.locator(".document-list li")).to_have_count(0)
        assert service.documents() == []


def test_phone_layout_reaches_documents_and_sources(
    page: "playwright.Page", service: DocMindService
) -> None:
    service.ingest_path(SAMPLE_DIR / "en_sundarbans.md")
    page.set_viewport_size({"width": 375, "height": 700})
    with _Server(service) as url:
        page.goto(url)
        page.get_by_role("button", name="Documents (1)").click()
        playwright.expect(page.get_by_text("en_sundarbans.md")).to_be_visible()
        page.get_by_role("button", name="Close").click()
        page.get_by_label("Question").fill("Sundarbans tiger")
        page.get_by_role("button", name="Ask", exact=True).click()
        page.get_by_role("button", name="Source 1: en_sundarbans.md").click()
        playwright.expect(page.get_by_role("complementary", name="Sources")).to_be_visible()
        assert page.evaluate("document.documentElement.scrollWidth") <= 375


def test_unreachable_server_is_explained(page: "playwright.Page", tmp_path: Path) -> None:
    with _Server(make_service(tmp_path)) as url:
        page.route("**/health", lambda route: route.abort())
        page.goto(url)
        playwright.expect(page.get_by_role("alert").first).to_contain_text("not reachable")
        page.unroute("**/health")
        page.get_by_role("button", name="Try again").click()
        playwright.expect(page.get_by_placeholder("Add a document first")).to_be_visible()


def test_read_only_demo_hides_document_controls(
    page: "playwright.Page", service: DocMindService
) -> None:
    service.ingest_path(SAMPLE_DIR / "en_sundarbans.md")
    with _Server(service, read_only=True) as url:
        page.goto(url)
        playwright.expect(page.get_by_text("This is a read-only demo.")).to_be_visible()
        assert page.get_by_role("button", name="Remove").count() == 0
        assert page.get_by_role("button", name="Add documents").count() == 0
