"""Keyless web search via the public Wikipedia API (bn or en edition by query language).

Wikimedia asks automated clients to send a descriptive User-Agent; it identifies the
software only, never the user.
"""

from urllib.parse import quote

import httpx
from pydantic import BaseModel

from docmind.textutils import detect_lang

USER_AGENT = "DocMind/0.1 (educational bilingual RAG demo; httpx)"


class WebPage(BaseModel):
    title: str
    url: str
    extract: str


class WebSearchError(RuntimeError):
    pass


class WikipediaClient:
    def __init__(
        self,
        timeout_s: float = 10.0,
        max_chars: int = 1000,
        transport: httpx.BaseTransport | None = None,
    ):
        self._max_chars = max_chars
        self._http = httpx.Client(
            timeout=timeout_s, headers={"User-Agent": USER_AGENT}, transport=transport
        )

    def search(self, query: str, limit: int = 3) -> list[WebPage]:
        lang = detect_lang(query)
        params: dict[str, str | int] = {
            "action": "query",
            "format": "json",
            "formatversion": 2,
            "generator": "search",
            "gsrsearch": query,
            "gsrlimit": limit,
            "prop": "extracts",
            "exintro": 1,
            "explaintext": 1,
            "exlimit": limit,
        }
        try:
            resp = self._http.get(f"https://{lang}.wikipedia.org/w/api.php", params=params)
            resp.raise_for_status()
            pages = resp.json().get("query", {}).get("pages", [])
        except (httpx.HTTPError, ValueError) as e:
            raise WebSearchError(f"Wikipedia search failed: {e}") from e
        pages = sorted(pages, key=lambda p: p.get("index", 0))
        return [
            WebPage(
                title=p["title"],
                url=f"https://{lang}.wikipedia.org/wiki/{quote(p['title'].replace(' ', '_'))}",
                extract=(p.get("extract") or "")[: self._max_chars],
            )
            for p in pages
            if p.get("title") and p.get("extract")
        ]
