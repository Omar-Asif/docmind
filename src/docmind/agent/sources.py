"""Numbered sources shared by all tools in one agent run, so the answer cites [n] uniformly."""

from typing import Literal

from pydantic import BaseModel

from docmind.chunking import Chunk
from docmind.retrieval import ScoredChunk
from docmind.textutils import detect_lang

SourceKind = Literal["doc", "web", "calc"]


class Source(BaseModel):
    marker: int
    kind: SourceKind
    title: str  # document file name, Wikipedia page title, or "calculator"
    ref: str  # chunk id, URL, or the expression
    page: int | None = None
    text: str

    def as_context(self) -> ScoredChunk:
        """View as a retrieved chunk so the grounding checker can score claims against it."""
        chunk = Chunk(
            chunk_id=f"source-{self.marker}",
            doc_id=self.kind,
            text=self.text,
            source=self.title,
            page=self.page or 1,
            chunk_index=self.marker,
            lang=detect_lang(self.text),
        )
        return ScoredChunk(chunk=chunk, score=0.0)


class SourceRegistry:
    """Assigns markers 1, 2, ... in order of first appearance; the same source keeps its
    marker when a later tool call returns it again."""

    def __init__(self) -> None:
        self._sources: list[Source] = []
        self._by_key: dict[tuple[str, str], int] = {}

    def add(
        self, kind: SourceKind, title: str, ref: str, text: str, page: int | None = None
    ) -> int:
        key = (kind, ref)
        if key not in self._by_key:
            marker = len(self._sources) + 1
            self._sources.append(
                Source(marker=marker, kind=kind, title=title, ref=ref, page=page, text=text)
            )
            self._by_key[key] = marker
        return self._by_key[key]

    @property
    def sources(self) -> list[Source]:
        return list(self._sources)
