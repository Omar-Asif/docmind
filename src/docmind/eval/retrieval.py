"""Retrieval ablation: run the golden questions through each retrieval configuration."""

import statistics
from collections.abc import Callable, Sequence

from pydantic import BaseModel

from docmind.eval.golden import GoldenItem
from docmind.eval.metrics import Rank, first_relevant_rank, hit_at_k, mrr
from docmind.retrieval import RetrievalMode
from docmind.service import DocMindService

DEPTH = 10  # rank cutoff for MRR; also how many chunks each config returns


class RetrievalConfig(BaseModel):
    name: str
    mode: RetrievalMode
    rerank: bool = False
    rewrite: bool = False

    @property
    def needs_llm(self) -> bool:
        return self.rewrite


CONFIGS = [
    RetrievalConfig(name="BM25", mode="bm25"),
    RetrievalConfig(name="Dense (E5)", mode="dense"),
    RetrievalConfig(name="Hybrid (RRF)", mode="hybrid"),
    RetrievalConfig(name="Dense + rerank", mode="dense", rerank=True),
    RetrievalConfig(name="Hybrid + rerank", mode="hybrid", rerank=True),
    RetrievalConfig(name="BM25 + rewrite", mode="bm25", rewrite=True),
    RetrievalConfig(name="Hybrid + rewrite", mode="hybrid", rewrite=True),
    RetrievalConfig(name="Hybrid + rerank + rewrite", mode="hybrid", rerank=True, rewrite=True),
]


class Scores(BaseModel):
    n: int
    hit_at_1: float
    hit_at_3: float
    hit_at_5: float
    mrr_at_10: float

    @classmethod
    def of(cls, ranks: Sequence[Rank]) -> "Scores":
        return cls(
            n=len(ranks),
            hit_at_1=hit_at_k(ranks, 1),
            hit_at_3=hit_at_k(ranks, 3),
            hit_at_5=hit_at_k(ranks, 5),
            mrr_at_10=mrr(ranks, DEPTH),
        )


class ItemResult(BaseModel):
    id: str
    rank: Rank
    top_source: str | None
    search_queries: list[str]
    latency_ms: float


class RetrievalReport(BaseModel):
    config: RetrievalConfig
    overall: Scores
    groups: dict[str, Scores]
    median_latency_ms: float
    items: list[ItemResult]


GROUPS: dict[str, Callable[[GoldenItem], bool]] = {
    "en questions": lambda g: g.lang == "en",
    "bn questions": lambda g: g.lang == "bn",
    "same-language": lambda g: not g.cross_lingual,
    "cross-lingual": lambda g: g.cross_lingual,
}


def evaluate_retrieval(
    service: DocMindService, items: Sequence[GoldenItem], config: RetrievalConfig
) -> RetrievalReport:
    results: list[ItemResult] = []
    for item in items:
        found = service.search(
            item.question, DEPTH, config.mode, rerank=config.rerank, rewrite=config.rewrite
        )
        chunks = [c.chunk for c in found.contexts]
        results.append(
            ItemResult(
                id=item.id,
                rank=first_relevant_rank(chunks, item),
                top_source=chunks[0].source if chunks else None,
                search_queries=found.search_queries,
                latency_ms=round(sum(found.timings_ms.values()), 1),
            )
        )
    rank_of = {r.id: r.rank for r in results}
    return RetrievalReport(
        config=config,
        overall=Scores.of([r.rank for r in results]),
        groups={
            name: Scores.of([rank_of[g.id] for g in items if keep(g)])
            for name, keep in GROUPS.items()
        },
        median_latency_ms=statistics.median(r.latency_ms for r in results) if results else 0.0,
        items=results,
    )
