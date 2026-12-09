"""Orchestrates an evaluation run over the golden set; returns one serializable result."""

import datetime as dt
import logging
import subprocess
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel

from docmind.config import Settings
from docmind.embeddings import Embedder
from docmind.eval.generation import GenerationReport, evaluate_generation
from docmind.eval.golden import GoldenItem
from docmind.eval.judge import Judge
from docmind.eval.retrieval import CONFIGS, RetrievalConfig, RetrievalReport, evaluate_retrieval
from docmind.llm import LLMClient
from docmind.retrieval import InMemoryVectorStore, Reranker
from docmind.service import DocMindService

log = logging.getLogger(__name__)


class EvalRun(BaseModel):
    created: str
    git_commit: str | None
    subset: str
    n_items: int
    n_en: int
    n_bn: int
    n_cross_lingual: int
    corpus_docs: int
    distractor_docs: int  # corpus documents that no golden question is about
    corpus_chunks: int
    rerank_pool: int
    embedder: str
    reranker: str | None
    llm: str | None
    judge: str | None
    retrieval: list[RetrievalReport]
    skipped: list[str]  # configs not run, with the reason
    generation: list[GenerationReport]


def check_gates(run: EvalRun, specs: Sequence[str]) -> list[str]:
    """Each spec is 'CONFIG NAME=MIN_HIT_AT_1'. Returns failure messages (empty = pass)."""
    by_name = {r.config.name: r for r in run.retrieval}
    failures = []
    for spec in specs:
        name, _, raw = spec.rpartition("=")
        threshold = float(raw)
        report = by_name.get(name.strip())
        if report is None:
            failures.append(f"gate '{spec}': config '{name.strip()}' was not run")
        elif report.overall.hit_at_1 < threshold:
            failures.append(f"gate '{spec}': hit@1 {report.overall.hit_at_1:.3f} < {threshold:.3f}")
    return failures


def git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip() or None


def build_service(
    corpora: Sequence[Path],
    embedder: Embedder,
    reranker: Reranker | None,
    llm: LLMClient | None,
    settings: Settings,
) -> DocMindService:
    """A fresh in-memory index over every file in `corpora` (never touches the app index)."""
    service = DocMindService(
        embedder, InMemoryVectorStore(embedder.dim), llm, settings, None, reranker
    )
    for corpus in corpora:
        for path in sorted(corpus.iterdir()):
            service.ingest_path(path)
    return service


def run_eval(
    service: DocMindService,
    items: Sequence[GoldenItem],
    *,
    subset: str,
    embedder_name: str,
    judge: Judge | None,
    configs: Sequence[RetrievalConfig] = CONFIGS,
    generation_rewrite: bool = False,
) -> EvalRun:
    has_llm = service.generator.llm is not None
    if service.rewriter is not None:
        # A failed rewrite must abort the run (the LLM cache lets a rerun resume), not
        # quietly turn a "+ rewrite" row into a plain retrieval row.
        service.rewriter.strict = True
    retrieval: list[RetrievalReport] = []
    skipped: list[str] = []
    for config in configs:
        if config.needs_llm and not has_llm:
            skipped.append(f"{config.name}: needs an LLM")
            continue
        if config.rerank and service.reranker is None:
            skipped.append(f"{config.name}: needs the reranker")
            continue
        log.info("retrieval: %s", config.name)
        retrieval.append(evaluate_retrieval(service, items, config))

    generation: list[GenerationReport] = []
    if has_llm and judge is not None:
        log.info("generation: default pipeline")
        generation.append(evaluate_generation(service, items, judge, "Hybrid + rerank"))
        if generation_rewrite:
            log.info("generation: with query rewrite")
            generation.append(
                evaluate_generation(service, items, judge, "Hybrid + rerank + rewrite", True)
            )

    chunks = service.retriever.chunks
    docs = {c.source for c in chunks}
    return EvalRun(
        created=dt.datetime.now(dt.UTC).strftime("%Y-%m-%d %H:%M UTC"),
        git_commit=git_commit(),
        subset=subset,
        n_items=len(items),
        n_en=sum(g.lang == "en" for g in items),
        n_bn=sum(g.lang == "bn" for g in items),
        n_cross_lingual=sum(g.cross_lingual for g in items),
        corpus_docs=len(docs),
        distractor_docs=len(docs - {g.source for g in items}),
        corpus_chunks=len(chunks),
        rerank_pool=service.settings.rerank_candidates,
        embedder=embedder_name,
        reranker=service.reranker.name if service.reranker else None,
        llm=service.generator.llm.model if service.generator.llm else None,
        judge=judge.llm.model if judge and has_llm else None,
        retrieval=retrieval,
        skipped=skipped,
        generation=generation,
    )
