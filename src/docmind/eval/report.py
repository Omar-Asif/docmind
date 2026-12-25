"""Render an EvalRun as Markdown (docs/RESULTS.md).

Everything is generated except the block between FINDINGS_START and FINDINGS_END, which is
hand-written analysis and is carried over when the file is regenerated.
"""

from collections.abc import Sequence
from pathlib import Path

from docmind.eval.golden import GoldenItem
from docmind.eval.runner import EvalRun

FINDINGS_START = "<!-- findings:start -->"
FINDINGS_END = "<!-- findings:end -->"
DEFAULT_FINDINGS = "_No hand-written findings yet._"
BASELINE = "Hybrid + rerank"  # the shipped default pipeline


def _pct(x: float) -> str:
    return f"{100 * x:.1f}"


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    return lines + ["| " + " | ".join(row) + " |" for row in rows]


def _setup(run: EvalRun) -> list[str]:
    return [
        "## Setup",
        "",
        f"- **Golden set:** {run.n_items} questions ({run.n_en} en / {run.n_bn} bn, "
        f"{run.n_cross_lingual} cross-lingual), subset `{run.subset}`, "
        "`data/eval/golden.jsonl`.",
        f"- **Corpus:** {run.corpus_docs} documents / {run.corpus_chunks} chunks: the "
        f"`data/sample/` demo corpus plus {run.distractor_docs} hard-negative distractors "
        "(`data/eval/distractors/`, topically close documents that do not contain the "
        f"answers). Rerank configs re-score a pool of {run.rerank_pool} of the "
        f"{run.corpus_chunks} chunks. The corpus is small, so absolute scores are "
        "optimistic; the comparison between configs is the point.",
        "- **Relevance:** a retrieved chunk counts only if it is from the expected document "
        "*and* contains the evidence span (chunk-level, not document-level).",
        f"- **Models:** embedder `{run.embedder}`, reranker `{run.reranker or 'none'}`, "
        f"LLM `{run.llm or 'none'}`, judge `{run.judge or 'none'}`.",
        "",
    ]


def _retrieval(run: EvalRun) -> list[str]:
    rows = [
        [
            r.config.name,
            _pct(r.overall.hit_at_1),
            _pct(r.overall.hit_at_3),
            _pct(r.overall.hit_at_5),
            f"{r.overall.mrr_at_10:.3f}",
            f"{r.median_latency_ms:.0f}",
        ]
        for r in run.retrieval
    ]
    lines = ["## Retrieval ablation", ""]
    lines += _table(["Config", "hit@1 %", "hit@3 %", "hit@5 %", "MRR@10", "median ms"], rows)
    if run.skipped:
        lines += ["", "Not run: " + "; ".join(run.skipped) + "."]
    groups = list(run.retrieval[0].groups) if run.retrieval else []
    group_rows = [
        [r.config.name]
        + [f"{_pct(r.groups[g].hit_at_1)} / {r.groups[g].mrr_at_10:.2f}" for g in groups]
        for r in run.retrieval
    ]
    lines += ["", "### By question type (hit@1 % / MRR@10)", ""]
    lines += _table(
        ["Config", *[f"{g} (n={run.retrieval[0].groups[g].n})" for g in groups]], group_rows
    )
    return [*lines, ""]


def _misses(run: EvalRun, golden: dict[str, GoldenItem]) -> list[str]:
    base = next((r for r in run.retrieval if r.config.name == BASELINE), None)
    if base is None:
        return []
    misses = [r for r in base.items if r.rank != 1]
    lines = [f"### Where `{BASELINE}` misses hit@1 ({len(misses)})", ""]
    if not misses:
        return [*lines, "None.", ""]
    rows = [
        [
            m.id,
            golden[m.id].question,
            "yes" if golden[m.id].cross_lingual else "no",
            golden[m.id].source,
            m.top_source or "-",
            str(m.rank) if m.rank else "> 10",
        ]
        for m in misses
    ]
    lines += _table(["id", "question", "cross-lingual", "expected", "top-1 source", "rank"], rows)
    return [*lines, ""]


def _cell(text: str, limit: int = 160) -> str:
    """One Markdown table cell: single line, no column separators, bounded length."""
    flat = " ".join(text.split()).replace("|", "\\|")
    return flat if len(flat) <= limit else flat[:limit] + " …"


def _weak_answers(run: EvalRun, golden: dict[str, GoldenItem]) -> list[str]:
    """Every shipped-pipeline answer that is not perfect, so the averages can be checked."""
    base = next((g for g in run.generation if g.name == BASELINE), None)
    if base is None:
        return []
    rows = [
        [
            a.id,
            _cell(golden[a.id].question),
            _cell(a.answer),
            "judge failed" if a.judge_error else _pct(a.faithfulness or 0),
            "-" if a.judge_error else _pct(a.correctness or 0),
            "yes" if a.language_match else "no",
        ]
        for a in base.items
        if a.judge_error or a.faithfulness != 1 or a.correctness != 1 or not a.language_match
    ]
    lines = [f"### `{BASELINE}` answers below full marks ({len(rows)})", ""]
    if not rows:
        return [*lines, "None.", ""]
    header = ["id", "question", "answer", "faithfulness", "correctness", "same language"]
    return [*lines, *_table(header, rows), ""]


def _generation(run: EvalRun) -> list[str]:
    lines = ["## Answer quality (LLM judge)", ""]
    if not run.generation:
        return [
            *lines,
            "Not run: no LLM configured. Set `DOCMIND_LLM_PROVIDER` and `DOCMIND_LLM_API_KEY` "
            "and rerun `scripts/run_eval.py`.",
            "",
        ]
    rows = [
        [
            g.name,
            f"{g.judged}/{g.n}",
            _pct(g.faithfulness),
            _pct(g.answer_relevance),
            _pct(g.correctness),
            f"{_pct(g.language_match)} / {_pct(g.language_match_cross_lingual)}",
            _pct(g.grounding_pass_rate),
            _pct(g.grounding_agreement) if g.grounding_agreement is not None else "-",
        ]
        for g in run.generation
    ]
    header = [
        "Pipeline", "judged", "faithfulness %", "relevance %", "correctness %",
        "same language % (all / cross-lingual)", "grounding pass %", "grounding/judge agree %",
    ]  # fmt: skip
    lines += _table(header, rows)
    lines += [
        "",
        "- **faithfulness:** share of the answer's claims that the judge finds supported by the "
        "retrieved passages (answers with no claims count as 1.0).",
        "- **relevance / correctness:** judge scores on 1-5 scales mapped to 0-100 "
        "(correctness compares with the golden reference answer).",
        "- **same language:** the answer is in the question's language (no LLM involved); second "
        "number: only questions whose source document is in the other language.",
        "- **grounding pass / agreement:** the Phase 2 cross-encoder grounding check, and how "
        "often it agrees with the judge on 'fully supported'.",
        "- The judge is an LLM grading LLM output; expect noise of a few points between runs "
        "or judge models.",
        "",
    ]
    return lines


def render(run: EvalRun, golden: Sequence[GoldenItem], findings: str = DEFAULT_FINDINGS) -> str:
    by_id = {g.id: g for g in golden}
    commit = f" (commit `{run.git_commit}`)" if run.git_commit else ""
    lines = [
        "# DocMind evaluation results",
        "",
        f"_Generated by `scripts/run_eval.py` on {run.created}{commit}. Tables are regenerated; "
        "edit only the Findings block._",
        "",
        "## Findings",
        "",
        FINDINGS_START,
        findings.strip(),
        FINDINGS_END,
        "",
        *_setup(run),
        *_retrieval(run),
        *_misses(run, by_id),
        *_generation(run),
        *_weak_answers(run, by_id),
        "## Reproduce",
        "",
        "```",
        "uv run python scripts/run_eval.py              # full run (LLM parts need a key)",
        "uv run python scripts/run_eval.py --no-llm     # retrieval ablation only",
        "",
        "# without any API key: local models through Ollama (about an hour on 2 CPU cores)",
        "ollama pull gemma4:e2b && ollama pull gemma4:e4b",
        "DOCMIND_LLM_PROVIDER=ollama DOCMIND_LLM_REASONING_EFFORT=none \\",
        "  uv run python scripts/run_eval.py --judge-model gemma4:e4b --throttle 0",
        "```",
        "",
    ]
    return "\n".join(lines)


def existing_findings(path: Path) -> str:
    """The hand-written findings block of an existing report, or the placeholder."""
    if not path.exists():
        return DEFAULT_FINDINGS
    text = path.read_text("utf-8")
    start, end = text.find(FINDINGS_START), text.find(FINDINGS_END)
    if start == -1 or end < start:
        return DEFAULT_FINDINGS
    return text[start + len(FINDINGS_START) : end].strip() or DEFAULT_FINDINGS
