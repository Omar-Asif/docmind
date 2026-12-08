"""Run the DocMind evaluation and write docs/RESULTS.md + data/eval/results.json.

Usage:
  uv run python scripts/run_eval.py                    # everything (LLM parts need a key)
  uv run python scripts/run_eval.py --no-llm           # retrieval ablation only
  uv run python scripts/run_eval.py --subset smoke --no-llm --out eval-smoke.md \
      --json-out eval-smoke.json --min-hit1 "Hybrid + rerank=0.9"   # CI smoke gate

LLM calls (rewrites, answers, judge) are cached in data/eval/llm_cache.jsonl, so an
interrupted run (e.g. a free-tier daily quota) resumes where it stopped.
"""

import argparse
import logging
import sys
from pathlib import Path

from docmind.config import Settings
from docmind.embeddings import E5Embedder, Embedder, HashingEmbedder
from docmind.eval import load_golden
from docmind.eval.judge import Judge
from docmind.eval.llm_cache import CachingLLM, Throttle, ThrottledLLM
from docmind.eval.report import existing_findings, render
from docmind.eval.runner import build_service, check_gates, run_eval
from docmind.llm import LLMClient, build_llm
from docmind.retrieval import CrossEncoderReranker, Reranker

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--subset", choices=["all", "smoke"], default="all")
    p.add_argument("--no-llm", action="store_true", help="skip rewrite configs and the judge")
    p.add_argument("--gen-rewrite", action="store_true", help="also judge answers with rewrite")
    p.add_argument("--embedder", choices=["e5", "hashing"], default="e5")
    p.add_argument("--no-rerank", action="store_true", help="don't load the cross-encoder")
    p.add_argument("--judge-model", default=None, help="judge model (default: the LLM model)")
    p.add_argument("--throttle", type=float, default=4.5, help="seconds between LLM calls")
    p.add_argument("--golden", type=Path, default=ROOT / "data" / "eval" / "golden.jsonl")
    p.add_argument(
        "--corpus",
        type=Path,
        nargs="+",
        default=[ROOT / "data" / "sample", ROOT / "data" / "eval" / "distractors"],
    )
    p.add_argument("--out", type=Path, default=ROOT / "docs" / "RESULTS.md")
    p.add_argument("--json-out", type=Path, default=ROOT / "data" / "eval" / "results.json")
    p.add_argument("--cache", type=Path, default=ROOT / "data" / "eval" / "llm_cache.jsonl")
    p.add_argument("--min-hit1", action="append", default=[], metavar="CONFIG=VALUE")
    return p.parse_args()


def build_llms(
    settings: Settings, args: argparse.Namespace
) -> tuple[LLMClient | None, Judge | None]:
    if args.no_llm:
        return None, None
    base = build_llm(settings)
    if base is None:
        logging.warning("No LLM configured: skipping rewrite configs and the LLM judge.")
        return None, None
    judge_settings = settings.model_copy(update={"llm_model": args.judge_model or base.model})
    judge_base = build_llm(judge_settings, temperature=0.0)
    assert judge_base is not None
    throttle = Throttle(args.throttle)  # one throttle: same API, same rate limit
    gen = CachingLLM(ThrottledLLM(base, throttle), args.cache)
    judge = Judge(CachingLLM(ThrottledLLM(judge_base, throttle), args.cache))
    return gen, judge


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    settings = Settings()

    items = load_golden(args.golden)
    if args.subset == "smoke":
        items = [g for g in items if g.smoke]

    embedder: Embedder = (
        E5Embedder(settings.embedding_model) if args.embedder == "e5" else HashingEmbedder()
    )
    embedder_name = settings.embedding_model if args.embedder == "e5" else "hashing (offline)"
    reranker: Reranker | None = (
        None if args.no_rerank else CrossEncoderReranker(settings.rerank_model)
    )
    llm, judge = build_llms(settings, args)
    service = build_service(args.corpus, embedder, reranker, llm, settings)

    run = run_eval(
        service,
        items,
        subset=args.subset,
        embedder_name=embedder_name,
        judge=judge,
        generation_rewrite=args.gen_rewrite,
    )

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(run.model_dump_json(indent=2), encoding="utf-8")
    findings = existing_findings(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render(run, items, findings), encoding="utf-8")
    logging.info("wrote %s and %s", args.out, args.json_out)

    for r in run.retrieval:
        o = r.overall
        print(f"{r.config.name:28} hit@1 {o.hit_at_1:.3f}  hit@5 {o.hit_at_5:.3f}  "
              f"MRR@10 {o.mrr_at_10:.3f}")  # fmt: skip
    for g in run.generation:
        print(f"{g.name:28} faithfulness {g.faithfulness:.3f}  relevance "
              f"{g.answer_relevance:.3f}  correctness {g.correctness:.3f}")  # fmt: skip

    failures = check_gates(run, args.min_hit1)
    for failure in failures:
        print(f"GATE FAILED: {failure}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
