"""Ingest data/sample/ into the configured index and optionally ask a question.

Usage: uv run python scripts/ingest_sample.py [--query "..."] [--mode hybrid|dense|bm25]
"""

import argparse
from pathlib import Path

from docmind.config import get_settings
from docmind.service import DocMindService

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "data" / "sample"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", default=None)
    parser.add_argument("--mode", default="hybrid", choices=["hybrid", "dense", "bm25"])
    args = parser.parse_args()

    service = DocMindService.from_settings(get_settings())
    for path in sorted(SAMPLE_DIR.iterdir()):
        r = service.ingest_path(path)
        print(f"{'skip' if r.skipped else 'ok  '} {r.source:28} chunks={r.chunks}")

    if args.query:
        res = service.query(args.query, mode=args.mode)
        print(f"\nQ: {args.query}\nA: {res.answer}\n")
        for c in res.citations:
            print(f"  [{c.marker}] {c.source} p{c.page} score={c.score}")


if __name__ == "__main__":
    main()
