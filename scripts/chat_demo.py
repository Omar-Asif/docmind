"""Scripted multi-turn conversation with the DocMind agent (needs an LLM key in .env).

Shows memory (follow-ups), cross-lingual doc search, the calculator and Wikipedia search.
Usage: uv run python scripts/chat_demo.py [--json]
"""

import argparse
import json
import sys
from pathlib import Path

from docmind.agent import build_chat_service
from docmind.config import Settings
from docmind.embeddings import E5Embedder
from docmind.retrieval import CrossEncoderReranker, InMemoryVectorStore
from docmind.service import DocMindService

ROOT = Path(__file__).resolve().parents[1]
CONVERSATION = [
    "When did the Padma Bridge open?",
    "How long is it, in miles?",
    "রবীন্দ্রনাথ ঠাকুর কোন বছর নোবেল পুরস্কার পান, আর সেটা কত বছর আগে?",
    "What is the capital of Japan?",
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true", help="print raw results as JSON lines")
    args = parser.parse_args()

    settings = Settings()
    embedder = E5Embedder(settings.embedding_model)
    service = DocMindService(
        embedder,
        InMemoryVectorStore(embedder.dim),
        None,
        settings,
        None,
        CrossEncoderReranker(settings.rerank_model),
    )
    for path in sorted((ROOT / "data" / "sample").iterdir()):
        service.ingest_path(path)

    chat = build_chat_service(service, settings)
    if chat is None:
        print("No LLM configured: set DOCMIND_LLM_PROVIDER and DOCMIND_LLM_API_KEY.")
        return 1

    session_id = None
    for message in CONVERSATION:
        result = chat.chat(message, session_id)
        session_id = result.session_id
        if args.json:
            print(result.model_dump_json())
            continue
        print(f"\nUSER: {message}")
        for step in result.steps:
            status = "ok" if step.ok else "ERROR"
            print(f"  -> {step.tool}({json.dumps(step.arguments, ensure_ascii=False)}) {status}")
        print(f"DOCMIND: {result.answer}")
        for s in result.sources:
            print(f"  [{s.marker}] {s.kind}: {s.title}")
        g = result.grounding
        grounding = f"{g.flagged} flagged of {len(g.claims)} claims" if g else "n/a"
        usage = result.usage
        cost = "?" if usage.cost_usd is None else f"${usage.cost_usd:.5f}"
        print(
            f"  grounding: {grounding} | {usage.llm_calls} LLM calls | "
            f"{usage.total_tokens} tokens | {cost} | "
            f"{result.latency_ms:.0f} ms"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
