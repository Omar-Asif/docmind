# DocMind

![CI](https://github.com/Omar-Asif/docmind/actions/workflows/ci.yml/badge.svg)

A bilingual (**Bangla + English**) document Q&A assistant. Upload PDFs, text or Markdown, then ask questions in either language. Answers cite their sources. Retrieval is **hybrid**: multilingual dense embeddings (`multilingual-e5-small`) plus BM25, fused with Reciprocal Rank Fusion. An English question can find a Bangla passage and vice versa.

**Status:** Phase 1 of 6 is complete (core RAG + API). See [docs/ROADMAP.md](docs/ROADMAP.md) and [docs/PROGRESS.md](docs/PROGRESS.md).

## Quickstart

```bash
uv sync                                   # Python 3.11, CPU-only torch
cp .env.example .env                      # optional: set DOCMIND_LLM_PROVIDER + DOCMIND_LLM_API_KEY
uv run python scripts/ingest_sample.py --query "When did the Padma Bridge open?"
uv run uvicorn docmind.api.app:app --port 8000
```

Without an LLM key, DocMind runs in **extractive mode**: it returns the best passage with citations. Set `DOCMIND_LLM_PROVIDER=groq|openai|gemini` and a key to get generated, cited answers.

### API

```bash
curl -F "files=@data/sample/en_sundarbans.md" localhost:8000/ingest
curl -H "Content-Type: application/json" localhost:8000/query \
     -d '{"question": "সুন্দরবনের কত অংশ বাংলাদেশে?", "top_k": 3, "mode": "hybrid"}'
```

`/query` returns `answer`, `citations[]` (marker, cited, source, page, score, snippet), `mode`, `generator` and `latency_ms`. `mode` can be `dense`, `bm25` or `hybrid`.

### Docker (API + Qdrant)

```bash
docker compose up --build
```

## Development

```bash
uv run ruff check . && uv run mypy && uv run pytest -m "not slow"   # what CI runs
uv run pytest                                                        # + real-model tests
```

## Stack

FastAPI · Pydantic · sentence-transformers · rank_bm25 · Qdrant / numpy · OpenAI-compatible LLMs (Groq, OpenAI, Gemini) · pytest · ruff · mypy · Docker · GitHub Actions
