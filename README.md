# DocMind

![CI](https://github.com/Omar-Asif/docmind/actions/workflows/ci.yml/badge.svg)

A bilingual (**Bangla + English**) document Q&A assistant. Upload PDFs, text or Markdown, then ask questions in either language. Answers cite their sources, and an English question can find a Bangla passage and vice versa.

- **Hybrid retrieval:** multilingual dense embeddings (`multilingual-e5-small`) plus BM25, fused with Reciprocal Rank Fusion.
- **Cross-encoder reranking** of the top-20 candidates. On the sample queries it raised top-1 accuracy from 7/10 to 10/10, fixing every cross-lingual miss.
- **Optional LLM query rewriting** into English and Bangla search queries.
- **Grounding check:** every sentence of a generated answer is flagged if it is uncited, cites a passage that doesn't exist, or cites a passage that doesn't support it.

**Status:** Phases 0–2 of 6 are complete (core RAG, API, retrieval quality). See [docs/ROADMAP.md](docs/ROADMAP.md) and [docs/PROGRESS.md](docs/PROGRESS.md).

## Quickstart

```bash
uv sync                                   # Python 3.11, CPU-only torch
cp .env.example .env                      # optional: set DOCMIND_LLM_PROVIDER + DOCMIND_LLM_API_KEY
uv run python scripts/ingest_sample.py --query "When did the Padma Bridge open?"
uv run uvicorn docmind.api.app:app --port 8000
```

Without an LLM key, DocMind runs in **extractive mode**: it returns the best passage with citations. Set `DOCMIND_LLM_PROVIDER=groq|openai|gemini` and a key to get generated, cited answers. Any other OpenAI-compatible server, such as a local Ollama, works through `DOCMIND_LLM_BASE_URL`.

### API

```bash
curl -F "files=@data/sample/en_sundarbans.md" localhost:8000/ingest
curl -H "Content-Type: application/json" localhost:8000/query \
     -d '{"question": "সুন্দরবনের কত অংশ বাংলাদেশে?", "top_k": 3, "mode": "hybrid", "rerank": true}'
```

Request options: `mode` (`dense`, `bm25` or `hybrid`), `rerank` and `rewrite` (`true`/`false`, or omit to use the server defaults).

`/query` returns:
- `answer`
- `citations[]`: marker, cited, source, page, score, snippet
- `grounding`: per-claim `ok`, `uncited`, `invalid_citation` or `weak_support`, plus overall coverage
- `search_queries`, `reranked`, `generator`
- `latency_ms`, with a per-stage breakdown in `timings_ms`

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

FastAPI · Pydantic · sentence-transformers (E5 embeddings, mMiniLM cross-encoder) · rank_bm25 · Qdrant / numpy · OpenAI-compatible LLMs (Groq, OpenAI, Gemini, Ollama) · pytest · ruff · mypy · Docker · GitHub Actions
