# CLAUDE.md

**Before working, read `docs/PROGRESS.md` and `docs/ROADMAP.md`. After working, update `docs/PROGRESS.md`** (dated entry, current phase, exact next step, known issues, decisions and why) and tick items in `docs/ROADMAP.md`.

## Purpose
DocMind is a bilingual (Bangla + English) document Q&A assistant: hybrid RAG with source citations, later a tool-using agent step and a rigorous eval harness. It is a portfolio project for AI/ML intern and entry-level roles, so code quality, tests and measured results matter more than feature count.

## Stack
Python 3.11 · uv · FastAPI · Pydantic v2 · sentence-transformers (`intfloat/multilingual-e5-small`, 384-d) · rank_bm25 · numpy in-memory store or Qdrant · OpenAI-compatible LLM client (Groq / OpenAI / Gemini) · pytest · ruff · mypy (strict) · Docker · GitHub Actions.

## Layout
```
src/docmind/
  config.py        Settings (env vars prefixed DOCMIND_, see .env.example)
  textutils.py     tokenize (Bangla-safe, stopwords), detect_lang
  ingest/          PDF/TXT/MD -> Document(pages); doc_id = content hash
  chunking/        recursive splitter with overlap -> Chunk (source, page, lang metadata)
  embeddings/      Embedder protocol; E5Embedder (real), HashingEmbedder (tests/offline)
  retrieval/       BM25Index, InMemoryVectorStore / QdrantVectorStore, RRF, HybridRetriever
  llm/             LLMClient protocol, OpenAICompatibleClient, prompts, AnswerGenerator
  service.py       DocMindService: ingest, query, index persistence
  api/app.py       FastAPI: GET /health, POST /ingest (multipart), POST /query
  eval/            Phase 3
tests/             unit + API tests; `slow` marker = loads the real E5 model
data/sample/       bilingual sample corpus; scripts/ = ingest_sample.py, make_sample_pdf.py
docs/              ROADMAP.md, PROGRESS.md (later RESULTS.md)
```

## Commands
If `uv` is not on PATH (this Windows machine), use `py -3.13 -m uv` in place of `uv`.
```
uv sync                                   # install (CPU torch)
uv run ruff format . ; uv run ruff check . # format + lint
uv run mypy                               # type check (strict, src only)
uv run pytest -m "not slow"               # fast tests (what CI runs)
uv run pytest                             # all tests incl. real E5 model
uv run uvicorn docmind.api.app:app --reload --port 8000
uv run python scripts/ingest_sample.py --query "When did the Padma Bridge open?"
docker compose up --build                 # API + Qdrant
```
`make check` runs lint, type check and fast tests (needs `make`).

## Conventions
- Run format, lint, mypy and tests before every commit; never commit red. Small, logical commits (conventional-commit prefixes: feat/fix/chore/docs/test/data).
- Fully typed, small functions; Protocols for swappable parts (Embedder, VectorStore, LLMClient); Pydantic models at boundaries.
- New behaviour gets a unit test. Tests use `HashingEmbedder` + `FakeLLM` (tests/conftest.py) so they are fast and offline; anything that needs the real model is `@pytest.mark.slow`.
- No secrets in the repo: keys only via `.env` (git-ignored). Retrieval mode (`dense` | `bm25` | `hybrid`) stays selectable per query; Phase 3 ablations depend on it.
- If a tool or service is unavailable, use the simplest working fallback and record it in PROGRESS.md.
