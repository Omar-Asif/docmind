# CLAUDE.md

**Before working, read `docs/PROGRESS.md` and `docs/ROADMAP.md`. After working, update `docs/PROGRESS.md`** (dated entry, current phase, exact next step, known issues, decisions and why) and tick items in `docs/ROADMAP.md`.

## Purpose
DocMind is a bilingual (Bangla + English) document Q&A assistant: hybrid RAG with source citations, a tool-using agent, a web UI and an eval harness. It is a portfolio project for AI/ML intern and entry-level roles, so code quality, tests and measured results matter more than feature count.

## Stack
Python 3.11 · uv · FastAPI · Pydantic v2 · sentence-transformers (`intfloat/multilingual-e5-small`, 384-d; cross-encoder `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` for reranking and grounding) · rank_bm25 · numpy in-memory store or Qdrant · OpenAI-compatible LLM client (Ollama / Groq / OpenAI / Gemini / any base URL) · Next.js static export (TypeScript) · pytest · Playwright · ruff · mypy (strict) · Docker · GitHub Actions.

## Query pipeline
`question → [LLM rewrite → en+bn queries] → hybrid retrieve (dense + BM25, multi-query RRF, pool of 20) → cross-encoder rerank → top_k → LLM answer with [n] citations (or extractive) → grounding check`. Each stage can be toggled (settings + per-query flags) and is timed in `timings_ms`.

Agent (`/chat`, needs an LLM): native function calling over `doc_search` (the pipeline above, minus generation), `calculator` and `web_search` (Wikipedia; only offered after doc_search succeeded in the turn). All tool results share one `[n]` citation space; the answer is grounding-checked against them, with calculator claims verified numerically. Memory keeps the last 6 Q&A turns per session.

## Layout
```
src/docmind/
  config.py        Settings (env vars prefixed DOCMIND_, see .env.example)
  textutils.py     tokenize (Bangla-safe, stopwords), detect_lang
  ingest/          PDF/TXT/MD -> Document(pages); doc_id = content hash
  chunking/        recursive splitter with overlap -> Chunk (source, page, lang metadata)
  embeddings/      Embedder protocol; E5Embedder (real), HashingEmbedder (tests/offline)
  retrieval/       BM25Index, InMemoryVectorStore / QdrantVectorStore, RRF, HybridRetriever,
                   Reranker protocol + CrossEncoderReranker + rerank()
  llm/             LLMClient protocol, OpenAICompatibleClient, prompts, AnswerGenerator,
                   QueryRewriter (en+bn search queries)
  grounding.py     GroundingChecker: per-sentence uncited / invalid_citation / weak_support
  service.py       DocMindService: ingest, search(), query pipeline, timings, persistence
  agent/           tools.py (doc_search, web_search, calculator), calculator.py (safe AST),
                   web.py (Wikipedia client), sources.py ([n] registry), agent.py (loop,
                   gating, step budget), memory.py (sessions), numeric.py, chat.py
  telemetry.py     UsageMeter (nested, ContextVar), PRICES, RequestLog, /stats aggregation
  api/app.py       FastAPI: /health, /stats, /ingest, /documents, /query, /chat, /chat/stream (SSE),
                   and the built UI at /
  api/middleware.py  request id, request log, rate limit (plain ASGI, so streams are timed)
  eval/            golden.py (items, chunk-level relevance), metrics.py (hit@k, MRR),
                   retrieval.py (ablation configs), judge.py (LLM judge), generation.py,
                   llm_cache.py (disk cache + shared throttle), runner.py, report.py
web/               Next.js UI: app/, components/, lib/ (API client, SSE + answer parsing, tests)
tests/             unit + API tests; `slow` marker = loads real models (test_model_quality.py);
                   `e2e` marker = built UI in a real browser (test_ui_e2e.py)
data/sample/       bilingual demo corpus (7 docs)
data/eval/         golden.jsonl (53 Q&A with evidence spans), distractors/ (eval-only hard
                   negatives), results.json; llm_cache.jsonl is git-ignored
scripts/           ingest_sample.py, make_sample_pdf.py, run_eval.py, chat_demo.py,
                   smoke_test.py (checks a running deployment by URL)
docs/              ROADMAP.md, PROGRESS.md, RESULTS.md (generated tables + hand-written Findings),
                   ARCHITECTURE.md (diagrams, decisions, limits), DEPLOY.md, demo.gif
```

## Commands
If `uv` is not on PATH (this Windows machine), use `py -3.13 -m uv` in place of `uv`.
```
uv sync                                   # install (CPU torch)
uv run ruff format . ; uv run ruff check . # format + lint
uv run mypy                               # type check (strict, src only)
uv run pytest -m "not slow and not e2e"   # fast tests (what CI runs)
cd web && npm ci && npm test && npm run build   # UI (output in web/out)
uv run --group e2e pytest -m e2e          # browser tests; needs the build and
                                          # `uv run --group e2e playwright install chromium`
uv run pytest                             # all tests incl. real E5 model
uv run uvicorn docmind.api.app:app --reload --port 8000
uv run python scripts/ingest_sample.py --query "When did the Padma Bridge open?"
uv run python scripts/run_eval.py --no-llm  # retrieval ablation -> docs/RESULTS.md (~1 min)
uv run python scripts/run_eval.py           # + rewrite rows and LLM judge (needs a key)
uv run python scripts/chat_demo.py          # 4-turn live agent conversation (needs a key)
docker compose up --build                 # API + Qdrant
```
`make check` runs lint, type check and fast tests (needs `make`).

## Conventions
- Run format, lint, mypy and tests before every commit; never commit red. Small, logical commits (conventional-commit prefixes: feat/fix/chore/docs/test/data).
- Fully typed, small functions; Protocols for swappable parts (Embedder, VectorStore, LLMClient); Pydantic models at boundaries.
- New behaviour gets a unit test. Tests use `HashingEmbedder` + `FakeLLM` + `FakeReranker` + `ScriptedChatLLM` (replays agent turns; tests/conftest.py) so they are fast and offline; anything that needs a real model is `@pytest.mark.slow`. Tests must never reach a real LLM: build `Settings(_env_file=None, ...)`, because `.env` holds a real key.
- LLM quota: the Gemini key in `.env` is free tier, **20 requests/day per model**. Quotas are per model, so live checks can switch with `DOCMIND_LLM_MODEL=...` (e.g. gemini-3.5-flash-lite). Keep live runs small.
- Quality changes need evidence: measure before picking a model or threshold (see the reranker benchmark and grounding calibration in PROGRESS) and record the numbers.
- Any change to chunking, retrieval, reranking or prompts: rerun `scripts/run_eval.py` and commit the regenerated `docs/RESULTS.md` + `data/eval/results.json`. Only edit RESULTS.md inside the Findings markers. New golden items need an exact evidence span (the validator test enforces it); distractors must never contain one.
- To use a real LLM without a key: `DOCMIND_LLM_PROVIDER=ollama DOCMIND_LLM_REASONING_EFFORT=none` (`gemma4:e2b`; `gemma4:e4b` for the agent and as `--judge-model`).
- Model names, prices and free tiers go stale. Check the provider's page before relying on one, and date what you write down.
- The LLM judge is lenient: read the answers before quoting its scores.
- UI: model output is parsed to data and rendered as React elements, never as HTML. Give `useEffect` a braces body, because some DOM calls now return promises. Turmeric (`--turmeric*`) marks cited text only.
- Index state is replaced in one assignment, never mutated: searches run on other threads.
- No secrets in the repo: keys only via `.env` (git-ignored). Retrieval mode (`dense` | `bm25` | `hybrid`) stays selectable per query; Phase 3 ablations depend on it.
- If a tool or service is unavailable, use the simplest working fallback and record it in PROGRESS.md.
