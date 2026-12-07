# Roadmap

## Phase 0: Scaffold ✅
- [x] Repo layout `src/docmind/{ingest,chunking,embeddings,retrieval,llm,api,eval}`, `tests/`, `data/sample/`, `scripts/`, `docs/`
- [x] `pyproject.toml` (uv, CPU torch index), ruff / mypy (strict) / pytest config
- [x] Dockerfile, docker-compose (API + Qdrant), `.dockerignore`
- [x] GitHub Actions CI (lint, type check, tests, Docker build)
- [x] `.env.example`, Makefile, `.gitattributes`

## Phase 1: Core RAG ✅
- [x] Ingestion: PDF (per page), TXT, MD; content-hash doc ids (idempotent re-ingest)
- [x] Recursive chunking with overlap; Bangla danda-aware; metadata (source, page, chunk index, lang)
- [x] Multilingual embeddings (`multilingual-e5-small`, query/passage prefixes)
- [x] Dense retrieval (numpy exact store; Qdrant backend)
- [x] BM25 with Bangla-safe tokenizer and en/bn stopwords
- [x] Hybrid retrieval with Reciprocal Rank Fusion; per-query mode `dense | bm25 | hybrid`
- [x] Provider-agnostic LLM client (Groq / OpenAI / Gemini) + extractive fallback without a key
- [x] `/ingest` and `/query` endpoints returning answer + citations (with `cited` flags)
- [x] Index persistence across restarts
- [x] Sample corpus: 7 docs (3 Bangla, 4 English incl. PDF)
- [x] Unit / API tests (51 incl. slow cross-lingual E5 tests)

## Phase 2: Retrieval quality
- [ ] Cross-encoder reranker over top-N hybrid candidates (multilingual, e.g. `BAAI/bge-reranker-v2-m3` or a smaller mMiniLM)
- [ ] Query rewriting (LLM-based; optional translation bn↔en for BM25 leg)
- [ ] Answer grounding check (every sentence cites a passage; flag/strip unsupported claims)
- [ ] Config flags + tests for each; latency impact noted

## Phase 3: Evaluation harness
- [ ] Golden Q&A set (~50, mixed bn/en, incl. cross-lingual) in `data/eval/`
- [ ] Retrieval metrics: hit@k, MRR
- [ ] Generation metrics: faithfulness, answer relevance (LLM-as-judge with fixed prompts)
- [ ] Ablation table: BM25 vs dense vs hybrid vs +rerank → `docs/RESULTS.md`
- [ ] `scripts/run_eval.py` + CI smoke eval on a tiny subset

## Phase 4: Agent
- [ ] Tool-using agent step: calculator, doc search, web search
- [ ] Conversation memory (session id, windowed history, follow-up question rewriting)
- [ ] Tests with a scripted fake LLM

## Phase 5: Product & ops
- [ ] UI (Streamlit or Next.js) with upload, chat, clickable citations
- [ ] Latency / token / cost logging per request
- [ ] Deploy (Render / HF Spaces / Fly.io)
- [ ] Demo GIF

## Phase 6: Polish
- [ ] README: architecture diagram (mermaid), results table, design decisions, limitations
- [ ] Clean-up pass, coverage badge
