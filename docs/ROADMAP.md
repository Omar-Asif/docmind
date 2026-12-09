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

## Phase 2: Retrieval quality ✅
- [x] Cross-encoder reranker over top-20 hybrid candidates (`mmarco-mMiniLMv2-L12-H384-v1`, picked over `bge-reranker-v2-m3` by benchmark: same top-1, ~9× faster)
- [x] Query rewriting (LLM → en + bn keyword queries, multi-query RRF; opt-in until Phase 3 measures it)
- [x] Answer grounding check (per-sentence: uncited / invalid citation / weak cross-encoder support; flagged, not stripped)
- [x] Config flags + per-query overrides + tests for each; per-stage latency in `timings_ms`, numbers in PROGRESS
- [x] `DOCMIND_LLM_BASE_URL` for any OpenAI-compatible server

## Phase 3: Evaluation harness ✅ (LLM-judged numbers pending a key)
- [x] Golden Q&A set: 53 questions (33 en / 20 bn, 23 cross-lingual) with evidence spans + reference answers, `data/eval/golden.jsonl`, validated by tests
- [x] 10 hard-negative distractor docs (eval-only) so reranking can't trivially re-score the whole corpus
- [x] Retrieval metrics: chunk-level hit@1/3/5, MRR@10, by language and cross-lingual
- [x] Generation metrics: LLM-judge faithfulness, answer relevance, correctness vs reference; same-language rate; grounding/judge agreement
- [x] Ablation: BM25 / dense / hybrid / dense+rerank / hybrid+rerank → `docs/RESULTS.md` (± query rewrite: implemented, rows pending an LLM)
- [x] `scripts/run_eval.py` (cached, throttled, resumable) + CI smoke eval with hit@1 gates
- [ ] Run the LLM-judged eval with a real LLM and write the answer-quality findings (blocked: the Gemini free tier allows 20 requests/day per model; needs billing or a Groq key)

## Phase 4: Agent ✅
- [x] Tool-using agent with native function calling: calculator (safe AST, Bangla digits), doc search (hybrid + rerank), web search (Wikipedia, bn/en)
- [x] Docs-first policy (web search gated behind doc search), shared `[n]` citations, grounding over cited sources, numeric verification of calculator claims
- [x] Conversation memory (session id, windowed Q&A history, LRU-bounded); follow-ups resolved by standalone `doc_search` queries
- [x] `POST /chat`, `GET/DELETE /chat/{id}`; `scripts/chat_demo.py`; verified live on Gemini
- [x] Tests with a scripted fake LLM (`ScriptedChatLLM`)

## Phase 5: Product & ops
- [ ] UI (Streamlit or Next.js) with upload, chat, clickable citations
- [ ] Latency / token / cost logging per request
- [ ] Deploy (Render / HF Spaces / Fly.io)
- [ ] Demo GIF

## Phase 6: Polish
- [ ] README: architecture diagram (mermaid), results table, design decisions, limitations
- [ ] Clean-up pass, coverage badge
