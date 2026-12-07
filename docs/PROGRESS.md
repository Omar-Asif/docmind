# Progress

## Current status
- **Phase:** 0, 1 and 2 complete and green (ruff, mypy strict, 100 tests incl. 23 slow real-model tests).
- **Next step:** Phase 3, task 1: build the golden Q&A set in `data/eval/golden.jsonl` (~50 items, mixed bn/en, at least 15 cross-lingual). Each item records the question, the expected source(s) and chunk text span, and a reference answer. Then write `src/docmind/eval/` metrics (hit@k, MRR) and the ablation runner (BM25 / dense / hybrid / hybrid+rerank, ± rewrite), and write results to `docs/RESULTS.md`. Fold the 10 queries from `tests/test_model_quality.py` into the golden set.
- **Remote:** https://github.com/Omar-Asif/docmind (`origin`, branch `main`).

## Log

### 2026-12-08: Phase 2 (retrieval quality)
Done:
- **Reranker** (`retrieval/reranker.py`): a `Reranker` protocol plus `CrossEncoderReranker`. The service retrieves a hybrid pool of `rerank_candidates` (20), reranks it and keeps `top_k`. Per-query `rerank` flag (default on when a reranker is configured), and `/health` reports the model.
- **Query rewriting** (`llm/rewriter.py`): the LLM returns `{"en": ..., "bn": ...}` keyword queries. These are fused with the original question through multi-query RRF (`HybridRetriever.retrieve(expansions=...)`), and the reranker always scores against the original question. Malformed JSON or LLM errors fall back to the question alone. **Off by default** (`DOCMIND_QUERY_REWRITE`, per-query `rewrite`).
- **Grounding check** (`grounding.py`): each answer sentence is a claim and gets one of `ok | uncited | invalid_citation | weak_support`. Support = max sigmoid(cross-encoder logit) over the cited passages, threshold 0.5. It runs on LLM answers only (extractive answers quote a passage verbatim) and skips refusals, fillers and markdown headings. The result is returned as `grounding` in `/query`.
- `/query` now also returns `reranked`, `search_queries` and per-stage `timings_ms` (rewrite / retrieve / rerank / generate / grounding).
- `DOCMIND_LLM_BASE_URL` targets any OpenAI-compatible server (Ollama, vLLM, LM Studio, OpenRouter).
- Verified end to end with the real E5 + cross-encoder and a **stub OpenAI-compatible LLM server** (no API key available). The run covered rewrite → multi-query retrieval → rerank → generation → grounding. The planted unsupported sentence was flagged every time.

Measurements (sample corpus, CPU, after warm-up):
- **Reranker selection, 10 bilingual queries (4 en, 6 bn, 6 cross-lingual), top-1 source:** hybrid alone 7/10 (all misses cross-lingual); + `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` **10/10**, ~770 ms per 15 pairs; + `BAAI/bge-reranker-v2-m3` 10/10, ~7,200 ms. Picked mMiniLM. The 10 queries are now slow regression tests (`tests/test_model_quality.py`). Ten queries is a small sample; Phase 3 re-measures on ~50.
- **Grounding support calibration, 14 hand-labelled claims:** E5 cosine put supported claims at 0.76–0.93 and off-topic citations at 0.74–0.75 (0.014 gap), and hallucinations at 0.80–0.85, so it is unusable. Cross-encoder logits: supported +1.45 to +10.9, off-topic −4.7 to −8.3, hallucinations −2.7 / −0.6 / +3.2. Threshold at logit 0 → 8/8 supported pass, 3/3 off-topic flagged, 2/3 hallucinations flagged.
- **Latency per query (live API):** retrieve 14–48 ms, rerank 660–690 ms (dominant), grounding ~40 ms, rewrite = one extra LLM call. Total ~0.75 s with rerank vs ~50 ms without (excluding the LLM).

Decisions (and why):
- **mMiniLM over bge-reranker-v2-m3:** same accuracy on our queries, ~9× faster on CPU, 1/5 the download. bge-m3 is one env var away (`DOCMIND_RERANK_MODEL`).
- **Reranking on by default:** it fixes the cross-lingual misses that change the answer, not just the ranking. In the live run, `rerank=false` made the LLM answer the Sundarbans question from the language-movement passage.
- **Rewriting off by default:** it costs an LLM call per query and its benefit is unmeasured (it can't be measured without an API key). The reranker already fixes the known cross-lingual misses. Phase 3's ablation decides.
- **Service owns the rerank step**, not the retriever, so each stage is timed separately and Phase 3 can ablate retrieval and reranking independently.
- **Cross-encoder logits, not E5 cosine, for grounding support** (calibration above). `CrossEncoderReranker` forces an identity activation so scores are always logits, whichever model is configured.
- **No-claim answers count as grounded** (coverage 1.0): a refusal asserts nothing to verify.
- **Explicit `charset=utf-8` on JSON responses.** Windows PowerShell 5.1 garbled Bangla otherwise; found in the end-to-end run.

### 2026-12-08: Phase 0 + Phase 1
Done:
- Scaffold: uv + pyproject (CPU-only torch index), ruff/mypy/pytest config, Dockerfile, docker-compose (API + Qdrant), CI (lint, mypy, tests, docker build), Makefile, .env.example.
- Ingestion (PDF per page via pypdf, TXT, MD), recursive chunking (800 chars, 120 overlap, danda-aware), E5 embeddings, BM25, numpy/Qdrant vector stores, RRF hybrid retriever, OpenAI-compatible LLM client with extractive fallback, `DocMindService` with on-disk persistence, FastAPI `/health`, `/ingest`, `/query`.
- Sample corpus: 7 docs in `data/sample/`.
- Verified end to end with the real model: `scripts/ingest_sample.py` and a live uvicorn server (index reloaded on restart; hybrid query takes about 18 ms on CPU after warm-up).

Decisions (and why):
- **numpy exact search instead of FAISS** for the local fallback. It is mathematically the same as FAISS `IndexFlatIP` on normalized vectors, it needs no extra binary dependency, and the corpus is small. Qdrant is the scalable backend (docker-compose).
- **Content-hash `doc_id`**, so re-ingesting the same file is a no-op.
- **RRF (k=60), candidate pool = 4×top_k per retriever.** No score calibration is needed between BM25 and cosine scores.
- **En/Bn stopwords in BM25 only.** Without them, an English question about a Bangla doc matched English docs on "when/did/the", and RRF let that noise outvote a correct dense rank 1. Found in the smoke test; there is a regression test.
- **One OpenAI-compatible client** covers Groq, OpenAI and Gemini (Gemini's OpenAI-compatible endpoint). With no key, the extractive fallback quotes the top passage, so the API always works.
- **Citations** return every retrieved passage with a `cited` flag parsed from `[n]` markers.
- **Sample corpus is original text written for this repo** (factual summaries, no licensing risk) instead of scraped pages. The PDF is generated by `scripts/make_sample_pdf.py` to avoid a reportlab dependency.
- **Tests use `HashingEmbedder` + `FakeLLM` + `FakeReranker`** (fast, offline). Real-model tests are marked `slow`; CI runs `-m "not slow"`.

## Environment notes
- `uv` is not on PATH: run it as `py -3.13 -m uv ...` (installed with `py -3.13 -m pip install --user uv`; Python 3.11.18 via `uv python install 3.11`).
- `python` on PATH is an MSYS2 interpreter, so use `py -3.13`, `uv run` or `.venv\Scripts\python.exe`.
- Docker is not installed locally. The Dockerfile **builds in CI**, but the image has never been run, and `docker compose` with a live Qdrant is unverified. The Qdrant backend is tested with qdrant-client's in-process `:memory:` mode.
- `gh` CLI not installed; check CI on the Actions page or via the README badge (the unauthenticated GitHub API was rate-limited from this IP).
- Pushing: Git Credential Manager here also holds a login for another GitHub account (`TMAn1An`). The remote URL is pinned to `https://Omar-Asif@github.com/...` so pushes use the Omar-Asif login.
- On Windows the HF cache warns about symlinks (harmless; set `HF_HUB_DISABLE_SYMLINKS_WARNING=1`).

## Known issues
- **No real LLM provider has been called yet** (no API key). The client is unit-tested with a mock transport and was run end to end against a local stub server. Default model names (`llama-3.1-8b-instant`, `gpt-4o-mini`, `gemini-2.0-flash`) may be retired by the provider; override them with `DOCMIND_LLM_MODEL`.
- **Grounding measures relevance, not entailment.** An on-topic sentence with a wrong detail ("Python 3.0 was released in 2015 by Microsoft" cited to the Python passage) passes. Grounding also checks faithfulness to the *cited* passage, not whether the answer addresses the question. Phase 3's LLM-judge faithfulness and answer-relevance metrics cover both.
- **Reranking costs ~0.7 s per query on CPU** for 20 candidates at max_length 512. Options if it matters: fewer candidates, shorter max_length, ONNX backend (`CrossEncoder(backend="onnx")`), or GPU.
- The first query after a cold start downloads/loads two models (~0.5 GB; ~50 s on first download). Use `--build-arg PRELOAD_MODEL=1` to bake them into the Docker image.
- Query rewriting's benefit is unmeasured (Phase 3).
- BM25 index is rebuilt on every ingest (O(N)); fine for small corpora.
- PDF text keeps the PDF's own line breaks (the chunker handles them, but citations' snippets show them).
