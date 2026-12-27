# Progress

## Current status
- **Phase:** 0-6 complete except the public deployment. Merged to `main` (pull request #1) and running locally on Windows with a Gemini key.
- **Next step:** deploy with `docs/DEPLOY.md`, run `scripts/smoke_test.py` on the public URL and add the link to the README.
- **After that:** see "Ideas after 1.0" in ROADMAP. An agent evaluation is the most valuable one.
- **Remote:** https://github.com/Omar-Asif/docmind (`origin`, branch `main`).

## Log

### 2026-12-28: First real use with Gemini, two grounding bugs
- **Bangla letters with two encodings.** য়, ড় and ঢ় exist as one character or as base letter + nukta. They look the same but do not compare equal. Gemini wrote its "nothing found" sentence in the form the refusal pattern lacked, so a correct refusal was flagged. `textutils.normalize` (NFC) now runs in `tokenize` and the grounding check. All sample and golden texts use one form, which is why no test caught it.
- **Search was not measurably affected:** with the 20 Bangla golden questions typed in the other form, hybrid + rerank still finds 19 of 20 first. BM25 now matches both forms anyway.
- **"No information in your documents, but X is Y [7]" was not checked at all.** The whole sentence was skipped as a refusal. Now only the refusing clause is dropped.
- Full evaluation rerun with cached LLM replies: every number identical, so RESULTS.md stands.
- `docs/DEPLOY.md`: added the missing `roles/run.builder` grant.

### 2026-12-25: Phase 3 unblocked, Phases 5 and 6
Done:
- **LLM-judged eval on local models.** New `ollama` provider (no key, no quota). Generator `gemma4:e2b`, judge `gemma4:e4b`; a full run takes about 45 minutes on 2 CPU cores. The runner generates all answers before judging, so a one-model server swaps once. Results and caveats in RESULTS.md.
- **Telemetry** (`telemetry.py`, `api/middleware.py`): nested ContextVar meters, cost from a dated price list, `X-Request-ID`, optional JSONL log without user text, `GET /stats` with p50/p95.
- **API:** `GET /documents`, `DELETE /documents/{id}`, `POST /chat/stream` (SSE), read-only mode, rate limit, start-up corpus. Citations carry the whole passage.
- **Web UI** (`web/`): Next.js static export served by FastAPI. Browser tests in `tests/test_ui_e2e.py`.
- **Container:** UI + API + models in one image, non-root, health check, `PORT`. CI runs it alone (offline) and with Qdrant across a restart.
- **Docs:** README, ARCHITECTURE, DEPLOY, demo GIF, coverage badge.

Bugs found by running things for real:
- **Default models were gone.** Groq shut down `llama-3.1-8b-instant` on 2026-08-16, OpenAI retires `gpt-4o-mini` on 2027-01-14, and Gemini 2.5 is limited to past users. New defaults: `openai/gpt-oss-20b`, `gpt-6-luna` (needs `reasoning_effort=none` for tool calls), `gemini-3.5-flash-lite`.
- **26% of answers were in the wrong language** (eval). Fixed by naming the language in both prompts: 73.6% to 98.1%.
- **An index could be lost silently** (first test against real Qdrant servers). If the local folder disappeared while Qdrant kept its vectors, every restart started empty. Chunks now live in the Qdrant payload. The numpy store re-embeds on a mismatch.
- **Searches could crash while documents changed**, because ids and matrix were swapped separately. Each index is now replaced in one assignment.
- **Unreadable PDFs returned 500**; now 422 with the reason.
- **The UI crashed after the first question** in current Chrome: `scrollIntoView()` returns a promise, and React called it as an effect cleanup. Types and unit tests missed it, hence the browser tests.
- **The agent returned a blank answer as a success** (`gemma4:e4b` after a tool call). It is asked once more, then the request fails clearly.
- **The new concurrency test hung CI** (minutes instead of seconds): threads searching in a busy loop starved the writer of the GIL. They now pause, and a 10 us switch interval keeps the test sharp: with the race put back it fails 10 times out of 10.
- **A refusal that offered a Wikipedia search was flagged** as two unsupported claims.

Decisions (and why):
- **Next.js static export instead of Streamlit.** Clickable citations beside the chat are the point of the UI, and static files keep it to one container and one origin. The cost is a Node build step.
- **Local models for the eval.** Free, unlimited and reproducible by anyone. The price is a weaker judge, so it was tested on labelled answers first, and all 53 answers were read.
- **Query rewriting stays off.** No gain with reranking on; it costs one LLM call per question.
- **`gemma4:e2b` as the ollama default,** since it was fastest and correct in the comparison. For the agent, `gemma4:e4b` did better in two 4-turn live runs: `e2b` used the wrong unit factor for miles, and the grounding check flagged it. Too few turns to call it a measurement.
- **Cloud Run as the suggested host.** The app needs about 1.9 GB. Hugging Face now charges for Docker Spaces, and Render's free tier has 512 MB.
- **`/stats` as JSON, not Prometheus.** One process and one reader; easy to swap later.

### 2026-12-09: Phase 4 (agent + memory), and the Gemini eval attempt
Done:
- **Native tool calling** in the LLM client: `chat(messages, tools)` (OpenAI `tools` format) returns content, parsed tool calls, usage and the raw assistant message. The raw message is echoed back verbatim so provider fields (e.g. Gemini thought signatures) survive.
- **Agent** (`src/docmind/agent/`) with three tools:
  - `doc_search` (hybrid + rerank).
  - `web_search` (Wikipedia API, bn or en edition chosen by the query's language).
  - `calculator` (safe AST evaluation; Bangla digits, ×, ÷, ^).

  All tool results share one `[n]` citation space. A step budget (4 rounds) ends in a forced no-tools final answer. Tool errors are returned to the model; LLM errors propagate (HTTP 502).
- **Docs-first policy:** `web_search` is only offered after `doc_search` succeeded in the turn, and refused if called earlier.
- **Grounding for agent answers:** the cross-encoder check runs over all cited sources. Claims citing calculator results are verified by matching the stated number (`agent/numeric.py`).
- **Memory:** per-session window of the last 6 Q&A turns, LRU-bounded at 1000 sessions, with old `[n]` markers stripped. Follow-up resolution comes from the agent writing standalone `doc_search` queries.
- **API:** `POST /chat` (`session_id` optional), `GET /chat/{id}`, `DELETE /chat/{id}`; 503 without an LLM; `/health` shows the agent model. `scripts/chat_demo.py` runs a scripted 4-turn conversation.
- Tests: `ScriptedChatLLM` replays assistant turns and records requests, covering tool routing, the verbatim echo, error recovery, the step limit, gating, memory, numeric checks and the endpoints.

Live run (`chat_demo.py`, `gemini-3.5-flash-lite`, after the fixes below):
1. "When did the Padma Bridge open?": doc_search found the *Bangla* article, giving "25 June 2022 [1]". Grounded.
2. "How long is it, in miles?": memory resolved "it"; doc_search + calculator gave "6.15 km ≈ 3.82 miles [1][5]". Grounded.
3. A Bangla question about Tagore's Nobel year and how long ago: a correct Bangla answer (১৯১৩, ১১৩ বছর) using doc_search + calculator.
4. "What is the capital of Japan?": the model tried web_search first and was refused; it then called doc_search, then web_search, giving "Tokyo [5]".

Turns took 5–22 s: 2–4 LLM calls each, Gemini 503 retries, and ~1 s of reranking per doc_search.

Bugs found live (the first run used `gemini-3.1-flash-lite`, before the fixes):
- **The agent never searched the documents.** It answered from Wikipedia (4 searches) and said the Padma opening date was unknown, although the docs have it. Fixed structurally with docs-first gating; a prompt rule alone was not enough.
- **Correct arithmetic was flagged as unsupported.** The cross-encoder scores relevance and a bare equation looks irrelevant. Fixed with numeric verification.

Gemini eval attempt (Phase 3 LLM rows), with what it revealed:
- `gemini-2.0-flash` is retired. The new Gemini default is `gemini-2.5-flash-lite`, picked after a live check: correct Bangla answer in 1.4 s. `gemini-2.5-pro` is unavailable to new users; `gemini-3.5-flash` intermittently returns 503.
- **The free tier is 20 requests/day per model.** The run died after ~20 calls. Two harness bugs surfaced:
  - (1) The serving rewriter swallows LLM errors, so 90 rate-limited rewrite calls silently turned the "+ rewrite" rows into plain retrieval rows. Evals now use a strict rewriter that aborts, and the cache resumes the run.
  - (2) The client retried a 16-hour quota wait with 2/4/8 s backoff and truncated the error before the quota details. It now honours Google's `retryDelay` up to 60 s, otherwise fails fast with the quota id and limit in the message.
- RESULTS.md was not overwritten (the run aborted before writing), so the committed retrieval results stand.

Decisions (and why):
- **Native function calling over JSON-in-text (ReAct-style).** It's more robust, and it's supported by all three providers. Echoing the raw assistant message avoids provider-specific breakage.
- **Wikipedia as `web_search`.** It's keyless, policy-friendly (descriptive User-Agent, no user data) and bilingual; it's the simplest working fallback for "web search". Its search is weak on full-sentence questions (noisy pages), which the docs-first policy and citations contain.
- **Structural gating over prompt-only rules.** The live run showed the prompt rule alone was ignored.
- **A memory window of Q&A text only.** Keeping tool traces would have cost tokens, and old citation numbers would have collided with new ones.
- **`/chat` returns 503 without an LLM.** There is no meaningful extractive agent; `/query` still works without a key.

### 2026-12-09: Phase 3 (evaluation harness)
Done:
- **Golden set** `data/eval/golden.jsonl`: 53 questions (33 en / 20 bn, 23 cross-lingual) over all 7 sample docs. Each item has the source document, an exact **evidence span** and a reference answer in the question's language. The 10 regression queries are tagged `smoke`. `tests/test_golden.py` validates every item against the real chunking: span inside a chunk, language labels, cross-lingual flag.
- **Hard-negative distractors** `data/eval/distractors/` (eval-only, 10 docs: Jamuna bridge, Liberation War, Nazrul, Dhaka, Java, classic IR, word embeddings, Bengal tiger, mangroves, RNN attention). They are topically close to golden answers but a test guarantees none contains an evidence span. Eval corpus: 17 docs / 28 chunks.
- **Metrics** (`eval/metrics.py`, `eval/retrieval.py`): chunk-level relevance (expected source + evidence span inside the chunk); hit@1/3/5 and MRR@10, overall and by en / bn / same-language / cross-lingual.
- **Ablation configs:** BM25, Dense, Hybrid, Dense + rerank, Hybrid + rerank, plus three rewrite variants (need an LLM). `DocMindService.search()` was split out of `query()` so retrieval is scored without generating answers.
- **LLM judge** (`eval/judge.py`, fixed prompts, temperature 0):
  - Claim-level **faithfulness**.
  - 1–5 **answer relevance** and **correctness** against the reference answer.
  - Two checks without an LLM: **same-language** rate, and **grounding/judge agreement** between the Phase 2 cross-encoder check and the judge.
  - Judge parse failures are recorded per item, not fatal.
- **Runner** `scripts/run_eval.py` writes `docs/RESULTS.md` (tables regenerated; a hand-written Findings block is preserved) and `data/eval/results.json`. LLM calls go through an on-disk cache (`data/eval/llm_cache.jsonl`, git-ignored) and one shared throttle, so free-tier runs resume after quota errors.
- **LLM client:** retries 429 / 5xx / network errors (Retry-After, else exponential backoff; `DOCMIND_LLM_MAX_RETRIES`). `build_llm(temperature=...)` for the judge.
- **CI `eval-smoke` job:** 10 smoke questions through the real E5 + cross-encoder (HF cache), gates `Hybrid + rerank` hit@1 ≥ 0.9 and `Dense (E5)` ≥ 0.8, report in the job summary. About 40 s locally.

Results (retrieval, full set; details and analysis in `docs/RESULTS.md`):

| Config | hit@1 | cross-lingual hit@1 | MRR@10 |
|---|---|---|---|
| BM25 | 50.9% | 0.0% | 0.542 |
| Dense (E5) | 83.0% | 69.6% | 0.874 |
| Hybrid (RRF) | 60.4% | 21.7% | 0.713 |
| Dense + rerank | 96.2% | 95.7% | 0.981 |
| Hybrid + rerank | 96.2% | 95.7% | 0.981 |

Decisions (and why):
- **Chunk-level relevance with evidence spans**, not document-level. A document-level hit can still hand the LLM a chunk without the answer.
- **Distractors added after the first run.** With 15 chunks and a 20-candidate rerank pool, the reranker re-scored the *whole corpus*, so the first run (rerank 100%) could not separate first-stage retrievers. Distractors stay eval-only so the demo corpus and its tests stay simple.
- **Added Dense + rerank** to test whether hybrid still matters once reranking runs. It ties exactly at this scale.
- **Defaults kept** (hybrid + rerank): it is tied for best. Without reranking, `dense` is clearly better than `hybrid`; that is recorded as a finding instead of changing defaults mid-phase.
- **Generation is judged for the shipped default only**; `--gen-rewrite` adds the rewrite pipeline. This keeps a full run within a free daily quota (~160 calls without it, ~270 with it).
- **Judge = generator model by default** (`--judge-model` to change). Self-preference bias is a known limitation; a stronger or different judge is one flag away.

Bugs found:
- An unfilled `DOCMIND_LLM_API_KEY=` line produced an illegal `Bearer ` header instead of the extractive fallback. Fixed: an empty key now means no LLM.
- The first eval design was saturated (see Distractors above).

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
- Docker is not installed on the Windows machine. CI builds and *runs* the image on every pull request: alone and offline (1.1 GiB when idle; about 1.9 GB after some use), and with Qdrant across a restart. The Qdrant backend was also tested against real 1.12, 1.17 and 1.20 servers.
- `gh` CLI not installed; check CI on the Actions page or via the README badge (the unauthenticated GitHub API was rate-limited from this IP).
- Pushing: Git Credential Manager here also holds a login for another GitHub account (`TMAn1An`). The remote URL is pinned to `https://Omar-Asif@github.com/...` so pushes use the Omar-Asif login.
- On Windows the HF cache warns about symlinks (harmless; set `HF_HUB_DISABLE_SYMLINKS_WARNING=1`).

## Known issues
- **The Gemini key was pasted into a chat transcript.** It lives only in the git-ignored `.env`, but rotate it in Google AI Studio when convenient.
- **Agent memory is in-process.** It is lost on restart and not shared between multiple API workers; Redis or SQLite would be the next step. The agent itself has no quantitative eval yet (a small scripted multi-turn scenario set would be the natural addition).
- **Agent latency is 5–20 s per turn** on the Gemini free tier (2–4 LLM calls, provider 503 retries, ~1 s reranking per doc_search on CPU).
- Models can still try `web_search` before `doc_search`. The guard refuses it, which costs one extra LLM round.
- **The eval corpus is small** (17 docs / 28 chunks): absolute scores are optimistic and one question is 1.9 points. Compare configs, not absolutes. Growing it (more docs, more questions, unanswerable questions) is a natural next step.
- Only Gemini and Ollama have been called live. Groq and OpenAI are covered by mock-transport tests only, so try one request before relying on them. Default models get retired; override them with `DOCMIND_LLM_MODEL`.
- The judge shares a model family with the generator and missed two mistranslated details (RESULTS.md, finding 8).
- `/stats`, the rate limit and chat sessions are per process.
- **Grounding measures relevance, not entailment.** An on-topic sentence with a wrong detail ("Python 3.0 was released in 2015 by Microsoft" cited to the Python passage) passes. Grounding also checks faithfulness to the *cited* passage, not whether the answer addresses the question. Phase 3's LLM-judge faithfulness and answer-relevance metrics cover both.
- **Reranking costs ~0.7–0.9 s per query on CPU** for 20 candidates at max_length 512 (0.9 s median in the Phase 3 eval). Options if it matters: fewer candidates, shorter max_length, ONNX backend (`CrossEncoder(backend="onnx")`), or GPU.
- The first query after a cold start downloads/loads two models (~0.5 GB; ~50 s on first download). The Docker image already contains them.
- BM25 index is rebuilt on every ingest (O(N)); fine for small corpora.
- PDF text keeps the PDF's own line breaks (the chunker handles them, but citations' snippets show them).
