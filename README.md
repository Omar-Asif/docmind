# DocMind

![CI](https://github.com/Omar-Asif/docmind/actions/workflows/ci.yml/badge.svg)

A bilingual (**Bangla + English**) document Q&A assistant. Upload PDFs, text or Markdown, then ask questions in either language. Answers cite their sources, and an English question can find a Bangla passage and vice versa.

- **Hybrid retrieval:** multilingual dense embeddings (`multilingual-e5-small`) plus BM25, fused with Reciprocal Rank Fusion.
- **Cross-encoder reranking** of the top-20 candidates. On the sample queries it raised top-1 accuracy from 7/10 to 10/10, fixing every cross-lingual miss.
- **Optional LLM query rewriting** into English and Bangla search queries.
- **Grounding check:** every sentence of a generated answer is flagged if it is uncited, cites a passage that doesn't exist, or cites a passage that doesn't support it.
- **Tool-using chat agent** with conversation memory. It searches your documents first, falls back to Wikipedia, and does arithmetic with a safe calculator. Every tool result gets a citation number.

**Status:** Phases 0–4 of 6 are complete: core RAG, API, retrieval quality, evaluation harness, and the agent with memory. The LLM-judged answer-quality numbers are pending a paid or higher-quota LLM key; Gemini's free tier allows 20 requests a day per model. See [docs/ROADMAP.md](docs/ROADMAP.md) and [docs/PROGRESS.md](docs/PROGRESS.md).

## Results

The eval uses a 53-question bilingual golden set (23 cross-lingual questions) over a corpus with hard-negative distractors. A retrieved chunk counts as a hit only if it contains the answer's evidence span. Full tables and analysis are in [docs/RESULTS.md](docs/RESULTS.md).

| Retrieval | hit@1 | cross-lingual hit@1 | MRR@10 |
|---|---|---|---|
| BM25 | 50.9% | 0.0% | 0.542 |
| Dense (multilingual-e5-small) | 83.0% | 69.6% | 0.874 |
| Hybrid (RRF) | 60.4% | 21.7% | 0.713 |
| **Hybrid + cross-encoder rerank** (default) | **96.2%** | **95.7%** | **0.981** |

What the numbers show:
- Reranking is the single biggest gain.
- Plain RRF hybrid is *worse* than dense alone on cross-lingual questions, because BM25 contributes noise there with equal weight in the fusion.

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

### Chat agent (needs an LLM key)

```bash
curl -H "Content-Type: application/json" localhost:8000/chat -d '{"message": "When did the Padma Bridge open?"}'
# -> {"session_id": "…", "answer": "The Padma Bridge was opened on June 25, 2022 [1].", "sources": [...], "steps": [...], ...}
curl -H "Content-Type: application/json" localhost:8000/chat \
     -d '{"message": "How long is it, in miles?", "session_id": "<session_id from above>"}'
# -> "The Padma Bridge is 6.15 kilometers long, which is approximately 3.82 miles [1][5]."  (doc_search + calculator)
```

Each response includes:
- `sources[]`: the cited documents, Wikipedia pages and calculator results
- `steps[]`: every tool call with its arguments, outcome and latency
- `grounding`
- token `usage`

`GET /chat/{session_id}` returns the conversation and `DELETE /chat/{session_id}` clears it. `uv run python scripts/chat_demo.py` runs a scripted 4-turn conversation.

### Docker (API + Qdrant)

```bash
docker compose up --build
```

## Development

```bash
uv run ruff check . && uv run mypy && uv run pytest -m "not slow"   # what CI runs
uv run pytest                                                        # + real-model tests
uv run python scripts/run_eval.py --no-llm                           # retrieval ablation
uv run python scripts/run_eval.py                                    # + LLM judge (needs a key)
```

## Stack

FastAPI · Pydantic · sentence-transformers (E5 embeddings, mMiniLM cross-encoder) · rank_bm25 · Qdrant / numpy · OpenAI-compatible LLMs (Groq, OpenAI, Gemini, Ollama) · pytest · ruff · mypy · Docker · GitHub Actions
