# DocMind

![CI](https://github.com/Omar-Asif/docmind/actions/workflows/ci.yml/badge.svg)
![Coverage](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/Omar-Asif/docmind/badges/coverage-badge.json)

Ask questions about your documents in **Bangla or English**, and check every answer against the passage it came from. An English question can find a Bangla document, and the other way round.

![DocMind answering an English question from a Bangla document and opening the cited passage](docs/demo.gif)

_A real session with `gemma4:e4b` running locally on 2 CPU cores. Waiting time is shortened: the two answers took 12 s and 29 s._

## What it does

- **Finds the right passage across languages.** Multilingual embeddings and BM25 feed a cross-encoder reranker.
- **Cites and checks itself.** Each sentence carries a numbered source. Sentences the source does not seem to support are flagged for you to check.
- **Uses tools when it needs them.** The chat agent searches your documents first, then Wikipedia, and does arithmetic with a real calculator. It remembers the conversation.
- **Shows what an answer cost.** Time, tokens and estimated price for each answer, with p50/p95 totals at `/stats`.
- **Runs without any API key.** Use a local model through Ollama, or no model at all: it then quotes the best passage.

## Results

Measured on 53 bilingual questions, 23 of them asked in one language about a document in the other, with ten look-alike documents added as traps. A hit counts only if the retrieved passage contains the answer.

| Retrieval | Right passage first | ...when languages differ | MRR@10 | Time per query (CPU) |
|---|---|---|---|---|
| BM25 | 50.9% | 0.0% | 0.542 | under 1 ms |
| Dense (multilingual E5) | 83.0% | 69.6% | 0.874 | 16 ms |
| Hybrid (rank fusion) | 60.4% | 21.7% | 0.713 | 13 ms |
| **Hybrid + cross-encoder** (default) | **96.2%** | **95.7%** | **0.981** | about 1 s |

What the measurements changed:

- **Hybrid search alone was worse than dense search.** BM25 cannot match across scripts, but rank fusion trusted it equally. Reranking repairs it.
- **LLM query rewriting is off by default.** It helped weak setups (BM25 +9.5 points) and added nothing once reranking was on.
- **A prompt bug showed up only in the evaluation.** 26% of answers came back in the wrong language. Naming the language in the prompt raised same-language answers from 73.6% to 98.1%.
- **The automatic judge is too kind.** It scored correctness at 100%. Reading all 53 answers found two with a mistranslated detail.

All tables, the judge's own test and the caveats are in [docs/RESULTS.md](docs/RESULTS.md).

## Quickstart

```bash
uv sync                                       # Python 3.11, CPU-only PyTorch
(cd web && npm ci && npm run build)           # the UI; skip it to use only the API
DOCMIND_PRELOAD_DIR=data/sample uv run uvicorn docmind.api.app:app --port 8000
```

Open http://localhost:8000. This already works in extractive mode, with seven sample documents loaded. To get written answers and chat, connect a model by copying `.env.example` to `.env`:

| Provider | Settings |
|---|---|
| Ollama, local and free | `DOCMIND_LLM_PROVIDER=ollama`, `DOCMIND_LLM_REASONING_EFFORT=none`, after `ollama pull gemma4:e2b`. For the chat agent, `DOCMIND_LLM_MODEL=gemma4:e4b` is slower and more reliable |
| Groq, OpenAI or Gemini | `DOCMIND_LLM_PROVIDER=groq` (or `openai`, `gemini`) and `DOCMIND_LLM_API_KEY` |
| Any OpenAI-compatible server | also set `DOCMIND_LLM_BASE_URL` and `DOCMIND_LLM_MODEL` |

With Docker, `docker compose up --build` starts the same app with Qdrant as the vector store. For a public link, see [docs/DEPLOY.md](docs/DEPLOY.md).

## How it works

```mermaid
flowchart LR
    Q["Question<br/>bn or en"] --> D["Dense search<br/>E5 embeddings"]
    Q --> B["BM25<br/>Bangla-aware"]
    D --> F["Rank fusion<br/>20 candidates"]
    B --> F
    F --> X["Cross-encoder<br/>rerank"]
    X --> G["LLM or agent<br/>answer with [n]"]
    G --> C["Grounding check<br/>per sentence"]
    C --> U["Answer, sources,<br/>flags, cost"]
```

[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) has the full diagrams, each design decision with its evidence, and the limits.

## API

| Endpoint | Purpose |
|---|---|
| `POST /ingest` | Add PDF, `.txt` or `.md` files |
| `GET /documents`, `DELETE /documents/{id}` | List and remove documents |
| `POST /query` | One question, one answer. `mode` (`dense`, `bm25`, `hybrid`), `rerank` and `rewrite` can be set per request |
| `POST /chat`, `POST /chat/stream` | Agent with memory; the stream reports tool use as server-sent events |
| `GET /chat/{id}`, `DELETE /chat/{id}` | Read or clear a conversation |
| `GET /stats`, `GET /health` | Latency, tokens and cost per route; status |

```bash
curl -F "files=@data/sample/en_sundarbans.md" localhost:8000/ingest
curl -H "Content-Type: application/json" localhost:8000/query \
     -d '{"question": "সুন্দরবনের কত অংশ বাংলাদেশে?", "top_k": 3}'
```

Interactive documentation is at `/docs`.

## Development

```bash
make check       # lint, types, fast tests: no network, no models, no keys
make test-all    # plus tests with the real models
make test-e2e    # the built UI in a real browser (first: uv run --group e2e playwright install chromium)
uv run python scripts/run_eval.py --no-llm             # retrieval ablation, about a minute
python3 scripts/smoke_test.py http://localhost:8000    # check any running deployment
```

CI runs the checks, an evaluation gate on real models (it fails if retrieval gets worse), the browser tests, and the container both alone and with Qdrant.

## Limits

- The evaluation is small: 53 questions over 28 passages. Use it to compare configurations, not as a general accuracy figure.
- Answer quality was graded by a small local model, not by people.
- Everyone who can reach the server shares one set of documents. There are no accounts.
- Scanned PDFs are not read, because there is no OCR.
- Conversations are kept in memory and end when the server restarts.

## Stack

Python, FastAPI, Pydantic, sentence-transformers, rank_bm25, Qdrant or numpy, Next.js, TypeScript, pytest, Playwright, mypy (strict), ruff, Docker, GitHub Actions.
