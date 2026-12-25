# Architecture

How DocMind works, why it is built this way, and where it stops working. Numbers come from [RESULTS.md](RESULTS.md); the dated record is in [PROGRESS.md](PROGRESS.md).

## The system

```mermaid
flowchart LR
    UI["Web UI<br/>Next.js static export"] -->|"same origin, JSON + SSE"| MW

    subgraph API["FastAPI process"]
        MW["Telemetry middleware<br/>request id, rate limit, log"] --> R["Routes"]
        R --> S["DocMindService<br/>ingest, search, query"]
        R --> C["ChatService<br/>agent + memory"]
        C --> S
    end

    S --> E["E5 embedder"]
    S --> X["Cross-encoder<br/>rerank + grounding"]
    S --> V[("numpy file<br/>or Qdrant")]
    S --> L
    C --> L["Any OpenAI-compatible LLM<br/>Groq, OpenAI, Gemini, Ollama"]
    C --> W["Wikipedia API"]
```

## One question through `/query`

```mermaid
flowchart LR
    Q["Question<br/>bn or en"] --> D["Dense<br/>E5, cosine"]
    Q --> B["BM25<br/>Bangla-aware tokens"]
    D --> F["RRF fusion<br/>20 candidates"]
    B --> F
    F --> X["Cross-encoder<br/>top 5"]
    X --> G["LLM answer<br/>with [n] citations"]
    G --> C["Grounding check<br/>per sentence"]
```

Every stage can be switched off per request and is timed separately. That is what makes the ablation in RESULTS.md possible.

## One turn through the agent

```mermaid
sequenceDiagram
    participant U as User
    participant A as Agent
    participant L as LLM
    participant T as Tools
    U->>A: "How long is it, in miles?"
    A->>L: history + question, tools: doc_search, calculator
    L-->>A: call doc_search("Padma Bridge length")
    A->>T: hybrid search + rerank
    T-->>A: passages [1] to [4]
    A->>L: results, web_search now also offered
    L-->>A: call calculator("6.15 * 0.621371")
    A->>T: safe AST evaluation
    T-->>A: [5] 3.82
    A->>L: results
    L-->>A: "6.15 km, about 3.82 miles [1][5]"
    A->>A: grounding check, save turn
    A-->>U: answer, sources, steps, cost
```

The UI gets `tool_start` and `tool_end` events while this runs, so a slow turn shows what it is doing.

## Decisions

Each one lists what was rejected and the evidence.

**Rerank with a cross-encoder, on by default.** It moves hit@1 from 60.4% (hybrid) or 83.0% (dense) to 96.2%, and cross-lingual hit@1 from 21.7% to 95.7%. It costs about 0.9 s per query on CPU. `bge-reranker-v2-m3` had the same accuracy on the selection queries and was about 9 times slower, so the smaller model won.

**Fuse with Reciprocal Rank Fusion, and know where it hurts.** RRF needs no score calibration between BM25 and cosine similarity. Without reranking, though, hybrid is *worse* than dense alone on cross-lingual questions: BM25 cannot match across scripts, but RRF gives its ranking equal weight. After reranking, both tie.

**Judge relevance by chunk, not by document.** A hit needs the evidence sentence inside the retrieved chunk. Document-level scoring would reward passages the LLM cannot answer from. The first version of the eval also scored a perfect 100%, because the reranker saw the whole corpus; ten hard-negative documents fixed that.

**Enforce "documents first" in code, not in the prompt.** In the first live run the agent answered from Wikipedia and claimed the documents had no answer. Now `web_search` is not offered until `doc_search` has succeeded in that turn.

**State the answer language explicitly.** Told to "answer in the language of the question", a small model copied the language of the passages. The code already knows the question's language, so the prompt now names it. Before and after are in RESULTS.md.

**Check grounding with the cross-encoder.** It is already loaded, costs about 40 ms and separated supported from off-topic claims where embedding similarity could not. It measures relevance, not entailment: a wrong detail in an on-topic sentence can pass. Unsupported statements are flagged for the reader, not silently removed.

**Meter tokens with a ContextVar.** Clients report each completion; whoever wants a total opens a meter around the work. `generate()` keeps its simple `-> str` signature and concurrent requests stay separate. An unknown price gives "unknown", never zero.

**Log sizes, never content.** The request log has timings, tokens, cost and the grounding result. It never has questions, answers or file names.

**Ship the UI as static files from the API.** One container, one origin, no CORS and no Node process in production. Model output is parsed into data and rendered as React elements, never as HTML, so a document cannot inject markup into the page.

**Keep the chunks in Qdrant.** They used to be in a local file beside it. Losing that file while Qdrant kept its vectors made every later restart come up empty. One store, one source of truth.

**Swap indexes, don't edit them.** Searches run on other threads while documents change. Each index is one immutable value replaced in a single assignment, so a search sees the old index or the new one, never half of each. Writers share a lock.

**Swappable parts are Protocols.** Embedder, vector store, reranker and LLM client are small interfaces with offline fakes. The fast test suite therefore runs in seconds with no network, models or keys.

## Limits

- **Small evaluation.** 53 questions over 28 chunks. One question is 1.9 points. Compare configurations; do not quote the absolute scores as general accuracy.
- **The judge is a small local model** from the same family as the generator. See the caveats in RESULTS.md.
- **One process.** Conversations, rate limits and `/stats` are in memory. BM25 is rebuilt on every change, which is linear in the corpus. Fine for hundreds of documents, not for a million chunks.
- **No accounts.** Everyone who can reach the server shares one document set.
- **No OCR.** A scanned PDF has no text to index, and the UI says so.
- **Uploaded text is untrusted input to the LLM.** A document could contain instructions aimed at the model. The damage is bounded: the tools can only search, read Wikipedia and do arithmetic, and output is never executed or rendered as HTML. A misleading answer is still possible.

## What I would do next at scale

1. Sessions and rate limits in Redis, so the API can run several replicas.
2. BM25 through Qdrant's sparse vectors, replacing the in-process rebuild.
3. The reranker on ONNX or a GPU; it is the slowest local stage.
4. A larger golden set with unanswerable questions, to measure when the system should refuse.
