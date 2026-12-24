// Mirrors the Pydantic response models in src/docmind (service.py, agent/, grounding.py).

export type Health = {
  documents: number;
  chunks: number;
  generator: string;
  agent: string;
  read_only: boolean;
};

export type DocumentInfo = {
  doc_id: string;
  source: string;
  chunks: number;
  pages: number;
  langs: string[];
};

export type IngestResult = { doc_id: string; source: string; chunks: number; skipped: boolean };

export type Usage = { llm_calls: number; total_tokens: number; cost_usd: number | null };

export type Claim = {
  text: string;
  citations: number[];
  issue: "ok" | "uncited" | "invalid_citation" | "weak_support";
};

export type Grounding = { grounded: boolean; flagged: number; claims: Claim[] };

export type Step = {
  tool: string;
  arguments: Record<string, unknown>;
  ok: boolean;
  latency_ms: number;
};

export type Source = {
  marker: number;
  kind: "doc" | "web" | "calc";
  title: string;
  ref: string;
  page: number | null;
  text: string;
};

export type ChatResult = {
  session_id: string;
  answer: string;
  sources: Source[];
  steps: Step[];
  grounding: Grounding | null;
  usage: Usage;
  latency_ms: number;
};

export type QueryResult = {
  answer: string;
  citations: { marker: number; chunk_id: string; source: string; page: number; text: string }[];
  generator: string;
  grounding: Grounding | null;
  usage: Usage;
  latency_ms: number;
};

/** One answered question, whichever endpoint produced it. */
export type Answer = {
  text: string;
  sources: Source[];
  steps: Step[];
  grounding: Grounding | null;
  usage: Usage;
  latencyMs: number;
  quoted: boolean; // extractive mode: the text is a passage, not a generated answer
};

export type ToolStart = { tool: string; arguments: Record<string, unknown> };
