import type { Answer, ChatResult, Claim, QueryResult, Source } from "./types";

export type Inline =
  | { type: "text"; text: string }
  | { type: "strong"; text: string }
  | { type: "cite"; marker: number };

export type Block = { type: "paragraph" | "item"; inlines: Inline[] };

const TOKEN = /\[(\d+)\]|\*\*(.+?)\*\*/g;
const LIST_ITEM = /^\s*(?:[-*•]|\d{1,2}[.)])\s+/;
const EXTRACTIVE_PREFIX = /^\(Extractive mode: no LLM configured\.\)\s*/;

/**
 * Parse the small Markdown subset models use here (bold, lists, [n] markers) into data that
 * React renders as elements. Model output is never turned into HTML, so it cannot inject any.
 * Markers without a matching source stay plain text instead of becoming dead buttons.
 */
export function parseAnswer(text: string, markers: ReadonlySet<number>): Block[] {
  const blocks: Block[] = [];
  for (const line of text.split("\n")) {
    if (!line.trim()) continue;
    const isItem = LIST_ITEM.test(line);
    const body = line.replace(isItem ? LIST_ITEM : /^#+\s+/, "").trim();
    const inlines: Inline[] = [];
    let last = 0;
    const pushText = (end: number) => {
      if (end > last) inlines.push({ type: "text", text: body.slice(last, end) });
    };
    for (const match of body.matchAll(TOKEN)) {
      const marker = match[1] === undefined ? null : Number(match[1]);
      if (marker !== null && !markers.has(marker)) continue;
      pushText(match.index);
      if (marker !== null) inlines.push({ type: "cite", marker });
      else inlines.push({ type: "strong", text: match[2] ?? "" });
      last = match.index + match[0].length;
    }
    pushText(body.length);
    blocks.push({ type: isItem ? "item" : "paragraph", inlines });
  }
  return blocks;
}

/** Sources the answer cites, in marker order; all of them when it cites none. */
export function citedSources(text: string, sources: Source[]): Source[] {
  const cited = new Set([...text.matchAll(/\[(\d+)\]/g)].map((m) => Number(m[1])));
  const used = sources.filter((s) => cited.has(s.marker));
  return used.length > 0 ? used : sources;
}

/** Split a passage into paragraphs, turning Markdown heading marks into a flag. */
export function passageParagraphs(text: string): { text: string; heading: boolean }[] {
  return text
    .split(/\n\s*\n|\n(?=#)|(?<=^#.*)\n/m)
    .map((p) => p.trim())
    .filter(Boolean)
    .map((p) => ({ text: p.replace(/^#+\s+/, ""), heading: /^#+\s/.test(p) }));
}

export function fromChat(r: ChatResult): Answer {
  const { answer, sources, steps, grounding, usage, latency_ms } = r;
  return { text: answer, sources, steps, grounding, usage, latencyMs: latency_ms, quoted: false };
}

export function fromQuery(r: QueryResult): Answer {
  return {
    text: r.answer.replace(EXTRACTIVE_PREFIX, ""),
    sources: r.citations.map((c) => ({
      marker: c.marker,
      kind: "doc",
      title: c.source,
      ref: c.chunk_id,
      page: c.page,
      text: c.text,
    })),
    steps: [],
    grounding: r.grounding,
    usage: r.usage,
    latencyMs: r.latency_ms,
    quoted: r.generator === "extractive",
  };
}

export function issueText(issue: Claim["issue"]): string {
  switch (issue) {
    case "ok":
      return "Supported by its source";
    case "uncited":
      return "No source given";
    case "invalid_citation":
      return "Cites a source that does not exist";
    case "weak_support":
      return "The cited passage may not support this";
  }
}

export function formatCost(usd: number | null): string {
  if (usd === null) return "Unknown";
  if (usd === 0) return "Free";
  return usd < 0.01 ? `$${usd.toFixed(5)}` : `$${usd.toFixed(3)}`;
}

/** BCP 47 tag for the dominant script, so the browser picks the right font and voice. */
export function langOf(text: string): "bn" | "en" {
  const bangla = text.match(/[\u0980-\u09FF]/g)?.length ?? 0;
  const latin = text.match(/[A-Za-z]/g)?.length ?? 0;
  return bangla > latin ? "bn" : "en";
}
