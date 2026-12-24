import { describe, expect, it } from "vitest";
import {
  citedSources,
  formatCost,
  fromQuery,
  langOf,
  parseAnswer,
  passageParagraphs,
} from "./answer";
import { createSseParser } from "./sse";
import type { QueryResult, Source } from "./types";

const source = (marker: number): Source => ({
  marker,
  kind: "doc",
  title: "a.md",
  ref: `c${marker}`,
  page: 1,
  text: "text",
});

describe("parseAnswer", () => {
  it("turns markers with a source into citations and leaves unknown ones as text", () => {
    const [block] = parseAnswer("Opened in 2022 [1][9].", new Set([1]));
    expect(block?.inlines).toEqual([
      { type: "text", text: "Opened in 2022 " },
      { type: "cite", marker: 1 },
      { type: "text", text: "[9]." },
    ]);
  });

  it("handles bold, lists, headings and blank lines", () => {
    const blocks = parseAnswer("## Facts\n\n- **Length:** 6.15 km [2]\n1. Second", new Set([2]));
    expect(blocks.map((b) => b.type)).toEqual(["paragraph", "item", "item"]);
    expect(blocks[0]?.inlines).toEqual([{ type: "text", text: "Facts" }]);
    expect(blocks[1]?.inlines[0]).toEqual({ type: "strong", text: "Length:" });
  });

  it("does not mistake a sentence that starts with a year for a list item", () => {
    const [block] = parseAnswer("2022 was the year.", new Set());
    expect(block?.type).toBe("paragraph");
  });

  it("keeps HTML in model output as literal text", () => {
    const html = "<img src=x onerror=alert(1)>";
    expect(parseAnswer(html, new Set())[0]?.inlines).toEqual([{ type: "text", text: html }]);
  });
});

describe("createSseParser", () => {
  it("reassembles events split at any position", () => {
    const wire = 'event: tool_start\ndata: {"q": "পদ্মা"}\n\nevent: result\ndata: {"ok": true}\n\n';
    for (let cut = 0; cut <= wire.length; cut++) {
      const parse = createSseParser();
      const events = [...parse(wire.slice(0, cut)), ...parse(wire.slice(cut))];
      expect(events).toEqual([
        { event: "tool_start", data: { q: "পদ্মা" } },
        { event: "result", data: { ok: true } },
      ]);
    }
  });
});

it("lists cited sources only, or all when nothing is cited", () => {
  const sources = [source(1), source(2), source(3)];
  expect(citedSources("x [3] y [1]", sources).map((s) => s.marker)).toEqual([1, 3]);
  expect(citedSources("no markers", sources)).toHaveLength(3);
});

it("splits passages into paragraphs without Markdown heading marks", () => {
  expect(passageParagraphs("# Title\n\nFirst line\nwrapped.\n\n## Part\nSecond. C# is fine.")).toEqual([
    { text: "Title", heading: true },
    { text: "First line\nwrapped.", heading: false },
    { text: "Part", heading: true },
    { text: "Second. C# is fine.", heading: false },
  ]);
});

it("strips the extractive notice, which the UI shows separately", () => {
  const result: QueryResult = {
    answer: "(Extractive mode: no LLM configured.) The passage. [1]",
    citations: [],
    generator: "extractive",
    grounding: null,
    usage: { llm_calls: 0, total_tokens: 0, cost_usd: 0 },
    latency_ms: 1,
  };
  expect(fromQuery(result)).toMatchObject({ text: "The passage. [1]", quoted: true });
});

it("formats cost and detects language", () => {
  expect([formatCost(null), formatCost(0), formatCost(0.00042), formatCost(0.25)]).toEqual([
    "Unknown",
    "Free",
    "$0.00042",
    "$0.250",
  ]);
  expect([langOf("পদ্মা সেতু 2022"), langOf("Padma Bridge"), langOf("2022")]).toEqual([
    "bn",
    "en",
    "en",
  ]);
});
