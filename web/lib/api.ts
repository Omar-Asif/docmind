import { createSseParser } from "./sse";
import type {
  ChatResult,
  DocumentInfo,
  Health,
  IngestResult,
  QueryResult,
  Step,
  ToolStart,
} from "./types";

export const MAX_UPLOAD_BYTES = 20 * 1024 * 1024;

async function check(response: Response): Promise<Response> {
  if (response.ok) return response;
  let detail = `The server answered with status ${response.status}.`;
  try {
    const body: unknown = await response.json();
    if (body && typeof body === "object" && "detail" in body && typeof body.detail === "string") {
      detail = body.detail;
    }
  } catch {
    // not JSON: keep the generic message
  }
  throw new Error(detail);
}

async function json<T>(path: string, init?: RequestInit): Promise<T> {
  return (await check(await fetch(path, init))).json() as Promise<T>;
}

const post = (body: unknown, signal?: AbortSignal): RequestInit => ({
  method: "POST",
  headers: { "content-type": "application/json" },
  body: JSON.stringify(body),
  signal: signal ?? null,
});

export const getHealth = () => json<Health>("/health");
export const getDocuments = () => json<DocumentInfo[]>("/documents");

export async function deleteDocument(id: string): Promise<void> {
  await check(await fetch(`/documents/${encodeURIComponent(id)}`, { method: "DELETE" }));
}

export async function uploadFile(file: File): Promise<IngestResult> {
  const form = new FormData();
  form.append("files", file);
  const [result] = await json<IngestResult[]>("/ingest", { method: "POST", body: form });
  if (!result) throw new Error("The server did not return a result for this file.");
  return result;
}

export const query = (question: string, signal: AbortSignal) =>
  json<QueryResult>("/query", post({ question }, signal));

export async function clearChat(sessionId: string): Promise<void> {
  await fetch(`/chat/${sessionId}`, { method: "DELETE" });
}

export type ChatHandlers = { onToolStart(e: ToolStart): void; onToolEnd(e: Step): void };

/** Ask the agent; tool activity arrives through the handlers, the final result is returned. */
export async function streamChat(
  message: string,
  sessionId: string | null,
  handlers: ChatHandlers,
  signal: AbortSignal,
): Promise<ChatResult> {
  const body = sessionId ? { message, session_id: sessionId } : { message };
  const response = await check(await fetch("/chat/stream", post(body, signal)));
  if (!response.body) throw new Error("The server sent an empty response.");

  const parse = createSseParser();
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) throw new Error("The connection closed before the answer was complete. Ask again.");
    for (const { event, data } of parse(value)) {
      if (event === "tool_start") handlers.onToolStart(data as ToolStart);
      else if (event === "tool_end") handlers.onToolEnd(data as Step);
      else if (event === "result") return data as ChatResult;
      else if (event === "error") throw new Error((data as { detail: string }).detail);
    }
  }
}
