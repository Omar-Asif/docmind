"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Composer } from "@/components/Composer";
import { DocumentPanel } from "@/components/DocumentPanel";
import { SourceReader } from "@/components/SourceReader";
import { Turn, type TurnState } from "@/components/Turn";
import { Welcome } from "@/components/Welcome";
import { fromChat, fromQuery } from "@/lib/answer";
import { clearChat, getDocuments, getHealth, query, streamChat } from "@/lib/api";
import type { DocumentInfo, Health } from "@/lib/types";

/** Which source is open in the reader: a marker within one turn's answer. */
type Selection = { turn: number; marker: number };

export default function Home() {
  const [health, setHealth] = useState<Health | null>(null);
  const [offline, setOffline] = useState(false);
  const [documents, setDocuments] = useState<DocumentInfo[]>([]);
  const [turns, setTurns] = useState<TurnState[]>([]);
  const [selection, setSelection] = useState<Selection | null>(null);
  const [showDocuments, setShowDocuments] = useState(false);
  const session = useRef<string | null>(null);
  const running = useRef<AbortController | null>(null);
  const end = useRef<HTMLDivElement>(null);

  const refresh = useCallback(async () => {
    try {
      const [h, docs] = await Promise.all([getHealth(), getDocuments()]);
      setHealth(h);
      setDocuments(docs);
      setOffline(false);
    } catch {
      setOffline(true);
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  // Braces matter: scrollIntoView returns a promise in current browsers, and React would call
  // an effect's return value as its cleanup function.
  useEffect(() => {
    end.current?.scrollIntoView({ block: "end" });
  }, [turns.length]);

  const agentOn = health !== null && health.agent !== "disabled";
  const busy = turns.at(-1)?.status === "working";

  async function ask(question: string) {
    const id = Date.now();
    const update = (patch: (t: TurnState) => Partial<TurnState>) =>
      setTurns((all) => all.map((t) => (t.id === id ? { ...t, ...patch(t) } : t)));
    const controller = new AbortController();
    running.current = controller;
    setSelection(null);
    setTurns((all) => [
      ...all,
      { id, question, status: "working", activity: [], answer: null, error: null },
    ]);
    try {
      let answer;
      if (agentOn) {
        const result = await streamChat(
          question,
          session.current,
          {
            onToolStart: (e) =>
              update((t) => ({ activity: [...t.activity, { ...e, state: "running" as const }] })),
            onToolEnd: (e) =>
              update((t) => ({
                activity: t.activity.map((a, i) =>
                  i === t.activity.length - 1 ? { ...a, state: e.ok ? "done" : "failed" } : a,
                ),
              })),
          },
          controller.signal,
        );
        controller.signal.throwIfAborted();
        session.current = result.session_id;
        answer = fromChat(result);
      } else {
        answer = fromQuery(await query(question, controller.signal));
      }
      update(() => ({ status: "done", answer }));
    } catch (e) {
      if (controller.signal.aborted) update(() => ({ status: "stopped" }));
      else update(() => ({ status: "failed", error: e instanceof Error ? e.message : String(e) }));
    }
  }

  function startOver() {
    running.current?.abort();
    if (session.current) void clearChat(session.current);
    session.current = null;
    setTurns([]);
    setSelection(null);
  }

  const openTurn = turns.find((t) => t.id === selection?.turn);

  return (
    <div className="app" data-reader={openTurn?.answer ? "open" : "closed"}>
      <header className="masthead">
        <button
          type="button"
          className="documents-toggle"
          aria-expanded={showDocuments}
          aria-controls="documents"
          onClick={() => setShowDocuments((v) => !v)}
        >
          Documents ({documents.length})
        </button>
        <p className="wordmark">DocMind</p>
        {turns.length > 0 && (
          <button type="button" className="start-over" onClick={startOver}>
            New conversation
          </button>
        )}
      </header>

      <DocumentPanel
        documents={documents}
        readOnly={health?.read_only ?? false}
        open={showDocuments}
        onClose={() => setShowDocuments(false)}
        onChange={refresh}
      />

      <main className="conversation">
        <div className="turns">
          {offline && (
            <div className="notice" role="alert">
              <p>The DocMind server is not reachable. Check that it is running, then try again.</p>
              <button type="button" onClick={() => void refresh()}>
                Try again
              </button>
            </div>
          )}
          {health && !agentOn && (
            <p className="notice">
              No language model is connected, so answers are quoted straight from your documents
              and follow-up questions are treated as new ones.
            </p>
          )}
          {turns.length === 0 && !offline && (
            <Welcome
              documents={documents}
              loaded={health !== null}
              generated={agentOn}
              onAsk={ask}
            />
          )}
          {turns.map((turn) => (
            <Turn
              key={turn.id}
              turn={turn}
              activeMarker={selection?.turn === turn.id ? selection.marker : null}
              onCite={(marker) => setSelection({ turn: turn.id, marker })}
              onRetry={() => {
                setTurns((all) => all.filter((t) => t.id !== turn.id));
                void ask(turn.question);
              }}
            />
          ))}
          <div ref={end} />
        </div>
        <Composer
          disabled={offline || health === null || documents.length === 0}
          busy={busy}
          placeholder={
            health !== null && documents.length === 0
              ? "Add a document first"
              : "Ask in Bangla or English"
          }
          onAsk={ask}
          onStop={() => running.current?.abort()}
        />
      </main>

      {openTurn?.answer && selection && (
        <SourceReader
          answer={openTurn.answer}
          active={selection.marker}
          onSelect={(marker) => setSelection({ turn: openTurn.id, marker })}
          onClose={() => setSelection(null)}
        />
      )}
    </div>
  );
}
