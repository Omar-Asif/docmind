import { useEffect, useRef } from "react";
import { citedSources, langOf, passageParagraphs } from "@/lib/answer";
import type { Answer, Source } from "@/lib/types";

function origin(source: Source): string {
  if (source.kind === "calc") return "Calculator";
  if (source.kind === "web") return "Wikipedia article, not one of your documents";
  return source.page ? `Page ${source.page}` : "Document";
}

type Props = {
  answer: Answer;
  active: number;
  onSelect(marker: number): void;
  onClose(): void;
};

export function SourceReader({ answer, active, onSelect, onClose }: Props) {
  const panel = useRef<HTMLElement>(null);
  const sources = citedSources(answer.text, answer.sources);

  useEffect(() => {
    panel.current?.querySelector("[data-active=true]")?.scrollIntoView({ block: "nearest" });
  }, [active, answer]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  return (
    <aside className="reader" ref={panel} aria-label="Sources">
      <div className="reader-head">
        <h2>Sources</h2>
        <button type="button" onClick={onClose}>
          Close
        </button>
      </div>
      <ol>
        {sources.map((s) => {
          const open = s.marker === active;
          return (
            <li key={s.marker} data-active={open}>
              <button
                type="button"
                className="source-title"
                aria-expanded={open}
                onClick={() => onSelect(s.marker)}
              >
                <span className="marker">{s.marker}</span>
                <span className="name">{s.kind === "calc" ? "Calculation" : s.title}</span>
              </button>
              {open && (
                <div className="passage">
                  <p className="origin">
                    {origin(s)}
                    {s.kind === "web" && (
                      <a href={s.ref} target="_blank" rel="noreferrer">
                        Open the article
                      </a>
                    )}
                  </p>
                  <div className="passage-text" lang={langOf(s.text)}>
                    {passageParagraphs(s.text).map((p, i) => (
                      <p key={i} className={p.heading ? "heading" : undefined}>
                        <mark>{p.text}</mark>
                      </p>
                    ))}
                  </div>
                </div>
              )}
            </li>
          );
        })}
      </ol>
    </aside>
  );
}
