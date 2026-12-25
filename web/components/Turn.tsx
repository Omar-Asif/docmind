import { Fragment } from "react";
import { formatCost, issueText, langOf, parseAnswer } from "@/lib/answer";
import type { Answer, ToolStart } from "@/lib/types";

export type Activity = ToolStart & { state: "running" | "done" | "failed" };

export type TurnState = {
  id: number;
  question: string;
  status: "working" | "done" | "stopped" | "failed";
  activity: Activity[];
  answer: Answer | null;
  error: string | null;
};

const TOOL_TEXT: Record<string, { label: string; argument: string }> = {
  doc_search: { label: "Searched your documents for", argument: "query" },
  web_search: { label: "Searched Wikipedia for", argument: "query" },
  calculator: { label: "Calculated", argument: "expression" },
};

function ToolLine({ tool, args }: { tool: string; args: Record<string, unknown> }) {
  const known = TOOL_TEXT[tool];
  if (!known) return <>Tried a tool that does not exist ({tool})</>;
  const value = String(args[known.argument] ?? "");
  return (
    <>
      {known.label} <q lang={langOf(value)}>{value}</q>
    </>
  );
}

type AnswerProps = { answer: Answer; activeMarker: number | null; onCite(marker: number): void };

function AnswerText({ answer, activeMarker, onCite }: AnswerProps) {
  const titles = new Map(answer.sources.map((s) => [s.marker, s.title]));
  const blocks = parseAnswer(answer.text, new Set(titles.keys()));
  return (
    <div className={answer.quoted ? "answer quoted" : "answer"} lang={langOf(answer.text)}>
      {blocks.map((block, i) => (
        <p key={i} className={block.type}>
          {block.inlines.map((inline, j) => {
            if (inline.type === "text") return <Fragment key={j}>{inline.text}</Fragment>;
            if (inline.type === "strong") return <strong key={j}>{inline.text}</strong>;
            return (
              <button
                key={j}
                type="button"
                className="cite"
                aria-pressed={inline.marker === activeMarker}
                aria-label={`Source ${inline.marker}: ${titles.get(inline.marker)}`}
                onClick={() => onCite(inline.marker)}
              >
                {inline.marker}
              </button>
            );
          })}
        </p>
      ))}
    </div>
  );
}

function Check({ answer }: { answer: Answer }) {
  const { grounding } = answer;
  if (!grounding || grounding.claims.length === 0) return null;
  if (grounding.grounded) {
    return <p className="check ok">Automatic check found no unsupported statements</p>;
  }
  const flagged = grounding.claims.filter((c) => c.issue !== "ok");
  return (
    <details className="check warn">
      <summary>
        Check {flagged.length} of {grounding.claims.length} statements yourself
      </summary>
      <ul>
        {flagged.map((claim, i) => (
          <li key={i}>
            <q lang={langOf(claim.text)}>{claim.text}</q>
            <span>{issueText(claim.issue)}</span>
          </li>
        ))}
      </ul>
    </details>
  );
}

function Workings({ answer }: { answer: Answer }) {
  const { steps, usage, latencyMs } = answer;
  return (
    <details className="workings">
      <summary>How this was answered</summary>
      {steps.length > 0 && (
        <ol>
          {steps.map((s, i) => (
            <li key={i}>
              <ToolLine tool={s.tool} args={s.arguments} />
              {s.ok ? "" : " (did not work)"}
            </li>
          ))}
        </ol>
      )}
      <dl>
        <div>
          <dt>Time</dt>
          <dd>{(latencyMs / 1000).toFixed(1)} s</dd>
        </div>
        <div>
          <dt>Model calls</dt>
          <dd>{usage.llm_calls}</dd>
        </div>
        <div>
          <dt>Tokens</dt>
          <dd>{usage.total_tokens.toLocaleString("en")}</dd>
        </div>
        <div>
          <dt>Cost</dt>
          <dd>{formatCost(usage.cost_usd)}</dd>
        </div>
      </dl>
    </details>
  );
}

type Props = {
  turn: TurnState;
  activeMarker: number | null;
  onCite(marker: number): void;
  onRetry(): void;
};

export function Turn({ turn, activeMarker, onCite, onRetry }: Props) {
  const { question, status, activity, answer, error } = turn;
  return (
    <article className="turn">
      <h2 lang={langOf(question)}>{question}</h2>
      <div aria-live="polite">
        {status === "working" && (
          <div className="working">
            {activity.map((a, i) => (
              <p key={i} data-state={a.state}>
                <ToolLine tool={a.tool} args={a.arguments} />
              </p>
            ))}
            {activity.at(-1)?.state !== "running" && (
              <p data-state="running">{activity.length ? "Writing the answer" : "Reading"}</p>
            )}
          </div>
        )}
        {status === "stopped" && <p className="stopped">Stopped before an answer was written.</p>}
        {status === "failed" && (
          <div className="notice error">
            <p>No answer: {error}</p>
            <button type="button" onClick={onRetry}>
              Ask again
            </button>
          </div>
        )}
        {answer && (
          <>
            <AnswerText answer={answer} activeMarker={activeMarker} onCite={onCite} />
            <div className="footnotes">
              <Check answer={answer} />
              <Workings answer={answer} />
            </div>
          </>
        )}
      </div>
    </article>
  );
}
