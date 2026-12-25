import { useRef, useState } from "react";
import { deleteDocument, MAX_UPLOAD_BYTES, uploadFile } from "@/lib/api";
import type { DocumentInfo } from "@/lib/types";

const LANGUAGES: Record<string, string> = { bn: "Bangla", en: "English" };
const ACCEPT = [".pdf", ".txt", ".md"];

type Upload = { id: number; name: string; state: "working" | "done" | "failed"; note: string };

type Props = {
  documents: DocumentInfo[];
  readOnly: boolean;
  open: boolean;
  onClose(): void;
  onChange(): Promise<void>;
};

function describe(doc: DocumentInfo): string {
  const languages = doc.langs.map((l) => LANGUAGES[l] ?? l).join(" and ");
  return doc.pages > 1 ? `${languages}, ${doc.pages} pages` : languages;
}

export function DocumentPanel({ documents, readOnly, open, onClose, onChange }: Props) {
  const [uploads, setUploads] = useState<Upload[]>([]);
  const [dragging, setDragging] = useState(false);
  const [confirming, setConfirming] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const input = useRef<HTMLInputElement>(null);
  const nextId = useRef(0);

  async function add(files: File[]) {
    // One request per file, so one unreadable file does not hide what happened to the rest.
    for (const file of files) {
      const id = nextId.current++;
      const finish = (state: Upload["state"], note: string) =>
        setUploads((all) => all.map((u) => (u.id === id ? { ...u, state, note } : u)));
      setUploads((all) => [...all, { id, name: file.name, state: "working", note: "Adding" }]);
      if (!ACCEPT.some((ext) => file.name.toLowerCase().endsWith(ext))) {
        finish("failed", "Not added. Use a PDF, .txt or .md file.");
        continue;
      }
      if (file.size > MAX_UPLOAD_BYTES) {
        finish("failed", "Not added. The limit is 20 MB.");
        continue;
      }
      try {
        const result = await uploadFile(file);
        if (result.skipped) finish("done", "Already in your documents");
        else if (result.chunks === 0) {
          finish("failed", "Not added. No text found; it may be a scan without selectable text.");
        } else setUploads((all) => all.filter((u) => u.id !== id));
      } catch (e) {
        finish("failed", `Not added. ${e instanceof Error ? e.message : String(e)}`);
      }
      await onChange();
    }
  }

  async function remove(id: string) {
    setConfirming(null);
    setError(null);
    try {
      await deleteDocument(id);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
    await onChange();
  }

  return (
    <section
      id="documents"
      className="documents"
      data-open={open}
      data-dragging={dragging}
      aria-label="Documents"
      onDragOver={(e) => {
        e.preventDefault(); // also stops the browser from opening a dropped file
        setDragging(!readOnly);
      }}
      onDragLeave={(e) => {
        if (!e.currentTarget.contains(e.relatedTarget as Node | null)) setDragging(false);
      }}
      onDrop={(e) => {
        e.preventDefault();
        setDragging(false);
        if (!readOnly) void add([...e.dataTransfer.files]);
      }}
    >
      <div className="documents-head">
        <h2>Documents</h2>
        <button type="button" className="documents-close" onClick={onClose}>
          Close
        </button>
      </div>

      {readOnly ? (
        <p className="hint">This is a read-only demo. Run DocMind yourself to add documents.</p>
      ) : (
        <>
          <input
            ref={input}
            type="file"
            multiple
            accept={ACCEPT.join(",")}
            className="visually-hidden"
            aria-label="Add documents"
            tabIndex={-1}
            onChange={(e) => {
              void add([...(e.target.files ?? [])]);
              e.target.value = ""; // allow choosing the same file again
            }}
          />
          <button type="button" className="add" onClick={() => input.current?.click()}>
            {dragging ? "Drop to add" : "Add documents"}
          </button>
          <p className="hint">PDF, text or Markdown, up to 20 MB. You can also drop files here.</p>
        </>
      )}

      {error && (
        <p className="upload-note" role="alert">
          {error}
        </p>
      )}
      <ul className="uploads" aria-live="polite">
        {uploads.map((u) => (
          <li key={u.id} data-state={u.state}>
            <span className="name">{u.name}</span>
            <span className="upload-note">{u.note}</span>
            {u.state !== "working" && (
              <button
                type="button"
                onClick={() => setUploads((all) => all.filter((x) => x.id !== u.id))}
              >
                Dismiss
              </button>
            )}
          </li>
        ))}
      </ul>

      <ul className="document-list">
        {documents.map((d) => (
          <li key={d.doc_id}>
            <span className="name">{d.source}</span>
            <span className="meta">{describe(d)}</span>
            {readOnly ? null : confirming === d.doc_id ? (
              <span className="confirm">
                <button type="button" onClick={() => void remove(d.doc_id)}>
                  Remove
                </button>
                <button type="button" onClick={() => setConfirming(null)}>
                  Keep
                </button>
              </span>
            ) : (
              <button
                type="button"
                className="remove"
                aria-label={`Remove ${d.source}`}
                onClick={() => setConfirming(d.doc_id)}
              >
                Remove
              </button>
            )}
          </li>
        ))}
      </ul>
    </section>
  );
}
