import type { DocumentInfo } from "@/lib/types";
import { langOf } from "@/lib/answer";

// Offered only when the sample document that answers it is loaded.
const EXAMPLES: { source: string; question: string }[] = [
  { source: "bn_padma_bridge.md", question: "When did the Padma Bridge open?" },
  { source: "en_sundarbans.md", question: "সুন্দরবনের কত অংশ বাংলাদেশে?" },
  { source: "bn_rabindranath.txt", question: "Which university did Tagore found, and when?" },
  { source: "en_python_history.pdf", question: "পাইথন প্রথম কবে প্রকাশিত হয়?" },
];

type Props = {
  documents: DocumentInfo[];
  loaded: boolean;
  generated: boolean; // a language model writes answers; otherwise passages are quoted as they are
  onAsk(question: string): void;
};

export function Welcome({ documents, loaded, generated, onAsk }: Props) {
  const sources = new Set(documents.map((d) => d.source));
  const examples = EXAMPLES.filter((e) => sources.has(e.source));
  return (
    <section className="welcome">
      <h1>
        <span lang="bn">নথিকে প্রশ্ন করুন</span>
        <span>Ask your documents</span>
      </h1>
      <p>
        {generated
          ? "Write in Bangla or English. The answer comes in your language, even when the source is in the other one, and every number opens the passage it came from."
          : "Write in Bangla or English. The best matching passage is found even when it is in the other language, and its number opens the source."}
      </p>
      {loaded && documents.length === 0 && (
        <p>Add a PDF, text or Markdown file under Documents to begin.</p>
      )}
      {examples.length > 0 && (
        <ul className="examples">
          {examples.map(({ question }) => (
            <li key={question}>
              <button type="button" lang={langOf(question)} onClick={() => onAsk(question)}>
                {question}
              </button>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
