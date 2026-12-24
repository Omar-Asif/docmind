import { useEffect, useRef, useState } from "react";

type Props = {
  disabled: boolean;
  busy: boolean;
  placeholder: string;
  onAsk(question: string): void;
  onStop(): void;
};

export function Composer({ disabled, busy, placeholder, onAsk, onStop }: Props) {
  const [text, setText] = useState("");
  const field = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    const el = field.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${el.scrollHeight}px`;
  }, [text]);

  function submit() {
    const question = text.trim();
    if (!question || busy || disabled) return;
    setText("");
    onAsk(question);
  }

  return (
    <form
      className="composer"
      onSubmit={(e) => {
        e.preventDefault();
        submit();
      }}
    >
      <label htmlFor="question" className="visually-hidden">
        Question
      </label>
      <textarea
        id="question"
        ref={field}
        rows={1}
        maxLength={2000}
        value={text}
        placeholder={placeholder}
        disabled={disabled}
        onChange={(e) => setText(e.target.value)}
        onKeyDown={(e) => {
          // isComposing: Enter is confirming a Bangla input-method suggestion, not sending
          if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
            e.preventDefault();
            submit();
          }
        }}
      />
      {busy ? (
        <button type="button" onClick={onStop}>
          Stop
        </button>
      ) : (
        <button type="submit" disabled={disabled || !text.trim()}>
          Ask
        </button>
      )}
    </form>
  );
}
