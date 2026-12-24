"""Check a running DocMind end to end: UI, upload, bilingual search, delete, telemetry.

Usage: python scripts/smoke_test.py https://your-deployment [--wait 120]
Standard library only, so it runs anywhere. It adds one small document and removes it again
(on a read-only deployment it only asks a question).
"""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable
from typing import Any


def call(
    url: str, body: bytes | None = None, content_type: str = "", method: str | None = None
) -> tuple[int, str]:
    request = urllib.request.Request(url, data=body, method=method)
    if content_type:
        request.add_header("content-type", content_type)
    with urllib.request.urlopen(request, timeout=120) as resp:
        return resp.status, resp.read().decode("utf-8")


def wait_until_up(base: str, seconds: float) -> dict[str, Any]:
    deadline = time.monotonic() + seconds
    while True:
        try:
            health: dict[str, Any] = json.loads(call(f"{base}/health")[1])
            return health
        except (OSError, ValueError):
            if time.monotonic() > deadline:
                raise
            time.sleep(2)


def upload(base: str, name: str, text: str) -> dict[str, Any]:
    boundary = uuid.uuid4().hex
    body = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="files"; filename="{name}"\r\n'
        f"Content-Type: text/markdown\r\n\r\n{text}\r\n--{boundary}--\r\n"
    ).encode()
    _, reply = call(f"{base}/ingest", body, f"multipart/form-data; boundary={boundary}")
    result: dict[str, Any] = json.loads(reply)[0]
    return result


def ask(base: str, question: str) -> dict[str, Any]:
    body = json.dumps({"question": question}).encode()
    answer: dict[str, Any] = json.loads(call(f"{base}/query", body, "application/json")[1])
    return answer


def check_upload_cycle(base: str, check: Callable[..., None]) -> None:
    """Add a Bangla document, find it with an English question, remove it."""
    code = uuid.uuid4().hex[:8]
    name = f"smoke-{code}.md"
    text = f"কর্ণফুলী টানেল চট্টগ্রামে অবস্থিত। এর দৈর্ঘ্য ৩.৩২ কিলোমিটার। সংকেত {code}।"
    doc = upload(base, name, text)
    try:
        check("upload is indexed", doc["chunks"] == 1, doc)
        answer = ask(base, "How long is the Karnaphuli tunnel?")
        sources = [c["source"] for c in answer["citations"]]
        check("English question finds the Bangla document", sources[:1] == [name], sources)
        check("answer is not empty", bool(answer["answer"].strip()))
    finally:
        status, _ = call(f"{base}/documents/{doc['doc_id']}", method="DELETE")
    check("document is removed", status == 204, status)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("--wait", type=float, default=0, help="seconds to wait for start-up")
    parser.add_argument("--no-ui", action="store_true", help="the web UI is not deployed")
    args = parser.parse_args()
    base = args.url.rstrip("/")

    health = wait_until_up(base, args.wait)
    print("health:", json.dumps(health))
    failures: list[str] = []

    def check(name: str, ok: bool, detail: object = "") -> None:
        print(f"{'ok  ' if ok else 'FAIL'} {name} {'' if ok else detail}")
        if not ok:
            failures.append(name)

    if not args.no_ui:
        check("web UI is served", "DocMind" in call(f"{base}/")[1])

    if health.get("read_only"):
        answer = ask(base, "When did the Padma Bridge open?")
        check("preloaded documents answer a question", bool(answer["citations"]), answer)
    else:
        check_upload_cycle(base, check)
    check("telemetry counts the query", "/query" in json.loads(call(f"{base}/stats")[1]))
    return 1 if failures else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except urllib.error.HTTPError as e:
        sys.exit(f"FAIL {e.url}: HTTP {e.code} {e.read()[:300]!r}")
