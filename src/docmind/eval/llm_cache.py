"""LLM wrappers for evaluation runs: an on-disk response cache and a request throttle.

The cache makes eval runs reproducible and resumable: a rerun after a rate-limit failure
only pays for the calls that did not complete. Keys are model + messages, so changing a
prompt or model naturally misses the cache.
"""

import hashlib
import json
import time
from collections.abc import Callable
from pathlib import Path

from docmind.llm import LLMClient, Message


def cache_key(model: str, messages: list[Message]) -> str:
    blob = json.dumps([model, messages], ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class CachingLLM:
    def __init__(self, llm: LLMClient, path: Path):
        self.model = llm.model
        self._llm = llm
        self._path = path
        self._cache: dict[str, str] = {}
        self.hits = self.misses = 0
        if path.exists():
            for line in path.read_text("utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    self._cache[row["key"]] = row["reply"]

    def generate(self, messages: list[Message]) -> str:
        key = cache_key(self.model, messages)
        if key in self._cache:
            self.hits += 1
            return self._cache[key]
        self.misses += 1
        reply = self._llm.generate(messages)
        self._cache[key] = reply
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "reply": reply}, ensure_ascii=False) + "\n")
        return reply


class Throttle:
    """Minimum spacing between requests; share one instance across clients that hit the
    same rate-limited API (e.g. the generator and the judge)."""

    def __init__(
        self,
        min_interval_s: float,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.min_interval_s = min_interval_s
        self._clock = clock
        self._sleep = sleep
        self._last: float | None = None

    def wait(self) -> None:
        if self._last is not None:
            remaining = self.min_interval_s - (self._clock() - self._last)
            if remaining > 0:
                self._sleep(remaining)

    def mark(self) -> None:
        self._last = self._clock()


class ThrottledLLM:
    """Waits on a shared Throttle before each call (put it *inside* CachingLLM so cache
    hits are not throttled)."""

    def __init__(self, llm: LLMClient, throttle: Throttle):
        self.model = llm.model
        self._llm = llm
        self._throttle = throttle

    def generate(self, messages: list[Message]) -> str:
        self._throttle.wait()
        try:
            return self._llm.generate(messages)
        finally:
            self._throttle.mark()
