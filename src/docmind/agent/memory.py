"""Per-session conversation memory: a window of recent Q&A turns, LRU-bounded."""

import re
import threading
import uuid
from collections import OrderedDict

from pydantic import BaseModel

_MARKER_RE = re.compile(r"\s*\[\d+\]")


class Turn(BaseModel):
    question: str
    answer: str


def strip_citations(text: str) -> str:
    """Old [n] markers would collide with the next turn's source numbering."""
    return _MARKER_RE.sub("", text).strip()


class ConversationStore:
    def __init__(self, max_turns: int = 6, max_sessions: int = 1000):
        self._max_turns = max_turns
        self._max_sessions = max_sessions
        self._sessions: OrderedDict[str, list[Turn]] = OrderedDict()
        self._lock = threading.Lock()

    @staticmethod
    def new_session_id() -> str:
        return uuid.uuid4().hex

    def history(self, session_id: str) -> list[Turn]:
        with self._lock:
            turns = self._sessions.get(session_id)
            if turns is None:
                return []
            self._sessions.move_to_end(session_id)
            return list(turns)

    def exists(self, session_id: str) -> bool:
        with self._lock:
            return session_id in self._sessions

    def append(self, session_id: str, question: str, answer: str) -> None:
        with self._lock:
            turns = self._sessions.setdefault(session_id, [])
            turns.append(Turn(question=question, answer=strip_citations(answer)))
            del turns[: -self._max_turns]
            self._sessions.move_to_end(session_id)
            while len(self._sessions) > self._max_sessions:
                self._sessions.popitem(last=False)

    def clear(self, session_id: str) -> bool:
        with self._lock:
            return self._sessions.pop(session_id, None) is not None
