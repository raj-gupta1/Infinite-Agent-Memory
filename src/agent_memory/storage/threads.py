"""Topic threads within a session (schema v9). See agent/threads.py.

A thread is a run of turns about one topic inside a session; a session can
have several and a thread can be resumed. Threads are numbered per session
(T1, T2, ...). Only user turns get a row in `thread_turns`: an assistant
reply belongs to the thread of the message it answers, so the transcript
table itself stays append-only and untouched.

Each thread keeps the running sum of its user messages' embeddings (and how
many there are, and with which model), so routing compares a new message
with the thread's centroid without re-embedding its history.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..domain import Turn
from .database import Database, now_iso

SCHEMA = """
CREATE TABLE IF NOT EXISTS threads (
    session_id TEXT NOT NULL,
    num INTEGER NOT NULL,              -- T1, T2, ... within the session
    user_id TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    vec BLOB,                          -- sum of the user messages' embeddings (float32)
    n INTEGER NOT NULL DEFAULT 0,      -- how many messages are in the sum
    model TEXT NOT NULL DEFAULT '',    -- embedding model of the sum
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (session_id, num)
);
CREATE TABLE IF NOT EXISTS thread_turns (
    turn_id TEXT PRIMARY KEY,          -- a user turn
    session_id TEXT NOT NULL,
    num INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS thread_turns_session ON thread_turns(session_id, num);
"""


def label(num: int) -> str:
    return f"T{num}"


@dataclass
class Thread:
    session_id: str
    num: int
    user_id: str
    title: str
    vec: np.ndarray | None
    n: int
    model: str

    @property
    def label(self) -> str:
        return label(self.num)

    def centroid(self, model: str) -> np.ndarray | None:
        """Mean direction of the thread's messages, if embedded with `model`."""
        if self.vec is None or not self.n or self.model != model:
            return None
        norm = float(np.linalg.norm(self.vec))
        return self.vec / norm if norm > 0 else None


class ThreadRepository:
    def __init__(self, db: Database):
        self.db = db

    @staticmethod
    def _row(r) -> Thread:
        vec = np.frombuffer(r["vec"], dtype=np.float32).copy() if r["vec"] is not None else None
        return Thread(session_id=r["session_id"], num=r["num"], user_id=r["user_id"], title=r["title"], vec=vec,
                      n=r["n"], model=r["model"])

    def for_session(self, session_id: str) -> list[Thread]:
        rows = self.db.execute("SELECT * FROM threads WHERE session_id = ? ORDER BY num", (session_id,))
        return [self._row(r) for r in rows]

    def create(self, session_id: str, user_id: str, title: str = "") -> Thread:
        row = self.db.execute("SELECT COALESCE(MAX(num), 0) FROM threads WHERE session_id = ?", (session_id,)).fetchone()
        now = now_iso()
        num = int(row[0]) + 1
        self.db.execute("INSERT INTO threads(session_id, num, user_id, title, created_at, updated_at) VALUES (?,?,?,?,?,?)",
                        (session_id, num, user_id, title, now, now))
        return Thread(session_id=session_id, num=num, user_id=user_id, title=title, vec=None, n=0, model="")

    def delete(self, session_id: str, num: int) -> None:
        self.db.execute("DELETE FROM threads WHERE session_id = ? AND num = ?", (session_id, num))

    def set_title(self, session_id: str, num: int, title: str) -> None:
        self.db.execute("UPDATE threads SET title = ?, updated_at = ? WHERE session_id = ? AND num = ?",
                        (title, now_iso(), session_id, num))

    def save_vector(self, thread: Thread) -> None:
        blob = thread.vec.astype(np.float32).tobytes() if thread.vec is not None else None
        self.db.execute("UPDATE threads SET vec = ?, n = ?, model = ?, updated_at = ? WHERE session_id = ? AND num = ?",
                        (blob, thread.n, thread.model, now_iso(), thread.session_id, thread.num))

    def assign(self, turn: Turn, num: int) -> None:
        self.db.execute("INSERT OR REPLACE INTO thread_turns(turn_id, session_id, num) VALUES (?,?,?)",
                        (turn.id, turn.session_id, num))

    def assignments(self, session_id: str) -> dict[str, int]:
        """Explicit assignments (user turns) of a session: turn id -> thread number."""
        rows = self.db.execute("SELECT turn_id, num FROM thread_turns WHERE session_id = ?", (session_id,))
        return {r[0]: r[1] for r in rows}

    def of_turns(self, session_id: str, turns: list[Turn]) -> dict[str, int]:
        """Every turn's thread: its own assignment, else the thread of the turn before it
        (a reply follows its message). Turns before the first assignment get the first
        thread the session has, if any."""
        explicit = self.assignments(session_id)
        first = min(explicit.values()) if explicit else None
        out, current = {}, first
        for turn in sorted(turns, key=lambda t: t.idx):
            current = explicit.get(turn.id, current)
            if current is not None:
                out[turn.id] = current
        return out
