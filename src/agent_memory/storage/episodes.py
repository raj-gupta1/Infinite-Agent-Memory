"""Episodes and storylines (schema v11). See dreaming/storylines.py.

An episode is what one topic thread of one session was about: a short title,
the thread's turns, and (through note_sources) the notes extracted from them.
A session without threads is one episode (thread 1). The light pass writes
episodes in the same call that extracts notes; it never adds a model call.

A storyline links episodes on the same topic across sessions ("the trip" in
March and "the trip" in May). The deep pass links them by embedding
similarity, without a model call, and wiki pages tell an entity's history
storyline by storyline. A storyline keeps the running sum of its episodes'
embeddings (and how many there are, and with which model), like a thread.

Ids: episodes E1, E2…, storylines S1, S2… (per database, never reused).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

from .database import Database, now_iso

SCHEMA = """
CREATE TABLE IF NOT EXISTS storylines (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    title TEXT NOT NULL,
    vec BLOB,                          -- sum of the episodes' embeddings (float32)
    n INTEGER NOT NULL DEFAULT 0,      -- how many episodes are in the sum
    model TEXT NOT NULL DEFAULT '',
    entities TEXT NOT NULL DEFAULT '[]',  -- entities of its episodes' notes (lower case)
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS storylines_user ON storylines(user_id);
CREATE TABLE IF NOT EXISTS episodes (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    thread INTEGER NOT NULL,           -- the topic thread (1 when the session has none)
    title TEXT NOT NULL,
    date TEXT,                         -- the session's date
    turn_ids TEXT NOT NULL,            -- JSON list, transcript order
    storyline INTEGER,                 -- storylines.seq, once linked
    vec BLOB,                          -- its embedding when linked (title + notes)
    model TEXT NOT NULL DEFAULT '',
    linked_at TEXT,                    -- NULL, or older than updated_at: to (re)link
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE (session_id, thread)
);
CREATE INDEX IF NOT EXISTS episodes_user ON episodes(user_id, date);
CREATE INDEX IF NOT EXISTS episodes_storyline ON episodes(storyline);
"""


def episode_id(seq: int) -> str:
    return f"E{seq}"


def storyline_id(seq: int) -> str:
    return f"S{seq}"


def _vec(blob: bytes | None) -> np.ndarray | None:
    return np.frombuffer(blob, dtype=np.float32).copy() if blob is not None else None


def _blob(vec: np.ndarray | None) -> bytes | None:
    return vec.astype(np.float32).tobytes() if vec is not None else None


@dataclass
class Episode:
    seq: int
    user_id: str
    session_id: str
    thread: int
    title: str
    date: str | None
    turn_ids: list[str]
    storyline: int | None = None
    vec: np.ndarray | None = None
    model: str = ""
    linked_at: str | None = None
    updated_at: str = ""

    @property
    def id(self) -> str:
        return episode_id(self.seq)

    @property
    def needs_link(self) -> bool:
        return self.linked_at is None or self.linked_at < self.updated_at


@dataclass
class Storyline:
    seq: int
    user_id: str
    title: str
    vec: np.ndarray | None
    n: int
    model: str
    entities: set[str] = field(default_factory=set)

    @property
    def id(self) -> str:
        return storyline_id(self.seq)

    def centroid(self, model: str) -> np.ndarray | None:
        if self.vec is None or not self.n or self.model != model:
            return None
        norm = float(np.linalg.norm(self.vec))
        return self.vec / norm if norm > 0 else None


class EpisodeRepository:
    def __init__(self, db: Database):
        self.db = db

    # ------------------------------------------------------------------ episodes

    @staticmethod
    def _episode(r) -> Episode:
        return Episode(seq=r["seq"], user_id=r["user_id"], session_id=r["session_id"], thread=r["thread"], title=r["title"],
                       date=r["date"], turn_ids=json.loads(r["turn_ids"]), storyline=r["storyline"], vec=_vec(r["vec"]),
                       model=r["model"], linked_at=r["linked_at"], updated_at=r["updated_at"])

    def upsert(self, user_id: str, session_id: str, thread: int, title: str, turn_ids: list[str],
               date: str | None) -> Episode:
        """Record (or extend) the episode of one thread of a session. A continued session
        adds its new turns; the title is replaced only by a non-empty one."""
        now = now_iso()
        row = self.db.execute("SELECT * FROM episodes WHERE session_id = ? AND thread = ?", (session_id, thread)).fetchone()
        if row is None:
            cur = self.db.execute(
                "INSERT INTO episodes(user_id, session_id, thread, title, date, turn_ids, created_at, updated_at)"
                " VALUES (?,?,?,?,?,?,?,?)", (user_id, session_id, thread, title, date, json.dumps(turn_ids), now, now))
            seq = int(cur.lastrowid)
        else:
            seq = row["seq"]
            turns = list(dict.fromkeys([*json.loads(row["turn_ids"]), *turn_ids]))
            self.db.execute("UPDATE episodes SET title = ?, turn_ids = ?, updated_at = ? WHERE seq = ?",
                            (title or row["title"], json.dumps(turns), now, seq))
        return self.get(seq)  # type: ignore[return-value]

    def get(self, seq: int) -> Episode | None:
        row = self.db.execute("SELECT * FROM episodes WHERE seq = ?", (seq,)).fetchone()
        return self._episode(row) if row else None

    def for_user(self, user_id: str) -> list[Episode]:
        rows = self.db.execute("SELECT * FROM episodes WHERE user_id = ? ORDER BY COALESCE(date, created_at), seq", (user_id,))
        return [self._episode(r) for r in rows]

    def for_session(self, session_id: str) -> list[Episode]:
        rows = self.db.execute("SELECT * FROM episodes WHERE session_id = ? ORDER BY thread", (session_id,))
        return [self._episode(r) for r in rows]

    def to_link(self, user_id: str) -> list[Episode]:
        """Episodes not linked yet, or changed since (a continued session), oldest first."""
        rows = self.db.execute("SELECT * FROM episodes WHERE user_id = ? AND (linked_at IS NULL OR linked_at < updated_at)"
                               " ORDER BY COALESCE(date, created_at), seq", (user_id,))
        return [self._episode(r) for r in rows]

    def set_link(self, episode: Episode, storyline: int | None, vec: np.ndarray | None, model: str) -> None:
        now = now_iso()
        self.db.execute("UPDATE episodes SET storyline = ?, vec = ?, model = ?, linked_at = ?, updated_at = ? WHERE seq = ?",
                        (storyline, _blob(vec), model, now, now, episode.seq))

    # ------------------------------------------------------------------ storylines

    @staticmethod
    def _storyline(r) -> Storyline:
        return Storyline(seq=r["seq"], user_id=r["user_id"], title=r["title"], vec=_vec(r["vec"]), n=r["n"], model=r["model"],
                         entities=set(json.loads(r["entities"])))

    def storylines(self, user_id: str) -> list[Storyline]:
        rows = self.db.execute("SELECT * FROM storylines WHERE user_id = ? ORDER BY seq", (user_id,))
        return [self._storyline(r) for r in rows]

    def create_storyline(self, user_id: str, title: str) -> Storyline:
        now = now_iso()
        cur = self.db.execute("INSERT INTO storylines(user_id, title, created_at, updated_at) VALUES (?,?,?,?)",
                              (user_id, title, now, now))
        return Storyline(seq=int(cur.lastrowid), user_id=user_id, title=title, vec=None, n=0, model="")

    def save_storyline(self, s: Storyline) -> None:
        self.db.execute("UPDATE storylines SET title = ?, vec = ?, n = ?, model = ?, entities = ?, updated_at = ? WHERE seq = ?",
                        (s.title, _blob(s.vec), s.n, s.model, json.dumps(sorted(s.entities)), now_iso(), s.seq))
