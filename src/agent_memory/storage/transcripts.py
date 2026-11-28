"""Transcript layer: sessions and turns. Append-only ground truth."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Iterable

from ..domain import Session, Turn
from ..text import fts_query
from .database import ConflictError, Database, now_iso

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    started_at TEXT,
    metadata TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS sessions_user ON sessions(user_id, started_at);

CREATE TABLE IF NOT EXISTS turns (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id),
    user_id TEXT NOT NULL,
    idx INTEGER NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    ts TEXT,
    created_at TEXT NOT NULL,
    UNIQUE (session_id, idx)
);
CREATE INDEX IF NOT EXISTS turns_user ON turns(user_id);
CREATE VIRTUAL TABLE IF NOT EXISTS turns_fts USING fts5(turn_id UNINDEXED, user_id UNINDEXED, content);
"""


def _hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]


class TranscriptRepository:
    def __init__(self, db: Database):
        self.db = db

    def add_session(self, session: Session) -> bool:
        """Insert a session; False if it already exists (idempotent)."""
        existing = self.db.execute("SELECT user_id FROM sessions WHERE id = ?", (session.id,)).fetchone()
        if existing:
            if existing["user_id"] != session.user_id:
                raise ConflictError(f"session {session.id} belongs to another user")
            return False
        self.db.execute(
            "INSERT INTO sessions(id, user_id, started_at, metadata, created_at) VALUES (?,?,?,?,?)",
            (session.id, session.user_id, session.started_at, json.dumps(session.metadata, sort_keys=True), now_iso()),
        )
        return True

    def add_turn(self, turn: Turn) -> bool:
        """Append one turn. An identical re-add is a no-op; a different turn
        under an existing id is refused (transcripts are ground truth)."""
        digest = _hash(turn.content)
        row = self.db.execute("SELECT content_hash FROM turns WHERE id = ?", (turn.id,)).fetchone()
        if row:
            if row["content_hash"] != digest:
                raise ConflictError(f"turn {turn.id} already exists with different content")
            return False
        self.db.execute(
            "INSERT INTO turns(id, session_id, user_id, idx, role, content, content_hash, ts, created_at)"
            " VALUES (?,?,?,?,?,?,?,?,?)",
            (turn.id, turn.session_id, turn.user_id, turn.idx, turn.role, turn.content, digest, turn.ts, now_iso()),
        )
        self.db.execute("INSERT INTO turns_fts(turn_id, user_id, content) VALUES (?,?,?)", (turn.id, turn.user_id, turn.content))
        return True

    def get_session(self, session_id: str) -> Session | None:
        row = self.db.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
        return self._session(row) if row else None

    def list_sessions(self, user_id: str) -> list[Session]:
        rows = self.db.execute(
            "SELECT * FROM sessions WHERE user_id = ? ORDER BY started_at IS NULL, started_at, created_at, id", (user_id,)
        ).fetchall()
        return [self._session(r) for r in rows]

    def list_users(self) -> list[str]:
        return [r[0] for r in self.db.execute("SELECT DISTINCT user_id FROM sessions ORDER BY user_id")]

    def session_turns(self, session_id: str) -> list[Turn]:
        rows = self.db.execute("SELECT * FROM turns WHERE session_id = ? ORDER BY idx", (session_id,)).fetchall()
        return [self._turn(r) for r in rows]

    def session_turns_since(self, session_id: str, since: str | None) -> list[Turn]:
        """Turns added to the session after `since` (all turns when None)."""
        if since is None:
            return self.session_turns(session_id)
        rows = self.db.execute("SELECT * FROM turns WHERE session_id = ? AND created_at > ? ORDER BY idx",
                               (session_id, since)).fetchall()
        return [self._turn(r) for r in rows]

    def next_turn_idx(self, session_id: str) -> int:
        row = self.db.execute("SELECT COALESCE(MAX(idx) + 1, 0) FROM turns WHERE session_id = ?", (session_id,)).fetchone()
        return int(row[0])

    def get_turns(self, turn_ids: Iterable[str]) -> list[Turn]:
        ids = list(dict.fromkeys(turn_ids))
        out: dict[str, Turn] = {}
        for i in range(0, len(ids), 500):
            chunk = ids[i:i + 500]
            marks = ",".join("?" * len(chunk))
            for r in self.db.execute(f"SELECT * FROM turns WHERE id IN ({marks})", chunk):
                out[r["id"]] = self._turn(r)
        return [out[i] for i in ids if i in out]

    def all_for_user(self, user_id: str) -> list[Turn]:
        rows = self.db.execute("SELECT * FROM turns WHERE user_id = ? ORDER BY session_id, idx", (user_id,)).fetchall()
        return [self._turn(r) for r in rows]

    def search(self, user_id: str, query: str, k: int) -> list[tuple[Turn, float]]:
        q = fts_query(query)
        if not q or k <= 0:
            return []
        rows = self.db.execute(
            "SELECT t.*, bm25(turns_fts) AS score FROM turns_fts JOIN turns t ON t.id = turns_fts.turn_id"
            " WHERE turns_fts MATCH ? AND turns_fts.user_id = ? ORDER BY score LIMIT ?",
            (q, user_id, k),
        ).fetchall()
        return [(self._turn(r), -float(r["score"])) for r in rows]

    @staticmethod
    def _session(r: sqlite3.Row) -> Session:
        return Session(id=r["id"], user_id=r["user_id"], started_at=r["started_at"], metadata=json.loads(r["metadata"]))

    @staticmethod
    def _turn(r: sqlite3.Row) -> Turn:
        return Turn(id=r["id"], session_id=r["session_id"], user_id=r["user_id"], idx=r["idx"], role=r["role"],
                    content=r["content"], ts=r["ts"])
