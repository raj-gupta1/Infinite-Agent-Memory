"""Dreaming bookkeeping: runs, which sessions each pass has processed, and
the scheduler's learned state per user."""

from __future__ import annotations

import json

from ..domain import Session, Turn
from .database import Database, now_iso
from .transcripts import TranscriptRepository

SCHEMA = """
CREATE TABLE IF NOT EXISTS dream_runs (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    stats TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS dream_runs_user ON dream_runs(user_id, kind, finished_at);
CREATE TABLE IF NOT EXISTS processed_sessions (
    session_id TEXT NOT NULL,
    pass TEXT NOT NULL,
    run_id TEXT NOT NULL,
    at TEXT NOT NULL,
    upto_idx INTEGER,  -- last turn the pass read (NULL: rows from before schema v7, fall back to `at`)
    PRIMARY KEY (session_id, pass)
);
CREATE TABLE IF NOT EXISTS scheduler_state (
    user_id TEXT PRIMARY KEY,
    threshold REAL NOT NULL,
    last_rate REAL,
    updated_at TEXT NOT NULL
);
"""


class DreamRunRepository:
    def __init__(self, db: Database, transcripts: TranscriptRepository):
        self.db = db
        self.transcripts = transcripts
        columns = {r[1] for r in db.execute("PRAGMA table_info(processed_sessions)")}
        if "upto_idx" not in columns:  # schema v7, on a database made before it
            db.execute("ALTER TABLE processed_sessions ADD COLUMN upto_idx INTEGER")

    def start(self, run_id: str, user_id: str, kind: str) -> None:
        self.db.execute("INSERT INTO dream_runs(id, user_id, kind, started_at) VALUES (?,?,?,?)", (run_id, user_id, kind, now_iso()))

    def finish(self, run_id: str, stats: dict) -> None:
        self.db.execute("UPDATE dream_runs SET finished_at = ?, stats = ? WHERE id = ?",
                        (now_iso(), json.dumps(stats, sort_keys=True), run_id))

    def for_user(self, user_id: str) -> list[dict]:
        rows = self.db.execute("SELECT * FROM dream_runs WHERE user_id = ? ORDER BY started_at, id", (user_id,)).fetchall()
        return [{**dict(r), "stats": json.loads(r["stats"])} for r in rows]

    def last_finished(self, user_id: str, kind: str) -> str | None:
        row = self.db.execute(
            "SELECT MAX(finished_at) FROM dream_runs WHERE user_id = ? AND kind = ? AND finished_at IS NOT NULL", (user_id, kind)
        ).fetchone()
        return row[0] if row else None

    def mark_processed(self, session_id: str, pass_name: str, run_id: str, upto_idx: int | None = None) -> None:
        """Record that the pass has read the session up to turn `upto_idx`. Turns logged
        after the pass read the session (a chat that goes on during a background save)
        have a higher index, so the next pass picks them up."""
        self.db.execute("INSERT OR REPLACE INTO processed_sessions(session_id, pass, run_id, at, upto_idx) VALUES (?,?,?,?,?)",
                        (session_id, pass_name, run_id, now_iso(), upto_idx))

    _NEWER_TURN = ("SELECT 1 FROM turns t WHERE t.session_id = p.session_id AND"
                   " (CASE WHEN p.upto_idx IS NULL THEN t.created_at > p.at ELSE t.idx > p.upto_idx END)")

    def unprocessed_sessions(self, user_id: str, pass_name: str) -> list[Session]:
        """Sessions the pass has not seen, or that gained turns since it last processed them
        (a chat that continues after dreaming ran)."""
        done = {r[0] for r in self.db.execute(
            "SELECT p.session_id FROM processed_sessions p JOIN sessions s ON s.id = p.session_id"
            f" WHERE p.pass = ? AND s.user_id = ? AND NOT EXISTS ({self._NEWER_TURN})", (pass_name, user_id))}
        return [s for s in self.transcripts.list_sessions(user_id) if s.id not in done]

    def processed_at(self, session_id: str, pass_name: str) -> str | None:
        row = self.db.execute("SELECT at FROM processed_sessions WHERE session_id = ? AND pass = ?", (session_id, pass_name)).fetchone()
        return row[0] if row else None

    def unprocessed_turns(self, session_id: str, pass_name: str) -> list[Turn]:
        """The session's turns the pass has not read yet (all of them if it never ran)."""
        row = self.db.execute("SELECT at, upto_idx FROM processed_sessions WHERE session_id = ? AND pass = ?",
                              (session_id, pass_name)).fetchone()
        if row is None:
            return self.transcripts.session_turns(session_id)
        if row["upto_idx"] is None:
            return self.transcripts.session_turns_since(session_id, row["at"])
        return [t for t in self.transcripts.session_turns(session_id) if t.idx > row["upto_idx"]]

    def processed_since(self, user_id: str, pass_name: str, since: str | None) -> int:
        sql = ("SELECT COUNT(*) FROM processed_sessions p JOIN sessions s ON s.id = p.session_id"
               " WHERE p.pass = ? AND s.user_id = ?")
        params: list[object] = [pass_name, user_id]
        if since is not None:
            sql += " AND p.at > ?"
            params.append(since)
        return int(self.db.execute(sql, params).fetchone()[0])

    def scheduler_state(self, user_id: str) -> dict | None:
        row = self.db.execute("SELECT * FROM scheduler_state WHERE user_id = ?", (user_id,)).fetchone()
        return dict(row) if row else None

    def save_scheduler_state(self, user_id: str, threshold: float, last_rate: float | None) -> None:
        self.db.execute("INSERT OR REPLACE INTO scheduler_state(user_id, threshold, last_rate, updated_at) VALUES (?,?,?,?)",
                        (user_id, threshold, last_rate, now_iso()))
