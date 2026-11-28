"""Session compaction state: the running summary of a live session's older turns.

One row per compaction (versioned). `upto_idx` is the last turn index the
summary covers; `turn_ids` lists every turn the summary stands in for, so the
answer model may cite them and the grounding check can read their text.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from .database import Database, now_iso

SCHEMA = """
CREATE TABLE IF NOT EXISTS session_compactions (
    session_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    upto_idx INTEGER NOT NULL,
    summary TEXT NOT NULL,
    turn_ids TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (session_id, version)
);
"""


@dataclass(frozen=True)
class Compaction:
    session_id: str
    version: int
    upto_idx: int
    summary: str
    turn_ids: list[str]
    created_at: str


class CompactionRepository:
    def __init__(self, db: Database):
        self.db = db

    def latest(self, session_id: str) -> Compaction | None:
        row = self.db.execute(
            "SELECT * FROM session_compactions WHERE session_id = ? ORDER BY version DESC LIMIT 1", (session_id,)
        ).fetchone()
        if not row:
            return None
        return Compaction(session_id=row["session_id"], version=row["version"], upto_idx=row["upto_idx"],
                          summary=row["summary"], turn_ids=json.loads(row["turn_ids"]), created_at=row["created_at"])

    def save(self, session_id: str, upto_idx: int, summary: str, turn_ids: list[str]) -> Compaction:
        with self.db.transaction():
            row = self.db.execute("SELECT COALESCE(MAX(version), 0) FROM session_compactions WHERE session_id = ?",
                                  (session_id,)).fetchone()
            self.db.execute(
                "INSERT INTO session_compactions(session_id, version, upto_idx, summary, turn_ids, created_at) VALUES (?,?,?,?,?,?)",
                (session_id, int(row[0]) + 1, upto_idx, summary, json.dumps(turn_ids), now_iso()),
            )
        latest = self.latest(session_id)
        assert latest is not None
        return latest
