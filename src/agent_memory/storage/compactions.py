"""Session compaction state: the running summary of a live session's older turns.

One row per compaction (versioned). `upto_idx` is the last turn index the
summary covers; `turn_ids` lists every turn the summary stands in for, so the
answer model may cite them and the grounding check can read their text.

Compaction runs per topic thread (schema v10): `thread` is the thread's number,
or 0 for a session compacted as a whole (threads off, or a row from before
v10). Thread 1 also reads the thread-0 rows: until a chat splits, all of it is
thread 1, so a summary made before the split is thread 1's.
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
    thread INTEGER NOT NULL DEFAULT 0,  -- topic thread (0 = whole session)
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
    thread: int = 0


def _threads(thread: int) -> tuple[int, ...]:
    return (0, 1) if thread in (0, 1) else (thread,)


class CompactionRepository:
    def __init__(self, db: Database):
        self.db = db
        columns = {r[1] for r in db.execute("PRAGMA table_info(session_compactions)")}
        if "thread" not in columns:  # schema v10, on a database made before it
            db.execute("ALTER TABLE session_compactions ADD COLUMN thread INTEGER NOT NULL DEFAULT 0")

    def latest(self, session_id: str, thread: int = 0) -> Compaction | None:
        """The newest summary of this thread of the session (0: the session as a whole)."""
        wanted = _threads(thread)
        row = self.db.execute(
            f"SELECT * FROM session_compactions WHERE session_id = ? AND thread IN ({','.join('?' * len(wanted))})"
            " ORDER BY version DESC LIMIT 1", (session_id, *wanted)).fetchone()
        if not row:
            return None
        return Compaction(session_id=row["session_id"], version=row["version"], upto_idx=row["upto_idx"],
                          summary=row["summary"], turn_ids=json.loads(row["turn_ids"]), created_at=row["created_at"],
                          thread=row["thread"])

    def latest_by_thread(self, session_id: str) -> list[Compaction]:
        """The newest summary of each thread of the session (thread-0 rows count as thread 1)."""
        nums = {max(1, r[0]) for r in self.db.execute(
            "SELECT DISTINCT thread FROM session_compactions WHERE session_id = ?", (session_id,))}
        found = [self.latest(session_id, n) for n in sorted(nums)]
        return [c for c in found if c is not None]

    def save(self, session_id: str, upto_idx: int, summary: str, turn_ids: list[str], thread: int = 0) -> Compaction:
        with self.db.transaction():
            row = self.db.execute("SELECT COALESCE(MAX(version), 0) FROM session_compactions WHERE session_id = ?",
                                  (session_id,)).fetchone()  # versions count per session, across threads
            self.db.execute(
                "INSERT INTO session_compactions(session_id, version, upto_idx, summary, turn_ids, created_at, thread)"
                " VALUES (?,?,?,?,?,?,?)",
                (session_id, int(row[0]) + 1, upto_idx, summary, json.dumps(turn_ids), now_iso(), thread),
            )
        latest = self.latest(session_id, thread)
        assert latest is not None
        return latest
