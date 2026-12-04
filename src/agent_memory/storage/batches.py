"""Deferred deep-pass work sent to a provider's batch API (schema v8).

One row per submitted batch: which user and step it is for, the provider's
batch id, and for every request in it the notes it checks with the version
each had when it was sent. When the results come back, a verdict is applied
only if its note still has that version; a note that changed meanwhile is
left for the next deep pass.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from .database import Database, now_iso

SCHEMA = """
CREATE TABLE IF NOT EXISTS deferred_batches (
    id TEXT PRIMARY KEY,           -- the provider's batch id
    user_id TEXT NOT NULL,
    step TEXT NOT NULL,            -- deep-pass step: 'verify'
    jobs TEXT NOT NULL,            -- JSON {custom_id: {note_id: version}}
    status TEXT NOT NULL,          -- submitted | applying | applied | failed
    submitted_at TEXT NOT NULL,
    checked_at TEXT,               -- last time the provider was asked
    finished_at TEXT,
    run_id TEXT,                   -- the deep run that applied it
    detail TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS deferred_batches_user ON deferred_batches(user_id, status);
"""


@dataclass
class DeferredBatch:
    id: str
    user_id: str
    step: str
    jobs: dict[str, dict[str, int]]
    status: str
    submitted_at: str
    checked_at: str | None
    finished_at: str | None
    run_id: str | None
    detail: str

    @property
    def notes(self) -> int:
        return sum(len(notes) for notes in self.jobs.values())

    def as_dict(self) -> dict:
        return {"id": self.id, "user_id": self.user_id, "step": self.step, "status": self.status,
                "requests": len(self.jobs), "notes": self.notes, "submitted_at": self.submitted_at,
                "checked_at": self.checked_at, "finished_at": self.finished_at, "run_id": self.run_id,
                "detail": self.detail}


class DeferredBatchRepository:
    def __init__(self, db: Database):
        self.db = db

    @staticmethod
    def _row(r) -> DeferredBatch:
        return DeferredBatch(id=r["id"], user_id=r["user_id"], step=r["step"], jobs=json.loads(r["jobs"]),
                             status=r["status"], submitted_at=r["submitted_at"], checked_at=r["checked_at"],
                             finished_at=r["finished_at"], run_id=r["run_id"], detail=r["detail"])

    def add(self, batch_id: str, user_id: str, step: str, jobs: dict[str, dict[str, int]]) -> DeferredBatch:
        self.db.execute("INSERT INTO deferred_batches(id, user_id, step, jobs, status, submitted_at) VALUES (?,?,?,?,?,?)",
                        (batch_id, user_id, step, json.dumps(jobs, sort_keys=True), "submitted", now_iso()))
        return self.get(batch_id)  # type: ignore[return-value]

    def get(self, batch_id: str) -> DeferredBatch | None:
        row = self.db.execute("SELECT * FROM deferred_batches WHERE id = ?", (batch_id,)).fetchone()
        return self._row(row) if row else None

    def pending(self, user_id: str | None = None) -> list[DeferredBatch]:
        sql, params = "SELECT * FROM deferred_batches WHERE status = 'submitted'", []
        if user_id is not None:
            sql += " AND user_id = ?"
            params.append(user_id)
        return [self._row(r) for r in self.db.execute(sql + " ORDER BY submitted_at", params)]

    def for_user(self, user_id: str, limit: int = 20) -> list[DeferredBatch]:
        rows = self.db.execute("SELECT * FROM deferred_batches WHERE user_id = ? ORDER BY submitted_at DESC LIMIT ?",
                               (user_id, limit))
        return [self._row(r) for r in rows]

    def checked(self, batch_id: str, detail: str) -> None:
        self.db.execute("UPDATE deferred_batches SET checked_at = ?, detail = ? WHERE id = ?", (now_iso(), detail, batch_id))

    def claim(self, batch_id: str) -> bool:
        """Mark a finished batch as being applied; False if another worker got there first.
        A crash while applying leaves it 'applying': its notes stay unconfirmed and a
        later deep pass checks them, so nothing waits on it."""
        cur = self.db.execute("UPDATE deferred_batches SET status = 'applying' WHERE id = ? AND status = 'submitted'",
                              (batch_id,))
        return cur.rowcount == 1

    def finish(self, batch_id: str, status: str, detail: str, run_id: str | None = None) -> None:
        now = now_iso()
        self.db.execute("UPDATE deferred_batches SET status = ?, detail = ?, run_id = ?, checked_at = ?, finished_at = ?"
                        " WHERE id = ?", (status, detail, run_id, now, now, batch_id))
