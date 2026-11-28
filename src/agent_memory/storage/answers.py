"""Answer records: what was asked, answered and cited, for `trace`."""

from __future__ import annotations

import json

from .database import Database, now_iso

SCHEMA = """
CREATE TABLE IF NOT EXISTS answers (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    question TEXT NOT NULL,
    record TEXT NOT NULL,
    asked_at TEXT NOT NULL
);
"""


class AnswerRepository:
    def __init__(self, db: Database):
        self.db = db

    def save(self, record: dict) -> str:
        seq = int(self.db.execute(
            "INSERT INTO answers(user_id, question, record, asked_at) VALUES (?,?,?,?)",
            (record["user_id"], record["question"], json.dumps(record, sort_keys=True), record.get("asked_at") or now_iso()),
        ).lastrowid)
        return f"A{seq}"

    def get(self, answer_id: str) -> dict | None:
        if not answer_id.startswith("A") or not answer_id[1:].isdigit():
            return None
        row = self.db.execute("SELECT record FROM answers WHERE seq = ?", (int(answer_id[1:]),)).fetchone()
        return {**json.loads(row["record"]), "id": answer_id} if row else None

    def latest_id(self, user_id: str | None = None) -> str | None:
        if user_id:
            row = self.db.execute("SELECT MAX(seq) FROM answers WHERE user_id = ?", (user_id,)).fetchone()
        else:
            row = self.db.execute("SELECT MAX(seq) FROM answers").fetchone()
        return f"A{row[0]}" if row and row[0] else None

    def for_user(self, user_id: str, limit: int = 50, offset: int = 0) -> tuple[list[dict], int]:
        """Newest first: (summaries, total)."""
        total = int(self.db.execute("SELECT COUNT(*) FROM answers WHERE user_id = ?", (user_id,)).fetchone()[0])
        rows = self.db.execute("SELECT seq, record FROM answers WHERE user_id = ? ORDER BY seq DESC LIMIT ? OFFSET ?",
                               (user_id, limit, offset)).fetchall()
        items = []
        for r in rows:
            rec = json.loads(r["record"])
            items.append({"id": f"A{r['seq']}", "question": rec["question"], "answer": rec.get("answer", ""),
                          "abstained": bool(rec.get("abstained")), "asked_at": rec.get("asked_at"),
                          "claims": len(rec.get("claims", [])), "removed": len(rec.get("rejected_claims", [])),
                          "has_pipeline": bool(rec.get("pipeline")),
                          "turn_id": next((e["data"].get("turn_id") for e in rec.get("pipeline", [])
                                           if e.get("step") == "message"), None)})
        return items, total
