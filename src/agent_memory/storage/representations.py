"""Representation and injected-context layers: wiki pages and core memory."""

from __future__ import annotations

import json
import sqlite3

from ..domain import CoreMemory, Page
from ..text import fts_query
from .database import Database, now_iso

SCHEMA = """
CREATE TABLE IF NOT EXISTS pages (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    entity TEXT NOT NULL,
    title TEXT NOT NULL,
    body TEXT NOT NULL,
    source_note_ids TEXT NOT NULL DEFAULT '[]',
    version INTEGER NOT NULL DEFAULT 1,
    updated_at TEXT NOT NULL,
    UNIQUE (user_id, entity)
);
CREATE VIRTUAL TABLE IF NOT EXISTS pages_fts USING fts5(page_seq UNINDEXED, user_id UNINDEXED, title, body);

CREATE TABLE IF NOT EXISTS core_memory (
    user_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    body TEXT NOT NULL,
    source_note_ids TEXT NOT NULL DEFAULT '[]',
    run_id TEXT,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (user_id, version)
);
"""


class PageRepository:
    def __init__(self, db: Database):
        self.db = db

    def upsert(self, user_id: str, entity: str, title: str, body: str, source_note_ids: list[str]) -> Page:
        ts = now_iso()
        with self.db.transaction():
            row = self.db.execute("SELECT seq FROM pages WHERE user_id = ? AND entity = ?", (user_id, entity)).fetchone()
            if row:
                seq = row["seq"]
                self.db.execute(
                    "UPDATE pages SET title = ?, body = ?, source_note_ids = ?, version = version + 1, updated_at = ? WHERE seq = ?",
                    (title, body, json.dumps(source_note_ids), ts, seq),
                )
                self.db.execute("DELETE FROM pages_fts WHERE page_seq = ?", (seq,))
            else:
                seq = int(self.db.execute(
                    "INSERT INTO pages(user_id, entity, title, body, source_note_ids, updated_at) VALUES (?,?,?,?,?,?)",
                    (user_id, entity, title, body, json.dumps(source_note_ids), ts),
                ).lastrowid)
            self.db.execute("INSERT INTO pages_fts(page_seq, user_id, title, body) VALUES (?,?,?,?)", (seq, user_id, title, body))
        page = self.get(user_id, entity)
        assert page is not None
        return page

    def get(self, user_id: str, entity: str) -> Page | None:
        row = self.db.execute("SELECT * FROM pages WHERE user_id = ? AND entity = ?", (user_id, entity)).fetchone()
        return self._page(row) if row else None

    def for_user(self, user_id: str) -> list[Page]:
        return [self._page(r) for r in self.db.execute("SELECT * FROM pages WHERE user_id = ? ORDER BY entity", (user_id,))]

    def search(self, user_id: str, query: str, k: int) -> list[tuple[Page, float]]:
        q = fts_query(query)
        if not q or k <= 0:
            return []
        rows = self.db.execute(
            "SELECT p.*, bm25(pages_fts) AS score FROM pages_fts JOIN pages p ON p.seq = pages_fts.page_seq"
            " WHERE pages_fts MATCH ? AND pages_fts.user_id = ? ORDER BY score LIMIT ?",
            (q, user_id, k),
        ).fetchall()
        return [(self._page(r), -float(r["score"])) for r in rows]

    @staticmethod
    def _page(r: sqlite3.Row) -> Page:
        return Page(id=f"P{r['seq']}", user_id=r["user_id"], entity=r["entity"], title=r["title"], body=r["body"],
                    source_note_ids=json.loads(r["source_note_ids"]), version=r["version"], updated_at=r["updated_at"])


class CoreMemoryRepository:
    """Injected context. Every change is a new version; old ones stay."""

    def __init__(self, db: Database):
        self.db = db

    def set(self, user_id: str, body: str, source_note_ids: list[str], run_id: str | None) -> CoreMemory:
        with self.db.transaction():
            row = self.db.execute("SELECT COALESCE(MAX(version), 0) FROM core_memory WHERE user_id = ?", (user_id,)).fetchone()
            self.db.execute(
                "INSERT INTO core_memory(user_id, version, body, source_note_ids, run_id, updated_at) VALUES (?,?,?,?,?,?)",
                (user_id, int(row[0]) + 1, body, json.dumps(source_note_ids), run_id, now_iso()),
            )
        core = self.get(user_id)
        assert core is not None
        return core

    def versions(self, user_id: str) -> list[CoreMemory]:
        """Every version of the injected context, oldest first."""
        rows = self.db.execute("SELECT * FROM core_memory WHERE user_id = ? ORDER BY version", (user_id,)).fetchall()
        return [CoreMemory(user_id=r["user_id"], version=r["version"], body=r["body"], source_note_ids=json.loads(r["source_note_ids"]),
                           run_id=r["run_id"], updated_at=r["updated_at"]) for r in rows]

    def get(self, user_id: str, version: int | None = None) -> CoreMemory | None:
        if version is None:
            row = self.db.execute("SELECT * FROM core_memory WHERE user_id = ? ORDER BY version DESC LIMIT 1", (user_id,)).fetchone()
        else:
            row = self.db.execute("SELECT * FROM core_memory WHERE user_id = ? AND version = ?", (user_id, version)).fetchone()
        if not row:
            return None
        return CoreMemory(user_id=row["user_id"], version=row["version"], body=row["body"],
                          source_note_ids=json.loads(row["source_note_ids"]), run_id=row["run_id"], updated_at=row["updated_at"])
