"""Vector storage. Vectors are cached by (model, content hash), so identical
text is embedded once across users and runs; the index maps each memory item
(turn, note, page) to the vector of its current text."""

from __future__ import annotations

from collections.abc import Iterable

from .database import Database

SCHEMA = """
CREATE TABLE IF NOT EXISTS vector_cache (
    model TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    dim INTEGER NOT NULL,
    vector BLOB NOT NULL,
    PRIMARY KEY (model, content_hash)
);
CREATE TABLE IF NOT EXISTS vector_index (
    kind TEXT NOT NULL,
    item_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    model TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    PRIMARY KEY (kind, item_id, model)
);
CREATE INDEX IF NOT EXISTS vector_index_user ON vector_index(user_id, kind, model);
"""


class VectorRepository:
    def __init__(self, db: Database):
        self.db = db

    def cached(self, model: str, hashes: Iterable[str]) -> dict[str, bytes]:
        hashes = list(dict.fromkeys(hashes))
        out: dict[str, bytes] = {}
        for i in range(0, len(hashes), 500):
            chunk = hashes[i:i + 500]
            marks = ",".join("?" * len(chunk))
            for r in self.db.execute(
                f"SELECT content_hash, vector FROM vector_cache WHERE model = ? AND content_hash IN ({marks})", [model, *chunk]
            ):
                out[r["content_hash"]] = r["vector"]
        return out

    def put(self, model: str, rows: list[tuple[str, int, bytes]]) -> None:
        """rows: (content_hash, dim, float32 bytes)"""
        self.db.executemany("INSERT OR IGNORE INTO vector_cache(model, content_hash, dim, vector) VALUES (?,?,?,?)",
                            [(model, h, d, v) for h, d, v in rows])

    def indexed(self, user_id: str, kind: str, model: str) -> dict[str, str]:
        rows = self.db.execute("SELECT item_id, content_hash FROM vector_index WHERE user_id = ? AND kind = ? AND model = ?",
                               (user_id, kind, model))
        return {r["item_id"]: r["content_hash"] for r in rows}

    def put_index(self, kind: str, model: str, rows: list[tuple[str, str, str]]) -> None:
        """rows: (item_id, user_id, content_hash)"""
        self.db.executemany(
            "INSERT OR REPLACE INTO vector_index(kind, item_id, user_id, model, content_hash) VALUES (?,?,?,?,?)",
            [(kind, i, u, model, h) for i, u, h in rows],
        )

    def for_user(self, user_id: str, kind: str, model: str) -> list[tuple[str, bytes]]:
        rows = self.db.execute(
            "SELECT i.item_id, c.vector FROM vector_index i JOIN vector_cache c ON c.model = i.model AND c.content_hash = i.content_hash"
            " WHERE i.user_id = ? AND i.kind = ? AND i.model = ? ORDER BY i.item_id",
            (user_id, kind, model),
        )
        return [(r["item_id"], r["vector"]) for r in rows]
