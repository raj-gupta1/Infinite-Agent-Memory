"""Memory-note layer: atomic facts with source links and a version history."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable

from ..domain import Note
from ..text import fts_query
from .database import ConflictError, Database, now_iso
from .transcripts import TranscriptRepository

SCHEMA = """
CREATE TABLE IF NOT EXISTS notes (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    entity TEXT NOT NULL,
    kind TEXT NOT NULL,
    text TEXT NOT NULL,
    event_date TEXT,
    observed_at TEXT,
    valid_from TEXT,
    valid_to TEXT,
    superseded_by TEXT,
    status TEXT NOT NULL DEFAULT 'active',
    confidence TEXT NOT NULL DEFAULT 'unconfirmed',
    version INTEGER NOT NULL DEFAULT 1,
    access_count INTEGER NOT NULL DEFAULT 0,
    last_accessed TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS notes_user ON notes(user_id, status, entity);
CREATE TABLE IF NOT EXISTS note_sources (
    note_seq INTEGER NOT NULL REFERENCES notes(seq),
    turn_id TEXT NOT NULL REFERENCES turns(id),
    PRIMARY KEY (note_seq, turn_id)
);
CREATE INDEX IF NOT EXISTS note_sources_turn ON note_sources(turn_id);
CREATE TABLE IF NOT EXISTS note_versions (
    note_seq INTEGER NOT NULL,
    version INTEGER NOT NULL,
    snapshot TEXT NOT NULL,
    op TEXT NOT NULL,
    run_id TEXT,
    at TEXT NOT NULL,
    PRIMARY KEY (note_seq, version)
);
-- Two active notes that disagree, where the transcripts do not show which is
-- right. Stored in both directions; open while both notes are active.
CREATE TABLE IF NOT EXISTS note_conflicts (
    note_seq INTEGER NOT NULL REFERENCES notes(seq),
    other_seq INTEGER NOT NULL REFERENCES notes(seq),
    run_id TEXT,
    at TEXT NOT NULL,
    PRIMARY KEY (note_seq, other_seq)
);
CREATE VIRTUAL TABLE IF NOT EXISTS notes_fts USING fts5(note_seq UNINDEXED, user_id UNINDEXED, entity, text);
"""

UPDATABLE = {"text", "entity", "kind", "event_date", "valid_from", "valid_to", "superseded_by", "status", "confidence"}


def note_id(seq: int) -> str:
    return f"N{seq}"


def note_seq(nid: str) -> int:
    if not nid.startswith("N") or not nid[1:].isdigit():
        raise ValueError(f"not a note id: {nid!r}")
    return int(nid[1:])


def is_note_id(value: str) -> bool:
    return bool(value) and value.startswith("N") and value[1:].isdigit()


class NoteRepository:
    def __init__(self, db: Database, transcripts: TranscriptRepository):
        self.db = db
        self.transcripts = transcripts

    def _require_turns(self, turn_ids: list[str]) -> None:
        missing = set(turn_ids) - {t.id for t in self.transcripts.get_turns(turn_ids)}
        if missing:
            raise ValueError(f"note cites unknown turns: {sorted(missing)}")

    def add(self, note: Note, *, op: str = "create", run_id: str | None = None) -> Note:
        """Insert a note and its source links; the id is assigned here."""
        if not note.source_turn_ids:
            raise ValueError("a note must cite at least one source turn")
        self._require_turns(note.source_turn_ids)
        ts = now_iso()
        with self.db.transaction():
            cur = self.db.execute(
                "INSERT INTO notes(user_id, entity, kind, text, event_date, observed_at, valid_from, valid_to,"
                " superseded_by, status, confidence, version, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,1,?,?)",
                (note.user_id, note.entity, note.kind, note.text, note.event_date, note.observed_at, note.valid_from,
                 note.valid_to, note.superseded_by, note.status, note.confidence, ts, ts),
            )
            seq = int(cur.lastrowid)
            self.db.executemany("INSERT OR IGNORE INTO note_sources(note_seq, turn_id) VALUES (?,?)",
                                [(seq, t) for t in dict.fromkeys(note.source_turn_ids)])
            self.db.execute("INSERT INTO notes_fts(note_seq, user_id, entity, text) VALUES (?,?,?,?)",
                            (seq, note.user_id, note.entity, note.text))
            saved = self.get(note_id(seq))
            assert saved is not None
            self._snapshot(saved, op, run_id)
        return saved

    def update(self, nid: str, *, expected_version: int, op: str, run_id: str | None = None,
               add_sources: Iterable[str] = (), **fields: object) -> Note:
        """Change a note with an optimistic version check: if it changed since
        `expected_version`, ConflictError instead of a silent overwrite."""
        bad = set(fields) - UPDATABLE
        if bad:
            raise ValueError(f"cannot update fields {sorted(bad)}")
        seq = note_seq(nid)
        add_sources = list(dict.fromkeys(add_sources))
        if add_sources:
            self._require_turns(add_sources)
        with self.db.transaction():
            sets = "".join(f"{k} = ?, " for k in fields)
            cur = self.db.execute(
                f"UPDATE notes SET {sets}updated_at = ?, version = version + 1 WHERE seq = ? AND version = ?",
                [*fields.values(), now_iso(), seq, expected_version],
            )
            if cur.rowcount != 1:
                raise ConflictError(f"note {nid} changed since version {expected_version}")
            self.db.executemany("INSERT OR IGNORE INTO note_sources(note_seq, turn_id) VALUES (?,?)",
                                [(seq, t) for t in add_sources])
            saved = self.get(nid)
            assert saved is not None
            if "text" in fields or "entity" in fields:
                self.db.execute("DELETE FROM notes_fts WHERE note_seq = ?", (seq,))
                self.db.execute("INSERT INTO notes_fts(note_seq, user_id, entity, text) VALUES (?,?,?,?)",
                                (seq, saved.user_id, saved.entity, saved.text))
            self._snapshot(saved, op, run_id)
        return saved

    def get(self, nid: str) -> Note | None:
        notes = self.get_many([nid]) if is_note_id(nid) else []
        return notes[0] if notes else None

    def get_many(self, nids: Iterable[str]) -> list[Note]:
        seqs = [note_seq(n) for n in dict.fromkeys(nids)]
        if not seqs:
            return []
        marks = ",".join("?" * len(seqs))
        rows = {r["seq"]: r for r in self.db.execute(f"SELECT * FROM notes WHERE seq IN ({marks})", seqs)}
        found = [s for s in seqs if s in rows]
        sources, conflicts = self._sources(found), self._conflicts(found)
        return [self._note(rows[s], sources.get(s, []), conflicts.get(s, [])) for s in found]

    def for_user(self, user_id: str, *, status: str | None = "active", entity: str | None = None) -> list[Note]:
        sql, params = "SELECT * FROM notes WHERE user_id = ?", [user_id]
        if status:
            sql += " AND status = ?"
            params.append(status)
        if entity:
            sql += " AND entity = ?"
            params.append(entity)
        rows = self.db.execute(sql + " ORDER BY seq", params).fetchall()
        seqs = [r["seq"] for r in rows]
        sources, conflicts = self._sources(seqs), self._conflicts(seqs)
        return [self._note(r, sources.get(r["seq"], []), conflicts.get(r["seq"], [])) for r in rows]

    def from_turns(self, turn_ids: Iterable[str]) -> list[Note]:
        ids = list(dict.fromkeys(turn_ids))
        if not ids:
            return []
        marks = ",".join("?" * len(ids))
        seqs = [r[0] for r in self.db.execute(f"SELECT DISTINCT note_seq FROM note_sources WHERE turn_id IN ({marks})", ids)]
        return self.get_many(note_id(s) for s in seqs)

    def search(self, user_id: str, query: str, k: int, *, include_inactive: bool = False) -> list[tuple[Note, float]]:
        q = fts_query(query)
        if not q or k <= 0:
            return []
        status_clause = "" if include_inactive else " AND n.status = 'active'"
        rows = self.db.execute(
            "SELECT n.*, bm25(notes_fts) AS score FROM notes_fts JOIN notes n ON n.seq = notes_fts.note_seq"
            f" WHERE notes_fts MATCH ? AND notes_fts.user_id = ?{status_clause} ORDER BY score LIMIT ?",
            (q, user_id, k),
        ).fetchall()
        seqs = [r["seq"] for r in rows]
        sources, conflicts = self._sources(seqs), self._conflicts(seqs)
        return [(self._note(r, sources.get(r["seq"], []), conflicts.get(r["seq"], [])), -float(r["score"])) for r in rows]

    def add_conflict(self, nid: str, other: str, *, run_id: str | None = None) -> None:
        """Record that two notes disagree. Readers see both, marked, until one is superseded or retracted."""
        a, b = note_seq(nid), note_seq(other)
        if a == b:
            raise ValueError("a note cannot conflict with itself")
        at = now_iso()
        self.db.executemany("INSERT OR IGNORE INTO note_conflicts(note_seq, other_seq, run_id, at) VALUES (?,?,?,?)",
                            [(a, b, run_id, at), (b, a, run_id, at)])

    def open_conflicts(self, user_id: str) -> list[tuple[str, str]]:
        """Pairs of active notes that disagree (each pair once, lower id first)."""
        rows = self.db.execute(
            "SELECT c.note_seq, c.other_seq FROM note_conflicts c JOIN notes a ON a.seq = c.note_seq"
            " JOIN notes b ON b.seq = c.other_seq WHERE a.user_id = ? AND a.status = 'active' AND b.status = 'active'"
            " AND c.note_seq < c.other_seq ORDER BY c.note_seq, c.other_seq", (user_id,)).fetchall()
        return [(note_id(r[0]), note_id(r[1])) for r in rows]

    def touch(self, nids: Iterable[str]) -> None:
        """Record reads; dreaming re-checks frequently read notes first."""
        ts = now_iso()
        rows = [(ts, note_seq(n)) for n in dict.fromkeys(nids)]
        if rows:
            self.db.executemany("UPDATE notes SET access_count = access_count + 1, last_accessed = ? WHERE seq = ?", rows)

    def recent_changes(self, user_id: str, limit: int = 200) -> list[dict]:
        """The user's latest note versions, newest first: what memory learned, changed or dropped, and when."""
        import json

        rows = self.db.execute(
            "SELECT nv.note_seq, nv.version, nv.snapshot, nv.op, nv.run_id, nv.at FROM note_versions nv"
            " JOIN notes n ON n.seq = nv.note_seq WHERE n.user_id = ? ORDER BY nv.at DESC, nv.note_seq DESC LIMIT ?",
            (user_id, limit)).fetchall()
        return [{"note_id": f"N{r['note_seq']}", "version": r["version"], "op": r["op"], "run_id": r["run_id"], "at": r["at"],
                 "note": json.loads(r["snapshot"])} for r in rows]

    def history(self, nid: str) -> list[dict]:
        import json

        rows = self.db.execute(
            "SELECT version, snapshot, op, run_id, at FROM note_versions WHERE note_seq = ? ORDER BY version", (note_seq(nid),)
        ).fetchall()
        return [{"version": r["version"], "op": r["op"], "run_id": r["run_id"], "at": r["at"], "note": json.loads(r["snapshot"])}
                for r in rows]

    def count_unconfirmed(self, user_id: str) -> int:
        return int(self.db.execute(
            "SELECT COUNT(*) FROM notes WHERE user_id = ? AND status = 'active' AND confidence = 'unconfirmed'", (user_id,)
        ).fetchone()[0])

    def count_changed_since(self, user_id: str, since: str | None) -> int:
        if since is None:
            return int(self.db.execute("SELECT COUNT(*) FROM notes WHERE user_id = ?", (user_id,)).fetchone()[0])
        return int(self.db.execute(
            "SELECT COUNT(*) FROM notes WHERE user_id = ? AND updated_at > ?", (user_id, since)
        ).fetchone()[0])

    def _snapshot(self, note: Note, op: str, run_id: str | None) -> None:
        self.db.execute(
            "INSERT INTO note_versions(note_seq, version, snapshot, op, run_id, at) VALUES (?,?,?,?,?,?)",
            (note_seq(note.id), note.version, note.model_dump_json(), op, run_id, now_iso()),
        )

    def _sources(self, seqs: list[int]) -> dict[int, list[str]]:
        out: dict[int, list[str]] = {}
        for i in range(0, len(seqs), 500):
            chunk = seqs[i:i + 500]
            marks = ",".join("?" * len(chunk))
            for r in self.db.execute(
                f"SELECT note_seq, turn_id FROM note_sources WHERE note_seq IN ({marks}) ORDER BY rowid", chunk
            ):
                out.setdefault(r["note_seq"], []).append(r["turn_id"])
        return out

    def _conflicts(self, seqs: list[int]) -> dict[int, list[str]]:
        """Open conflicts only: the other note must still be active."""
        out: dict[int, list[str]] = {}
        for i in range(0, len(seqs), 500):
            chunk = seqs[i:i + 500]
            marks = ",".join("?" * len(chunk))
            for r in self.db.execute(
                f"SELECT c.note_seq, c.other_seq FROM note_conflicts c JOIN notes o ON o.seq = c.other_seq"
                f" WHERE c.note_seq IN ({marks}) AND o.status = 'active' ORDER BY c.other_seq", chunk
            ):
                out.setdefault(r["note_seq"], []).append(note_id(r["other_seq"]))
        return out

    @staticmethod
    def _note(r: sqlite3.Row, sources: list[str], conflicts: list[str] | None = None) -> Note:
        return Note(
            id=note_id(r["seq"]), user_id=r["user_id"], entity=r["entity"], kind=r["kind"], text=r["text"],
            source_turn_ids=sources, event_date=r["event_date"], observed_at=r["observed_at"], valid_from=r["valid_from"],
            valid_to=r["valid_to"], superseded_by=r["superseded_by"], status=r["status"], confidence=r["confidence"],
            version=r["version"], access_count=r["access_count"], last_accessed=r["last_accessed"],
            created_at=r["created_at"], updated_at=r["updated_at"], conflicts_with=conflicts or [],
        )
