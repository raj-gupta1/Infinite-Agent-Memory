"""SQLite persistence for every memory layer.

One file holds the whole memory, so it survives process restarts and can be
copied, inspected with any SQLite client, or deleted to start over.

Layers and their tables:

- transcripts       -> sessions, turns (+ turns_fts)          append-only ground truth
- memory notes      -> notes, note_sources, note_versions (+ notes_fts)
- representations   -> pages (+ pages_fts)                    wiki pages per entity
- injected context  -> core_memory                            versioned, small
- bookkeeping       -> dream_runs, processed_sessions, answers

Full-text search uses SQLite FTS5 with BM25 ranking. Everything is scoped by
`user_id`, so one database can hold many users (or many benchmark haystacks)
without leaking memory between them.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from .models import CoreMemory, Note, Page, Session, Turn

SCHEMA_VERSION = 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);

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
CREATE TABLE IF NOT EXISTS note_versions (
    note_seq INTEGER NOT NULL,
    version INTEGER NOT NULL,
    snapshot TEXT NOT NULL,
    op TEXT NOT NULL,
    run_id TEXT,
    at TEXT NOT NULL,
    PRIMARY KEY (note_seq, version)
);
CREATE VIRTUAL TABLE IF NOT EXISTS notes_fts USING fts5(note_seq UNINDEXED, user_id UNINDEXED, entity, text);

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

CREATE TABLE IF NOT EXISTS dream_runs (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    stats TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS processed_sessions (
    session_id TEXT NOT NULL,
    pass TEXT NOT NULL,
    run_id TEXT NOT NULL,
    at TEXT NOT NULL,
    PRIMARY KEY (session_id, pass)
);

-- Vector search. Vectors are cached by (model, content hash), so identical
-- text is embedded once across users and runs; vector_index says which
-- memory item (turn, note, page) currently uses which vector.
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

CREATE TABLE IF NOT EXISTS answers (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    question TEXT NOT NULL,
    record TEXT NOT NULL,
    asked_at TEXT NOT NULL
);
"""

_STOPWORDS = frozenset(
    """a an and are as at be been but by can could did do does for from had has have he her his how i if in
    into is it its me my of on or our she so than that the their them then there these they this to was we were
    what when where which who whom why will with would you your about after before did any all also just""".split()
)
# Same word boundaries as FTS5's unicode61 tokenizer: letters and digits only.
_TOKEN = re.compile(r"[A-Za-z0-9]+")


def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def fts_query(text: str, max_terms: int = 24) -> str | None:
    """Turn free text into a safe FTS5 query: quoted terms joined with OR.

    Free text can contain FTS5 operators or punctuation that would be a
    syntax error, so every term is quoted. OR (not AND) keeps recall high;
    BM25 then ranks documents that match more and rarer terms first.
    """
    terms: list[str] = []
    for raw in _TOKEN.findall(text.lower()):
        term = raw
        if len(term) < 2 or term in _STOPWORDS or term in terms:
            continue
        terms.append(term)
        if len(terms) >= max_terms:
            break
    if not terms:
        return None
    return " OR ".join(f'"{t}"' for t in terms)


def note_id(seq: int) -> str:
    return f"N{seq}"


def note_seq(nid: str) -> int:
    if not nid.startswith("N") or not nid[1:].isdigit():
        raise ValueError(f"not a note id: {nid!r}")
    return int(nid[1:])


def _hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]


class ConflictError(RuntimeError):
    """Raised when a write would overwrite data that changed underneath it."""


class MemoryStore:
    """All reads and writes of persistent memory go through this class."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        if str(self.path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(self.path), isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys = ON")
        if str(self.path) != ":memory:":
            self.db.execute("PRAGMA journal_mode = WAL")
        self.db.executescript(SCHEMA)
        self.db.execute(
            "INSERT OR IGNORE INTO meta(key, value) VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),)
        )
        self._depth = 0

    def close(self) -> None:
        self.db.close()

    def __enter__(self) -> "MemoryStore":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Atomic write block. BEGIN IMMEDIATE takes the write lock up front,
        so two writers on the same database serialise instead of interleaving."""
        if self._depth:
            self._depth += 1
            try:
                yield
            finally:
                self._depth -= 1
            return
        self.db.execute("BEGIN IMMEDIATE")
        self._depth = 1
        try:
            yield
        except BaseException:
            self.db.execute("ROLLBACK")
            raise
        else:
            self.db.execute("COMMIT")
        finally:
            self._depth = 0

    # ------------------------------------------------------------------ transcripts

    def add_session(self, session: Session) -> bool:
        """Insert a session; returns False if it already exists (idempotent)."""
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
        """Append one turn. Re-adding an identical turn is a no-op; adding a
        different turn under an existing id is refused (transcripts are
        append-only ground truth)."""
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
        self.db.execute(
            "INSERT INTO turns_fts(turn_id, user_id, content) VALUES (?,?,?)", (turn.id, turn.user_id, turn.content)
        )
        return True

    def get_session(self, session_id: str) -> Session | None:
        row = self.db.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
        if not row:
            return None
        return Session(id=row["id"], user_id=row["user_id"], started_at=row["started_at"], metadata=json.loads(row["metadata"]))

    def list_sessions(self, user_id: str) -> list[Session]:
        rows = self.db.execute(
            "SELECT * FROM sessions WHERE user_id = ? ORDER BY started_at IS NULL, started_at, created_at, id", (user_id,)
        ).fetchall()
        return [Session(id=r["id"], user_id=r["user_id"], started_at=r["started_at"], metadata=json.loads(r["metadata"])) for r in rows]

    def list_users(self) -> list[str]:
        return [r[0] for r in self.db.execute("SELECT DISTINCT user_id FROM sessions ORDER BY user_id")]

    def session_turns(self, session_id: str) -> list[Turn]:
        rows = self.db.execute("SELECT * FROM turns WHERE session_id = ? ORDER BY idx", (session_id,)).fetchall()
        return [self._turn(r) for r in rows]

    def next_turn_idx(self, session_id: str) -> int:
        row = self.db.execute("SELECT COALESCE(MAX(idx) + 1, 0) FROM turns WHERE session_id = ?", (session_id,)).fetchone()
        return int(row[0])

    def get_turns(self, turn_ids: Iterable[str]) -> list[Turn]:
        ids = list(dict.fromkeys(turn_ids))
        if not ids:
            return []
        marks = ",".join("?" * len(ids))
        rows = {r["id"]: r for r in self.db.execute(f"SELECT * FROM turns WHERE id IN ({marks})", ids)}
        return [self._turn(rows[i]) for i in ids if i in rows]

    def search_turns(self, user_id: str, query: str, k: int) -> list[tuple[Turn, float]]:
        q = fts_query(query)
        if not q or k <= 0:
            return []
        rows = self.db.execute(
            "SELECT t.*, bm25(turns_fts) AS score FROM turns_fts JOIN turns t ON t.id = turns_fts.turn_id"
            " WHERE turns_fts MATCH ? AND turns_fts.user_id = ? ORDER BY score LIMIT ?",
            (q, user_id, k),
        ).fetchall()
        return [(self._turn(r), -float(r["score"])) for r in rows]

    def count(self, table: str, user_id: str | None = None) -> int:
        if table not in {"sessions", "turns", "notes", "pages", "answers"}:
            raise ValueError(table)
        if user_id is None:
            return int(self.db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
        return int(self.db.execute(f"SELECT COUNT(*) FROM {table} WHERE user_id = ?", (user_id,)).fetchone()[0])

    @staticmethod
    def _turn(r: sqlite3.Row) -> Turn:
        return Turn(id=r["id"], session_id=r["session_id"], user_id=r["user_id"], idx=r["idx"], role=r["role"], content=r["content"], ts=r["ts"])

    # ------------------------------------------------------------------ notes

    def add_note(self, note: Note, *, op: str = "create", run_id: str | None = None) -> Note:
        """Insert a note and its source links. The note's id is assigned here."""
        if not note.source_turn_ids:
            raise ValueError("a note must cite at least one source turn")
        missing = set(note.source_turn_ids) - {t.id for t in self.get_turns(note.source_turn_ids)}
        if missing:
            raise ValueError(f"note cites unknown turns: {sorted(missing)}")
        ts = now_iso()
        with self.transaction():
            cur = self.db.execute(
                "INSERT INTO notes(user_id, entity, kind, text, event_date, observed_at, valid_from, valid_to,"
                " superseded_by, status, confidence, version, created_at, updated_at)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,1,?,?)",
                (note.user_id, note.entity, note.kind, note.text, note.event_date, note.observed_at, note.valid_from,
                 note.valid_to, note.superseded_by, note.status, note.confidence, ts, ts),
            )
            seq = int(cur.lastrowid)
            self.db.executemany(
                "INSERT OR IGNORE INTO note_sources(note_seq, turn_id) VALUES (?,?)",
                [(seq, t) for t in dict.fromkeys(note.source_turn_ids)],
            )
            self.db.execute(
                "INSERT INTO notes_fts(note_seq, user_id, entity, text) VALUES (?,?,?,?)",
                (seq, note.user_id, note.entity, note.text),
            )
            saved = self.get_note(note_id(seq))
            assert saved is not None
            self._snapshot(saved, op, run_id)
        return saved

    def update_note(self, nid: str, *, expected_version: int, op: str, run_id: str | None = None,
                    add_sources: Iterable[str] = (), **fields: object) -> Note:
        """Change a note with an optimistic version check.

        The caller passes the version it read; if someone else changed the
        note since, the update is refused with ConflictError instead of
        silently overwriting their change.
        """
        allowed = {"text", "entity", "kind", "event_date", "valid_from", "valid_to", "superseded_by", "status", "confidence"}
        bad = set(fields) - allowed
        if bad:
            raise ValueError(f"cannot update fields {sorted(bad)}")
        seq = note_seq(nid)
        add_sources = list(dict.fromkeys(add_sources))
        if add_sources:
            missing = set(add_sources) - {t.id for t in self.get_turns(add_sources)}
            if missing:
                raise ValueError(f"note cites unknown turns: {sorted(missing)}")
        with self.transaction():
            sets = ", ".join(f"{k} = ?" for k in fields)
            params = [*fields.values(), now_iso(), seq, expected_version]
            cur = self.db.execute(
                f"UPDATE notes SET {sets}{', ' if sets else ''}updated_at = ?, version = version + 1"
                " WHERE seq = ? AND version = ?",
                params,
            )
            if cur.rowcount != 1:
                raise ConflictError(f"note {nid} changed since version {expected_version}")
            self.db.executemany(
                "INSERT OR IGNORE INTO note_sources(note_seq, turn_id) VALUES (?,?)", [(seq, t) for t in add_sources]
            )
            if "text" in fields or "entity" in fields:
                note = self.get_note(nid)
                assert note is not None
                self.db.execute("DELETE FROM notes_fts WHERE note_seq = ?", (seq,))
                self.db.execute(
                    "INSERT INTO notes_fts(note_seq, user_id, entity, text) VALUES (?,?,?,?)",
                    (seq, note.user_id, note.entity, note.text),
                )
            saved = self.get_note(nid)
            assert saved is not None
            self._snapshot(saved, op, run_id)
        return saved

    def get_note(self, nid: str) -> Note | None:
        notes = self.get_notes([nid])
        return notes[0] if notes else None

    def get_notes(self, nids: Iterable[str]) -> list[Note]:
        seqs = [note_seq(n) for n in dict.fromkeys(nids)]
        if not seqs:
            return []
        marks = ",".join("?" * len(seqs))
        rows = {r["seq"]: r for r in self.db.execute(f"SELECT * FROM notes WHERE seq IN ({marks})", seqs)}
        sources = self._sources([s for s in seqs if s in rows])
        return [self._note(rows[s], sources.get(s, [])) for s in seqs if s in rows]

    def notes_for_user(self, user_id: str, *, status: str | None = "active", entity: str | None = None) -> list[Note]:
        sql = "SELECT * FROM notes WHERE user_id = ?"
        params: list[object] = [user_id]
        if status:
            sql += " AND status = ?"
            params.append(status)
        if entity:
            sql += " AND entity = ?"
            params.append(entity)
        rows = self.db.execute(sql + " ORDER BY seq", params).fetchall()
        sources = self._sources([r["seq"] for r in rows])
        return [self._note(r, sources.get(r["seq"], [])) for r in rows]

    def notes_from_turns(self, turn_ids: Iterable[str]) -> list[Note]:
        ids = list(dict.fromkeys(turn_ids))
        if not ids:
            return []
        marks = ",".join("?" * len(ids))
        seqs = [r[0] for r in self.db.execute(f"SELECT DISTINCT note_seq FROM note_sources WHERE turn_id IN ({marks})", ids)]
        return self.get_notes(note_id(s) for s in seqs)

    def search_notes(self, user_id: str, query: str, k: int, *, include_inactive: bool = False) -> list[tuple[Note, float]]:
        q = fts_query(query)
        if not q or k <= 0:
            return []
        status_clause = "" if include_inactive else " AND n.status = 'active'"
        rows = self.db.execute(
            "SELECT n.*, bm25(notes_fts) AS score FROM notes_fts JOIN notes n ON n.seq = notes_fts.note_seq"
            f" WHERE notes_fts MATCH ? AND notes_fts.user_id = ?{status_clause} ORDER BY score LIMIT ?",
            (q, user_id, k),
        ).fetchall()
        sources = self._sources([r["seq"] for r in rows])
        return [(self._note(r, sources.get(r["seq"], [])), -float(r["score"])) for r in rows]

    def touch_notes(self, nids: Iterable[str]) -> None:
        """Record that notes were read; dreaming uses this to decide what to re-check."""
        seqs = [(now_iso(), note_seq(n)) for n in dict.fromkeys(nids)]
        if seqs:
            self.db.executemany("UPDATE notes SET access_count = access_count + 1, last_accessed = ? WHERE seq = ?", seqs)

    def note_history(self, nid: str) -> list[dict]:
        rows = self.db.execute(
            "SELECT version, snapshot, op, run_id, at FROM note_versions WHERE note_seq = ? ORDER BY version", (note_seq(nid),)
        ).fetchall()
        return [{"version": r["version"], "op": r["op"], "run_id": r["run_id"], "at": r["at"], "note": json.loads(r["snapshot"])} for r in rows]

    def _snapshot(self, note: Note, op: str, run_id: str | None) -> None:
        self.db.execute(
            "INSERT INTO note_versions(note_seq, version, snapshot, op, run_id, at) VALUES (?,?,?,?,?,?)",
            (note_seq(note.id), note.version, note.model_dump_json(), op, run_id, now_iso()),
        )

    def _sources(self, seqs: list[int]) -> dict[int, list[str]]:
        if not seqs:
            return {}
        marks = ",".join("?" * len(seqs))
        out: dict[int, list[str]] = {}
        for r in self.db.execute(f"SELECT note_seq, turn_id FROM note_sources WHERE note_seq IN ({marks}) ORDER BY rowid", seqs):
            out.setdefault(r["note_seq"], []).append(r["turn_id"])
        return out

    @staticmethod
    def _note(r: sqlite3.Row, sources: list[str]) -> Note:
        return Note(
            id=note_id(r["seq"]), user_id=r["user_id"], entity=r["entity"], kind=r["kind"], text=r["text"],
            source_turn_ids=sources, event_date=r["event_date"], observed_at=r["observed_at"], valid_from=r["valid_from"],
            valid_to=r["valid_to"], superseded_by=r["superseded_by"], status=r["status"], confidence=r["confidence"],
            version=r["version"], access_count=r["access_count"], last_accessed=r["last_accessed"],
            created_at=r["created_at"], updated_at=r["updated_at"],
        )

    # ------------------------------------------------------------------ pages

    def upsert_page(self, user_id: str, entity: str, title: str, body: str, source_note_ids: list[str]) -> Page:
        ts = now_iso()
        with self.transaction():
            row = self.db.execute("SELECT seq, version FROM pages WHERE user_id = ? AND entity = ?", (user_id, entity)).fetchone()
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
        page = self.get_page(user_id, entity)
        assert page is not None
        return page

    def get_page(self, user_id: str, entity: str) -> Page | None:
        row = self.db.execute("SELECT * FROM pages WHERE user_id = ? AND entity = ?", (user_id, entity)).fetchone()
        return self._page(row) if row else None

    def pages_for_user(self, user_id: str) -> list[Page]:
        return [self._page(r) for r in self.db.execute("SELECT * FROM pages WHERE user_id = ? ORDER BY entity", (user_id,))]

    def search_pages(self, user_id: str, query: str, k: int) -> list[tuple[Page, float]]:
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

    # ------------------------------------------------------------------ injected context

    def set_core(self, user_id: str, body: str, source_note_ids: list[str], run_id: str | None) -> CoreMemory:
        with self.transaction():
            row = self.db.execute("SELECT COALESCE(MAX(version), 0) FROM core_memory WHERE user_id = ?", (user_id,)).fetchone()
            version = int(row[0]) + 1
            self.db.execute(
                "INSERT INTO core_memory(user_id, version, body, source_note_ids, run_id, updated_at) VALUES (?,?,?,?,?,?)",
                (user_id, version, body, json.dumps(source_note_ids), run_id, now_iso()),
            )
        core = self.get_core(user_id)
        assert core is not None
        return core

    def get_core(self, user_id: str, version: int | None = None) -> CoreMemory | None:
        if version is None:
            row = self.db.execute("SELECT * FROM core_memory WHERE user_id = ? ORDER BY version DESC LIMIT 1", (user_id,)).fetchone()
        else:
            row = self.db.execute("SELECT * FROM core_memory WHERE user_id = ? AND version = ?", (user_id, version)).fetchone()
        if not row:
            return None
        return CoreMemory(user_id=row["user_id"], version=row["version"], body=row["body"],
                          source_note_ids=json.loads(row["source_note_ids"]), run_id=row["run_id"], updated_at=row["updated_at"])

    # ------------------------------------------------------------------ dreaming bookkeeping

    def start_run(self, run_id: str, user_id: str, kind: str) -> None:
        self.db.execute("INSERT INTO dream_runs(id, user_id, kind, started_at) VALUES (?,?,?,?)", (run_id, user_id, kind, now_iso()))

    def finish_run(self, run_id: str, stats: dict) -> None:
        self.db.execute("UPDATE dream_runs SET finished_at = ?, stats = ? WHERE id = ?", (now_iso(), json.dumps(stats, sort_keys=True), run_id))

    def runs(self, user_id: str) -> list[dict]:
        rows = self.db.execute("SELECT * FROM dream_runs WHERE user_id = ? ORDER BY started_at, id", (user_id,)).fetchall()
        return [{**dict(r), "stats": json.loads(r["stats"])} for r in rows]

    def mark_processed(self, session_id: str, pass_name: str, run_id: str) -> None:
        self.db.execute(
            "INSERT OR REPLACE INTO processed_sessions(session_id, pass, run_id, at) VALUES (?,?,?,?)",
            (session_id, pass_name, run_id, now_iso()),
        )

    def unprocessed_sessions(self, user_id: str, pass_name: str) -> list[Session]:
        done = {r[0] for r in self.db.execute("SELECT session_id FROM processed_sessions WHERE pass = ?", (pass_name,))}
        return [s for s in self.list_sessions(user_id) if s.id not in done]

    # ------------------------------------------------------------------ vectors

    def cached_vectors(self, model: str, hashes: Iterable[str]) -> dict[str, bytes]:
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

    def put_vectors(self, model: str, rows: list[tuple[str, int, bytes]]) -> None:
        """rows: (content_hash, dim, float32 bytes)"""
        self.db.executemany(
            "INSERT OR IGNORE INTO vector_cache(model, content_hash, dim, vector) VALUES (?,?,?,?)",
            [(model, h, d, v) for h, d, v in rows],
        )

    def indexed_items(self, user_id: str, kind: str, model: str) -> dict[str, str]:
        rows = self.db.execute(
            "SELECT item_id, content_hash FROM vector_index WHERE user_id = ? AND kind = ? AND model = ?", (user_id, kind, model)
        )
        return {r["item_id"]: r["content_hash"] for r in rows}

    def put_index(self, kind: str, model: str, rows: list[tuple[str, str, str]]) -> None:
        """rows: (item_id, user_id, content_hash)"""
        self.db.executemany(
            "INSERT OR REPLACE INTO vector_index(kind, item_id, user_id, model, content_hash) VALUES (?,?,?,?,?)",
            [(kind, i, u, model, h) for i, u, h in rows],
        )

    def user_vectors(self, user_id: str, kind: str, model: str) -> list[tuple[str, bytes]]:
        rows = self.db.execute(
            "SELECT i.item_id, c.vector FROM vector_index i JOIN vector_cache c"
            " ON c.model = i.model AND c.content_hash = i.content_hash"
            " WHERE i.user_id = ? AND i.kind = ? AND i.model = ? ORDER BY i.item_id",
            (user_id, kind, model),
        )
        return [(r["item_id"], r["vector"]) for r in rows]

    def all_turns(self, user_id: str) -> list[Turn]:
        rows = self.db.execute("SELECT * FROM turns WHERE user_id = ? ORDER BY session_id, idx", (user_id,)).fetchall()
        return [self._turn(r) for r in rows]

    # ------------------------------------------------------------------ answers (provenance records)

    def save_answer(self, record: dict) -> str:
        seq = int(self.db.execute(
            "INSERT INTO answers(user_id, question, record, asked_at) VALUES (?,?,?,?)",
            (record["user_id"], record["question"], json.dumps(record, sort_keys=True), record.get("asked_at") or now_iso()),
        ).lastrowid)
        return f"A{seq}"

    def get_answer(self, answer_id: str) -> dict | None:
        if not answer_id.startswith("A") or not answer_id[1:].isdigit():
            return None
        row = self.db.execute("SELECT record FROM answers WHERE seq = ?", (int(answer_id[1:]),)).fetchone()
        if not row:
            return None
        return {**json.loads(row["record"]), "id": answer_id}

    def latest_answer_id(self, user_id: str | None = None) -> str | None:
        if user_id:
            row = self.db.execute("SELECT MAX(seq) FROM answers WHERE user_id = ?", (user_id,)).fetchone()
        else:
            row = self.db.execute("SELECT MAX(seq) FROM answers").fetchone()
        return f"A{row[0]}" if row and row[0] else None
