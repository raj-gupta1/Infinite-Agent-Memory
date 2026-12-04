"""Persistence for every memory layer, in one SQLite file.

`MemoryStore` composes one repository per layer over a shared connection:

    store.transcripts   sessions + turns (append-only ground truth, BM25)
    store.compactions   running summaries of long live sessions (versioned)
    store.notes         memory notes, source links, version history (BM25)
    store.pages         wiki pages per entity (BM25)
    store.core          injected context, versioned
    store.graph         entities, aliases, dated relations (BM25 + bounded walk)
    store.skills        procedural memory: versioned skills, global and learned
    store.vectors       embedding cache + per-user vector index
    store.runs          dreaming runs, processed sessions, scheduler state
    store.batches       deep-pass work waiting on a provider's batch API
    store.threads       topic threads within a session, and which thread each message is in
    store.answers       answer records for provenance tracing
    store.forgetting    delete a session or user and everything derived from it

Everything is scoped by user_id. One store per thread; the file can be shared.
"""

from __future__ import annotations

from pathlib import Path

from . import answers, batches, compactions, episodes, graph, notes, representations, runs, skills, threads, transcripts, vectors
from .answers import AnswerRepository
from .batches import DeferredBatch, DeferredBatchRepository
from .threads import Thread, ThreadRepository
from .episodes import Episode, EpisodeRepository, Storyline
from .database import SCHEMA_VERSION, ConflictError, Database, now_iso
from .compactions import Compaction, CompactionRepository
from .forgetting import ForgetReport, Forgetter
from .graph import GraphRepository, normalise_name
from .skills import GLOBAL, SkillRepository, parse_skill_file
from .notes import NoteRepository, is_note_id, note_id, note_seq
from .representations import CoreMemoryRepository, PageRepository
from .runs import DreamRunRepository
from .transcripts import TranscriptRepository
from .vectors import VectorRepository

_COUNTABLE = {"sessions", "turns", "notes", "pages", "answers"}


class MemoryStore:
    def __init__(self, path: str | Path):
        self.db = Database(path)
        self.db.executescript("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);")
        for module in (transcripts, compactions, notes, representations, graph, skills, runs, vectors, answers, batches, threads, episodes):
            self.db.executescript(module.SCHEMA)
        self.db.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),))
        self.transcripts = TranscriptRepository(self.db)
        self.compactions = CompactionRepository(self.db)
        self.notes = NoteRepository(self.db, self.transcripts)
        self.pages = PageRepository(self.db)
        self.core = CoreMemoryRepository(self.db)
        self.graph = GraphRepository(self.db)
        self.skills = SkillRepository(self.db)
        self.vectors = VectorRepository(self.db)
        self.runs = DreamRunRepository(self.db, self.transcripts)
        self.answers = AnswerRepository(self.db)
        self.batches = DeferredBatchRepository(self.db)
        self.threads = ThreadRepository(self.db)
        self.episodes = EpisodeRepository(self.db)
        self.forgetting = Forgetter(self.db)

    @property
    def path(self) -> Path:
        return self.db.path

    def transaction(self):
        return self.db.transaction()

    def count(self, table: str, user_id: str | None = None) -> int:
        if table not in _COUNTABLE:
            raise ValueError(table)
        if user_id is None:
            return int(self.db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
        return int(self.db.execute(f"SELECT COUNT(*) FROM {table} WHERE user_id = ?", (user_id,)).fetchone()[0])

    def close(self) -> None:
        self.db.close()

    def __enter__(self) -> "MemoryStore":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


__all__ = [
    "MemoryStore", "Database", "ConflictError", "now_iso", "note_id", "note_seq", "is_note_id",
    "TranscriptRepository", "NoteRepository", "PageRepository", "CoreMemoryRepository",
    "VectorRepository", "DreamRunRepository", "DeferredBatch", "DeferredBatchRepository", "Thread", "ThreadRepository", "Episode", "EpisodeRepository", "Storyline", "AnswerRepository", "GraphRepository", "normalise_name", "SkillRepository", "GLOBAL", "parse_skill_file", "Forgetter", "ForgetReport", "Compaction", "CompactionRepository",
]
