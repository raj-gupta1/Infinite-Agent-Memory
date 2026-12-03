"""Composition root: the one place that wires components together.

Every other module receives its dependencies (store, llm, retriever, ...)
through its constructor and never builds them itself, so components can be
swapped (another LLM backend, embedder, retrieval mode, dreaming policy) by
configuration, and tests can inject fakes.

    MemorySystem
      store      storage.MemoryStore           one SQLite file, one repository per layer
      llm        llm.make_llm(settings)        OpenAI | Claude | offline
      embedder   embeddings.make_embedder      text-embedding-3-small | offline | none
      index      embeddings.VectorIndex
      retriever  retrieval.Retriever           hybrid | bm25 | vector
      dreamer    dreaming.Dreamer              light + deep passes (verify, pages, skills, core)
      skill_gate dreaming.make_gate            replay | manual | auto
      scheduler  dreaming.DreamScheduler       adaptive | fixed
      agent      agent.MemoryAgent             answers with provenance

Clients are created lazily, so commands that only read memory (notes, trace)
need no API key.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from functools import cached_property
from pathlib import Path
from typing import TypeVar

from .agent import MemoryAgent
from .concurrency import parallel_map
from .config import Settings
from .dreaming import Dreamer, DreamScheduler, DreamStats, SkillGate, make_gate
from .dreaming.scheduler import ScheduleOutcome
from .embeddings import Embedder, VectorIndex, make_embedder
from .ingestion import IngestReport, SessionInput, ingest_sessions, load_sessions
from .llm import LLM, make_llm
from .retrieval import Retriever
from .storage import MemoryStore
from .domain import Answer, Skill
from .tracing import NULL, Trace

T = TypeVar("T")
_UNSET = object()


class MemorySystem:
    def __init__(self, settings: Settings, *, store: MemoryStore | None = None, llm: LLM | None = None,
                 embedder: Embedder | None | object = _UNSET):
        self.settings = settings
        self.store = store or MemoryStore(settings.db_path)
        self._llm = llm
        self._embedder = embedder
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ components (built on first use)

    @property
    def llm(self) -> LLM:
        with self._lock:
            if self._llm is None:
                self._llm = make_llm(self.settings)
            return self._llm

    @property
    def embedder(self) -> Embedder | None:
        with self._lock:
            if self._embedder is _UNSET:
                self._embedder = make_embedder(self.settings)
            return self._embedder  # type: ignore[return-value]

    @cached_property
    def index(self) -> VectorIndex | None:
        embedder = self.embedder
        return VectorIndex(self.store, embedder) if embedder is not None else None

    @cached_property
    def retriever(self) -> Retriever:
        return Retriever(self.store, self.settings, self.index if self.settings.retrieval != "bm25" else None)

    @cached_property
    def skill_gate(self) -> SkillGate:
        def replay_answer(user_id: str, question: str, now: str | None, skills: list[Skill]) -> str:
            return self.agent.answer(user_id, question, now=now, save=False, skills=skills).answer

        return make_gate(self.settings, self.store, self.llm, replay_answer)

    @cached_property
    def dreamer(self) -> Dreamer:
        return Dreamer(self.store, self.llm, self.settings, self.skill_gate if self.settings.skills else None,
                       index=lambda: self.index)

    @cached_property
    def scheduler(self) -> DreamScheduler:
        return DreamScheduler(self.store, self.dreamer, self.settings)

    @cached_property
    def agent(self) -> MemoryAgent:
        self.seed_skills()
        return MemoryAgent(self.store, self.llm, self.settings, self.retriever)

    def seed_skills(self) -> list[Skill]:
        """Load built-in skills from settings.skills_dir (idempotent: unchanged files are skipped)."""
        if not self.settings.skills:
            return []
        return self.store.skills.sync_global(self.settings.skills_dir)

    # ------------------------------------------------------------------ use cases

    def ingest(self, source: str | Path | list[SessionInput]) -> IngestReport:
        sessions = load_sessions(source) if isinstance(source, (str, Path)) else source
        return ingest_sessions(self.store, sessions)

    def dream(self, user_id: str, *, deep: bool = True, trace: Trace | None = None) -> list[DreamStats]:
        """Run the passes now (light, then deep unless deep=False), then index."""
        runs = self.dreamer.run(user_id, deep=deep, trace=trace)
        self.sync_index(user_id, trace)
        return runs

    def end_session(self, user_id: str, trace: Trace | None = None, session_ids: list[str] | None = None) -> ScheduleOutcome:
        """What to do when a session ends (or the memory saver saves a batch): the scheduler
        decides which passes run. `session_ids` limits the light pass to those chats."""
        outcome = self.scheduler.run(user_id, trace if trace is not None else NULL, session_ids)
        if outcome.runs:
            self.sync_index(user_id, trace)
        return outcome

    def collect_batches(self, user_id: str, trace: Trace | None = None, min_interval: float = 0) -> list[DreamStats]:
        """Finish scheduled deep passes whose Batch API results are back (see dreaming/deferred.py)."""
        runs = self.scheduler.collect(user_id, trace if trace is not None else NULL, min_interval)
        if runs:
            self.sync_index(user_id, trace)
        return runs

    def sync_index(self, user_id: str, trace: Trace | None = None) -> dict[str, int]:
        if self.index is None:
            return {}
        if trace is None:
            return self.index.sync(user_id)
        with trace.span("index", "Update vector index", embedder=self.settings.resolved_embedder()) as out:
            out["embedded"] = self.index.sync(user_id)
        return out["embedded"]

    def ask(self, user_id: str, question: str, *, now: str | None = None, trace: Trace | None = None) -> Answer:
        return self.agent.answer(user_id, question, now=now, trace=trace)

    def forget(self, user_id: str, session_id: str | None = None, *, dry_run: bool = False):
        """Delete a session (or the whole user) and everything derived from it."""
        if session_id is not None:
            session = self.store.transcripts.get_session(session_id)
            if session is None or session.user_id != user_id:
                raise ValueError(f"user {user_id} has no session {session_id}")
            report = self.store.forgetting.forget_session(session_id, dry_run=dry_run)
        else:
            report = self.store.forgetting.forget_user(user_id, dry_run=dry_run)
        if self.index is not None and not dry_run:
            self.index.forget_cache(user_id)
        return report

    def usage(self) -> dict:
        out: dict = {"llm": self._llm.usage_log.as_dict() if self._llm is not None else {}}
        if self._embedder not in (_UNSET, None):
            out["embeddings"] = dict(self._embedder.usage)  # type: ignore[union-attr]
        return out

    # ------------------------------------------------------------------ lifecycle

    def close(self) -> None:
        self.store.close()

    def __enter__(self) -> "MemorySystem":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def for_each_user(settings: Settings, user_ids: list[str], fn: Callable[[MemorySystem, str], T], *,
                  workers: int | None = None, llm: LLM | None = None, embedder: Embedder | None | object = _UNSET) -> list[T]:
    """Run `fn(system, user_id)` for many users in parallel.

    Users are independent, so this is where throughput comes from (e.g.
    dreaming or answering a benchmark's many haystacks). Each worker gets its
    own MemorySystem and SQLite connection on the same file (WAL lets them
    read concurrently; writes queue on the lock). The model client and
    embedder are shared, so usage is counted once.
    """
    shared = MemorySystem(settings, llm=llm, embedder=embedder)
    model, emb = shared.llm, shared.embedder
    shared.seed_skills()  # once, before workers start, so they never race to seed
    shared.close()

    def work(user_id: str) -> T:
        with MemorySystem(settings, llm=model, embedder=emb) as system:
            return fn(system, user_id)

    return parallel_map(work, user_ids, workers if workers is not None else settings.concurrency)
