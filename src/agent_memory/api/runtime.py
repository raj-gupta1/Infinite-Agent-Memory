"""Process-wide state shared by requests: settings, model clients, jobs.

Requests are stateless: each gets its own MemorySystem (and SQLite
connection) built around the shared, thread-safe model and embedding
clients. Everything that must outlive a request lives in the database;
background jobs are the one exception (see JobManager).
"""

from __future__ import annotations

import logging
import threading
import uuid
from datetime import datetime, timezone
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from ..app import MemorySystem
from ..config import Settings
from ..dreaming.saver import MemorySaver
from ..embeddings import Embedder, make_embedder
from ..llm import LLM, make_llm
from ..storage import now_iso

_UNSET = object()
log = logging.getLogger("agent_memory.jobs")


class Runtime:
    def __init__(self, settings: Settings, *, llm: LLM | None = None, embedder: Embedder | None | object = _UNSET):
        self.settings = settings
        self._llm = llm
        self._embedder = embedder
        self._lock = threading.Lock()
        self.jobs = JobManager(self)
        self.saves = SaveRunner(self)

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

    def system(self) -> MemorySystem:
        """A request-scoped MemorySystem: own connection, shared clients (built on first use)."""
        return MemorySystem(self.settings, llm=_LazyLLM(self), embedder=_LazyEmbedder(self) if self.settings.resolved_embedder() != "none" else None)

    def close(self) -> None:
        self.saves.stop()
        self.jobs.shutdown()


class _LazyLLM:
    """Defers building the model client until a request actually needs it,
    so read-only endpoints work without an API key."""

    def __init__(self, runtime: Runtime):
        self._runtime = runtime

    @property
    def usage_log(self):
        return self._runtime.llm.usage_log

    def structured(self, **kwargs):
        return self._runtime.llm.structured(**kwargs)

    @property
    def supports_batch(self) -> bool:
        return bool(getattr(self._runtime.llm, "supports_batch", False))

    def submit_batch(self, requests):
        return self._runtime.llm.submit_batch(requests)

    def batch_state(self, batch_id: str):
        return self._runtime.llm.batch_state(batch_id)


class _LazyEmbedder:
    def __init__(self, runtime: Runtime):
        self._runtime = runtime

    @property
    def model(self) -> str:
        embedder = self._runtime.embedder
        return embedder.model if embedder is not None else "none"

    @property
    def usage(self) -> dict:
        embedder = self._runtime.embedder
        return embedder.usage if embedder is not None else {}

    def embed(self, texts):
        embedder = self._runtime.embedder
        if embedder is None:
            raise RuntimeError("no embedder configured")
        return embedder.embed(texts)


class JobManager:
    """Background jobs for slow work (dreaming), on a small thread pool.

    Job state is kept in memory: it is lost on restart, but the work itself is
    not (dreaming writes to the database, and a lost run is picked up by the
    next one because processed sessions are tracked). A production
    deployment would put this behind a durable queue.
    """

    def __init__(self, runtime: Runtime, workers: int = 2):
        self._runtime = runtime
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="memory-job")
        self._jobs: dict[str, dict] = {}
        self._lock = threading.Lock()

    def submit(self, kind: str, user_id: str, fn: Callable[[MemorySystem], dict]) -> dict:
        job = {"id": f"job_{uuid.uuid4().hex[:12]}", "kind": kind, "user_id": user_id, "status": "queued",
               "created_at": now_iso(), "finished_at": None, "result": None, "error": None}
        with self._lock:
            self._jobs[job["id"]] = job

        def run() -> None:
            self._update(job["id"], status="running")
            log.info("job %s started: %s for %s", job["id"], kind, user_id)
            try:
                with self._runtime.system() as system:
                    result = fn(system)
                self._update(job["id"], status="succeeded", result=result, finished_at=now_iso())
                log.info("job %s succeeded: %s for %s", job["id"], kind, user_id)
            except Exception as exc:  # the job records the failure; the server keeps running
                self._update(job["id"], status="failed", error=f"{type(exc).__name__}: {exc}", finished_at=now_iso())
                log.exception("job %s failed: %s for %s", job["id"], kind, user_id)

        self._pool.submit(run)
        return dict(job)

    def submit_task(self, kind: str, user_id: str, fn: Callable[[Callable[[str], None]], dict]) -> dict:
        """A job that reports progress lines as it goes (an evaluation run). One per kind at a time."""
        with self._lock:
            busy = next((j for j in self._jobs.values() if j["kind"] == kind and j["status"] in ("queued", "running")), None)
        if busy:
            raise ValueError(f"a {kind} job is already running ({busy['id']})")
        job = {"id": f"job_{uuid.uuid4().hex[:12]}", "kind": kind, "user_id": user_id, "status": "queued",
               "created_at": now_iso(), "finished_at": None, "result": None, "error": None, "progress": []}
        with self._lock:
            self._jobs[job["id"]] = job

        def report(line: str) -> None:
            with self._lock:
                lines = self._jobs[job["id"]]["progress"]
                lines.append(line)
                del lines[:-300]  # keep the latest lines

        def run() -> None:
            self._update(job["id"], status="running")
            log.info("job %s started: %s", job["id"], kind)
            try:
                self._update(job["id"], status="succeeded", result=fn(report), finished_at=now_iso())
                log.info("job %s succeeded: %s", job["id"], kind)
            except Exception as exc:  # recorded on the job; the server keeps running
                self._update(job["id"], status="failed", error=f"{type(exc).__name__}: {exc}", finished_at=now_iso())
                log.exception("job %s failed: %s", job["id"], kind)

        self._pool.submit(run)
        return dict(job)

    def get(self, job_id: str) -> dict | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return {**job, "progress": list(job.get("progress", []))} if job else None

    def _update(self, job_id: str, **fields: object) -> None:
        with self._lock:
            self._jobs[job_id].update(fields)

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)


def _age(iso: str) -> float:
    return (datetime.now(timezone.utc) - datetime.fromisoformat(iso)).total_seconds()


class SaveRunner:
    """Runs the memory saver's decisions (dreaming/saver.py) as background jobs.

    After each reply it asks the saver which chats to save; a sweep thread looks
    for idle chats. At most one save job per user is queued or running: a trigger
    that fires meanwhile reports that job instead of starting another, and what
    it wanted saved is caught by the next trigger.
    """

    def __init__(self, runtime: Runtime):
        self._runtime = runtime
        self._lock = threading.Lock()
        self._active: dict[str, str] = {}  # user id -> job id
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def active(self, user_id: str) -> dict | None:
        job_id = self._active.get(user_id)
        job = self._runtime.jobs.get(job_id) if job_id else None
        return job if job and job["status"] in ("queued", "running") else None

    def start(self, user_id: str, session_ids: list[str], reason: str) -> dict:
        from .routes.dreaming import dream_work  # here: the routes import this module

        with self._lock:
            busy = self.active(user_id)
            if busy:
                return busy
            job = self._runtime.jobs.submit("save", user_id, dream_work(user_id, "auto", session_ids=session_ids))
            self._active[user_id] = job["id"]
        log.info("save %s for %s: %d chat(s) (%s)", job["id"], user_id, len(session_ids), reason)
        return job

    def after_reply(self, system: MemorySystem, user_id: str, session_id: str) -> dict:
        """Start a save if the saver says so; return the chat's memory state for the reply."""
        decision = MemorySaver(system.store, self._runtime.settings).after_reply(user_id, session_id)
        job = self.start(user_id, decision.session_ids, decision.reason) if decision.session_ids else None
        return self.state(system, user_id, session_id, job=job, reason=decision.reason)

    def state(self, system: MemorySystem, user_id: str, session_id: str, *, job: dict | None = None,
              reason: str | None = None) -> dict:
        s = self._runtime.settings
        job = job or self.active(user_id)
        chat = MemorySaver(system.store, s).state(session_id)
        idle_save_in = None  # when the idle sweep will have saved this chat, if it will
        if (s.save_mode != "manual" and s.save_sweep_seconds > 0 and chat.unsaved_tokens >= s.save_min_tokens
                and chat.last_turn_at and job is None):
            since = (datetime.now(timezone.utc) - datetime.fromisoformat(chat.last_turn_at)).total_seconds()
            idle_save_in = max(0, int(s.save_idle_seconds + s.save_sweep_seconds - since))
        return {**chat.as_dict(), "saving": job is not None, "job_id": job["id"] if job else None,
                "reason": reason, "mode": s.save_mode, "idle_save_in_seconds": idle_save_in}

    def sweep(self) -> list[dict]:
        """Save chats that went idle with enough unsaved conversation (also leftovers after a restart),
        and finish scheduled deep passes whose Batch API results may be back."""
        s = self._runtime.settings
        with self._runtime.system() as system:
            due = MemorySaver(system.store, s).idle()
            batch_users = sorted({b.user_id for b in system.store.batches.pending()
                                  if not b.checked_at or _age(b.checked_at) >= s.batch_poll_seconds})
        jobs = [self.start(user_id, ids, "idle") for user_id, ids in due.items()]
        return jobs + [self.start_collect(user_id) for user_id in batch_users]

    def start_collect(self, user_id: str) -> dict:
        """A background job that applies finished Batch API results (shares the user's save slot)."""
        from .routes.dreaming import collect_work

        with self._lock:
            busy = self.active(user_id)
            if busy:
                return busy
            job = self._runtime.jobs.submit("collect", user_id, collect_work(user_id, self._runtime.settings.batch_poll_seconds))
            self._active[user_id] = job["id"]
        return job

    def start_sweeper(self) -> None:
        s = self._runtime.settings
        if s.save_sweep_seconds <= 0 or (s.save_mode == "manual" and not s.deep_batch_api) or self._thread is not None:
            return

        def loop() -> None:
            while not self._stop.wait(s.save_sweep_seconds):
                try:
                    self.sweep()
                except Exception:  # a failed sweep is logged; the next one tries again
                    log.exception("memory save sweep failed")

        self._thread = threading.Thread(target=loop, name="memory-save-sweep", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
