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
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from ..app import MemorySystem
from ..config import Settings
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
