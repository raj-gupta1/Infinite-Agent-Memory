"""HTTP API (FastAPI): create_app() builds the service.

    uv run agent-memory serve                    # http://127.0.0.1:8000, docs at /docs
    uv run uvicorn --factory agent_memory.api:create_app

Design:
- versioned resources under /v1, scoped per user (/v1/users/{user_id}/...);
  every lookup checks ownership, so ids from another user are 404
- stateless requests: each gets its own MemorySystem/SQLite connection, the
  model and embedding clients are shared; all session state is in the
  database, so restarts and multiple workers are safe
- errors are RFC 7807 problem documents carrying the request id
- optional API key (AGENT_MEMORY_API_KEY), health and readiness probes,
  X-Request-ID and X-Process-Time-Ms on every response
- slow work (dreaming) can run as a background job (202 + poll /v1/jobs/{id})
- the pipeline of any answer or dreaming run can be streamed live (SSE)
- a web console at /ui (static files; a client of this same API)
"""

from __future__ import annotations

import logging
import os
import time
import uuid
from contextlib import asynccontextmanager

from pathlib import Path

from fastapi import Depends, FastAPI, Request
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from .. import __version__
from ..config import Settings, load_dotenv
from ..logs import setup_logging
from . import errors
from .deps import require_api_key
from .routes import answers, dreaming, evaluation, health, memory, sessions, skills
from .runtime import Runtime

TAGS = [
    {"name": "ingestion", "description": "Load past sessions into the transcript layer."},
    {"name": "sessions", "description": "Live sessions: send messages, get answers from memory, end sessions."},
    {"name": "answers", "description": "Ask from memory, and trace any answer to the turns behind each claim."},
    {"name": "memory", "description": "Inspect notes, the memory graph, wiki pages, the injected context."},
    {"name": "skills", "description": "Procedural memory: built-in and learned skills, approvals."},
    {"name": "dreaming", "description": "Run the Dreaming agent; poll background jobs."},
    {"name": "forgetting", "description": "Delete a session or a user and everything derived from it (dry run by default)."},
    {"name": "evaluation", "description": "LongMemEval results written by `agent-memory eval run` (read-only)."},
    {"name": "health", "description": "Liveness and readiness probes."},
]

DESCRIPTION = """Persistent, provenance-first memory for an LLM agent.

Every fact about past interactions in an answer is returned as a **claim** with the ids of the
transcript turns that support it; statements that fail the provenance checks are listed under
`removed`. Long live sessions are compacted automatically, with citations.

Every answer stores its **pipeline** (one trace event per step: compaction, each retrieval signal,
fusion, prompt blocks, tool calls, raw segments, provenance checks). The `.../stream` endpoints
send those events live as server-sent events. A web console that uses this API is served at `/ui`.

Authentication: if the server sets `AGENT_MEMORY_API_KEY`, send it as `Authorization: Bearer <key>`
or `X-API-Key: <key>`. Errors use `application/problem+json` (RFC 7807).
"""


log = logging.getLogger("agent_memory.api")

def create_app(settings: Settings | None = None, runtime: Runtime | None = None) -> FastAPI:
    if runtime is None:
        if settings is None:
            load_dotenv()
            settings = Settings.from_env()
        runtime = Runtime(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        path = setup_logging()  # here, not earlier: uvicorn resets its loggers when it starts
        log.info("server started: backend %s, model %s, database %s, log file %s", runtime.settings.llm,
                 runtime.settings.resolved_model(), runtime.settings.db_path, path or "off")
        if not (Path.cwd() / "evals").is_dir() and "AGENT_MEMORY_EVALS_DIR" not in os.environ:
            log.warning("started in %s, which is not the project folder (no evals/ here): .env, eval configs (evals/), "
                        "results (runs/) and relative database paths are all looked up in this folder. "
                        "Start the server from the project folder.", Path.cwd())
        missing = runtime.settings.missing_credentials()
        if missing:  # .env is read from the folder the server starts in; say which one, so a wrong folder is obvious
            env = Path.cwd() / ".env"
            log.warning("%s not set, so model calls will fail. The server reads .env from the folder it was started in: "
                        "%s (%s). Start the server from the project folder, or export the key in the shell.",
                        ", ".join(missing), env, "found, but without that key" if env.is_file() else "not found")
        with runtime.system() as system:
            system.seed_skills()
        runtime.saves.start_sweeper()  # saves chats that go idle (and leftovers from before a restart)
        yield
        log.info("server stopping")
        runtime.close()

    app = FastAPI(title="Infinite Agent Memory API", version=__version__, description=DESCRIPTION,
                  openapi_tags=TAGS, lifespan=lifespan)
    app.state.runtime = runtime

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        request.state.request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        started = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
        response.headers["X-Process-Time-Ms"] = f"{(time.perf_counter() - started) * 1000:.1f}"
        return response

    errors.install(app)
    app.include_router(health.router)
    protected = [Depends(require_api_key)]
    for module in (sessions, answers, memory, skills, dreaming, evaluation):
        app.include_router(module.router, prefix="/v1", dependencies=protected)

    app.mount("/ui", StaticFiles(directory=UI_DIR, html=True), name="ui")

    @app.get("/", include_in_schema=False)
    def home() -> RedirectResponse:
        return RedirectResponse("/ui/")

    return app


UI_DIR = Path(__file__).resolve().parent.parent / "ui"
