"""Liveness and readiness probes (no authentication)."""

from __future__ import annotations

from fastapi import APIRouter

from ... import __version__
from ..deps import RuntimeDep
from ..schemas import Health, Ready

router = APIRouter(tags=["health"])


@router.get("/healthz", response_model=Health, summary="Liveness: the process is up")
def healthz() -> Health:
    return Health(version=__version__)


@router.get("/readyz", response_model=Ready, summary="Readiness: the database is reachable")
def readyz(runtime: RuntimeDep) -> Ready:
    s = runtime.settings
    try:
        with runtime.system() as system:
            system.store.db.execute("SELECT 1").fetchone()
        ok = True
    except Exception:
        ok = False
    return Ready(status="ready" if ok else "not_ready", database=ok, llm=s.llm, model=s.resolved_model(),
                 embedder=s.resolved_embedder(), missing_credentials=s.missing_credentials())
