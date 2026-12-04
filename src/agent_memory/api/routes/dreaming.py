"""Run the Dreaming agent on demand, synchronously or as a background job."""

from __future__ import annotations

from collections.abc import Callable

from fastapi import APIRouter, Response, status
from fastapi.responses import StreamingResponse

from ...app import MemorySystem
from ...dreaming.saver import user_lock
from ...meter import metered
from ...tracing import Trace
from ..deps import RuntimeDep, System
from ..errors import NotFound
from ..schemas import DreamRequest, DreamResult, DreamRuns, Job
from ..streaming import SSE_RESPONSES, stream

router = APIRouter(tags=["dreaming"])


def dream_work(user_id: str, mode: str, trace: Trace | None = None,
               session_ids: list[str] | None = None) -> Callable[[MemorySystem], dict]:
    """One dreaming use case: `none`, `light`, `deep` (light then deep) or `auto` (the scheduler decides)."""
    def run(system: MemorySystem) -> dict:
        if mode == "none":
            return {"user_id": user_id, "mode": "none", "decision": None, "runs": []}
        if mode == "auto":
            outcome = system.end_session(user_id, trace, session_ids)
            return {"user_id": user_id, "mode": mode, "decision": outcome.as_dict(), "runs": [r.as_dict() for r in outcome.runs]}
        if mode == "light":
            runs = [system.dreamer.light_pass(user_id, session_ids, trace=trace)]
            system.sync_index(user_id, trace)
        else:
            runs = system.dream(user_id, deep=True, trace=trace)
        return {"user_id": user_id, "mode": mode, "decision": None, "runs": [r.as_dict() for r in runs]}

    def work(system: MemorySystem) -> dict:
        # one save per user at a time (a background save and "save now" would read the same turns)
        with user_lock(user_id), metered() as meter:  # the whole memory update: passes and the vector index
            out = run(system)
        out["meter"] = meter.summary()
        if trace is not None:
            trace.emit("meter", "Calls and tokens", **out["meter"])
        return out
    return work


def collect_work(user_id: str, min_interval: float = 0) -> Callable[[MemorySystem], dict]:
    """Finish the user's scheduled deep passes whose Batch API results are back."""
    def work(system: MemorySystem) -> dict:
        with user_lock(user_id), metered() as meter:
            runs = system.collect_batches(user_id, min_interval=min_interval)
        return {"user_id": user_id, "mode": "collect", "decision": None, "runs": [r.as_dict() for r in runs],
                "meter": meter.summary()}
    return work


@router.post("/users/{user_id}/dream", response_model=DreamResult | Job,
             responses={202: {"model": Job, "description": "queued as a background job"}},
             summary="Run dreaming for a user")
def dream(user_id: str, body: DreamRequest, system: System, runtime: RuntimeDep, response: Response) -> DreamResult | Job:
    """`deep` (default) runs the light pass then the deep pass (verify, pages, skills,
    injected context); `light` only extracts notes; `auto` lets the scheduler decide.
    Set `background: true` for a 202 with a job id to poll."""
    work = dream_work(user_id, body.mode, session_ids=body.session_ids)
    if body.background:
        response.status_code = status.HTTP_202_ACCEPTED
        return Job(**runtime.jobs.submit(f"dream:{body.mode}", user_id, work))
    return DreamResult(**work(system))


@router.post("/users/{user_id}/dream/stream", response_class=StreamingResponse, responses=SSE_RESPONSES,
             summary="Run dreaming and watch each step live (SSE)")
def dream_stream(user_id: str, body: DreamRequest, runtime: RuntimeDep) -> StreamingResponse:
    """Same as `dream`, streamed as server-sent events: the scheduler decision (`auto`),
    each extracted session with its proposed, applied and rejected operations, the
    verification verdicts, pages, skills, the recompiled injected context and the
    index update; then `done` with the `DreamResult`. `background` is ignored."""
    return stream(runtime, lambda system, trace: dream_work(user_id, body.mode, trace, body.session_ids)(system))


@router.get("/users/{user_id}/dream/runs", response_model=DreamRuns, summary="Dreaming history and scheduler state")
def dream_runs(user_id: str, system: System) -> DreamRuns:
    """Every dreaming run with its stats and one-line summary (newest first), the
    scheduler's learned threshold, the signals it would decide on right now, and
    a rough input-token estimate for running both passes now (no model calls)."""
    scheduler = system.scheduler
    signals = scheduler.signals(user_id)
    decision = scheduler.decide(user_id)
    return DreamRuns(runs=list(reversed(system.store.runs.for_user(user_id))), policy=scheduler.policy.name,
                     threshold=scheduler.threshold(user_id), state=system.store.runs.scheduler_state(user_id),
                     signals={**signals.__dict__, "debt": round(signals.debt, 2)},
                     next_decision={"light": decision.light, "deep": decision.deep, "reason": decision.reason},
                     estimate=system.dreamer.estimate(user_id),
                     batches=[b.as_dict() for b in system.store.batches.for_user(user_id)],
                     batch_api=system.settings.deep_batch_api)


@router.get("/jobs/{job_id}", response_model=Job, summary="Background job status")
def job(job_id: str, runtime: RuntimeDep) -> Job:
    found = runtime.jobs.get(job_id)
    if found is None:
        raise NotFound(f"job {job_id}")
    return Job(**found)
