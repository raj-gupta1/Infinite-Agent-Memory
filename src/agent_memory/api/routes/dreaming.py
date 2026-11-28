"""Run the Dreaming agent on demand, synchronously or as a background job."""

from __future__ import annotations

from fastapi import APIRouter, Response, status

from ..deps import RuntimeDep, System
from ..errors import NotFound
from ..schemas import DreamRequest, DreamResult, Job

router = APIRouter(tags=["dreaming"])


def _dream(user_id: str, mode: str):
    def work(system) -> dict:
        if mode == "auto":
            outcome = system.end_session(user_id)
            return {"user_id": user_id, "mode": mode, "decision": outcome.as_dict(), "runs": [r.as_dict() for r in outcome.runs]}
        runs = system.dream(user_id, deep=mode == "deep")
        return {"user_id": user_id, "mode": mode, "decision": None, "runs": [r.as_dict() for r in runs]}
    return work


@router.post("/users/{user_id}/dream", response_model=DreamResult | Job,
             responses={202: {"model": Job, "description": "queued as a background job"}},
             summary="Run dreaming for a user")
def dream(user_id: str, body: DreamRequest, system: System, runtime: RuntimeDep, response: Response) -> DreamResult | Job:
    """`deep` (default) runs the light pass then the deep pass (verify, pages, skills,
    injected context); `light` only extracts notes; `auto` lets the scheduler decide.
    Set `background: true` for a 202 with a job id to poll."""
    work = _dream(user_id, body.mode)
    if body.background:
        response.status_code = status.HTTP_202_ACCEPTED
        return Job(**runtime.jobs.submit(f"dream:{body.mode}", user_id, work))
    return DreamResult(**work(system))


@router.get("/jobs/{job_id}", response_model=Job, summary="Background job status")
def job(job_id: str, runtime: RuntimeDep) -> Job:
    found = runtime.jobs.get(job_id)
    if found is None:
        raise NotFound(f"job {job_id}")
    return Job(**found)
