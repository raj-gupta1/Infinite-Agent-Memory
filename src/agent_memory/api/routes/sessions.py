"""Ingestion and live sessions: log turns, answer with memory, end sessions."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Annotated

from fastapi import APIRouter, Query, Response, status

from ...domain import Session
from ...ingestion import log_turn
from ..deps import RuntimeDep, System
from ..schemas import (
    CompactionState,
    DreamResult,
    EndSession,
    ForgetResult,
    IngestRequest,
    IngestResult,
    Job,
    MessageCreate,
    MessageResult,
    SessionCreate,
    SessionDetail,
    SessionList,
    SessionSummary,
)
from .common import answer_out, require_session, session_summary

router = APIRouter(tags=["sessions"])


@router.post("/ingest", response_model=IngestResult, tags=["ingestion"],
             summary="Load past sessions into memory (idempotent)")
def ingest(body: IngestRequest, system: System) -> IngestResult:
    """Append sessions and their turns to the transcript layer. Re-sending the same
    sessions adds nothing; a different turn under an existing id is a 409."""
    return IngestResult(**system.ingest(body.sessions).as_dict())


@router.post("/users/{user_id}/sessions", response_model=SessionSummary, status_code=status.HTTP_201_CREATED,
             summary="Start a live session")
def create_session(user_id: str, body: SessionCreate, system: System) -> SessionSummary:
    now = datetime.now(timezone.utc).replace(microsecond=0)
    session = Session(id=body.session_id or f"api-{now.strftime('%Y%m%dT%H%M%S')}-{user_id}"[:120],
                      user_id=user_id, started_at=body.started_at or now.isoformat())
    with system.store.transaction():
        system.store.transcripts.add_session(session)
    return session_summary(system, system.store.transcripts.get_session(session.id) or session)


@router.get("/users/{user_id}/sessions", response_model=SessionList, summary="List a user's sessions")
def list_sessions(user_id: str, system: System, limit: Annotated[int, Query(ge=1, le=500)] = 50,
                  offset: Annotated[int, Query(ge=0)] = 0) -> SessionList:
    sessions = system.store.transcripts.list_sessions(user_id)
    page = sessions[offset: offset + limit]
    return SessionList(items=[session_summary(system, s) for s in page], total=len(sessions), limit=limit, offset=offset)


@router.get("/users/{user_id}/sessions/{session_id}", response_model=SessionDetail,
            summary="A session's transcript and compaction state")
def get_session(user_id: str, session_id: str, system: System) -> SessionDetail:
    session = require_session(system, user_id, session_id)
    turns = system.store.transcripts.session_turns(session_id)
    latest = system.store.compactions.latest(session_id)
    compaction = (CompactionState(version=latest.version, summary=latest.summary, summarised_turn_ids=latest.turn_ids)
                  if latest else None)
    return SessionDetail(id=session.id, user_id=session.user_id, started_at=session.started_at, turns=len(turns),
                         transcript=turns, compaction=compaction)


@router.post("/users/{user_id}/sessions/{session_id}/messages", response_model=MessageResult,
             summary="Send a message in a live session")
def send_message(user_id: str, session_id: str, body: MessageCreate, system: System) -> MessageResult:
    """Logs the user's turn, answers it from memory (with claim-level citations and
    in-session compaction when the session is long), and logs the reply."""
    session = require_session(system, user_id, session_id)
    history = system.store.transcripts.session_turns(session_id)
    user_turn = log_turn(system.store, session, "user", body.content)
    answer = system.agent.answer(user_id, body.content, now=body.now or session.started_at, history=history,
                                 current_turn=user_turn)
    reply = log_turn(system.store, session, "assistant", answer.answer)
    record = system.store.answers.get(answer.id) if answer.id else None
    return MessageResult(user_turn_id=user_turn.id, reply_turn_id=reply.id, answer=answer_out(answer),
                         compaction=(record or {}).get("compaction") or {})


@router.post("/users/{user_id}/sessions/{session_id}/end", response_model=DreamResult | Job,
             responses={202: {"model": Job, "description": "dreaming queued as a background job"}},
             summary="End a session and let dreaming run")
def end_session(user_id: str, session_id: str, body: EndSession, system: System, runtime: RuntimeDep,
                response: Response) -> DreamResult | Job:
    """`auto` (default) lets the scheduler decide: the light pass always, the deep pass
    when memory debt says so. `light`/`deep` force a pass; `none` skips dreaming."""
    require_session(system, user_id, session_id)

    def work(sys_) -> dict:
        if body.dream == "none":
            return {"user_id": user_id, "mode": "none", "decision": None, "runs": []}
        if body.dream == "auto":
            outcome = sys_.end_session(user_id)
            return {"user_id": user_id, "mode": "auto", "decision": outcome.as_dict(), "runs": [r.as_dict() for r in outcome.runs]}
        runs = sys_.dream(user_id, deep=body.dream == "deep") if body.dream == "deep" else [sys_.dreamer.light_pass(user_id)]
        sys_.sync_index(user_id)
        return {"user_id": user_id, "mode": body.dream, "decision": None, "runs": [r.as_dict() for r in runs]}

    if body.background:
        response.status_code = status.HTTP_202_ACCEPTED
        return Job(**runtime.jobs.submit("end_session", user_id, work))
    return DreamResult(**work(system))


@router.delete("/users/{user_id}/sessions/{session_id}", response_model=ForgetResult, tags=["forgetting"],
               summary="Forget a session and everything derived from it")
def forget_session(user_id: str, session_id: str, system: System,
                   dry_run: Annotated[bool, Query(description="report only; nothing is deleted")] = True) -> ForgetResult:
    """Deletes the session's turns and cascades through notes, graph relations, pages,
    injected context, skills, answer records, compaction summaries and vectors.
    **Defaults to a dry run**: pass `dry_run=false` to delete."""
    require_session(system, user_id, session_id)
    return ForgetResult(**system.forget(user_id, session_id, dry_run=dry_run).as_dict())
