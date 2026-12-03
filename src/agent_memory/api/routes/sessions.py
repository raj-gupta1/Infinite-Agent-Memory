"""Ingestion and live sessions: log turns, answer with memory, end sessions."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Annotated

from fastapi import APIRouter, Query, Response, status
from fastapi.responses import StreamingResponse

from ...app import MemorySystem
from ...domain import Session
from ...ingestion import SessionInput, log_turn
from ...tracing import Trace
from ..deps import RuntimeDep, System
from ..streaming import SSE_RESPONSES, stream
from ..schemas import (
    CacheState,
    ThreadState,
    CompactRequest,
    CompactResult,
    DreamResult,
    EndSession,
    ForgetResult,
    AddMemory,
    AddMemoryResult,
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
from .common import (answer_out, compaction_state, context_state, current_thread, require_session, session_summary,
                     thread_compactions)
from .dreaming import dream_work

router = APIRouter(tags=["sessions"])


@router.post("/ingest", response_model=IngestResult, tags=["ingestion"],
             summary="Load past sessions into memory (idempotent)")
def ingest(body: IngestRequest, system: System) -> IngestResult:
    """Append sessions and their turns to the transcript layer. Re-sending the same
    sessions adds nothing; a different turn under an existing id is a 409."""
    return IngestResult(**system.ingest(body.sessions).as_dict())


@router.post("/users/{user_id}/memory", response_model=AddMemoryResult, status_code=status.HTTP_201_CREATED,
             tags=["ingestion"], summary="Add a note or document to memory")
def add_memory(user_id: str, body: AddMemory, system: System) -> AddMemoryResult:
    """Stores free text (notes, a pasted document) as a new session of the user, one turn per
    paragraph, so it is searchable at once and citable like any conversation. Run dreaming
    (light, with this `session_id`) to extract notes and graph relations from it."""
    now = datetime.now(timezone.utc).replace(microsecond=0)
    paragraphs = [p.strip() for p in body.text.replace("\r\n", "\n").split("\n\n") if p.strip()]
    title = (body.title or "").strip() or " ".join(paragraphs[0].split())[:60]
    session_id = f"doc-{now.strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:4]}"
    sessions = [SessionInput(session_id=session_id, user_id=user_id, started_at=now.isoformat(),
                             metadata={"kind": "document", "title": title},
                             turns=[{"role": "user", "content": p} for p in paragraphs])]
    report = system.ingest(sessions)
    return AddMemoryResult(session_id=session_id, turns_added=report.turns_added, title=title)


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
def get_session(user_id: str, session_id: str, system: System, runtime: RuntimeDep) -> SessionDetail:
    session = require_session(system, user_id, session_id)
    turns = system.store.transcripts.session_turns(session_id)
    summary = session_summary(system, session)
    context = context_state(system, session_id)
    memory = runtime.saves.state(system, user_id, session_id)
    of_turn = system.store.threads.of_turns(session_id, turns)
    threads = [ThreadState(id=t.label, title=t.title, turn_ids=[i for i, n in of_turn.items() if n == t.num])
               for t in system.store.threads.for_session(session_id)]
    return SessionDetail(**summary.model_dump(), transcript=turns, threads=threads, compaction=compaction_state(system, session_id),
                         compactions=thread_compactions(system, session_id), context=context, memory=memory, cache=cache_state(system, user_id, memory["last_turn_at"], context.tokens))


def cache_state(system: MemorySystem, user_id: str, last_turn_at: str | None, session_tokens: int) -> CacheState:
    ttl = system.settings.cache_ttl_seconds
    idle = int((datetime.now(timezone.utc) - datetime.fromisoformat(last_turn_at)).total_seconds()) if last_turn_at else None
    return CacheState(idle_seconds=idle, ttl_seconds=ttl, likely_expired=idle is not None and idle >= ttl,
                      prefix_tokens=system.agent.cached_prefix_tokens(user_id, session_tokens))


@router.post("/users/{user_id}/sessions/{session_id}/compact", response_model=CompactResult,
             summary="Compact a session now (like /compact)")
def compact_session(user_id: str, session_id: str, system: System, body: CompactRequest | None = None) -> CompactResult:
    """Folds everything but the last `keep_turns` turns into the session's cited running summary,
    whatever the budget. Long sessions are compacted automatically; this does it on request.
    The turns stay in the transcript and stay citable. In a chat with several topic threads,
    this compacts the current thread (the latest turn's); each thread has its own summary."""
    require_session(system, user_id, session_id)
    keep = (body or CompactRequest()).keep_turns
    num, turns = current_thread(system, session_id)
    before = system.store.compactions.latest(session_id, num)
    upto = before.upto_idx if before else -1
    pending = [t for t in turns if t.idx > upto]
    if len(pending) <= keep:
        return CompactResult(compacted=False, detail=f"nothing to compact: {len(pending)} turns since the last summary, {keep} kept verbatim",
                             compaction=compaction_state(system, session_id), context=context_state(system, session_id))
    result = system.agent.compactor.compact_now(session_id, turns, keep, thread=num)
    return CompactResult(compacted=result.compacted_now, detail=result.note or f"summary v{result.version} now stands in for {len(result.summary_turn_ids)} turns",
                         compaction=compaction_state(system, session_id), context=context_state(system, session_id))


@router.post("/users/{user_id}/sessions/{session_id}/messages", response_model=MessageResult,
             summary="Send a message in a live session")
def send_message(user_id: str, session_id: str, body: MessageCreate, system: System, runtime: RuntimeDep) -> MessageResult:
    """Logs the user's turn, answers it from memory (with claim-level citations and
    in-session compaction when the session is long), and logs the reply. Then the memory
    saver decides whether to save this chat (or chats the user left) in the background."""
    return _send(system, require_session(system, user_id, session_id), body, None, runtime)


@router.post("/users/{user_id}/sessions/{session_id}/messages/stream", response_class=StreamingResponse,
             responses=SSE_RESPONSES, summary="Send a message and watch the pipeline live (SSE)")
def send_message_stream(user_id: str, session_id: str, body: MessageCreate, system: System,
                        runtime: RuntimeDep) -> StreamingResponse:
    """Same as `messages`, streamed as server-sent events: one `step` event per pipeline
    step as it happens (turn logged, session context and compaction, each retrieval
    signal, fused evidence, prompt blocks, tool calls, the model's raw segments, the
    structural and grounding checks, the answer, reply logged), then `done` with the
    `MessageResult`."""
    session = require_session(system, user_id, session_id)  # 404 before the stream starts
    return stream(runtime, lambda sys_, trace: _send(sys_, session, body, trace, runtime).model_dump())


def _send(system: MemorySystem, session: Session, body: MessageCreate, trace: Trace | None, runtime) -> MessageResult:
    history = system.store.transcripts.session_turns(session.id)
    user_turn = log_turn(system.store, session, "user", body.content)
    if trace is not None:
        trace.emit("logged", "User turn logged", turn_id=user_turn.id, layer="transcripts (append-only)")
    answer = system.agent.answer(session.user_id, body.content, now=body.now or session.started_at, history=history,
                                 current_turn=user_turn, trace=trace)
    reply = log_turn(system.store, session, "assistant", answer.answer)
    if trace is not None:
        trace.emit("logged", "Reply logged", turn_id=reply.id, answer_id=answer.id, layer="transcripts (append-only)")
    record = system.store.answers.get(answer.id) if answer.id else None
    memory = runtime.saves.after_reply(system, session.user_id, session.id)
    if trace is not None:
        trace.emit("saver", "Memory saver", **memory)
    return MessageResult(user_turn_id=user_turn.id, reply_turn_id=reply.id, answer=answer_out(answer),
                         compaction=(record or {}).get("compaction") or {}, memory=memory,
                         thread=(record or {}).get("thread"))


@router.post("/users/{user_id}/sessions/{session_id}/end", response_model=DreamResult | Job,
             responses={202: {"model": Job, "description": "dreaming queued as a background job"}},
             summary="End a session and let dreaming run")
def end_session(user_id: str, session_id: str, body: EndSession, system: System, runtime: RuntimeDep,
                response: Response) -> DreamResult | Job:
    """`auto` (default) lets the scheduler decide: the light pass always, the deep pass
    when memory debt says so. `light`/`deep` force a pass; `none` skips dreaming."""
    require_session(system, user_id, session_id)
    work = dream_work(user_id, body.dream)

    if body.background:
        response.status_code = status.HTTP_202_ACCEPTED
        return Job(**runtime.jobs.submit("end_session", user_id, work))
    return DreamResult(**work(system))


@router.post("/users/{user_id}/sessions/{session_id}/end/stream", response_class=StreamingResponse,
             responses=SSE_RESPONSES, summary="End a session and watch dreaming live (SSE)")
def end_session_stream(user_id: str, session_id: str, body: EndSession, system: System,
                       runtime: RuntimeDep) -> StreamingResponse:
    """Same as `end`, streamed: the scheduler's decision, each session the light pass
    extracts (proposed, applied and rejected operations), each deep-pass step, the
    vector index update, then `done` with the `DreamResult`. `background` is ignored."""
    require_session(system, user_id, session_id)
    return stream(runtime, lambda sys_, trace: dream_work(user_id, body.dream, trace)(sys_))


@router.delete("/users/{user_id}/sessions/{session_id}", response_model=ForgetResult, tags=["forgetting"],
               summary="Forget a session and everything derived from it")
def forget_session(user_id: str, session_id: str, system: System,
                   dry_run: Annotated[bool, Query(description="report only; nothing is deleted")] = True) -> ForgetResult:
    """Deletes the session's turns and cascades through notes, graph relations, pages,
    injected context, skills, answer records, compaction summaries and vectors.
    **Defaults to a dry run**: pass `dry_run=false` to delete."""
    require_session(system, user_id, session_id)
    return ForgetResult(**system.forget(user_id, session_id, dry_run=dry_run).as_dict())
