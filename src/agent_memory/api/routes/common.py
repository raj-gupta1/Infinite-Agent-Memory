"""Helpers shared by routers: ownership checks and response shaping."""

from __future__ import annotations

from ...app import MemorySystem
from ...domain import Answer, Session, Turn
from ..errors import NotFound
from ...config import estimate_tokens
from ..schemas import AnswerOut, CompactionState, ContextState, SessionSummary


def require_session(system: MemorySystem, user_id: str, session_id: str) -> Session:
    """404 unless the session exists AND belongs to this user (no cross-user reads)."""
    session = system.store.transcripts.get_session(session_id)
    if session is None or session.user_id != user_id:
        raise NotFound(f"session {session_id} of user {user_id}")
    return session


def answer_out(answer: Answer) -> AnswerOut:
    return AnswerOut(id=answer.id, answer=answer.answer, abstained=answer.abstained, claims=answer.claims,
                     removed=answer.rejected_claims, evidence_turn_ids=answer.evidence_turn_ids,
                     meter=answer.meter)


def current_thread(system: MemorySystem, session_id: str) -> tuple[int, list[Turn]]:
    """The thread compaction works on now, and its turns. With several topic threads that
    is the thread of the latest turn (each thread is compacted on its own); otherwise the
    whole session (thread 1 if the chat has its one thread, 0 when threads never ran)."""
    turns = system.store.transcripts.session_turns(session_id)
    threads = system.store.threads.for_session(session_id)
    if len(threads) < 2 or not turns:
        return (1 if threads else 0), turns
    of_turn = system.store.threads.of_turns(session_id, turns)
    num = of_turn.get(turns[-1].id, threads[0].num)
    return num, [t for t in turns if of_turn.get(t.id) == num]


def _label(system: MemorySystem, session_id: str, num: int) -> str | None:
    return f"T{num}" if num and len(system.store.threads.for_session(session_id)) > 1 else None


def compaction_state(system: MemorySystem, session_id: str) -> CompactionState | None:
    num, _ = current_thread(system, session_id)
    latest = system.store.compactions.latest(session_id, num)
    return CompactionState(version=latest.version, summary=latest.summary, summarised_turn_ids=latest.turn_ids,
                           thread=_label(system, session_id, num)) if latest else None


def thread_compactions(system: MemorySystem, session_id: str) -> list[CompactionState]:
    """With several topic threads, the latest summary of each; empty otherwise."""
    if len(system.store.threads.for_session(session_id)) < 2:
        return []
    return [CompactionState(version=c.version, summary=c.summary, summarised_turn_ids=c.turn_ids,
                            thread=f"T{max(1, c.thread)}") for c in system.store.compactions.latest_by_thread(session_id)]


def context_state(system: MemorySystem, session_id: str) -> ContextState:
    num, turns = current_thread(system, session_id)
    latest = system.store.compactions.latest(session_id, num)
    upto = latest.upto_idx if latest else -1
    verbatim = [t for t in turns if t.idx > upto]
    summary_tokens = estimate_tokens(latest.summary) if latest else 0
    return ContextState(tokens=summary_tokens + sum(estimate_tokens(t.content) + 8 for t in verbatim),
                        budget_tokens=system.settings.history_budget_tokens, summary_tokens=summary_tokens,
                        verbatim_turns=len(verbatim), summarised_turns=len(latest.turn_ids) if latest else 0,
                        thread=_label(system, session_id, num))


def session_summary(system: MemorySystem, session: Session) -> SessionSummary:
    turns = system.store.transcripts.session_turns(session.id)
    first = session.metadata.get("title") or next((t.content for t in turns if t.role == "user"), None)
    title = (" ".join(first.split())[:77] + ("…" if len(" ".join(first.split())) > 77 else "")) if first else None
    kind = "document" if session.metadata.get("kind") == "document" else "chat"
    return SessionSummary(id=session.id, user_id=session.user_id, started_at=session.started_at, turns=len(turns),
                          title=title, last_at=turns[-1].ts if turns else None, kind=kind)
