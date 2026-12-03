"""Helpers shared by routers: ownership checks and response shaping."""

from __future__ import annotations

from ...app import MemorySystem
from ...domain import Answer, Session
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


def compaction_state(system: MemorySystem, session_id: str) -> CompactionState | None:
    latest = system.store.compactions.latest(session_id)
    return CompactionState(version=latest.version, summary=latest.summary, summarised_turn_ids=latest.turn_ids) if latest else None


def context_state(system: MemorySystem, session_id: str) -> ContextState:
    turns = system.store.transcripts.session_turns(session_id)
    latest = system.store.compactions.latest(session_id)
    upto = latest.upto_idx if latest else -1
    verbatim = [t for t in turns if t.idx > upto]
    summary_tokens = estimate_tokens(latest.summary) if latest else 0
    return ContextState(tokens=summary_tokens + sum(estimate_tokens(t.content) + 8 for t in verbatim),
                        budget_tokens=system.settings.history_budget_tokens, summary_tokens=summary_tokens,
                        verbatim_turns=len(verbatim), summarised_turns=len(latest.turn_ids) if latest else 0)


def session_summary(system: MemorySystem, session: Session) -> SessionSummary:
    turns = system.store.transcripts.session_turns(session.id)
    first = session.metadata.get("title") or next((t.content for t in turns if t.role == "user"), None)
    title = (" ".join(first.split())[:77] + ("…" if len(" ".join(first.split())) > 77 else "")) if first else None
    kind = "document" if session.metadata.get("kind") == "document" else "chat"
    return SessionSummary(id=session.id, user_id=session.user_id, started_at=session.started_at, turns=len(turns),
                          title=title, last_at=turns[-1].ts if turns else None, kind=kind)
