"""One-shot questions and provenance traces."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Query
from fastapi.responses import StreamingResponse

from ..deps import RuntimeDep, System
from ..errors import NotFound
from ..schemas import AnswerList, AnswerOut, AskRequest, Claim, Trace, TracedClaim
from ..streaming import SSE_RESPONSES, stream
from .common import answer_out

router = APIRouter(tags=["answers"])


@router.post("/users/{user_id}/ask", response_model=AnswerOut, summary="Answer a question from memory")
def ask(user_id: str, body: AskRequest, system: System) -> AnswerOut:
    """Every fact about past interactions in the reply is a claim with its source turn
    ids; statements that failed the provenance checks are listed under `removed`."""
    return answer_out(system.ask(user_id, body.question, now=body.now))


@router.post("/users/{user_id}/ask/stream", response_class=StreamingResponse, responses=SSE_RESPONSES,
             summary="Answer a question and watch the pipeline live (SSE)")
def ask_stream(user_id: str, body: AskRequest, runtime: RuntimeDep) -> StreamingResponse:
    """Same as `ask`, streamed as server-sent events (one `step` per pipeline step),
    then `done` with the `AnswerOut`."""
    return stream(runtime, lambda system, trace: answer_out(system.ask(user_id, body.question, now=body.now,
                                                                       trace=trace)).model_dump())


@router.get("/users/{user_id}/answers", response_model=AnswerList, summary="A user's answers, newest first")
def list_answers(user_id: str, system: System, limit: Annotated[int, Query(ge=1, le=500)] = 50,
                 offset: Annotated[int, Query(ge=0)] = 0) -> AnswerList:
    items, total = system.store.answers.for_user(user_id, limit, offset)
    return AnswerList(items=items, total=total, limit=limit, offset=offset)


@router.get("/users/{user_id}/answers/{answer_id}", response_model=Trace, summary="Trace an answer to its sources")
def trace(user_id: str, answer_id: str, system: System) -> Trace:
    store = system.store
    record = store.answers.get(answer_id)
    if record is None or record["user_id"] != user_id:
        raise NotFound(f"answer {answer_id} of user {user_id}")
    claims = [TracedClaim(text=c["text"], turn_ids=c["turn_ids"], sources=store.transcripts.get_turns(c["turn_ids"]),
                          notes=store.notes.from_turns(c["turn_ids"])) for c in record.get("claims", [])]
    return Trace(id=answer_id, user_id=user_id, question=record["question"], answer=record["answer"],
                 asked_at=record.get("asked_at"), claims=claims,
                 removed=[Claim(**c) for c in record.get("rejected_claims", [])], grounding=record.get("grounding") or {},
                 compaction=record.get("compaction"), tool_calls=record.get("tool_calls", []),
                 skills_loaded=record.get("skills_loaded", []), pipeline=record.get("pipeline", []), record=record)
