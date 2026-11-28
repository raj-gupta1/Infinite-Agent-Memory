"""Read what memory holds: notes, graph, pages, injected context, stats; forget a user."""

from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, Query

from ..deps import System
from ..errors import NotFound
from ..schemas import CoreMemory, ForgetResult, GraphView, NoteDetail, NoteList, Page, Stats, Turn, UserSummary

router = APIRouter(tags=["memory"])


@router.get("/users", response_model=list[UserSummary], summary="Users with memory")
def users(system: System) -> list[UserSummary]:
    store = system.store
    return [UserSummary(user_id=u, **{t: store.count(t, u) for t in ("sessions", "turns", "notes")})
            for u in store.transcripts.list_users()]


@router.get("/users/{user_id}/turns", response_model=list[Turn], summary="Transcript turns by id")
def turns(user_id: str, system: System,
          ids: Annotated[str, Query(description="comma-separated turn ids, e.g. a cited claim's turn_ids")]) -> list[Turn]:
    """Look up the turns behind citations. Turns of other users are left out."""
    wanted = [i.strip() for i in ids.split(",") if i.strip()][:200]
    return [t for t in system.store.transcripts.get_turns(wanted) if t.user_id == user_id]


@router.get("/users/{user_id}/notes", response_model=NoteList, summary="List memory notes")
def list_notes(user_id: str, system: System, status: Literal["active", "all"] = "active",
               limit: Annotated[int, Query(ge=1, le=1000)] = 100, offset: Annotated[int, Query(ge=0)] = 0) -> NoteList:
    notes = system.store.notes.for_user(user_id, status=None if status == "all" else "active")
    return NoteList(items=notes[offset: offset + limit], total=len(notes), limit=limit, offset=offset)


@router.get("/users/{user_id}/notes/{note_id}", response_model=NoteDetail, summary="A note, its source turns and history")
def get_note(user_id: str, note_id: str, system: System) -> NoteDetail:
    note = system.store.notes.get(note_id)
    if note is None or note.user_id != user_id:
        raise NotFound(f"note {note_id} of user {user_id}")
    return NoteDetail(note=note, sources=system.store.transcripts.get_turns(note.source_turn_ids),
                      history=system.store.notes.history(note_id))


@router.get("/users/{user_id}/graph", response_model=GraphView, summary="The memory graph (or a query's neighbourhood)")
def graph(user_id: str, system: System, query: str | None = None,
          status: Literal["active", "all"] = "active") -> GraphView:
    g = system.store.graph
    if query:
        relations = g.neighbourhood(user_id, query, hops=system.settings.graph_hops)
        ids = {i for r in relations for i in (r.subject_id, r.object_id) if i}
        entities = [e for e in g.entities_for_user(user_id) if e.id in ids]
    else:
        relations = g.relations_for_user(user_id, status=None if status == "all" else "active")
        entities = g.entities_for_user(user_id)
    return GraphView(entities=entities, relations=relations)


@router.get("/users/{user_id}/pages", response_model=list[Page], summary="Wiki pages")
def pages(user_id: str, system: System) -> list[Page]:
    return system.store.pages.for_user(user_id)


@router.get("/users/{user_id}/core", response_model=CoreMemory, summary="The injected context")
def core(user_id: str, system: System) -> CoreMemory:
    current = system.store.core.get(user_id)
    if current is None:
        raise NotFound(f"injected context of user {user_id}")
    return current


@router.get("/users/{user_id}/stats", response_model=Stats, summary="Counts per layer")
def stats(user_id: str, system: System) -> Stats:
    return Stats(**{t: system.store.count(t, user_id) for t in ("sessions", "turns", "notes", "pages", "answers")})


@router.delete("/users/{user_id}", response_model=ForgetResult, tags=["forgetting"], summary="Forget a user entirely")
def forget_user(user_id: str, system: System,
                dry_run: Annotated[bool, Query(description="report only; nothing is deleted")] = True) -> ForgetResult:
    """Deletes every session of the user and everything derived from it.
    **Defaults to a dry run**: pass `dry_run=false` to delete."""
    return ForgetResult(**system.forget(user_id, dry_run=dry_run).as_dict())
