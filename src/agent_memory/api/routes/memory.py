"""Read what memory holds: notes, graph, pages, storylines, injected context, stats; forget a user."""

from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, Query

from ..deps import System
from ..errors import NotFound
from ..schemas import (CoreMemory, EpisodeOut, ForgetResult, GraphView, NoteDetail, NoteList, Page, Stats, StorylineList,
                       StorylineOut, Turn, UserSummary)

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


@router.get("/users/{user_id}/storylines", response_model=StorylineList, summary="Storylines and their episodes")
def storylines(user_id: str, system: System) -> StorylineList:
    """Each topic thread of a session is an episode (titled by the light pass); the deep pass
    links episodes on the same topic across sessions into storylines, and wiki pages tell
    an entity's history storyline by storyline."""
    store = system.store
    out: dict[int, list[EpisodeOut]] = {}
    unlinked = []
    for e in store.episodes.for_user(user_id):
        notes = [n.id for n in store.notes.from_turns(e.turn_ids) if n.user_id == user_id and n.status == "active"]
        item = EpisodeOut(id=e.id, session_id=e.session_id, thread=f"T{e.thread}", title=e.title, date=e.date,
                          note_ids=notes, turns=len(e.turn_ids))
        if e.storyline is None:
            unlinked.append(item)
        else:
            out.setdefault(e.storyline, []).append(item)
    stories = [StorylineOut(id=s.id, title=s.title, entities=sorted(s.entities), episodes=out[s.seq])
               for s in store.episodes.storylines(user_id) if s.seq in out]
    stories.sort(key=lambda s: (-len(s.episodes), s.episodes[0].date or ""))
    return StorylineList(storylines=stories, unlinked=unlinked)


@router.get("/users/{user_id}/core", response_model=CoreMemory, summary="The injected context")
def core(user_id: str, system: System) -> CoreMemory:
    current = system.store.core.get(user_id)
    if current is None:
        raise NotFound(f"injected context of user {user_id}")
    return current


@router.get("/users/{user_id}/activity", summary="What memory did, newest first")
def activity(user_id: str, system: System, limit: Annotated[int, Query(ge=1, le=200)] = 60) -> dict:
    """One timeline of how memory works for this user: each answer (with the injected-context
    version its prompt carried and how much evidence it used), each dreaming run with the notes
    it added, changed or dropped, notes the agent saved itself, and each new version of the
    injected context with the previous one to compare."""
    store = system.store
    items: list[dict] = []
    answers, _ = store.answers.for_user(user_id, limit, 0)
    for a in answers:
        rec = store.answers.get(a["id"]) or {}
        context = next((e["data"] for e in rec.get("pipeline", []) if e.get("step") == "context"), {})
        items.append({"type": "answer", "at": rec.get("created_at") or rec.get("asked_at"), **a,
                      "core_version": rec.get("core_version"), "evidence_turns": len(rec.get("evidence_turn_ids", [])),
                      "evidence_notes": len(rec.get("evidence_note_ids", [])), "tool_calls": len(rec.get("tool_calls", [])),
                      "prompt_tokens": {b["name"]: b["tokens"] for b in context.get("blocks", [])}})
    runs = {r["id"]: r for r in store.runs.for_user(user_id)}
    by_run: dict[str, list[dict]] = {}
    for change in store.notes.recent_changes(user_id, limit * 4):
        note = change["note"]
        entry = {"note_id": change["note_id"], "op": change["op"], "version": change["version"], "at": change["at"],
                 "text": note.get("text"), "entity": note.get("entity"), "status": note.get("status"),
                 "source_turn_ids": note.get("source_turn_ids", [])}
        if change["run_id"] and change["run_id"] in runs:
            by_run.setdefault(change["run_id"], []).append(entry)
        else:
            items.append({"type": "note", **entry})  # saved by the agent during a chat (memory_write)
    for run_id, run in runs.items():
        if run["kind"] == "light" and not by_run.get(run_id):
            continue  # a light pass that learned nothing (e.g. after a plain question) is not news
        items.append({"type": "dream", "at": run.get("finished_at") or run["started_at"], "run_id": run_id, "kind": run["kind"],
                      "stats": run["stats"], "changes": sorted(by_run.get(run_id, []), key=lambda c: c["at"])})
    versions = store.core.versions(user_id)
    for i, core in enumerate(versions):
        items.append({"type": "core", "at": core.updated_at, "version": core.version, "body": core.body, "run_id": core.run_id,
                      "previous_body": versions[i - 1].body if i else ""})
    items.sort(key=lambda x: x.get("at") or "", reverse=True)
    return {"items": items[:limit * 2]}


@router.get("/users/{user_id}/stats", response_model=Stats, summary="Counts per layer")
def stats(user_id: str, system: System) -> Stats:
    return Stats(**{t: system.store.count(t, user_id) for t in ("sessions", "turns", "notes", "pages", "answers")})


@router.delete("/users/{user_id}", response_model=ForgetResult, tags=["forgetting"], summary="Forget a user entirely")
def forget_user(user_id: str, system: System,
                dry_run: Annotated[bool, Query(description="report only; nothing is deleted")] = True) -> ForgetResult:
    """Deletes every session of the user and everything derived from it.
    **Defaults to a dry run**: pass `dry_run=false` to delete."""
    return ForgetResult(**system.forget(user_id, dry_run=dry_run).as_dict())
