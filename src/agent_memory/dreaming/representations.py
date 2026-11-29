"""Deep pass, step 2: rebuild wiki pages for entities whose notes changed.

A page gathers what memory knows about one entity (current state first, then
history), citing note ids. Entities with a single note get no page: the
note is its own page. Pages are built in parallel; citations to notes that
are not the entity's are stripped before saving.
"""

from __future__ import annotations

from collections import defaultdict

from ..concurrency import parallel_map
from ..domain import Note
from ..llm import LLMError
from .context import DreamContext, DreamStats, format_notes
from .prompts import PAGE_INSTRUCTIONS, PAGE_SCHEMA
from .staging import INJECTION_REASON, contains_secret, looks_like_injection, strip_unknown_citations


class PageStep:
    def __init__(self, ctx: DreamContext, limit: int = 30):
        self.ctx = ctx
        self.store = ctx.store
        self.limit = limit

    def stale_entities(self, user_id: str) -> list[tuple[str, list[Note]]]:
        by_entity: dict[str, list[Note]] = defaultdict(list)
        for n in self.store.notes.for_user(user_id, status=None):
            by_entity[n.entity].append(n)
        todo = []
        for entity, notes in by_entity.items():
            if len(notes) < 2 or not any(n.status == "active" for n in notes):
                continue
            page = self.store.pages.get(user_id, entity)
            latest = max(n.updated_at or "" for n in notes)
            if page is None or latest > (page.updated_at or "") or {n.id for n in notes} != set(page.source_note_ids):
                todo.append((entity, notes))
        todo.sort(key=lambda item: -len(item[1]))
        return todo[: self.limit]

    def run(self, user_id: str, stats: DreamStats) -> None:
        # database reads on this thread; only the model calls run in parallel
        jobs = [(entity, notes, self._graph_text(user_id, entity)) for entity, notes in self.stale_entities(user_id)]
        pages = parallel_map(self._ask, jobs, self.ctx.settings.concurrency)
        for (entity, notes, _), page in zip(jobs, pages):
            if isinstance(page, str):
                stats.errors.append(page)
                continue
            allowed = {n.id for n in notes}
            body = strip_unknown_citations(page.get("body", ""), allowed)
            if contains_secret(body):
                stats.reject("looks like a credential", {"op": "page", "text": entity})
                continue
            if looks_like_injection(body):
                stats.reject(INJECTION_REASON, {"op": "page", "text": entity})
                continue
            self.store.pages.upsert(user_id, entity, page.get("title") or entity, body,
                                    sorted(allowed, key=lambda i: int(i[1:])))
            stats.pages += 1

    def _graph_text(self, user_id: str, entity: str) -> str:
        known = self.store.graph.find_entity(user_id, entity)
        return "\n".join(r.render() for r in self.store.graph.relations_of([known.id])) if known else "(none)"

    def _ask(self, job: tuple[str, list[Note], str]) -> dict | str:
        entity, notes, graph = job
        try:
            return self.ctx.llm.structured(
                route="page", instructions=PAGE_INSTRUCTIONS,
                user_content=f"Entity: {entity}\n\nNotes (oldest first):\n{format_notes(notes)}\n\nGraph relations:\n{graph}",
                schema=PAGE_SCHEMA, effort=self.ctx.settings.dream_effort,
                payload={"entity": entity, "notes": [n.model_dump() for n in notes]},
            ).data
        except LLMError as exc:
            return f"page {entity}: {exc}"
