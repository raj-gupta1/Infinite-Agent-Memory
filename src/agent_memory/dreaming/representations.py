"""Deep pass, step 2: rebuild wiki pages for entities whose notes changed.

A page gathers what memory knows about one entity (current state first, then
history), citing note ids. Entities with a single note get no page: the
note is its own page. Pages are written in batches (settings.page_batch_size,
5 by default): one call writes several pages, each from its own entity's
notes. Citations to notes that are not the entity's are stripped before
saving, so a batch cannot leak one entity's notes into another's page. An
entity missing from the reply keeps its stale page and is rebuilt next time.

Storylines (storylines.py): the prompt also lists the episodes the entity's
notes came from, grouped by storyline, so the page tells a topic that came
back across sessions as one story. A page is rebuilt when its notes change
or when their episodes are linked anew.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from ..concurrency import parallel_map
from ..config import estimate_tokens
from ..domain import Note
from ..llm import LLMError
from ..storage.episodes import Episode, storyline_id
from .context import DreamContext, DreamStats, format_notes
from .prompts import PAGE_INSTRUCTIONS, PAGE_SCHEMA
from .staging import INJECTION_REASON, contains_secret, looks_like_injection, strip_unknown_citations


@dataclass
class PageJob:
    entity: str
    notes: list[Note]
    graph: str
    storylines: str = ""

    def prompt(self) -> str:
        story = f"\n\nStorylines (episodes on the same topic across sessions):\n{self.storylines}" if self.storylines else ""
        return (f"Entity: {self.entity}\n\nNotes (oldest first):\n{format_notes(self.notes)}"
                f"\n\nGraph relations:\n{self.graph}{story}")


@dataclass
class PageBatch:
    jobs: list[PageJob]

    def prompt(self) -> str:
        return "\n\n---\n\n".join(job.prompt() for job in self.jobs)

    def payload(self) -> dict:
        return {"entities": [{"entity": j.entity, "notes": [n.model_dump() for n in j.notes], "storylines": j.storylines}
                             for j in self.jobs]}


class PageStep:
    def __init__(self, ctx: DreamContext, limit: int = 30):
        self.ctx = ctx
        self.store = ctx.store
        self.limit = limit

    def stale_entities(self, user_id: str) -> list[tuple[str, list[Note]]]:
        by_entity: dict[str, list[Note]] = defaultdict(list)
        for n in self.store.notes.for_user(user_id, status=None):
            by_entity[n.entity].append(n)
        episodes = self._episodes_by_turn(user_id)
        todo = []
        for entity, notes in by_entity.items():
            if len(notes) < 2 or not any(n.status == "active" for n in notes):
                continue
            page = self.store.pages.get(user_id, entity)
            linked = [e.linked_at or "" for n in notes for t in n.source_turn_ids if (e := episodes.get(t))]
            latest = max([n.updated_at or "" for n in notes] + linked)
            if page is None or latest > (page.updated_at or "") or {n.id for n in notes} != set(page.source_note_ids):
                todo.append((entity, notes))
        todo.sort(key=lambda item: -len(item[1]))
        return todo[: self.limit]

    def jobs(self, user_id: str) -> list[PageBatch]:
        size = max(1, self.ctx.settings.page_batch_size)
        episodes = self._episodes_by_turn(user_id)
        titles = {s.seq: s.title for s in self.store.episodes.storylines(user_id)}
        jobs = [PageJob(entity, notes, self._graph_text(user_id, entity), storyline_text(notes, episodes, titles))
                for entity, notes in self.stale_entities(user_id)]
        return [PageBatch(jobs[i:i + size]) for i in range(0, len(jobs), size)]

    def _episodes_by_turn(self, user_id: str) -> dict[str, Episode]:
        if not self.ctx.settings.storylines:
            return {}
        return {t: e for e in self.store.episodes.for_user(user_id) for t in e.turn_ids}

    def estimate(self, user_id: str) -> dict:
        batches = self.jobs(user_id)
        return {"pages": sum(len(b.jobs) for b in batches), "calls": len(batches), "input_tokens": sum(
            estimate_tokens(PAGE_INSTRUCTIONS) + estimate_tokens(b.prompt()) for b in batches)}

    def request(self, batch: PageBatch) -> dict:
        return {"route": "page", "instructions": PAGE_INSTRUCTIONS, "user_content": batch.prompt(),
                "schema": PAGE_SCHEMA, "effort": self.ctx.settings.dream_effort, "payload": batch.payload()}

    def run(self, user_id: str, stats: DreamStats) -> None:
        # database reads on this thread; only the model calls run in parallel
        batches = self.jobs(user_id)
        results = parallel_map(lambda b: self._ask(b, stats), batches, self.ctx.settings.concurrency)
        self.apply(user_id, batches, results, stats)

    def apply(self, user_id: str, batches: list[PageBatch], results: list[dict | str | None], stats: DreamStats) -> None:
        for batch, result in zip(batches, results):
            if result is None:  # over budget: the pages stay stale and are rebuilt next time
                continue
            if isinstance(result, str):
                stats.errors.append(result)
                continue
            pages = {p.get("entity"): p for p in result.get("pages", []) if isinstance(p, dict)}
            for job in batch.jobs:
                page = pages.get(job.entity)
                if page is None:
                    stats.errors.append(f"page {job.entity}: missing from the reply")
                    continue
                self._save(user_id, job, page, stats)

    def _save(self, user_id: str, job: PageJob, page: dict, stats: DreamStats) -> None:
        allowed = {n.id for n in job.notes}
        body = strip_unknown_citations(page.get("body", ""), allowed)
        if contains_secret(body):
            return stats.reject("looks like a credential", {"op": "page", "text": job.entity})
        if looks_like_injection(body):
            return stats.reject(INJECTION_REASON, {"op": "page", "text": job.entity})
        self.store.pages.upsert(user_id, job.entity, page.get("title") or job.entity, body,
                                sorted(allowed, key=lambda i: int(i[1:])))
        stats.pages += 1

    def _graph_text(self, user_id: str, entity: str) -> str:
        known = self.store.graph.find_entity(user_id, entity)
        return "\n".join(r.render() for r in self.store.graph.relations_of([known.id])) if known else "(none)"

    def _ask(self, batch: PageBatch, stats: DreamStats) -> dict | str | None:
        try:
            result = self.ctx.ask(stats, **self.request(batch))
            return None if result is None else result.data
        except LLMError as exc:
            return f"page {', '.join(j.entity for j in batch.jobs)}: {exc}"


def storyline_text(notes: list[Note], episodes: dict[str, Episode], titles: dict[int, str]) -> str:
    """The entity's episodes (the notes each one holds), grouped by storyline; empty
    when no storyline has two or more of them (the dated notes then say it all)."""
    held: dict[int, list[str]] = defaultdict(list)
    by_seq: dict[int, Episode] = {}
    for n in notes:
        for t in n.source_turn_ids:
            e = episodes.get(t)
            if e is not None and n.id not in held[e.seq]:
                held[e.seq].append(n.id)
                by_seq[e.seq] = e
    stories: dict[int, list[Episode]] = defaultdict(list)
    for e in by_seq.values():
        if e.storyline is not None:
            stories[e.storyline].append(e)
    if not any(len(eps) > 1 for eps in stories.values()):
        return ""
    blocks = []
    for seq, eps in sorted(stories.items(), key=lambda kv: min((e.date or "") for e in kv[1])):
        eps.sort(key=lambda e: (e.date or "", e.seq))
        lines = [f"  - {(e.date or '')[:10] or 'undated'} {e.id} {e.title}: {', '.join(held[e.seq])}" for e in eps]
        blocks.append(f"{storyline_id(seq)} {titles.get(seq, '')} ({len(eps)} episodes)\n" + "\n".join(lines))
    return "\n".join(blocks)
