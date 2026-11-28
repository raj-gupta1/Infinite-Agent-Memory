"""The Dreaming agent: an offline job that maintains the memory store.

It holds no data of its own. Each run reads the store, asks the model for a
set of proposed changes, checks them in plain code (staging), and commits
the survivors as new versions. Transcripts are read-only to it.

    light pass  (session end)       extract + reconcile notes for unprocessed sessions
    deep pass   (nightly / every N) verify unconfirmed notes, rebuild wiki pages,
                                    recompile the injected context within its budget

Inside a run:  work picker (code) -> model (prompts.py) -> operations ->
staging checks (staging.py) -> commit (store, versioned).
"""

from __future__ import annotations

import re
import uuid
from collections import defaultdict
from dataclasses import dataclass, field

from .config import Settings, estimate_tokens
from .llm import LLM, LLMError
from .models import Note, Session, Turn
from .prompts import (
    CORE_INSTRUCTIONS,
    CORE_SCHEMA,
    EXTRACT_INSTRUCTIONS,
    EXTRACT_SCHEMA,
    NOTE_KINDS,
    PAGE_INSTRUCTIONS,
    PAGE_SCHEMA,
    VERIFY_INSTRUCTIONS,
    VERIFY_SCHEMA,
)
from .staging import cited_note_ids, contains_secret, fit_to_budget, lexical_support
from .store import ConflictError, MemoryStore

_DATE = re.compile(r"^\d{4}(-\d{2}(-\d{2})?)?$")
SUPPORT_THRESHOLD = 0.6  # lexical support below this leaves a note 'unconfirmed' for the deep pass


@dataclass
class DreamStats:
    run_id: str
    kind: str
    sessions: int = 0
    added: int = 0
    superseded: int = 0
    confirmed: int = 0
    retracted: int = 0
    verified: int = 0
    corrected: int = 0
    unsupported: int = 0
    pages: int = 0
    core_version: int | None = None
    rejected: list[dict] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def reject(self, reason: str, op: dict) -> None:
        self.rejected.append({"reason": reason, "op": op.get("op"), "note_id": op.get("note_id"), "text": op.get("text", "")[:120]})

    def as_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}


def _clean_entity(entity: str, known: dict[str, str]) -> str:
    name = " ".join((entity or "").split()) or "user"
    return known.get(name.lower(), name)


def _clean_date(value: str) -> str | None:
    value = (value or "").strip()
    return value if _DATE.match(value) else None


def _format_turns(turns: list[Turn]) -> str:
    return "\n".join(f"[{t.id}] {t.role}: {t.content}" for t in turns)


def _format_notes(notes: list[Note]) -> str:
    lines = []
    for n in notes:
        date = f", {n.event_date}" if n.event_date else ""
        state = "" if n.status == "active" else f", {n.status}"
        lines.append(f"[{n.id}] {n.entity} ({n.kind}{date}{state}): {n.text}")
    return "\n".join(lines) or "(none)"


class Dreamer:
    def __init__(self, store: MemoryStore, llm: LLM, settings: Settings):
        self.store = store
        self.llm = llm
        self.settings = settings

    # ------------------------------------------------------------------ public

    def run(self, user_id: str, *, deep: bool = True) -> list[DreamStats]:
        stats = [self.light_pass(user_id)]
        if deep:
            stats.append(self.deep_pass(user_id))
        return stats

    def light_pass(self, user_id: str, session_ids: list[str] | None = None) -> DreamStats:
        """Extract and reconcile notes for every session not yet processed."""
        stats = self._start(user_id, "light")
        pending = self.store.unprocessed_sessions(user_id, "light")  # work picker: new sessions, oldest first
        if session_ids is not None:
            pending = [s for s in pending if s.id in set(session_ids)]
        for session in pending:
            turns = self.store.session_turns(session.id)
            if not turns:
                self.store.mark_processed(session.id, "light", stats.run_id)
                continue
            try:
                self._extract_session(session, turns, stats)
                stats.sessions += 1
            except LLMError as exc:
                stats.errors.append(f"{session.id}: {exc}")  # leave unprocessed; the next run retries it
        self._finish(stats)
        return stats

    def deep_pass(self, user_id: str) -> DreamStats:
        """Verify unconfirmed notes, rebuild pages, recompile injected context."""
        stats = self._start(user_id, "deep")
        self._verify_notes(user_id, stats)
        self._rebuild_pages(user_id, stats)
        self._recompile_core(user_id, stats)
        self._finish(stats)
        return stats

    # ------------------------------------------------------------------ light pass

    def _related_notes(self, user_id: str, turns: list[Turn], limit: int = 40) -> list[Note]:
        found: dict[str, Note] = {}
        for t in turns:
            for note, _ in self.store.search_notes(user_id, t.content, k=8):
                found.setdefault(note.id, note)
            if len(found) >= limit:
                break
        return list(found.values())[:limit]

    def _extract_session(self, session: Session, turns: list[Turn], stats: DreamStats) -> None:
        related = self._related_notes(session.user_id, turns)
        known = {n.entity.lower(): n.entity for n in self.store.notes_for_user(session.user_id)}
        user_content = (
            f"Session {session.id}, date: {session.started_at or 'unknown'}\n\n"
            f"Turns:\n{_format_turns(turns)}\n\n"
            f"Existing notes that may relate:\n{_format_notes(related)}\n\n"
            f"Entity names already in use: {', '.join(sorted(set(known.values()))) or '(none)'}"
        )
        payload = {
            "session_date": session.started_at,
            "turns": [t.model_dump() for t in turns],
            "existing": [n.model_dump() for n in related],
        }
        result = self.llm.structured(
            route="extract", instructions=EXTRACT_INSTRUCTIONS, user_content=user_content,
            schema=EXTRACT_SCHEMA, effort=self.settings.dream_effort, payload=payload,
        )
        ops = result.data.get("operations", [])
        with self.store.transaction():
            for op in ops:
                self._apply(op, session, turns, known, stats)
            self.store.mark_processed(session.id, "light", stats.run_id)

    def _apply(self, op: dict, session: Session, turns: list[Turn], known: dict[str, str], stats: DreamStats) -> None:
        """Staging + commit for one proposed operation."""
        texts = {t.id: t.content for t in turns}
        sources = [s for s in dict.fromkeys(op.get("source_turn_ids") or []) if s in texts]
        if not sources:
            return stats.reject("no source turn from this session", op)
        kind = op.get("op")
        text = (op.get("text") or "").strip()
        if kind in ("add", "supersede"):
            if not text:
                return stats.reject("empty text", op)
            if contains_secret(text):
                return stats.reject("looks like a credential", op)
        existing: Note | None = None
        if kind in ("supersede", "confirm", "retract"):
            existing = self.store.get_note(op.get("note_id", "")) if re.fullmatch(r"N\d+", op.get("note_id") or "") else None
            if existing is None or existing.user_id != session.user_id or existing.status != "active":
                if kind == "supersede":
                    kind = "add"  # nothing valid to replace: keep the new fact
                else:
                    return stats.reject("unknown or inactive note", op)
        entity = _clean_entity(op.get("entity", ""), known)
        known.setdefault(entity.lower(), entity)
        try:
            if kind == "add" or kind == "supersede":
                support = lexical_support(text, [texts[s] for s in sources])
                new = self.store.add_note(
                    Note(id="new", user_id=session.user_id, entity=entity,
                         kind=op.get("kind") if op.get("kind") in NOTE_KINDS else "fact",
                         text=text, source_turn_ids=sources, event_date=_clean_date(op.get("event_date", "")),
                         observed_at=session.started_at, valid_from=_clean_date(op.get("event_date", "")) or session.started_at,
                         confidence="verified" if support >= SUPPORT_THRESHOLD else "unconfirmed"),
                    op="create", run_id=stats.run_id)
                if kind == "supersede" and existing is not None:
                    self.store.update_note(existing.id, expected_version=existing.version, op="supersede", run_id=stats.run_id,
                                           status="superseded", valid_to=session.started_at, superseded_by=new.id)
                    stats.superseded += 1
                else:
                    stats.added += 1
            elif kind == "confirm" and existing is not None:
                self.store.update_note(existing.id, expected_version=existing.version, op="confirm", run_id=stats.run_id,
                                       add_sources=sources, confidence="verified")
                stats.confirmed += 1
            elif kind == "retract" and existing is not None:
                self.store.update_note(existing.id, expected_version=existing.version, op="retract", run_id=stats.run_id,
                                       add_sources=sources, status="retracted", valid_to=session.started_at)
                stats.retracted += 1
            else:
                stats.reject("unknown operation", op)
        except (ConflictError, ValueError) as exc:
            stats.reject(f"store refused: {exc}", op)

    # ------------------------------------------------------------------ deep pass

    def _verify_notes(self, user_id: str, stats: DreamStats, limit: int = 50) -> None:
        """Check unconfirmed notes against their transcripts. Most-read first:
        an error in a note that is read often does the most damage."""
        candidates = [n for n in self.store.notes_for_user(user_id) if n.confidence == "unconfirmed"]
        candidates.sort(key=lambda n: (-n.access_count, int(n.id[1:])))
        for note in candidates[:limit]:
            context = self._source_context(note)
            payload = {"note": note.model_dump(), "turns": [t.model_dump() for t in context]}
            user_content = f"Note:\n{_format_notes([note])}\n\nTranscript turns:\n{_format_turns(context)}"
            try:
                verdict = self.llm.structured(route="verify", instructions=VERIFY_INSTRUCTIONS, user_content=user_content,
                                              schema=VERIFY_SCHEMA, effort=self.settings.dream_effort, payload=payload).data
            except LLMError as exc:
                stats.errors.append(f"verify {note.id}: {exc}")
                continue
            try:
                with self.store.transaction():
                    if verdict.get("verdict") == "supported":
                        self.store.update_note(note.id, expected_version=note.version, op="verify", run_id=stats.run_id, confidence="verified")
                        stats.verified += 1
                    elif verdict.get("verdict") == "corrected" and (verdict.get("corrected_text") or "").strip():
                        corrected = verdict["corrected_text"].strip()
                        if contains_secret(corrected):
                            stats.reject("looks like a credential", {"op": "correct", "note_id": note.id, "text": corrected})
                            continue
                        new = self.store.add_note(
                            note.model_copy(update={"text": corrected, "confidence": "verified", "status": "active",
                                                    "event_date": _clean_date(verdict.get("event_date", "")) or note.event_date}),
                            op="correct", run_id=stats.run_id)
                        self.store.update_note(note.id, expected_version=note.version, op="corrected", run_id=stats.run_id,
                                               status="superseded", superseded_by=new.id)
                        stats.corrected += 1
                    else:
                        self.store.update_note(note.id, expected_version=note.version, op="unsupported", run_id=stats.run_id,
                                               status="retracted")
                        stats.unsupported += 1
            except ConflictError as exc:
                stats.reject(f"store refused: {exc}", {"op": "verify", "note_id": note.id})

    def _source_context(self, note: Note) -> list[Turn]:
        """The cited turns plus their immediate neighbours, in order."""
        out: dict[str, Turn] = {}
        for turn in self.store.get_turns(note.source_turn_ids):
            session_turns = self.store.session_turns(turn.session_id)
            for t in session_turns:
                if abs(t.idx - turn.idx) <= 1:
                    out[t.id] = t
        return sorted(out.values(), key=lambda t: (t.session_id, t.idx))

    def _rebuild_pages(self, user_id: str, stats: DreamStats, limit: int = 30) -> None:
        by_entity: dict[str, list[Note]] = defaultdict(list)
        for n in self.store.notes_for_user(user_id, status=None):
            by_entity[n.entity].append(n)
        todo = []
        for entity, notes in by_entity.items():
            if len(notes) < 2 or not any(n.status == "active" for n in notes):
                continue  # a single note is its own page
            page = self.store.get_page(user_id, entity)
            latest = max(n.updated_at or "" for n in notes)
            if page is None or latest > (page.updated_at or "") or {n.id for n in notes} != set(page.source_note_ids):
                todo.append((entity, notes))
        todo.sort(key=lambda item: -len(item[1]))
        for entity, notes in todo[:limit]:
            payload = {"entity": entity, "notes": [n.model_dump() for n in notes]}
            user_content = f"Entity: {entity}\n\nNotes (oldest first):\n{_format_notes(notes)}"
            try:
                page = self.llm.structured(route="page", instructions=PAGE_INSTRUCTIONS, user_content=user_content,
                                           schema=PAGE_SCHEMA, effort=self.settings.dream_effort, payload=payload).data
            except LLMError as exc:
                stats.errors.append(f"page {entity}: {exc}")
                continue
            allowed = {n.id for n in notes}
            body = page.get("body", "")
            bad = [c for c in cited_note_ids(body) if c not in allowed]
            for c in bad:
                body = body.replace(f"[{c}]", "")
            if contains_secret(body):
                stats.reject("looks like a credential", {"op": "page", "text": entity})
                continue
            self.store.upsert_page(user_id, entity, page.get("title") or entity, body, sorted(allowed, key=lambda i: int(i[1:])))
            stats.pages += 1

    def _recompile_core(self, user_id: str, stats: DreamStats) -> None:
        active = self.store.notes_for_user(user_id)
        if not active:
            return
        standing = [n for n in active if n.kind in ("preference", "rule") or n.entity.lower() == "user"]
        ongoing = [n for n in active if n.kind == "plan"]
        popular = sorted(active, key=lambda n: -n.access_count)[:20]
        chosen = list({n.id: n for n in standing + ongoing + popular}.values())
        pages = self.store.pages_for_user(user_id)
        word_limit = int(self.settings.core_budget_tokens * 0.7)
        payload = {"notes": [n.model_dump() for n in chosen], "pages": [p.model_dump() for p in pages], "word_limit": word_limit}
        user_content = (
            f"Word limit: {word_limit}\n\nCandidate notes:\n{_format_notes(chosen)}\n\n"
            f"Entities with memory pages: {', '.join(p.entity for p in pages) or '(none)'}"
        )
        try:
            body = self.llm.structured(route="core", instructions=CORE_INSTRUCTIONS, user_content=user_content,
                                       schema=CORE_SCHEMA, effort=self.settings.dream_effort, payload=payload).data.get("body", "")
        except LLMError as exc:
            stats.errors.append(f"core: {exc}")
            return
        allowed = {n.id for n in active}
        lines = [ln for ln in body.splitlines() if not contains_secret(ln)]
        body = "\n".join(lines)
        for c in cited_note_ids(body):
            if c not in allowed:
                body = body.replace(f"[{c}]", "")
        body = fit_to_budget(body.strip(), self.settings.core_budget_tokens)
        current = self.store.get_core(user_id)
        if current and current.body == body:
            stats.core_version = current.version  # unchanged: keep the cached block valid
            return
        core = self.store.set_core(user_id, body, [c for c in cited_note_ids(body) if c in allowed], stats.run_id)
        stats.core_version = core.version

    # ------------------------------------------------------------------ bookkeeping

    def _start(self, user_id: str, kind: str) -> DreamStats:
        run_id = f"{kind}-{uuid.uuid4().hex[:10]}"
        self.store.start_run(run_id, user_id, kind)
        return DreamStats(run_id=run_id, kind=kind)

    def _finish(self, stats: DreamStats) -> None:
        self.store.finish_run(stats.run_id, stats.as_dict())


def core_tokens(store: MemoryStore, user_id: str) -> int:
    core = store.get_core(user_id)
    return estimate_tokens(core.body) if core else 0
