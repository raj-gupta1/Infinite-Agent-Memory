"""Light pass: extract and reconcile notes for each new session.

For one session the model sees its turns (only the new ones, when the session
continued after an earlier pass) and the existing notes they may touch, and proposes operations (add / supersede / confirm / retract). Each
operation goes through staging, and the survivors commit in one transaction
together with marking the session processed. Sessions of one user run in
date order, because a later session may supersede what an earlier one said.

Thread-aware: when a chat moved between topic threads, its turns are shown
grouped by thread, and the same call names each thread's episode (a short
title). Each (session, thread) becomes an episode; the deep pass links
episodes across sessions into storylines (storylines.py).
"""

from __future__ import annotations

from collections import defaultdict

from ..config import estimate_tokens
from ..domain import NOTE_KINDS, Note, Session, Turn
from ..llm import LLMError
from ..storage import ConflictError, is_note_id
from .context import DreamContext, DreamStats, format_notes, format_turns
from .prompts import EXTRACT_INSTRUCTIONS, EXTRACT_SCHEMA
from .staging import (INJECTION_REASON, SUPPORT_THRESHOLD, clean_date, clean_entity, clean_predicate, contains_secret,
                      lexical_support, looks_like_injection)

PASS = "light"


class LightPass:
    def __init__(self, ctx: DreamContext):
        self.ctx = ctx
        self.store = ctx.store

    def pending(self, user_id: str, session_ids: list[str] | None = None) -> list[Session]:
        """Work picker: sessions not processed yet (or continued since), oldest first."""
        pending = self.store.runs.unprocessed_sessions(user_id, PASS)
        if session_ids is not None:
            wanted = set(session_ids)
            pending = [s for s in pending if s.id in wanted]
        return pending

    def new_turns(self, session: Session) -> list[Turn]:
        """A session that continued after an earlier pass: only what was added since."""
        return self.store.runs.unprocessed_turns(session.id, PASS)

    def estimate(self, user_id: str, session_ids: list[str] | None = None) -> dict:
        """Input tokens this pass would send now, without calling the model."""
        sessions = [(s, t) for s in self.pending(user_id, session_ids) if (t := self.new_turns(s))]
        tokens = sum(estimate_tokens(EXTRACT_INSTRUCTIONS) + estimate_tokens(self._prompt(s, t)[0]) for s, t in sessions)
        return {"sessions": len(sessions), "input_tokens": tokens}

    def run(self, user_id: str, session_ids: list[str] | None = None) -> DreamStats:
        stats = self.ctx.start(user_id, PASS)
        pending = self.pending(user_id, session_ids)
        stats.inputs_expected = len(pending)
        stats.estimated_tokens = self.estimate(user_id, session_ids)["input_tokens"]
        self.ctx.trace.emit("light", "Light pass", run_id=stats.run_id, pending_sessions=[s.id for s in pending],
                            estimated_tokens=stats.estimated_tokens, token_budget=stats.token_budget)
        for session in pending:
            turns = self.new_turns(session)
            if not turns:
                last = self.store.transcripts.session_turns(session.id)
                self.store.runs.mark_processed(session.id, PASS, stats.run_id, last[-1].idx if last else None)
                stats.inputs_expected -= 1  # nothing new in it: not work
                continue
            if stats.budget_exhausted:  # left unprocessed: the next run picks it up
                stats.skipped_for_budget += 1
                continue
            before, rejected_before = stats.counts(), len(stats.rejected)
            with self.ctx.trace.span("extract", f"Extract: {session.id}", session_id=session.id, turns=len(turns)) as out:
                try:
                    proposed = self._session(session, turns, stats)
                    if proposed is None:
                        out["skipped"] = "token budget reached"
                    else:
                        out["proposed"] = proposed
                        stats.sessions += 1
                except LLMError as exc:
                    stats.errors.append(f"{session.id}: {exc}")  # left unprocessed: the next run retries it
                    out["error"] = str(exc)
                out["applied"] = stats.delta(before)
                out["rejected"] = stats.rejected[rejected_before:]
        self.ctx.finish(stats)
        return stats

    def _related_notes(self, user_id: str, turns: list[Turn], limit: int = 40) -> list[Note]:
        found: dict[str, Note] = {}
        for t in turns:
            for note, _ in self.store.notes.search(user_id, t.content, k=8):
                found.setdefault(note.id, note)
            if len(found) >= limit:
                break
        return list(found.values())[:limit]

    def topics(self, session: Session, turns: list[Turn]) -> dict[int, list[Turn]]:
        """The turns by topic thread (one group, thread 1, when the chat never split)."""
        if not self.store.threads.for_session(session.id):
            return {1: list(turns)}
        of_turn = self.store.threads.of_turns(session.id, self.store.transcripts.session_turns(session.id))
        groups: dict[int, list[Turn]] = defaultdict(list)
        for t in turns:
            groups[of_turn.get(t.id, 1)].append(t)
        return dict(sorted(groups.items()))

    def _prompt(self, session: Session, turns: list[Turn]) -> tuple[str, list[Note], dict[str, str]]:
        related = self._related_notes(session.user_id, turns)
        known = {n.entity.lower(): n.entity for n in self.store.notes.for_user(session.user_id)}
        groups = self.topics(session, turns)
        if len(groups) > 1:
            titles = {t.num: t.title for t in self.store.threads.for_session(session.id)}
            shown = "Turns, grouped by topic (the chat moved between topics; give one episode per topic):\n\n" + "\n\n".join(
                f"Topic T{num}" + (f" ({titles[num]})" if titles.get(num) else "") + f":\n{format_turns(group)}"
                for num, group in groups.items())
        else:
            shown = f"Turns:\n{format_turns(turns)}"
        user_content = (
            f"Session {session.id}, date: {session.started_at or 'unknown'}\n\n"
            f"{shown}\n\n"
            f"Existing notes that may relate:\n{format_notes(related)}\n\n"
            f"Entity names already in use: {', '.join(sorted(set(known.values()))) or '(none)'}"
        )
        return user_content, related, known

    def _session(self, session: Session, turns: list[Turn], stats: DreamStats) -> list[dict] | None:
        user_content, related, known = self._prompt(session, turns)
        groups = self.topics(session, turns)
        result = self.ctx.ask(
            stats, route="extract", instructions=EXTRACT_INSTRUCTIONS, user_content=user_content, schema=EXTRACT_SCHEMA,
            effort=self.ctx.settings.dream_effort,
            payload={"session_date": session.started_at, "turns": [t.model_dump() for t in turns],
                     "existing": [n.model_dump() for n in related],
                     "topics": [{"topic": f"T{num}", "turn_ids": [t.id for t in group]} for num, group in groups.items()]},
        )
        if result is None:
            return None
        with self.store.transaction():
            for op in result.data.get("operations", []):
                self._apply(op, session, turns, known, stats)
            self._episodes(session, groups, result.data.get("episodes"), stats)
            self.store.runs.mark_processed(session.id, PASS, stats.run_id, turns[-1].idx)  # what this pass read
        return [{k: op.get(k) for k in ("op", "entity", "kind", "text", "note_id", "source_turn_ids", "relations")}
                for op in result.data.get("operations", [])]

    def _episodes(self, session: Session, groups: dict[int, list[Turn]], named: list | None, stats: DreamStats) -> None:
        """One episode per topic thread of the session, titled by the model (or, if the
        reply left a topic out, by the thread's title or its first words)."""
        titles: dict[int, str] = {}
        for item in named or []:
            topic = str(item.get("topic") or "T1").strip().upper().lstrip("T") if isinstance(item, dict) else ""
            title = _title(item.get("title") if isinstance(item, dict) else "")
            if topic.isdigit() and title and not contains_secret(title) and not looks_like_injection(title):
                titles.setdefault(int(topic), title)
        threads = {t.num: t.title for t in self.store.threads.for_session(session.id)}
        for num, group in groups.items():
            first = next((t.content for t in group if t.role == "user"), group[0].content if group else "")
            title = titles.get(num) or (titles.get(1) if len(groups) == 1 else "") or _title(threads.get(num)) or _title(first)
            self.store.episodes.upsert(session.user_id, session.id, num, title, [t.id for t in group],
                                       session.started_at or (group[0].ts if group else None))
            stats.episodes += 1

    def _apply(self, op: dict, session: Session, turns: list[Turn], known: dict[str, str], stats: DreamStats) -> None:
        """Staging + commit for one proposed operation."""
        texts = {t.id: t.content for t in turns}
        sources = [s for s in dict.fromkeys(op.get("source_turn_ids") or []) if s in texts]
        if not sources:
            return stats.reject("no source turn from this session", op)
        kind = op.get("op")
        text = (op.get("text") or "").strip()
        if kind in ("add", "supersede", "conflict"):
            if not text:
                return stats.reject("empty text", op)
            if contains_secret(text):
                return stats.reject("looks like a credential", op)
            if looks_like_injection(text):
                return stats.reject(INJECTION_REASON, op)
        existing: Note | None = None
        if kind in ("supersede", "confirm", "retract", "conflict"):
            nid = op.get("note_id") or ""
            existing = self.store.notes.get(nid) if is_note_id(nid) else None
            if existing is None or existing.user_id != session.user_id or existing.status != "active":
                if kind not in ("supersede", "conflict"):
                    return stats.reject("unknown or inactive note", op)
                kind, existing = "add", None  # nothing valid to replace or contradict: keep the new fact
        entity = clean_entity(op.get("entity"), known)
        known.setdefault(entity.lower(), entity)
        try:
            if kind in ("add", "supersede", "conflict"):
                support = lexical_support(text, [texts[s] for s in sources])
                event_date = clean_date(op.get("event_date"))
                new = self.store.notes.add(
                    Note(id="new", user_id=session.user_id, entity=entity,
                         kind=op.get("kind") if op.get("kind") in NOTE_KINDS else "fact", text=text,
                         source_turn_ids=sources, event_date=event_date, observed_at=session.started_at,
                         valid_from=event_date or session.started_at,
                         confidence="verified" if support >= SUPPORT_THRESHOLD else "unconfirmed"),
                    op="create", run_id=stats.run_id)
                if kind == "conflict" and existing is not None:
                    # both stay active; readers see them side by side until a later session settles it
                    self.store.notes.add_conflict(new.id, existing.id, run_id=stats.run_id)
                    stats.conflicts += 1
                elif existing is not None:
                    self.store.notes.update(existing.id, expected_version=existing.version, op="supersede", run_id=stats.run_id,
                                            status="superseded", valid_to=session.started_at, superseded_by=new.id)
                    self.store.graph.retire_for_note(existing.id, "superseded", session.started_at)
                    stats.superseded += 1
                else:
                    stats.added += 1
                self._relations(op, new, session, stats)
            elif kind == "confirm" and existing is not None:
                self.store.notes.update(existing.id, expected_version=existing.version, op="confirm", run_id=stats.run_id,
                                        add_sources=sources, confidence="verified")
                stats.confirmed += 1
            elif kind == "retract" and existing is not None:
                self.store.notes.update(existing.id, expected_version=existing.version, op="retract", run_id=stats.run_id,
                                        add_sources=sources, status="retracted", valid_to=session.started_at)
                self.store.graph.retire_for_note(existing.id, "retracted", session.started_at)
                stats.retracted += 1
            else:
                stats.reject("unknown operation", op)
        except (ConflictError, ValueError) as exc:
            stats.reject(f"store refused: {exc}", op)

    def _relations(self, op: dict, note: Note, session: Session, stats: DreamStats) -> None:
        """Graph edges for a new note. They share the note's sources and fate."""
        for rel in op.get("relations") or []:
            subject = " ".join((rel.get("subject") or "").split())
            obj = " ".join((rel.get("object") or "").split())
            predicate = clean_predicate(rel.get("predicate"))
            if not subject or not obj or not predicate:
                stats.reject("incomplete relation", {"op": "relation", "text": f"{subject} {predicate} {obj}"})
                continue
            if contains_secret(obj):
                stats.reject("looks like a credential", {"op": "relation", "text": predicate})
                continue
            self.store.graph.add_relation(
                session.user_id, subject, predicate, obj, object_is_entity=bool(rel.get("object_is_entity")),
                note_id=note.id, source_turn_ids=note.source_turn_ids, valid_from=note.valid_from)
            stats.relations += 1


def _title(text: str | None, words: int = 8) -> str:
    return " ".join((text or "").split()[:words]).strip(" .,:;")[:80]
