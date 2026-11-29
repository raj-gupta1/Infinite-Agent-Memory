"""Deep pass, step 1: verify unconfirmed notes against their transcripts.

A note that is wrong from the start, or that drifted when it was written,
would be trusted by every later session. Each unconfirmed note is checked
against the turns it cites (plus their neighbours): supported -> verified,
corrected -> superseded by the corrected note, unsupported -> retracted.
Most-read notes go first: an error in a note that is read often does the
most damage.
"""

from __future__ import annotations

from ..concurrency import parallel_map
from ..domain import Note, Turn
from ..llm import LLMError
from ..storage import ConflictError
from .context import DreamContext, DreamStats, format_notes, format_turns
from .prompts import VERIFY_INSTRUCTIONS, VERIFY_SCHEMA
from .staging import INJECTION_REASON, clean_date, contains_secret, looks_like_injection


class VerifyStep:
    def __init__(self, ctx: DreamContext, limit: int = 50):
        self.ctx = ctx
        self.store = ctx.store
        self.limit = limit

    def run(self, user_id: str, stats: DreamStats) -> None:
        candidates = [n for n in self.store.notes.for_user(user_id) if n.confidence == "unconfirmed"]
        candidates.sort(key=lambda n: (-n.access_count, int(n.id[1:])))
        jobs = [(note, self._context(note)) for note in candidates[: self.limit]]  # DB reads: main thread
        verdicts = parallel_map(self._ask, jobs, self.ctx.settings.concurrency)  # model calls: in parallel
        self.ctx.trace.emit("verify_notes", "Verdicts", notes=[
            {"note_id": note.id, "text": note.text, "source_turn_ids": note.source_turn_ids,
             **({"error": v} if isinstance(v, str) else {"verdict": v.get("verdict"), "corrected_text": v.get("corrected_text")})}
            for (note, _), v in zip(jobs, verdicts)])
        for (note, _), verdict in zip(jobs, verdicts):  # writes: main thread, in order
            if isinstance(verdict, str):
                stats.errors.append(verdict)
                continue
            stats.checked += 1
            try:
                self._apply(note, verdict, stats)
            except ConflictError as exc:
                stats.reject(f"store refused: {exc}", {"op": "verify", "note_id": note.id})

    def _context(self, note: Note) -> list[Turn]:
        """The cited turns plus their immediate neighbours, in order."""
        out: dict[str, Turn] = {}
        for turn in self.store.transcripts.get_turns(note.source_turn_ids):
            for t in self.store.transcripts.session_turns(turn.session_id):
                if abs(t.idx - turn.idx) <= 1:
                    out[t.id] = t
        return sorted(out.values(), key=lambda t: (t.session_id, t.idx))

    def _ask(self, job: tuple[Note, list[Turn]]) -> dict | str:
        note, turns = job
        try:
            return self.ctx.llm.structured(
                route="verify", instructions=VERIFY_INSTRUCTIONS,
                user_content=f"Note:\n{format_notes([note])}\n\nTranscript turns:\n{format_turns(turns)}",
                schema=VERIFY_SCHEMA, effort=self.ctx.settings.dream_effort,
                payload={"note": note.model_dump(), "turns": [t.model_dump() for t in turns]},
            ).data
        except LLMError as exc:
            return f"verify {note.id}: {exc}"

    def _apply(self, note: Note, verdict: dict, stats: DreamStats) -> None:
        run = stats.run_id
        with self.store.transaction():
            if verdict.get("verdict") == "supported":
                self.store.notes.update(note.id, expected_version=note.version, op="verify", run_id=run, confidence="verified")
                stats.verified += 1
                return
            corrected = (verdict.get("corrected_text") or "").strip()
            if verdict.get("verdict") == "corrected" and corrected:
                if contains_secret(corrected):
                    return stats.reject("looks like a credential", {"op": "correct", "note_id": note.id, "text": corrected})
                if looks_like_injection(corrected):
                    return stats.reject(INJECTION_REASON, {"op": "correct", "note_id": note.id, "text": corrected})
                new = self.store.notes.add(
                    note.model_copy(update={"text": corrected, "confidence": "verified", "status": "active",
                                            "event_date": clean_date(verdict.get("event_date")) or note.event_date}),
                    op="correct", run_id=run)
                self.store.notes.update(note.id, expected_version=note.version, op="corrected", run_id=run,
                                        status="superseded", superseded_by=new.id)
                self.store.graph.retire_for_note(note.id, "superseded", None)
                stats.corrected += 1
                return
            self.store.notes.update(note.id, expected_version=note.version, op="unsupported", run_id=run, status="retracted")
            self.store.graph.retire_for_note(note.id, "retracted", None)
            stats.unsupported += 1
