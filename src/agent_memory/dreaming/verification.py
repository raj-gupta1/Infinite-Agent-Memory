"""Deep pass, step 1: verify unconfirmed notes against their transcripts.

A note that is wrong from the start, or that drifted when it was written,
would be trusted by every later session. Each unconfirmed note is checked
against the turns it cites (plus their neighbours): supported -> verified,
corrected -> superseded by the corrected note, unsupported -> retracted.
Most-read notes go first: an error in a note that is read often does the
most damage.

Notes are checked in batches (settings.verify_batch_size, 10 by default): one
call judges several notes, each against its own cited turns. Notes from the
same conversation go in the same batch, so turns they share are sent once.
A note the model gives no verdict for, or a batch that fails, stays
unconfirmed and is checked on the next deep pass.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..concurrency import parallel_map
from ..config import estimate_tokens
from ..domain import Note, Turn
from ..llm import LLMError
from ..storage import ConflictError
from .context import DreamContext, DreamStats, format_notes, format_turns
from .prompts import VERIFY_INSTRUCTIONS, VERIFY_SCHEMA
from .staging import INJECTION_REASON, clean_date, contains_secret, looks_like_injection


@dataclass
class VerifyBatch:
    """Notes checked in one call, and every transcript turn any of them is checked against."""

    notes: list[Note]
    turns: list[Turn]

    def prompt(self) -> str:
        lines = []
        for note in self.notes:
            lines.append(format_notes([note]))
            lines.append(f"  cites: {', '.join(note.source_turn_ids) or '(nothing)'}")
        return "Notes to check:\n" + "\n".join(lines) + f"\n\nTranscript turns:\n{format_turns(self.turns)}"

    def payload(self) -> dict:
        return {"notes": [n.model_dump() for n in self.notes], "turns": [t.model_dump() for t in self.turns]}


class VerifyStep:
    def __init__(self, ctx: DreamContext, limit: int = 50):
        self.ctx = ctx
        self.store = ctx.store
        self.limit = limit

    def candidates(self, user_id: str) -> list[Note]:
        """Unconfirmed notes, most-read first, at most `limit`."""
        notes = [n for n in self.store.notes.for_user(user_id) if n.confidence == "unconfirmed"]
        notes.sort(key=lambda n: (-n.access_count, int(n.id[1:])))
        return notes[: self.limit]

    def jobs(self, user_id: str) -> list[VerifyBatch]:
        """The candidates in batches, with the turns to check them against (DB reads only)."""
        size = max(1, self.ctx.settings.verify_batch_size)
        candidates = self.candidates(user_id)
        contexts = {n.id: self._context(n) for n in candidates}
        notes = sorted(candidates, key=lambda n: self._position(contexts[n.id]))  # same chat together
        batches = []
        for start in range(0, len(notes), size):
            group = notes[start:start + size]
            turns = {t.id: t for n in group for t in contexts[n.id]}
            batches.append(VerifyBatch(group, sorted(turns.values(), key=lambda t: (t.session_id, t.idx))))
        return batches

    def estimate(self, user_id: str) -> dict:
        jobs = self.jobs(user_id)
        return {"notes": sum(len(b.notes) for b in jobs), "calls": len(jobs), "input_tokens": sum(
            estimate_tokens(VERIFY_INSTRUCTIONS) + estimate_tokens(b.prompt()) for b in jobs)}

    def request(self, batch: VerifyBatch) -> dict:
        """The model call for one batch, as keyword arguments to llm.structured (also used for the Batch API)."""
        return {"route": "verify", "instructions": VERIFY_INSTRUCTIONS, "user_content": batch.prompt(),
                "schema": VERIFY_SCHEMA, "effort": self.ctx.settings.dream_effort, "payload": batch.payload()}

    def run(self, user_id: str, stats: DreamStats) -> None:
        jobs = self.jobs(user_id)  # DB reads: main thread
        stats.inputs_expected = sum(len(b.notes) for b in jobs)
        results = parallel_map(lambda b: self._ask(b, stats), jobs, self.ctx.settings.concurrency)  # model calls
        self.apply(jobs, results, stats)

    def apply(self, jobs: list[VerifyBatch], results: list[dict | str | None], stats: DreamStats) -> None:
        """Write the verdicts. A result is the model's output, an error message, or None (over budget)."""
        rows: list[tuple[Note, dict | str | None]] = []
        for batch, result in zip(jobs, results):
            if result is None or isinstance(result, str):
                rows += [(note, result) for note in batch.notes]
                if isinstance(result, str):
                    stats.errors.append(result)
                continue
            by_id = {v.get("note_id"): v for v in result.get("verdicts", []) if isinstance(v, dict)}
            for note in batch.notes:
                verdict = by_id.get(note.id)
                rows.append((note, verdict if verdict is not None else f"verify {note.id}: no verdict in the reply"))
                if verdict is None:
                    stats.errors.append(f"verify {note.id}: no verdict in the reply")
        self.ctx.trace.emit("verify_notes", "Verdicts", calls=len(jobs), notes=[
            {"note_id": note.id, "text": note.text, "source_turn_ids": note.source_turn_ids,
             **({"skipped": "token budget reached"} if v is None else {"error": v} if isinstance(v, str)
                else {"verdict": v.get("verdict"), "corrected_text": v.get("corrected_text")})}
            for note, v in rows])
        for note, verdict in rows:  # writes: main thread, in order
            if verdict is None or isinstance(verdict, str):  # stays unconfirmed for the next deep pass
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

    @staticmethod
    def _position(turns: list[Turn]) -> tuple[str, int]:
        return (turns[0].session_id, turns[0].idx) if turns else ("", 0)

    def _ask(self, batch: VerifyBatch, stats: DreamStats) -> dict | str | None:
        try:
            result = self.ctx.ask(stats, **self.request(batch))
            return None if result is None else result.data
        except LLMError as exc:
            return f"verify {', '.join(n.id for n in batch.notes)}: {exc}"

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
