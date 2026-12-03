"""Forgetting: delete a session or a user, and everything derived from it.

Memory is built in layers on top of transcripts, so deleting turns has to
cascade upward or the forgotten content survives in derived text:

    turns -> notes that cite them -> graph relations, wiki pages, injected
    context versions and learned skills built on those notes
          -> answer records that used them -> vectors of all of the above

An answer record is deleted when the answer stated something from forgotten
content: a claim or segment (kept or removed) cites a forgotten turn, or a
tool call touched it. Otherwise the record is kept and scrubbed: forgotten
ids leave its evidence lists, and pipeline steps that mention them are
redacted (the trace lists every search candidate, used or not, so most
answers mention some turn of most sessions).

Limit: replies already logged in other sessions' transcripts keep their
text. Transcripts are append-only ground truth, so forgetting one session
does not rewrite another; forget those sessions too, or the whole user.

A note that cites a deleted turn is deleted even if it also cites surviving
turns (its text may still carry the forgotten fact). The surviving sessions
it cited are queued again for the light pass, so dreaming re-derives what
they still support: memory regenerates from the transcripts that remain.

Everything runs in one transaction. dry_run=True reports the effect and
rolls back.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass

from .database import Database


class _Rollback(Exception):
    pass


@dataclass
class ForgetReport:
    sessions: int = 0
    turns: int = 0
    notes: int = 0
    relations: int = 0
    entities: int = 0
    pages: int = 0
    core_versions: int = 0
    skills: int = 0
    answers: int = 0
    answer_traces_redacted: int = 0
    vectors: int = 0
    sessions_requeued: int = 0
    dry_run: bool = False

    def as_dict(self) -> dict:
        return asdict(self)


def _strings(value: object, out: set[str] | None = None) -> set[str]:
    """Every string value in a JSON document (ids appear as whole strings)."""
    out = set() if out is None else out
    if isinstance(value, str):
        out.add(value)
    elif isinstance(value, dict):
        for v in value.values():
            _strings(v, out)
    elif isinstance(value, list):
        for v in value:
            _strings(v, out)
    return out


# fields of an answer record that say what the answer used (as opposed to its trace)
_USED = ("claims", "rejected_claims", "segments", "tool_calls", "notes_written")


def _mentions(ids: set[str]) -> re.Pattern | None:
    """Matches any of the ids as a whole token, also inside text like '[s1:t0]' or '[N12]'."""
    if not ids:
        return None
    alternatives = "|".join(re.escape(i) for i in sorted(ids, key=len, reverse=True))
    return re.compile(rf"(?<![A-Za-z0-9_:-])(?:{alternatives})(?![A-Za-z0-9_])")


def _marks(items: list) -> str:
    return ",".join("?" * len(items))


class Forgetter:
    def __init__(self, db: Database):
        self.db = db

    def forget_session(self, session_id: str, *, dry_run: bool = False) -> ForgetReport:
        row = self.db.execute("SELECT user_id FROM sessions WHERE id = ?", (session_id,)).fetchone()
        if not row:
            raise ValueError(f"no session {session_id}")
        return self._run(row["user_id"], [session_id], whole_user=False, dry_run=dry_run)

    def forget_user(self, user_id: str, *, dry_run: bool = False) -> ForgetReport:
        sessions = [r[0] for r in self.db.execute("SELECT id FROM sessions WHERE user_id = ?", (user_id,))]
        return self._run(user_id, sessions, whole_user=True, dry_run=dry_run)

    def _run(self, user_id: str, session_ids: list[str], *, whole_user: bool, dry_run: bool) -> ForgetReport:
        report = ForgetReport(dry_run=dry_run)
        try:
            with self.db.transaction():
                self._cascade(user_id, session_ids, whole_user, report)
                if dry_run:
                    raise _Rollback
        except _Rollback:
            pass
        return report

    def _cascade(self, user_id: str, session_ids: list[str], whole_user: bool, report: ForgetReport) -> None:
        q = self.db.execute
        turn_ids = [r[0] for r in q(f"SELECT id FROM turns WHERE session_id IN ({_marks(session_ids)})", session_ids)] if session_ids else []
        doomed_turns = set(turn_ids)

        # notes citing any doomed turn
        note_seqs = sorted({r[0] for r in q(f"SELECT note_seq FROM note_sources WHERE turn_id IN ({_marks(turn_ids)})", turn_ids)}) if turn_ids else []
        if whole_user:
            note_seqs = sorted({*note_seqs, *(r[0] for r in q("SELECT seq FROM notes WHERE user_id = ?", (user_id,)))})
        doomed_notes = {f"N{s}" for s in note_seqs}
        if note_seqs and not whole_user:
            # surviving sessions these notes also cited: re-derive their facts on the next light pass
            others = {r[0] for r in q(
                f"SELECT DISTINCT t.session_id FROM note_sources ns JOIN turns t ON t.id = ns.turn_id"
                f" WHERE ns.note_seq IN ({_marks(note_seqs)})", note_seqs)} - set(session_ids)
            for sid in others:
                report.sessions_requeued += q("DELETE FROM processed_sessions WHERE session_id = ? AND pass = 'light'", (sid,)).rowcount
        if note_seqs:
            m = _marks(note_seqs)
            q(f"DELETE FROM note_sources WHERE note_seq IN ({m})", note_seqs)
            q(f"DELETE FROM note_versions WHERE note_seq IN ({m})", note_seqs)
            q(f"DELETE FROM note_conflicts WHERE note_seq IN ({m}) OR other_seq IN ({m})", note_seqs + note_seqs)
            q(f"DELETE FROM notes_fts WHERE note_seq IN ({m})", note_seqs)
            report.notes = q(f"DELETE FROM notes WHERE seq IN ({m})", note_seqs).rowcount

        # graph relations from doomed notes or doomed turns
        rel_seqs = []
        for r in q("SELECT seq, note_id, source_turn_ids FROM relations WHERE user_id = ?", (user_id,)):
            if whole_user or r["note_id"] in doomed_notes or doomed_turns & set(json.loads(r["source_turn_ids"])):
                rel_seqs.append(r["seq"])
        if rel_seqs:
            q(f"DELETE FROM relations_fts WHERE relation_seq IN ({_marks(rel_seqs)})", rel_seqs)
            report.relations = q(f"DELETE FROM relations WHERE seq IN ({_marks(rel_seqs)})", rel_seqs).rowcount
        orphans = [r[0] for r in q(
            "SELECT e.seq FROM entities e WHERE e.user_id = ? AND NOT EXISTS"
            " (SELECT 1 FROM relations r WHERE r.subject_seq = e.seq OR r.object_seq = e.seq)", (user_id,))]
        if orphans:
            m = _marks(orphans)
            q(f"DELETE FROM entity_aliases WHERE entity_seq IN ({m})", orphans)
            q(f"DELETE FROM entities_fts WHERE entity_seq IN ({m})", orphans)
            report.entities = q(f"DELETE FROM entities WHERE seq IN ({m})", orphans).rowcount

        def cites_doomed(source_json: str) -> bool:
            return whole_user or bool(doomed_notes & set(json.loads(source_json)))

        page_seqs = [r["seq"] for r in q("SELECT seq, source_note_ids FROM pages WHERE user_id = ?", (user_id,)) if cites_doomed(r["source_note_ids"])]
        if page_seqs:
            q(f"DELETE FROM pages_fts WHERE page_seq IN ({_marks(page_seqs)})", page_seqs)
            report.pages = q(f"DELETE FROM pages WHERE seq IN ({_marks(page_seqs)})", page_seqs).rowcount
        for r in q("SELECT version, source_note_ids FROM core_memory WHERE user_id = ?", (user_id,)).fetchall():
            if cites_doomed(r["source_note_ids"]):
                report.core_versions += q("DELETE FROM core_memory WHERE user_id = ? AND version = ?", (user_id, r["version"])).rowcount
        for r in q("SELECT seq, source_note_ids FROM skills WHERE user_id = ?", (user_id,)).fetchall():
            if cites_doomed(r["source_note_ids"]):
                report.skills += q("DELETE FROM skills WHERE seq = ?", (r["seq"],)).rowcount

        # answer records: delete those that used doomed turns or notes; redact trace steps that only mention them
        doomed_ids = doomed_turns | doomed_notes | {f"P{p}" for p in page_seqs}
        pattern = None if whole_user else _mentions(doomed_ids)
        for r in q("SELECT seq, record FROM answers WHERE user_id = ?", (user_id,)).fetchall():
            rec = json.loads(r["record"])
            if whole_user or doomed_ids & _strings({k: rec.get(k) for k in _USED}):
                report.answers += q("DELETE FROM answers WHERE seq = ?", (r["seq"],)).rowcount
                continue
            pipeline = rec.get("pipeline") or []
            hit = [pattern is not None and bool(pattern.search(json.dumps(e))) for e in pipeline]
            evidence = {k: [i for i in rec.get(k) or [] if i not in doomed_ids] for k in ("evidence_turn_ids", "evidence_note_ids")}
            if any(hit) or any(len(v) != len(rec.get(k) or []) for k, v in evidence.items()):
                rec.update(evidence)
                rec["pipeline"] = [{"step": e["step"], "title": e["title"], "at_ms": e.get("at_ms"),
                                    "data": {"redacted": "mentioned forgotten content"}} if h else e
                                   for e, h in zip(pipeline, hit)]
                q("UPDATE answers SET record = ? WHERE seq = ?", (json.dumps(rec, sort_keys=True), r["seq"]))
                report.answer_traces_redacted += 1

        # vectors: index entries for deleted items, then any cached vector nothing references any more
        doomed_items = [("turn", t) for t in turn_ids] + [("note", n) for n in doomed_notes] + [("page", f"P{p}") for p in page_seqs]
        for kind, item in doomed_items:
            report.vectors += q("DELETE FROM vector_index WHERE kind = ? AND item_id = ? AND user_id = ?", (kind, item, user_id)).rowcount
        if whole_user:
            report.vectors += q("DELETE FROM vector_index WHERE user_id = ?", (user_id,)).rowcount
        q("DELETE FROM vector_cache WHERE NOT EXISTS (SELECT 1 FROM vector_index i"
          " WHERE i.model = vector_cache.model AND i.content_hash = vector_cache.content_hash)")

        # transcripts last
        if turn_ids:
            m = _marks(turn_ids)
            q(f"DELETE FROM turns_fts WHERE turn_id IN ({m})", turn_ids)
            report.turns = q(f"DELETE FROM turns WHERE id IN ({m})", turn_ids).rowcount
        if session_ids:
            m = _marks(session_ids)
            q(f"DELETE FROM session_compactions WHERE session_id IN ({m})", session_ids)  # summaries quote the turns
            q(f"DELETE FROM processed_sessions WHERE session_id IN ({m})", session_ids)
            q(f"DELETE FROM thread_turns WHERE session_id IN ({m})", session_ids)  # titles quote the chat
            q(f"DELETE FROM threads WHERE session_id IN ({m})", session_ids)
            # episodes quote the chat; a storyline it was in is dissolved (its title and vectors
            # came from it too), and the other episodes are linked again on the next deep pass
            touched = [r[0] for r in q(f"SELECT DISTINCT storyline FROM episodes WHERE session_id IN ({m})"
                                       " AND storyline IS NOT NULL", session_ids)]
            q(f"DELETE FROM episodes WHERE session_id IN ({m})", session_ids)
            if touched:
                t = _marks(touched)
                q(f"UPDATE episodes SET storyline = NULL, vec = NULL, linked_at = NULL WHERE storyline IN ({t})", touched)
                q(f"DELETE FROM storylines WHERE seq IN ({t})", touched)
            report.sessions = q(f"DELETE FROM sessions WHERE id IN ({m})", session_ids).rowcount
        if whole_user:
            q("DELETE FROM dream_runs WHERE user_id = ?", (user_id,))
            q("DELETE FROM scheduler_state WHERE user_id = ?", (user_id,))
            q("DELETE FROM deferred_batches WHERE user_id = ?", (user_id,))
            q("DELETE FROM episodes WHERE user_id = ?", (user_id,))
            q("DELETE FROM storylines WHERE user_id = ?", (user_id,))
