"""Memory saver: when to save a live chat to memory (run the light pass).

Plain code, no model. Saving after every reply costs one extraction call per
reply; saving in batches costs one call per batch, and the chat being saved is
already in the prompt, so nothing is lost while its turns wait. Extraction
that sees several exchanges at once also has the whole arc ("moving to Pune…
actually Bangalore") instead of fragments.

Triggers (mode "batched", the default):

    enough conversation   a chat has >= save_after_exchanges unsaved exchanges,
                          or >= save_after_tokens tokens of unsaved turns
    switched chats        the user sent a message in another chat: the chats
                          they left are saved (if >= save_min_tokens unsaved)
    idle                  a chat's last turn is older than save_idle_seconds
                          (if >= save_min_tokens unsaved); found by a sweep
    save now              the user or a client asks (POST .../sessions/{id}/end)

"Remember that..." is not waited for: the answer model saves it at once with
memory_write. Mode "every_reply" saves the chat after each reply (the old
behaviour, done by the server); mode "manual" saves only on request.

The saver only decides. Running a save is the caller's job (the server runs
it as a background job); `user_lock` keeps saves of one user one at a time,
because two light passes over the same turns would extract them twice.
"""

from __future__ import annotations

import threading
from dataclasses import asdict, dataclass
from datetime import datetime, timezone

from ..config import Settings, estimate_tokens
from ..storage import MemoryStore

PASS = "light"
MODES = ("batched", "every_reply", "manual")

_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


def user_lock(user_id: str) -> threading.Lock:
    """One lock per user for the whole process: saves of one user run one at a time."""
    with _locks_guard:
        return _locks.setdefault(user_id, threading.Lock())


@dataclass(frozen=True)
class ChatMemory:
    """How much of one chat is not saved to memory yet."""

    session_id: str
    unsaved_turns: int
    unsaved_exchanges: int  # user turns among them
    unsaved_tokens: int
    last_turn_at: str | None  # when the newest turn was logged (server clock)

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class SaveDecision:
    session_ids: list[str]  # chats to save now (empty: nothing to do)
    reason: str


class MemorySaver:
    def __init__(self, store: MemoryStore, settings: Settings):
        if settings.save_mode not in MODES:
            raise ValueError(f"unknown save mode {settings.save_mode!r} ({', '.join(MODES)})")
        self.store = store
        self.settings = settings

    def state(self, session_id: str) -> ChatMemory:
        turns = self.store.runs.unprocessed_turns(session_id, PASS)
        row = self.store.db.execute("SELECT MAX(created_at) FROM turns WHERE session_id = ?", (session_id,)).fetchone()
        return ChatMemory(session_id=session_id, unsaved_turns=len(turns),
                          unsaved_exchanges=sum(t.role == "user" for t in turns),
                          unsaved_tokens=sum(estimate_tokens(t.content) for t in turns),
                          last_turn_at=row[0] if row else None)

    def _unsaved(self, user_id: str) -> list[ChatMemory]:
        return [m for s in self.store.runs.unprocessed_sessions(user_id, PASS) if (m := self.state(s.id)).unsaved_turns]

    def after_reply(self, user_id: str, session_id: str) -> SaveDecision:
        """What to save now that `session_id` has a new reply."""
        s = self.settings
        if s.save_mode == "manual":
            return SaveDecision([], "manual: saved only when asked")
        chats = {m.session_id: m for m in self._unsaved(user_id)}
        here = chats.pop(session_id, None)
        left = [m.session_id for m in chats.values() if m.unsaved_tokens >= s.save_min_tokens]
        reasons = [f"you moved on from {len(left)} other chat{'s' if len(left) != 1 else ''}"] if left else []
        save_here = False
        if here is not None:
            if s.save_mode == "every_reply":
                save_here, why = True, "saving after every reply"
            elif here.unsaved_exchanges >= s.save_after_exchanges:
                save_here, why = True, f"{here.unsaved_exchanges} exchanges not saved (saves at {s.save_after_exchanges})"
            elif here.unsaved_tokens >= s.save_after_tokens:
                save_here, why = True, f"~{here.unsaved_tokens} tokens not saved (saves at {s.save_after_tokens})"
            else:
                why = (f"{here.unsaved_exchanges} of {s.save_after_exchanges} exchanges, "
                       f"~{here.unsaved_tokens} of {s.save_after_tokens} tokens: saved later")
            reasons.insert(0, why)
        ids = ([session_id] if save_here else []) + left
        return SaveDecision(ids, "; ".join(reasons) or "nothing unsaved")

    def idle(self, now: datetime | None = None) -> dict[str, list[str]]:
        """Chats of every user whose last turn is older than the idle time and that have
        enough unsaved conversation, grouped by user."""
        s = self.settings
        if s.save_mode == "manual":
            return {}
        now = now or datetime.now(timezone.utc)
        out: dict[str, list[str]] = {}
        for user_id in self.store.transcripts.list_users():
            for m in self._unsaved(user_id):
                if m.unsaved_tokens < s.save_min_tokens or not m.last_turn_at:
                    continue
                if (now - datetime.fromisoformat(m.last_turn_at)).total_seconds() >= s.save_idle_seconds:
                    out.setdefault(user_id, []).append(m.session_id)
        return out
