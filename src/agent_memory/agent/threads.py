"""Topic threads: keep unrelated turns of a chat out of the answer's prompt.

A chat mixes topics (a trip, then a Python error, then back to the trip). Long-term
memory keeps everything; working memory (the prompt) should hold the thread being
worked on. Each user message is routed to a thread of its session:

    continue   the current thread (the thread of the previous message)
    new        a new thread
    return     an earlier thread of this chat

Routing costs no LLM call:

0. Off in short chats: below settings.threads_min_tokens of session text, every
   message continues (nothing is embedded); everything fits and old turns
   barely distract.
1. Cue words: a follow-up ("and what about her?", "also...") continues; "back to"
   or "as I said" lets an earlier thread win.
2. Embeddings: the message is compared with each thread's centroid (the mean of
   its messages' embeddings). Clearly closer to an earlier thread -> return;
   unlike every thread -> new; otherwise continue. Unsure means continue: a wrong
   split hides context the answer needs, a wrong merge only adds some noise.
3. The answer model labels the topic in its output (`topic`: same / new /
   return to Tn, plus a short title). That costs a few output tokens, names the
   thread, and corrects a wrong routing for the next message on.

With more than one thread, the prompt holds the current thread's turns verbatim
and one line per other thread; the open_thread tool shows one when the line is
not enough (the safety net for a wrong split). Every turn stays in the
transcript and stays retrievable, so provenance is unchanged.

The search query is made standalone without an LLM: the message plus the
previous user message of its thread, so "what about her sister?" searches with
its antecedent.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from ..config import Settings, estimate_tokens
from ..domain import Turn
from ..embeddings import VectorIndex
from ..embeddings.offline import HashEmbedder
from ..storage import MemoryStore, Thread
from ..storage.threads import label
from ..tracing import NULL, Trace
from .tools import recent_window

# "and what about...", "also", "what about her?": the message leans on the one before it.
FOLLOW_UP = re.compile(r"^\s*(and|also|but|so|then|ok(ay)?|what about|how about|why|it|its|it's|that|this|those|"
                       r"these|they|them|he|she|her|his|their|same|more)\b", re.I)
# "back to the trip", "as I said earlier": an earlier topic is coming back.
GOING_BACK = re.compile(r"\b(back to|going back|as i (said|mentioned)|like i said|earlier (you|i|we)|"
                        r"(you|we) (said|talked about) (before|earlier))\b", re.I)
_BACKFILL = 5  # user messages embedded when a long chat first needs a centroid
_TITLE_WORDS = 8


@dataclass
class Routing:
    """Where one message went, and why (also the trace step "Thread routing")."""

    session_id: str
    num: int  # the thread the message is in
    previous: int | None  # the thread of the previous message
    decision: str  # first | off | continue | new | return
    reason: str
    scores: dict[int, float] = field(default_factory=dict)
    created: bool = False  # the thread was created for this message
    vec: np.ndarray | None = None  # the message's embedding (moved with it on a correction)
    model: str = ""
    query: str = ""  # the standalone search query

    def as_dict(self) -> dict:
        return {"thread": label(self.num), "previous": label(self.previous) if self.previous else None,
                "decision": self.decision, "reason": self.reason, "created": self.created,
                "scores": {label(k): round(v, 3) for k, v in sorted(self.scores.items())}, "query": self.query}


@dataclass
class ThreadContext:
    """What of the session the answer model sees when the chat has several threads."""

    window: list[Turn]  # the current thread's turns, verbatim (most recent within the budget)
    stubs: str  # one line per other thread, plus the current topic
    hidden: dict[str, list[Turn]]  # other threads' turns, by label, for open_thread
    dropped: int  # turns of the current thread over the budget


class ThreadRouter:
    def __init__(self, store: MemoryStore, settings: Settings, index: VectorIndex | None):
        self.store = store
        self.settings = settings
        self.index = index
        self._hash = HashEmbedder() if index is None else None  # lexical fallback without an embedder

    @property
    def model(self) -> str:
        return self.index.model if self.index is not None else self._hash.model  # type: ignore[union-attr]

    def _embed(self, texts: list[str]) -> list[np.ndarray]:
        if self.index is not None:
            return [self.index.embed_query(t) for t in texts]
        return self._hash.embed(texts)  # type: ignore[union-attr]

    # ------------------------------------------------------------------ routing

    def route(self, user_id: str, history: list[Turn], turn: Turn, trace: Trace = NULL) -> Routing:
        """Put the logged user turn `turn` into a thread of its session."""
        routing = self._decide(user_id, history, turn)
        self.store.threads.assign(turn, routing.num)
        if routing.vec is not None:
            self._add_vector(routing.session_id, routing.num, routing.vec, +1)
        routing.query = self._query(history, turn, routing)
        trace.emit("thread", "Thread routing", **routing.as_dict(),
                   threads=[{"thread": t.label, "title": t.title, "messages": n}
                            for t, n in self._counts(routing.session_id, [*history, turn])])
        return routing

    def _decide(self, user_id: str, history: list[Turn], turn: Turn) -> Routing:
        sid = turn.session_id
        threads = {t.num: t for t in self.store.threads.for_session(sid)}
        if not threads:  # the chat's first message, or a chat from before threads existed
            first = self.store.threads.create(sid, user_id)
            first_user = next((t for t in history if t.role == "user"), None)
            if first_user is not None:
                self.store.threads.assign(first_user, first.num)
            return Routing(sid, first.num, first.num if history else None, "first",
                           "the chat's first thread", created=not history)
        of_turn = self.store.threads.of_turns(sid, history)
        previous = next((of_turn[t.id] for t in reversed(history) if t.id in of_turn), min(threads))
        session_tokens = sum(estimate_tokens(t.content) for t in history)
        if not self.settings.threads or session_tokens < self.settings.threads_min_tokens:
            why = "threads off" if not self.settings.threads else (
                f"short chat (~{session_tokens} of {self.settings.threads_min_tokens} tokens): everything stays in the prompt")
            return Routing(sid, previous, previous, "off", why)

        vec = self._embed([turn.content])[0]
        scores = {}
        for num, thread in threads.items():
            centroid = thread.centroid(self.model) if thread.n else None
            if centroid is None:
                centroid = self._backfill(thread, history, of_turn)
            if centroid is not None:
                scores[num] = float(np.dot(vec, centroid))
        current = scores.get(previous, 0.0)
        others = {n: v for n, v in scores.items() if n != previous}
        best, best_score = max(others.items(), key=lambda kv: kv[1]) if others else (None, 0.0)
        s = self.settings
        base = dict(scores=scores, vec=vec, model=self.model)
        if GOING_BACK.search(turn.content) and best is not None and best_score > current:
            return Routing(sid, best, previous, "return", f"'back to' cue; {label(best)} is closest ({best_score:.2f})", **base)
        if FOLLOW_UP.match(turn.content):
            return Routing(sid, previous, previous, "continue", "follow-up wording: continues the current thread", **base)
        if best is not None and best_score >= s.thread_return_above and best_score - current >= s.thread_return_margin:
            return Routing(sid, best, previous, "return",
                           f"{label(best)} {best_score:.2f} vs current {current:.2f} (return at {s.thread_return_above:g}, "
                           f"margin {s.thread_return_margin:g})", **base)
        if scores and max(scores.values()) < s.thread_new_below:
            new = self.store.threads.create(sid, user_id)
            return Routing(sid, new.num, previous, "new",
                           f"unlike every thread (best {max(scores.values()):.2f} < {s.thread_new_below:g})", created=True, **base)
        return Routing(sid, previous, previous, "continue",
                       f"current {current:.2f}; not clearly another topic (unsure means continue)", **base)

    def _backfill(self, thread: Thread, history: list[Turn], of_turn: dict[str, int]) -> np.ndarray | None:
        """A thread that has no centroid yet (the chat was short until now): embed its last few messages."""
        texts = [t.content for t in history if t.role == "user" and of_turn.get(t.id) == thread.num][-_BACKFILL:]
        if not texts:
            return None
        vecs = self._embed(texts)
        thread.vec, thread.n, thread.model = np.sum(vecs, axis=0).astype(np.float32), len(vecs), self.model
        self.store.threads.save_vector(thread)
        return thread.centroid(self.model)

    def _add_vector(self, session_id: str, num: int, vec: np.ndarray, sign: int) -> None:
        thread = next((t for t in self.store.threads.for_session(session_id) if t.num == num), None)
        if thread is None:
            return
        if thread.vec is None or thread.model != self.model:
            if sign < 0:
                return
            thread.vec, thread.n, thread.model = vec.astype(np.float32).copy(), 1, self.model
        else:
            thread.vec = (thread.vec + sign * vec).astype(np.float32)
            thread.n = max(0, thread.n + sign)
        self.store.threads.save_vector(thread)

    def _query(self, history: list[Turn], turn: Turn, routing: Routing) -> str:
        """The standalone search query: the message plus the previous user message of its thread."""
        if routing.decision == "new" or (routing.decision == "first" and not history):
            return turn.content
        of_turn = self.store.threads.of_turns(turn.session_id, history)
        before = next((t for t in reversed(history) if t.role == "user" and of_turn.get(t.id, routing.num) == routing.num), None)
        return f"{before.content}\n{turn.content}" if before else turn.content

    # ------------------------------------------------------------------ prompt

    def context(self, history: list[Turn], routing: Routing) -> ThreadContext | None:
        """The thread view of the session, or None when the chat has one thread (the usual
        session window and compaction apply then)."""
        threads = {t.num: t for t in self.store.threads.for_session(routing.session_id)}
        if len(threads) < 2:
            return None
        of_turn = self.store.threads.of_turns(routing.session_id, history)
        mine = [t for t in history if of_turn.get(t.id) == routing.num]
        window = recent_window(mine, self.settings.history_budget_tokens) if mine else []
        hidden: dict[str, list[Turn]] = {}
        for t in history:
            num = of_turn.get(t.id)
            if num is not None and num != routing.num:
                hidden.setdefault(label(num), []).append(t)
        current = threads[routing.num]
        lines = [f"[{label(n)}] {_title(threads[n], turns)} — {len(turns)} turns"
                 for n, turns in ((int(k[1:]), v) for k, v in hidden.items())]
        here = f"[{current.label}] {current.title or '(not named yet)'}" + (" — new topic" if routing.created else "")
        stubs = ("[Topics of this chat. Only the current topic's turns are shown below; the others are left out to keep "
                 "the conversation focused. Call open_thread to read one if the message needs it.]\n"
                 f"Current topic: {here}\nOther topics earlier in this chat:\n" + ("\n".join(lines) or "(none)"))
        return ThreadContext(window=window, stubs=stubs, hidden=hidden, dropped=len(mine) - len(window))

    def topic_hint(self, routing: Routing) -> str:
        """For the message block: the thread ids the answer's `topic` field may name."""
        threads = self.store.threads.for_session(routing.session_id)
        listed = "; ".join(f"{t.label} {t.title or '(not named yet)'}" for t in threads)
        previous = label(routing.previous) if routing.previous else "none (first message)"
        return f"Topics so far: {listed}. The previous message was in {previous}; this one was placed in {label(routing.num)}."

    # ------------------------------------------------------------------ the answer's label

    def apply_topic(self, routing: Routing, topic: dict | None, turn: Turn, trace: Trace = NULL) -> dict:
        """Apply the answer model's `topic` label: name the thread, and move the message if the
        model placed it elsewhere (so the next message starts from the right thread)."""
        if not topic:
            return {"applied": False, "reason": "no topic label"}
        change = (topic.get("change") or "same").lower()
        title = " ".join((topic.get("title") or "").split()[:_TITLE_WORDS]).strip(" .")[:80]
        threads = {t.num: t for t in self.store.threads.for_session(routing.session_id)}
        target = routing.num
        if routing.decision in ("off", "first"):
            pass  # short chat, or its first message: the label only names the thread
        elif change == "same" and routing.previous is not None:
            target = routing.previous
        elif change == "new" and not routing.created:
            target = self.store.threads.create(routing.session_id, threads[routing.num].user_id).num
        elif change == "return":
            named = _thread_num(topic.get("thread"))
            if named in threads:
                target = named
        moved = target != routing.num
        if moved:
            self.store.threads.assign(turn, target)
            if routing.vec is not None:
                self._add_vector(routing.session_id, routing.num, routing.vec, -1)
                self._add_vector(routing.session_id, target, routing.vec, +1)
            if routing.created:  # made for this message, now empty
                self.store.threads.delete(routing.session_id, routing.num)
        target_thread = next((t for t in self.store.threads.for_session(routing.session_id) if t.num == target), None)
        named = False
        if title and target_thread is not None and (not target_thread.title or (change == "new" and moved)):
            self.store.threads.set_title(routing.session_id, target, title)
            named = True
        out = {"applied": True, "change": change, "thread": label(target), "moved": moved,
               "from": label(routing.num) if moved else None, "name": title, "named": named}
        trace.emit("topic", "Topic label from the answer", **out)
        return out

    def _counts(self, session_id: str, turns: list[Turn]) -> list[tuple[Thread, int]]:
        of_turn = self.store.threads.of_turns(session_id, turns)
        return [(t, sum(1 for n in of_turn.values() if n == t.num)) for t in self.store.threads.for_session(session_id)]


def _title(thread: Thread, turns: list[Turn]) -> str:
    if thread.title:
        return thread.title
    first = next((t.content for t in turns if t.role == "user"), "")
    return " ".join(first.split()[:_TITLE_WORDS]) + ("…" if len(first.split()) > _TITLE_WORDS else "")


def _thread_num(value: str | None) -> int | None:
    match = re.fullmatch(r"\s*\[?T?(\d+)\]?\s*", value or "", re.I)
    return int(match.group(1)) if match else None
