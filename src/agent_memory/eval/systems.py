"""The systems under test, all answering with the same model.

    no-memory      the question alone: how far general knowledge gets
    full-context   every haystack session in the prompt (truncated to a token
                   budget, oldest sessions dropped first): the brute-force bound
    rag-turns      top-K transcript turns by embedding similarity: the vector
                   RAG design (the original Miro diagram's retrieval)
    ours           this system: dreaming (notes, graph, pages, injected
                   context, skills), hybrid retrieval, provenance checks
    ours-*         ablations: one component switched off (see ABLATIONS)
    mem0           Mem0, open source, run in this harness (mem0_system.py)

Memory for a question is built once per build kind and cached on disk:
`raw` (transcripts + vector index) serves rag-turns and ours-no-dreaming,
`dreamed` (raw + a full light and deep pass) serves ours and its other
ablations. A build belongs to a question's memory key: the question itself on
LongMemEval, the whole conversation on LoCoMo (its questions share it). Dreaming runs after the whole haystack is ingested; the light pass
still processes sessions oldest first, as it would after each session.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import shutil
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from ..app import MemorySystem
from ..config import Settings, estimate_tokens
from ..embeddings import Embedder
from ..llm import LLM, LLMResult, UsageLog
from ..retrieval import Retriever
from ..storage import MemoryStore
from .dataset import Question
from .mem0_system import Mem0System

log = logging.getLogger("agent_memory.eval")

ABLATIONS: dict[str, dict] = {  # system -> settings overrides on top of `ours`
    "ours": {},
    "ours-no-graph": {"graph": False},
    "ours-bm25": {"retrieval": "bm25"},
    "ours-no-skills": {"skills": False},
    "ours-no-verify": {"verify_claims": False},
    "ours-no-dreaming": {},
}
BUILD_FOR = {"rag-turns": "raw", "ours-no-dreaming": "raw", **{k: "dreamed" for k in ABLATIONS if k != "ours-no-dreaming"}}

BASELINE_INSTRUCTIONS = (
    "You are a helpful assistant answering the user's question about your past conversations with them. "
    "Use the chat history provided (if any). Pay attention to dates: the question is asked on the current date, "
    "and later information overrides earlier information. If the history does not contain the answer, say that "
    "you don't know rather than guessing. Answer concisely."
)
BASELINE_SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"],
                   "additionalProperties": False}


@dataclass
class Response:
    text: str
    usage: dict
    latency_ms: float
    cited_turn_ids: list[str] | None = None  # None: the system does not cite
    retrieved_turn_ids: list[str] | None = None  # None: not a retrieval system (or everything was shown)
    abstained: bool | None = None
    extra: dict = field(default_factory=dict)


class CountingLLM:
    """Attributes token usage to one question: wraps the shared client."""

    def __init__(self, inner: LLM):
        self.inner = inner
        self.usage: dict[str, int] = {}
        self.calls = 0
        self._lock = threading.Lock()

    @property
    def usage_log(self) -> UsageLog:
        return self.inner.usage_log

    def structured(self, **kwargs) -> LLMResult:
        result = self.inner.structured(**kwargs)
        with self._lock:
            self.calls += 1
            for k, v in (result.usage or {}).items():
                if isinstance(v, int):
                    self.usage[k] = self.usage.get(k, 0) + v
        return result


def merge_usage(*usages: dict) -> dict:
    out: dict[str, int] = {}
    for u in usages:
        for k, v in (u or {}).items():
            if isinstance(v, int):
                out[k] = out.get(k, 0) + v
    return out


def _turn_lines(sessions, budget_tokens: int | None = None) -> tuple[str, int]:
    """Sessions in time order as text; with a budget, the oldest sessions are dropped first."""
    blocks = []
    for s in sorted(sessions, key=lambda s: s.started_at or ""):
        lines = [f"### Session {s.session_id} ({s.started_at})"] + [f"{t.role}: {t.content}" for t in s.turns]
        blocks.append("\n".join(lines))
    dropped = 0
    if budget_tokens is not None:
        while blocks and sum(estimate_tokens(b) for b in blocks) > budget_tokens:
            blocks.pop(0)
            dropped += 1
    return "\n\n".join(blocks), dropped


class Runner:
    """Builds memory and answers one question with one system."""

    def __init__(self, base: Settings, llm: LLM, embedder: Embedder | None, memory_dir: Path, *,
                 rag_top_k: int, full_context_tokens: int, mem0: Mem0System | None = None):
        self.base = base
        self.llm = llm
        self.embedder = embedder
        self.memory_dir = memory_dir
        self.rag_top_k = rag_top_k
        self.full_context_tokens = full_context_tokens
        self.mem0 = mem0 or Mem0System(memory_dir / "mem0", backend=base.llm, model=base.resolved_model(),
                                       embedding_model=base.embedding_model)
        self._locks: dict[str, threading.Lock] = {}
        self._guard = threading.Lock()

    def _lock(self, key: str) -> threading.Lock:
        with self._guard:
            return self._locks.setdefault(key, threading.Lock())

    # ------------------------------------------------------------------ memory builds

    def db_path(self, build: str, q: Question) -> Path:
        return self.memory_dir / build / f"{q.memory_key}.db"

    def build(self, build: str, q: Question) -> dict:
        """Ingest (and for `dreamed`, dream) once per memory key; the marker file makes it resumable.
        Questions that share a memory (LoCoMo) wait for the one build."""
        with self._lock(f"{build}/{q.memory_key}"):
            return self._build(build, q)

    def _build(self, build: str, q: Question) -> dict:
        path = self.db_path(build, q)
        marker = path.with_suffix(".json")
        if marker.exists() and path.exists():  # a summary without its database (e.g. pulled from git) is rebuilt
            return json.loads(marker.read_text())
        for leftover in path.parent.glob(f"{q.memory_key}.db*"):  # an interrupted build starts over
            leftover.unlink()
        path.parent.mkdir(parents=True, exist_ok=True)
        log.info("building %s memory for %s: %d sessions", build, q.memory_key, len(q.sessions))
        counting = CountingLLM(self.llm)
        started = time.perf_counter()
        settings = dataclasses.replace(self.base, db_path=path)
        with MemorySystem(settings, llm=counting, embedder=self.embedder) as system:
            system.seed_skills()
            system.ingest(q.sessions)
            runs = system.dream(q.memory_key, deep=True) if build == "dreamed" else []
            system.sync_index(q.memory_key)
            counts = {t: system.store.count(t, q.memory_key) for t in ("sessions", "turns", "notes", "pages")}
        info = {"build": build, "seconds": round(time.perf_counter() - started, 2), "llm_calls": counting.calls,
                "usage": counting.usage, "counts": counts, "runs": [r.as_dict() for r in runs]}
        marker.write_text(json.dumps(info))
        tokens = sum(v for k, v in counting.usage.items() if k.endswith("input_tokens"))
        log.info("built %s memory for %s in %.0fs: %d model calls, %d input tokens, %s", build, q.memory_key,
                 info["seconds"], counting.calls, tokens, ", ".join(f"{v} {k}" for k, v in counts.items()))
        return info

    # ------------------------------------------------------------------ systems

    def answer(self, system: str, q: Question) -> Response:
        if system == "no-memory":
            return self._baseline(q, None)
        if system == "full-context":
            history, dropped = _turn_lines(q.sessions, self.full_context_tokens)
            return self._baseline(q, history, extra={"sessions_dropped_for_budget": dropped})
        if system == "rag-turns":
            return self._rag(q)
        if system in ABLATIONS:
            return self._ours(system, q)
        if system == "mem0":
            return self._mem0(q)
        raise ValueError(f"unknown system {system}")

    def _mem0(self, q: Question) -> Response:
        self.mem0.build(q)
        started = time.perf_counter()
        text, usage, memories = self.mem0.answer(q, self.llm, self.base.answer_effort)
        return Response(text=text, usage=usage, latency_ms=round((time.perf_counter() - started) * 1000, 1),
                        extra={"memories_used": len(memories)})

    def _baseline(self, q: Question, history: str | None, *, retrieved: list[str] | None = None,
                  extra: dict | None = None) -> Response:
        counting = CountingLLM(self.llm)
        content = f"Current date: {q.question_date}\n\n"
        if history is not None:
            content += f"Chat history:\n{history or '(empty)'}\n\n"
        content += f"Question: {q.question}"
        started = time.perf_counter()
        result = counting.structured(route="baseline", instructions=BASELINE_INSTRUCTIONS, user_content=content,
                                     schema=BASELINE_SCHEMA, effort=self.base.answer_effort,
                                     payload={"question": q.question, "history": history or ""})
        return Response(text=str(result.data.get("answer", "")), usage=counting.usage,
                        latency_ms=round((time.perf_counter() - started) * 1000, 1), retrieved_turn_ids=retrieved,
                        extra={**(extra or {}), "prompt_tokens_estimate": estimate_tokens(content)})

    def _rag(self, q: Question) -> Response:
        self.build("raw", q)
        settings = dataclasses.replace(self.base, db_path=self.db_path("raw", q), retrieval="vector", graph=False,
                                       turns_k=self.rag_top_k, notes_k=0, pages_k=0, evidence_budget_tokens=10**9)
        started = time.perf_counter()
        with MemoryStore(settings.db_path) as store:
            from ..embeddings import VectorIndex
            evidence = Retriever(store, settings, VectorIndex(store, self.embedder)).search(q.memory_key, q.question)
            turns = sorted(evidence.turns, key=lambda t: (t.ts or "", t.session_id, t.idx))
        history = "\n".join(f"[{t.ts}] {t.role}: {t.content}" for t in turns)
        retrieval_ms = (time.perf_counter() - started) * 1000
        response = self._baseline(q, history, retrieved=[t.id for t in turns])
        response.latency_ms = round(response.latency_ms + retrieval_ms, 1)
        return response

    def _ours(self, system: str, q: Question) -> Response:
        build = BUILD_FOR[system]
        self.build(build, q)
        settings = dataclasses.replace(self.base, db_path=self.db_path(build, q), **ABLATIONS[system])
        counting = CountingLLM(self.llm)
        with MemorySystem(settings, llm=counting, embedder=self.embedder if settings.retrieval != "bm25" else None) as mem:
            started = time.perf_counter()
            answer = mem.ask(q.memory_key, q.question, now=q.question_date)
            latency = (time.perf_counter() - started) * 1000
            record = mem.store.answers.get(answer.id) if answer.id else {}
        steps = {e["step"]: e.get("data", {}).get("duration_ms") for e in (record or {}).get("pipeline", [])
                 if e.get("data", {}).get("duration_ms") is not None}
        return Response(text=answer.answer, usage=counting.usage, latency_ms=round(latency, 1),
                        cited_turn_ids=sorted({t for c in answer.claims for t in c.turn_ids}),
                        retrieved_turn_ids=answer.evidence_turn_ids, abstained=answer.abstained,
                        extra={"answer_id": answer.id, "claims": len(answer.claims), "removed": len(answer.rejected_claims),
                               "step_ms": steps, "tool_calls": len((record or {}).get("tool_calls", []))})


def clear_builds(memory_dir: Path) -> None:
    shutil.rmtree(memory_dir, ignore_errors=True)
