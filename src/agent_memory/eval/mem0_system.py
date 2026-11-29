"""Mem0 (open source, Apache-2.0) as a system under test, inside this harness.

Same questions, same answer model and same judge as every other system, so the
comparison is like for like, instead of quoting numbers published under other
setups. Mem0 builds its memory its own way (its LLM extracts and updates facts
in a local Qdrant store) and answers with the prompt Mem0 publishes for LoCoMo
(third_party/mem0_locomo_prompts.py).

Install it with `uv sync --extra compare`. It needs a real model and an
embedder: `OPENAI_API_KEY` (embeddings, and the model if the backend is OpenAI),
or `ANTHROPIC_API_KEY` with Claude plus a local fastembed embedder.

Two things differ from the hosted Mem0 platform and are recorded in each run:
- the open-source `Memory.add` refuses a `timestamp` ("platform-only"), so each
  session's date is given in the first message and as metadata, and memories
  are shown to the answerer with their session date;
- Mem0's internal model calls (extraction, updates) are not counted in this
  harness's token totals; only its answer calls are.
"""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
from collections import defaultdict
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from ..llm import LLM
from .dataset import Question
from .third_party import mem0_locomo_prompts as mem0_prompts

MemoryFactory = Callable[[dict], Any]

ANSWER_INSTRUCTIONS = ("Follow the instructions in the message. Think through the steps in `reasoning`, "
                       "then put your final answer, what you would write after ANSWER:, in `answer`.")
ANSWER_SCHEMA = {"type": "object", "properties": {"reasoning": {"type": "string"}, "answer": {"type": "string"}},
                 "required": ["reasoning", "answer"], "additionalProperties": False}


def human_date(iso: str | None) -> str:
    try:
        return datetime.fromisoformat((iso or "")[:19]).strftime("%A, %B %d, %Y")
    except ValueError:
        return iso or "unknown date"


def default_factory(config: dict) -> Any:
    try:
        from mem0 import Memory
    except ImportError as exc:  # optional dependency
        raise RuntimeError("the mem0 system needs the mem0ai package: uv sync --extra compare") from exc
    return Memory.from_config(config)


class Mem0System:
    def __init__(self, base_dir: Path, *, backend: str, model: str, embedding_model: str = "text-embedding-3-small",
                 top_k: int = 30, factory: MemoryFactory | None = None):
        self.base_dir = base_dir
        self.backend, self.model, self.embedding_model, self.top_k = backend, model, embedding_model, top_k
        self.factory = factory or default_factory
        self._memories: dict[str, Any] = {}
        self._locks: dict[str, threading.Lock] = defaultdict(threading.Lock)
        self._guard = threading.Lock()

    def config(self, key: str) -> dict:
        where = self.base_dir / key
        reasoning = self.model.startswith(("gpt-5", "o1", "o3", "o4"))
        llm = ({"provider": "openai", "config": {"model": self.model, "is_reasoning_model": reasoning}} if self.backend == "openai"
               else {"provider": "anthropic", "config": {"model": self.model}})
        embedder = ({"provider": "openai", "config": {"model": self.embedding_model}} if os.environ.get("OPENAI_API_KEY")
                    else {"provider": "fastembed", "config": {}})
        dims = 1536 if embedder["provider"] == "openai" else 384
        return {"llm": llm, "embedder": embedder, "history_db_path": str(where / "history.db"),
                "vector_store": {"provider": "qdrant", "config": {"collection_name": "mem0", "path": str(where / "qdrant"),
                                                                  "on_disk": True, "embedding_model_dims": dims}}}

    def _lock(self, key: str) -> threading.Lock:
        with self._guard:
            return self._locks[key]

    def _memory(self, key: str) -> Any:
        if key not in self._memories:
            (self.base_dir / key).mkdir(parents=True, exist_ok=True)
            self._memories[key] = self.factory(self.config(key))
        return self._memories[key]

    def build(self, q: Question) -> dict:
        """Add every session of the history, oldest first (once per memory key; resumable)."""
        key = q.memory_key
        marker = self.base_dir / key / "build.json"
        with self._lock(key):
            if marker.exists() and (self.base_dir / key / "qdrant").exists():  # a summary without its store is rebuilt
                return json.loads(marker.read_text())
            if (self.base_dir / key).exists() and key not in self._memories:
                shutil.rmtree(self.base_dir / key)  # an interrupted build starts over
            memory = self._memory(key)
            started = time.perf_counter()
            for s in sorted(q.sessions, key=lambda s: s.started_at or ""):
                messages = [{"role": "user", "content": f"(This conversation took place on {human_date(s.started_at)}.)"}]
                messages += [{"role": t.role, "content": t.content} for t in s.turns]
                memory.add(messages, user_id=key, metadata={"session_date": s.started_at, "session_id": s.session_id}, infer=True)
            count = len((memory.get_all(filters={"user_id": key}, top_k=10_000) or {}).get("results", []))
            info = {"build": "mem0", "seconds": round(time.perf_counter() - started, 2), "llm_calls": None,
                    "usage": {}, "counts": {"sessions": len(q.sessions), "notes": count}, "runs": []}
            marker.write_text(json.dumps(info))
            return info

    def answer(self, q: Question, llm: LLM, effort: str) -> tuple[str, dict, list[dict]]:
        """Search Mem0, then answer with Mem0's published LoCoMo answer prompt. Returns (answer, usage, memories)."""
        key = q.memory_key
        with self._lock(key):
            found = (self._memory(key).search(q.question, top_k=self.top_k, filters={"user_id": key}) or {}).get("results", [])
        dated = [{**m, "created_at": (m.get("metadata") or {}).get("session_date") or m.get("created_at", "")} for m in found]
        prompt = mem0_prompts.get_answer_generation_prompt(q.question, dated, reference_date=human_date(q.question_date))
        result = llm.structured(route="mem0_answer", instructions=ANSWER_INSTRUCTIONS, user_content=prompt, schema=ANSWER_SCHEMA,
                                effort=effort, payload={"question": q.question,
                                                        "history": "\n".join(m.get("memory", "") for m in dated)})
        return str(result.data.get("answer", "")).strip(), result.usage, dated
