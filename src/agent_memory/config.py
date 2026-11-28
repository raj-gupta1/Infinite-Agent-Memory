"""Runtime settings, read from environment variables with sensible defaults.

Every knob that changes what the model sees (model id, effort, budgets) lives
here so that an evaluation run can record its exact configuration.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, replace
from pathlib import Path

# Default model per backend; override with AGENT_MEMORY_MODEL.
DEFAULT_MODELS = {"openai": "gpt-5.5", "anthropic": "claude-opus-5-5", "offline": "offline-stub"}
DEFAULT_DB = Path(".memory") / "memory.db"


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    return int(value) if value else default


@dataclass(frozen=True)
class Settings:
    """Configuration for one memory instance."""

    db_path: Path = DEFAULT_DB
    # "openai" (default) or "anthropic" call a hosted model; "offline" uses the
    # deterministic stub in fake_llm.py (tests, demos without an API key).
    llm: str = "openai"
    model: str = ""  # empty = the backend's default in DEFAULT_MODELS
    answer_effort: str = "medium"
    dream_effort: str = "medium"
    # Send the effort as reasoning_effort (OpenAI reasoning models). Turn off
    # for models that do not take it.
    reasoning: bool = True
    use_fallbacks: bool = True
    max_tokens: int = 16000

    # Injected context ("core memory") must stay small: it is loaded into
    # every session and cached as one block.
    core_budget_tokens: int = 2000
    # Retrieved evidence shown to the answer model per question.
    evidence_budget_tokens: int = 8000
    notes_k: int = 20
    turns_k: int = 12
    pages_k: int = 4
    # Extra memory_search rounds the answer model may take (0 = single shot).
    max_tool_rounds: int = 2

    # Retrieval: "hybrid" (BM25 + vectors, fused), "bm25" or "vector".
    retrieval: str = "hybrid"
    # "openai", "offline" (hashed bag of words, no network) or "none";
    # empty = "offline" when llm is offline, else "openai".
    embedder: str = ""
    embedding_model: str = "text-embedding-3-small"
    embedding_dims: int = 0  # 0 = the model's full dimension (1536)

    @classmethod
    def from_env(cls, **overrides: object) -> "Settings":
        base = cls(
            db_path=Path(os.environ.get("AGENT_MEMORY_DB", str(DEFAULT_DB))),
            llm=os.environ.get("AGENT_MEMORY_LLM", "openai"),
            model=os.environ.get("AGENT_MEMORY_MODEL", ""),
            reasoning=os.environ.get("AGENT_MEMORY_REASONING", "1") not in ("0", "false", "no"),
            answer_effort=os.environ.get("AGENT_MEMORY_ANSWER_EFFORT", "medium"),
            dream_effort=os.environ.get("AGENT_MEMORY_DREAM_EFFORT", "medium"),
            core_budget_tokens=_env_int("AGENT_MEMORY_CORE_BUDGET", 2000),
            evidence_budget_tokens=_env_int("AGENT_MEMORY_EVIDENCE_BUDGET", 8000),
            max_tool_rounds=_env_int("AGENT_MEMORY_MAX_TOOL_ROUNDS", 2),
            retrieval=os.environ.get("AGENT_MEMORY_RETRIEVAL", "hybrid"),
            embedder=os.environ.get("AGENT_MEMORY_EMBEDDER", ""),
            embedding_model=os.environ.get("AGENT_MEMORY_EMBEDDING_MODEL", "text-embedding-3-small"),
            embedding_dims=_env_int("AGENT_MEMORY_EMBEDDING_DIMS", 0),
        )
        clean = {k: v for k, v in overrides.items() if v is not None}
        if "db_path" in clean:
            clean["db_path"] = Path(str(clean["db_path"]))
        return replace(base, **clean)

    def resolved_embedder(self) -> str:
        if self.retrieval == "bm25":
            return "none"
        if self.embedder:
            return self.embedder
        return "offline" if self.llm == "offline" else "openai"

    def resolved_model(self) -> str:
        return self.model or DEFAULT_MODELS.get(self.llm, "")

    def to_dict(self) -> dict:
        data = asdict(self)
        data["db_path"] = str(self.db_path)
        data["model"] = self.resolved_model()
        data["embedder"] = self.resolved_embedder()
        return data


def estimate_tokens(text: str) -> int:
    """Cheap token estimate (about 4 characters per token) for budgets.

    Budgets only need to be conservative, not exact; the exact count comes
    back in each API response's usage block.
    """
    return max(1, (len(text) + 3) // 4)
