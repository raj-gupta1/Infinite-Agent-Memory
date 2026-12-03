"""Runtime settings, read from the environment (and a local `.env` file).

Every knob that changes what the model sees (model id, effort, budgets,
retrieval mode, dreaming policy) lives here, so an evaluation run can record
its exact configuration with `Settings.to_dict()`.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, replace
from pathlib import Path

# Default model per backend; override with AGENT_MEMORY_MODEL.
DEFAULT_MODELS = {"openai": "gpt-5.5", "anthropic": "claude-opus-5-5", "offline": "offline-stub"}
# Small model per backend for narrow checks (the grounding check); override with AGENT_MEMORY_SMALL_MODEL.
DEFAULT_SMALL_MODELS = {"openai": "gpt-5.4-mini", "anthropic": "claude-haiku-5-5", "offline": "offline-stub"}
DEFAULT_DB = Path(".memory") / "memory.db"


def load_dotenv(path: str | Path = ".env", *, override: bool = False) -> dict[str, str]:
    """Load KEY=VALUE lines from a .env file into os.environ.

    Variables already set in the environment win unless `override` is true.
    Empty values are skipped, so a blank `OPENAI_API_KEY=` in the file never
    hides a key exported in the shell. Supports comments, `export KEY=...`
    and quoted values. Returns what was loaded.
    """
    file = Path(path)
    if not file.is_file():
        return {}
    loaded: dict[str, str] = {}
    for raw in file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):]
        key, sep, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if not sep or not key:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        else:
            value = value.split(" #", 1)[0].strip()
        if not value:
            continue
        if override or key not in os.environ:
            os.environ[key] = value
            loaded[key] = value
    return loaded


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    return int(value) if value else default


def _env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    return float(value) if value else default


@dataclass(frozen=True)
class Settings:
    """Configuration for one memory system."""

    db_path: Path = DEFAULT_DB

    # Model backend: "openai" (default) or "anthropic" call a hosted model;
    # "offline" uses the deterministic stub (tests, demos without a key).
    llm: str = "openai"
    model: str = ""  # empty = the backend's default in DEFAULT_MODELS
    answer_effort: str = "medium"
    dream_effort: str = "medium"
    reasoning: bool = True  # send effort as reasoning_effort (OpenAI reasoning models)
    use_fallbacks: bool = True  # Claude backend only
    max_tokens: int = 16000

    # Injected context must stay small: it is loaded into every session.
    core_budget_tokens: int = 2000
    # In-session compaction: when a live session's uncompacted turns exceed
    # history_budget_tokens, the older ones are summarised (with citations) and
    # the newest compact_keep_tokens stay verbatim. With compaction off, older
    # turns simply drop out of the prompt (they stay retrievable either way).
    history_budget_tokens: int = 6000
    compaction: bool = True
    compact_keep_tokens: int = 2000
    compact_max_words: int = 400
    # Retrieved evidence shown to the answer model per message.
    evidence_budget_tokens: int = 8000
    notes_k: int = 20
    turns_k: int = 12
    pages_k: int = 4
    max_tool_rounds: int = 1  # extra tool rounds (memory_search, memory_write); 0 = single shot
    # Grounding check: one extra model call per answer verifies that cited
    # turns support each memory segment and that no past fact goes uncited.
    # It runs on the small model: a narrow check of one claim against its turns.
    verify_claims: bool = True
    small_model: str = ""  # empty = the backend's default in DEFAULT_SMALL_MODELS
    # Built-in skills (a few hundred tokens) go into the frozen, cached instructions
    # in full, so the model never spends a round loading them; learned skills stay
    # an index with load_skill.
    inline_skills: bool = True
    # Topic threads (agent/threads.py): once a live chat passes threads_min_tokens,
    # each message is routed to a thread by comparing its embedding with each
    # thread's centroid (no LLM call), and only the current thread goes into the
    # prompt verbatim; other threads are one-line stubs (open_thread shows one).
    # Routing is conservative: when unsure it continues the current thread.
    threads: bool = True
    threads_min_tokens: int = 2000
    thread_new_below: float = 0.20  # similar to no thread above this -> new thread
    thread_return_above: float = 0.40  # an earlier thread this similar ...
    thread_return_margin: float = 0.10  # ... and this much closer than the current one -> go back to it
    # Storylines (dreaming/storylines.py): each thread of a session is an episode
    # (titled by the light pass, no extra call); the deep pass links episodes on the
    # same topic across sessions into storylines by embedding similarity (no LLM
    # call), and wiki pages tell an entity's history storyline by storyline.
    storylines: bool = True
    storyline_link_above: float = 0.55  # an episode this similar to a storyline joins it ...
    storyline_shared_entity: float = 0.40  # ... or this similar, when they share an entity

    # Retrieval: "hybrid" (BM25 + vectors, fused), "bm25" or "vector".
    retrieval: str = "hybrid"
    # "openai", "offline" (hashed bag of words) or "none"; empty = "offline"
    # when llm is offline, else "openai".
    embedder: str = ""
    embedding_model: str = "text-embedding-3-small"
    embedding_dims: int = 0  # 0 = the model's full dimension
    # Memory graph as an extra retrieval signal (entities + dated relations).
    graph: bool = True
    graph_hops: int = 2
    graph_relations_k: int = 20
    # Vector hits less similar than this are dropped, so small talk can retrieve
    # nothing instead of the top-k of everything (BM25 and graph hits are kept).
    vector_floor: float = 0.20

    # Procedural memory (skills). Built-in skills are seeded from skills_dir;
    # learned skills must pass the gate: "replay" (A/B on the user's past
    # requests, judged against their stated rules), "manual" (wait for
    # `agent-memory skills approve`) or "auto" (no gate; demos and tests).
    skills: bool = True
    skills_dir: Path = Path("skills")
    skill_gate: str = "replay"
    skill_gate_cases: int = 3

    # Parallel model/embedding calls (deep-pass steps, many users at once).
    concurrency: int = 8

    # Dreaming schedule (see dreaming/scheduler.py). The light pass runs after
    # every session; the deep pass runs when the policy says so.
    dream_policy: str = "adaptive"  # "adaptive" or "fixed"
    dream_every_n: float = 5.0  # fixed: sessions between deep passes; adaptive: starting threshold
    dream_min_n: float = 2.0  # adaptive bounds
    dream_max_n: float = 20.0
    # Tokens one dreaming pass may spend (0 = no limit). Work that does not fit
    # waits for the next run: sessions stay unprocessed, notes stay unconfirmed.
    dream_token_budget: int = 0
    # Deep pass batching: notes checked per verify call, entities written per page call.
    # 1 = one call per note / entity (the old behaviour).
    verify_batch_size: int = 10
    page_batch_size: int = 5
    # Scheduled deep passes send their verify calls through the provider's Batch API
    # (about half price, results within 24 h; dreaming/deferred.py). Off by default
    # until checked on a real run. "Dream now" and `agent-memory dream` stay direct.
    deep_batch_api: bool = False
    batch_poll_seconds: int = 300  # how often the server asks whether a batch is done

    # Saving to memory (see dreaming/saver.py). "batched": the light pass runs when
    # a chat has enough unsaved conversation, goes idle, or the user moves to another
    # chat; "every_reply": after each reply; "manual": only when asked.
    save_mode: str = "batched"
    save_after_exchanges: int = 8
    save_after_tokens: int = 3000
    save_idle_seconds: int = 300
    save_min_tokens: int = 200  # idle and switched-away chats with less wait for more
    save_sweep_seconds: int = 60  # how often the server looks for idle chats (0 = never)

    # How long the provider keeps a prompt prefix cached after its last use. After
    # that, the console warns that the next message re-sends (re-caches) the prefix.
    # OpenAI keeps prefixes for about 5-10 minutes of inactivity, Claude 5 minutes.
    cache_ttl_seconds: int = 300

    @classmethod
    def from_env(cls, **overrides: object) -> "Settings":
        e = os.environ.get
        base = cls(
            db_path=Path(e("AGENT_MEMORY_DB", str(DEFAULT_DB))),
            llm=e("AGENT_MEMORY_LLM", "openai"),
            model=e("AGENT_MEMORY_MODEL", ""),
            answer_effort=e("AGENT_MEMORY_ANSWER_EFFORT", "medium"),
            dream_effort=e("AGENT_MEMORY_DREAM_EFFORT", "medium"),
            reasoning=e("AGENT_MEMORY_REASONING", "1").lower() not in ("0", "false", "no"),
            core_budget_tokens=_env_int("AGENT_MEMORY_CORE_BUDGET", 2000),
            evidence_budget_tokens=_env_int("AGENT_MEMORY_EVIDENCE_BUDGET", 8000),
            history_budget_tokens=_env_int("AGENT_MEMORY_HISTORY_BUDGET", 6000),
            compaction=e("AGENT_MEMORY_COMPACTION", "1").lower() not in ("0", "false", "no"),
            compact_keep_tokens=_env_int("AGENT_MEMORY_COMPACT_KEEP", 2000),
            max_tool_rounds=_env_int("AGENT_MEMORY_MAX_TOOL_ROUNDS", 1),
            verify_claims=e("AGENT_MEMORY_VERIFY_CLAIMS", "1").lower() not in ("0", "false", "no"),
            small_model=e("AGENT_MEMORY_SMALL_MODEL", ""),
            inline_skills=e("AGENT_MEMORY_INLINE_SKILLS", "1").lower() not in ("0", "false", "no"),
            threads=e("AGENT_MEMORY_THREADS", "1").lower() not in ("0", "false", "no"),
            threads_min_tokens=_env_int("AGENT_MEMORY_THREADS_MIN_TOKENS", 2000),
            thread_new_below=_env_float("AGENT_MEMORY_THREAD_NEW_BELOW", 0.20),
            thread_return_above=_env_float("AGENT_MEMORY_THREAD_RETURN_ABOVE", 0.40),
            thread_return_margin=_env_float("AGENT_MEMORY_THREAD_RETURN_MARGIN", 0.10),
            storylines=e("AGENT_MEMORY_STORYLINES", "1").lower() not in ("0", "false", "no"),
            storyline_link_above=_env_float("AGENT_MEMORY_STORYLINE_LINK_ABOVE", 0.55),
            storyline_shared_entity=_env_float("AGENT_MEMORY_STORYLINE_SHARED_ENTITY", 0.40),
            vector_floor=_env_float("AGENT_MEMORY_VECTOR_FLOOR", 0.20),
            retrieval=e("AGENT_MEMORY_RETRIEVAL", "hybrid"),
            embedder=e("AGENT_MEMORY_EMBEDDER", ""),
            embedding_model=e("AGENT_MEMORY_EMBEDDING_MODEL", "text-embedding-3-small"),
            embedding_dims=_env_int("AGENT_MEMORY_EMBEDDING_DIMS", 0),
            graph=e("AGENT_MEMORY_GRAPH", "1").lower() not in ("0", "false", "no"),
            graph_hops=_env_int("AGENT_MEMORY_GRAPH_HOPS", 2),
            concurrency=_env_int("AGENT_MEMORY_CONCURRENCY", 8),
            skills=e("AGENT_MEMORY_SKILLS", "1").lower() not in ("0", "false", "no"),
            skills_dir=Path(e("AGENT_MEMORY_SKILLS_DIR", "skills")),
            skill_gate=e("AGENT_MEMORY_SKILL_GATE", "replay"),
            skill_gate_cases=_env_int("AGENT_MEMORY_SKILL_GATE_CASES", 3),
            dream_policy=e("AGENT_MEMORY_DREAM_POLICY", "adaptive"),
            dream_every_n=_env_float("AGENT_MEMORY_DREAM_EVERY_N", 5.0),
            dream_token_budget=_env_int("AGENT_MEMORY_DREAM_TOKEN_BUDGET", 0),
            verify_batch_size=max(1, _env_int("AGENT_MEMORY_VERIFY_BATCH", 10)),
            page_batch_size=max(1, _env_int("AGENT_MEMORY_PAGE_BATCH", 5)),
            deep_batch_api=e("AGENT_MEMORY_DEEP_BATCH_API", "0").lower() in ("1", "true", "yes"),
            batch_poll_seconds=_env_int("AGENT_MEMORY_BATCH_POLL_SECONDS", 300),
            save_mode=e("AGENT_MEMORY_SAVE_MODE", "batched"),
            save_after_exchanges=_env_int("AGENT_MEMORY_SAVE_AFTER_EXCHANGES", 8),
            save_after_tokens=_env_int("AGENT_MEMORY_SAVE_AFTER_TOKENS", 3000),
            save_idle_seconds=_env_int("AGENT_MEMORY_SAVE_IDLE_SECONDS", 300),
            save_min_tokens=_env_int("AGENT_MEMORY_SAVE_MIN_TOKENS", 200),
            save_sweep_seconds=_env_int("AGENT_MEMORY_SAVE_SWEEP_SECONDS", 60),
            cache_ttl_seconds=_env_int("AGENT_MEMORY_CACHE_TTL_SECONDS", 300),
        )
        clean = {k: v for k, v in overrides.items() if v is not None}
        for key in ("db_path", "skills_dir"):
            if key in clean:
                clean[key] = Path(str(clean[key]))
        return replace(base, **clean)

    def missing_credentials(self) -> list[str]:
        """Environment variables the configured backends need but do not have (names only, never values)."""
        needed = []
        if self.llm == "openai" or self.resolved_embedder() == "openai":
            needed.append("OPENAI_API_KEY")
        if self.llm == "anthropic":
            needed.append("ANTHROPIC_API_KEY")
        return [name for name in needed if not os.environ.get(name, "").strip()]

    def resolved_model(self) -> str:
        return self.model or DEFAULT_MODELS.get(self.llm, "")

    def resolved_small_model(self) -> str:
        return self.small_model or DEFAULT_SMALL_MODELS.get(self.llm, "") or self.resolved_model()

    def resolved_embedder(self) -> str:
        if self.retrieval == "bm25":
            return "none"
        if self.embedder:
            return self.embedder
        if self.llm == "offline":
            return "offline"
        if self.llm == "anthropic" and not os.environ.get("OPENAI_API_KEY", "").strip():
            return "offline"  # Claude has no embeddings API: without an OpenAI key, vectors use the local embedder
        return "openai"

    def to_dict(self) -> dict:
        data = asdict(self)
        data["db_path"] = str(self.db_path)
        data["skills_dir"] = str(self.skills_dir)
        data["model"] = self.resolved_model()
        data["small_model"] = self.resolved_small_model()
        data["embedder"] = self.resolved_embedder()
        return data


def estimate_tokens(text: str) -> int:
    """Cheap token estimate (about 4 characters per token) for budgets.

    Budgets only need to be conservative, not exact; the exact count comes
    back in each API response's usage block.
    """
    return max(1, (len(text) + 3) // 4)
