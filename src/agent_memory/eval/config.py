"""Evaluation settings, read from a TOML file (see evals/*.toml)."""

from __future__ import annotations

import tomllib
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

ALL_SYSTEMS = ("no-memory", "full-context", "rag-turns", "ours", "ours-no-graph", "ours-bm25", "ours-no-skills",
               "ours-no-verify", "ours-no-dreaming", "mem0")


@dataclass
class EvalConfig:
    name: str = "longmemeval"
    dataset: str = "s"  # LongMemEval: oracle | s | m; or locomo (see dataset.FILES)
    data_dir: Path = Path("data/longmemeval")
    out_dir: Path = Path("runs")
    n: int | None = 60  # questions; None = all 500
    seed: int = 7
    types: list[str] = field(default_factory=list)  # empty = every type
    systems: list[str] = field(default_factory=lambda: ["no-memory", "full-context", "rag-turns", "ours"])
    reference: str = "ours"  # the system significance tests compare against
    # models
    llm: str = "openai"  # openai | anthropic | offline (offline is for smoke tests only)
    model: str = "gpt-5.5"
    answer_effort: str = "medium"
    grader_model: str = "gpt-5.5"
    grader_effort: str = "low"
    # baselines
    rag_top_k: int = 20
    full_context_tokens: int = 120_000
    # throughput
    concurrency: int = 4  # questions in parallel (each also parallelises its own dreaming steps)
    # $ per 1M tokens, per model: {"gpt-5.5" = {input = 0.0, cached_input = 0.0, output = 0.0}}
    pricing: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path | None = None, **overrides: object) -> "EvalConfig":
        data: dict = {}
        if path:
            data = tomllib.loads(Path(path).read_text())
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown eval settings: {', '.join(sorted(unknown))}")
        data.update({k: v for k, v in overrides.items() if v is not None})
        for key in ("data_dir", "out_dir"):
            if key in data:
                data[key] = Path(data[key])
        if data.get("n") in (0, "all"):
            data["n"] = None
        config = cls(**data)
        bad = [s for s in config.systems if s not in ALL_SYSTEMS]
        if bad:
            raise ValueError(f"unknown systems: {', '.join(bad)} (known: {', '.join(ALL_SYSTEMS)})")
        return config

    @property
    def run_dir(self) -> Path:
        return self.out_dir / self.name

    @property
    def memory_dir(self) -> Path:
        """Memory builds depend on the data and the model, not on the run: runs that share
        both (the main comparison and the ablations) reuse each other's builds."""
        slug = "".join(c if c.isalnum() or c in "-._" else "_" for c in f"{self.dataset}-{self.llm}-{self.model}")
        return self.out_dir / "_memory" / slug

    def as_dict(self) -> dict:
        out = asdict(self)
        out["data_dir"], out["out_dir"] = str(self.data_dir), str(self.out_dir)
        return out
