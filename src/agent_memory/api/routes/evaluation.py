"""Evaluation results (read-only): the runs `agent-memory eval run` wrote."""

from __future__ import annotations

import json
import os
from pathlib import Path

from fastapi import APIRouter

from ..errors import NotFound

router = APIRouter(tags=["evaluation"])


def runs_dir() -> Path:
    return Path(os.environ.get("AGENT_MEMORY_RUNS_DIR", "runs"))


@router.get("/eval/runs", summary="Evaluation runs with results")
def list_runs() -> list[dict]:
    """Every run directory that has a results.json (written by `agent-memory eval run` or `eval report`)."""
    out = []
    for path in sorted(runs_dir().glob("*/results.json")):
        r = json.loads(path.read_text())
        out.append({"name": path.parent.name, "questions": r.get("questions"), "dataset": r["manifest"]["dataset"]["file"],
                    "llm": r["manifest"]["config"].get("llm"), "model": r["manifest"]["config"].get("model"),
                    "systems": {k: v.get("accuracy") for k, v in r.get("systems", {}).items()}})
    return out


@router.get("/eval/runs/{name}", summary="One evaluation run's results")
def get_run(name: str) -> dict:
    path = runs_dir() / name / "results.json"
    if "/" in name or ".." in name or not path.exists():
        raise NotFound(f"evaluation run {name}")
    return json.loads(path.read_text())
