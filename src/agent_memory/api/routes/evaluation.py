"""Evaluation from the console: the configs (evals/*.toml), a plan with its token
estimate, starting a run as a background job, and the results of finished runs.

A run with a real model costs money, so starting one needs `confirm: true`, and
it is refused up front when the keys it needs are missing. One run at a time.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from fastapi import APIRouter, Response, status
from pydantic import BaseModel, Field

from ..deps import RuntimeDep
from ..errors import NotFound
from ..schemas import Job

router = APIRouter(tags=["evaluation"])


def runs_dir() -> Path:
    return Path(os.environ.get("AGENT_MEMORY_RUNS_DIR", "runs"))


def evals_dir() -> Path:
    return Path(os.environ.get("AGENT_MEMORY_EVALS_DIR", "evals"))


class EvalRequest(BaseModel):
    config: str = Field(description="a config in evals/, by file name without .toml (e.g. locomo, smoke)")
    confirm: bool = Field(False, description="required for a run with a real model: it costs money")


def _load(name: str):
    from ...eval import EvalConfig

    path = evals_dir() / f"{name}.toml"
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or not path.exists():
        raise NotFound(f"evaluation config {name}")
    config = EvalConfig.load(path)
    return config.__class__.load(path, out_dir=runs_dir())


def _blockers(config) -> list[str]:
    from ...eval.run import blockers

    return blockers(config)


@router.get("/eval/configs", summary="Evaluation configs you can run")
def configs() -> list[dict]:
    from ...eval.dataset import BENCHMARK, FILES

    out = []
    for path in sorted(evals_dir().glob("*.toml")):
        try:
            config = _load(path.stem)
        except Exception as exc:  # a broken config is listed with its error
            out.append({"id": path.stem, "error": str(exc)})
            continue
        head = next((line[1:].strip() for line in path.read_text().splitlines() if line.startswith("#")), "")
        out.append({"id": path.stem, "name": config.name, "description": head, "dataset": config.dataset,
                    "benchmark": BENCHMARK.get(config.dataset, "longmemeval"), "n": config.n, "systems": config.systems,
                    "llm": config.llm, "model": config.model, "grader_model": config.grader_model,
                    "data_downloaded": (config.data_dir / FILES[config.dataset][0]).exists() if config.dataset in FILES else False,
                    "has_results": (config.run_dir / "results.json").exists(), "blockers": _blockers(config)})
    return out


@router.post("/eval/plan", summary="What a run would do and roughly what it costs (no model calls)")
def plan_run(body: EvalRequest) -> dict:
    """Sizes and an input-token estimate. Downloads the dataset first if it is not there yet."""
    from ...eval.run import plan

    config = _load(body.config)
    return {**plan(config), "blockers": _blockers(config), "llm": config.llm, "run_name": config.name}


@router.post("/eval/run", response_model=Job, status_code=status.HTTP_202_ACCEPTED, summary="Start an evaluation run")
def start_run(body: EvalRequest, runtime: RuntimeDep, response: Response) -> Job:
    """Runs in the background (resumable: an interrupted run continues where it stopped).
    Poll `GET /v1/jobs/{id}` for progress lines and, when done, the results."""
    from ...eval.run import run

    config = _load(body.config)
    blockers = _blockers(config)
    if blockers:
        raise ValueError("; ".join(blockers))
    if config.llm != "offline" and not body.confirm:
        raise ValueError("this run calls a real model and costs money: send confirm: true")
    return Job(**runtime.jobs.submit_task("eval", "*", lambda report: _summary(run(config, progress=report))))


def _summary(results: dict) -> dict:
    return {"run": results["run"], "questions": results["questions"],
            "accuracy": {k: v.get("accuracy") for k, v in results["systems"].items()}}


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
