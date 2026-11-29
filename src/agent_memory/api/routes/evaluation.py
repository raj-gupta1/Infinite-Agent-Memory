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
    n: int | None = Field(None, ge=0, description="run on fewer questions than the config (stratified sample; 0 = all); "
                                                  "saved under its own run name, e.g. locomo-n10")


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

    config = _load(body.config).partial(n=body.n)
    return {**plan(config), "blockers": _blockers(config), "llm": config.llm, "run_name": config.name}


@router.post("/eval/run", response_model=Job, status_code=status.HTTP_202_ACCEPTED, summary="Start an evaluation run")
def start_run(body: EvalRequest, runtime: RuntimeDep, response: Response) -> Job:
    """Runs in the background (resumable: an interrupted run continues where it stopped).
    Poll `GET /v1/jobs/{id}` for progress lines and, when done, the results."""
    from ...eval.run import run

    config = _load(body.config).partial(n=body.n)
    blockers = _blockers(config)
    if blockers:
        raise ValueError("; ".join(blockers))
    if config.llm != "offline" and not body.confirm:
        raise ValueError("this run calls a real model and costs money: send confirm: true")
    return Job(**runtime.jobs.submit_task("eval", "*", lambda report: _summary(run(config, progress=report))))


def _summary(results: dict) -> dict:
    return {"run": results["run"], "questions": results["questions"],
            "accuracy": {k: v.get("accuracy") for k, v in results["systems"].items()}}


def _run_dir(name: str) -> Path:
    path = runs_dir() / name
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or name.startswith(".") or not (path / "manifest.json").exists():
        raise NotFound(f"evaluation run {name}")
    return path


def _running(run_dir: Path) -> dict | None:
    """The run's .running marker, if the process that wrote it is still alive (a killed run leaves a stale one)."""
    try:
        info = json.loads((run_dir / ".running").read_text())
        os.kill(int(info["pid"]), 0)
    except PermissionError:  # alive, owned by another user
        return info
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return info


def _tail(path: Path, lines: int) -> list[str]:
    if not path.exists():
        return []
    with path.open("rb") as f:
        f.seek(max(0, path.stat().st_size - 256_000))  # logs can grow; the tail is enough
        return f.read().decode("utf-8", errors="replace").splitlines()[-lines:]


def _latest(path: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
                out[rec["question_id"]] = rec
            except (ValueError, KeyError):
                continue  # a line being written right now
    return out


@router.get("/eval/runs", summary="Evaluation runs: finished ones and ones in progress")
def list_runs() -> list[dict]:
    """Every run directory with a manifest (written when `agent-memory eval run` starts). Runs without
    results.json yet are listed with no scores; `running` says whether one is going right now."""
    out = []
    for manifest_path in sorted(runs_dir().glob("*/manifest.json")):
        run_dir = manifest_path.parent
        results = run_dir / "results.json"
        r = json.loads(results.read_text()) if results.exists() else None
        manifest = r["manifest"] if r else json.loads(manifest_path.read_text())
        config = manifest["config"]
        out.append({"name": run_dir.name, "questions": r.get("questions") if r else len(manifest.get("question_ids", [])),
                    "dataset": manifest["dataset"]["file"], "llm": config.get("llm"), "model": config.get("model"),
                    "systems": {k: v.get("accuracy") for k, v in r.get("systems", {}).items()} if r
                    else {s: None for s in config.get("systems", [])},
                    "has_results": r is not None, "running": _running(run_dir) is not None})
    return out


@router.get("/eval/runs/{name}", summary="One evaluation run's results")
def get_run(name: str) -> dict:
    path = _run_dir(name) / "results.json"
    if not path.exists():
        raise NotFound(f"results of evaluation run {name} (not finished yet)")
    return json.loads(path.read_text())


@router.get("/eval/runs/{name}/live", summary="A run's progress so far and its logs (for a live view; poll it)")
def live_run(name: str, lines: int = 200) -> dict:
    """Read from the run folder, so it works for runs started from the console or the command line.
    Scores so far count graded answers only: grading starts once every question is answered."""
    run_dir = _run_dir(name)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    ids = set(manifest.get("question_ids", []))
    lines = max(1, min(lines, 1000))
    systems = {}
    for s in manifest["config"].get("systems", []):
        raw = {k: v for k, v in _latest(run_dir / "raw" / f"{s}.jsonl").items() if k in ids}
        grades = {k: v for k, v in _latest(run_dir / "grades" / f"{s}.jsonl").items()
                  if k in ids and v.get("correct") is not None}
        correct = sum(1 for g in grades.values() if g["correct"])
        systems[s] = {"answered": sum(1 for r in raw.values() if not r.get("error")),
                      "failed": sum(1 for r in raw.values() if r.get("error")),
                      "graded": len(grades), "correct": correct,
                      "accuracy": correct / len(grades) if grades else None}
    running = _running(run_dir)
    return {"name": name, "running": running is not None, "since": (running or {}).get("since"),
            "questions": len(ids), "model": manifest["config"].get("model"), "has_results": (run_dir / "results.json").exists(),
            "systems": systems, "run_log": _tail(run_dir / "run.log", lines), "app_log": _tail(run_dir / "app.log", lines)}
