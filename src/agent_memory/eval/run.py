"""One evaluation run: sample, build memory, answer, grade, report.

Everything is cached under runs/<name>/ and the run resumes where it stopped:

    manifest.json        config, dataset file + SHA-256 + revision, sampled ids, git commit, deviations
    raw/<system>.jsonl   one answer per question (append-only; the last line per question wins)
    grades/<system>.jsonl
    runs/_memory/<dataset>-<backend>-<model>/<build>/<question>.db (+ .json: time, model calls, tokens),
                         shared by every run on the same data and model
    results.json, report.md   rebuilt from the files above by `eval report`

A failed answer is recorded with its error and retried on the next run.
"""

from __future__ import annotations

import json
import subprocess
import threading
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from ..concurrency import parallel_map
from ..config import Settings
from ..embeddings import make_embedder
from ..llm import make_llm
from .config import EvalConfig
from .dataset import FILES, REVISION, Question, download, load_questions, sample_questions
from .grader import grade
from .systems import BUILD_FOR, Runner

DEVIATIONS = [
    "Judge: gpt-5.5 (low reasoning effort) instead of gpt-4o-2024-08-06 at temperature 0; official prompts and "
    "the official 'yes' parse, but the reply arrives in a JSON field.",
    "All systems answer with the same model (config `model`), so differences come from memory, not the model.",
    "Haystacks are ingested whole, then dreamed once (light pass oldest session first, then a deep pass), "
    "instead of dreaming after every session.",
    "Empty turns are dropped before ingestion; turn ids are '<session>:t<index>' over the kept turns.",
]


class JsonlLog:
    """Append-only JSONL, thread-safe; reading keeps the last record per key."""

    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, record: dict) -> None:
        line = json.dumps(record, sort_keys=True, default=str)
        with self._lock, self.path.open("a") as f:
            f.write(line + "\n")

    def latest(self) -> dict[str, dict]:
        out: dict[str, dict] = {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                if line.strip():
                    rec = json.loads(line)
                    out[rec["question_id"]] = rec
        return out


def _git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def prepare(config: EvalConfig) -> tuple[list[Question], Path]:
    path = download(config.dataset, config.data_dir)
    questions = sample_questions(load_questions(path), config.n, config.seed, config.types or None)
    return questions, path


def plan(config: EvalConfig) -> dict:
    """What a run would do, without any model call: sizes and a token estimate."""
    questions, _ = prepare(config)
    haystack = [q.haystack_tokens() for q in questions]
    sessions = [len(q.sessions) for q in questions]
    builds = sorted({BUILD_FOR[s] for s in config.systems if s in BUILD_FOR})
    per_q_build = sum(haystack) / len(haystack) if haystack else 0
    baselines = {  # rough input-token estimate per system for the whole sample (outputs and reasoning are extra)
        "no-memory": 700 * len(questions),
        "full-context": sum(min(h, config.full_context_tokens) + 700 for h in haystack),
        "rag-turns": (config.rag_top_k * 120 + 700) * len(questions),
    }
    est = {k: v for k, v in baselines.items() if k in config.systems}
    for s in config.systems:
        if s.startswith("ours"):
            est[s] = 12_000 * len(questions)  # evidence budget + instructions + grounding check
    pending_builds = sum(1 for q in questions if not (config.memory_dir / "dreamed" / f"{q.question_id}.json").exists())
    if "dreamed" in builds and pending_builds:
        # each turn is read once by extraction, plus verification, pages and the injected context
        est["memory build (dreamed, once per question)"] = int(per_q_build * 1.6 * pending_builds)
    est["grading"] = 400 * len(questions) * len(config.systems)
    return {
        "dataset": config.dataset, "questions": len(questions),
        "by_stratum": {k: sum(1 for q in questions if q.stratum == k) for k in sorted({q.stratum for q in questions})},
        "sessions_per_question": {"mean": round(sum(sessions) / len(sessions), 1) if sessions else 0, "max": max(sessions, default=0)},
        "haystack_tokens_per_question": {"mean": round(per_q_build), "max": max(haystack, default=0)},
        "systems": config.systems, "memory_builds": builds,
        "dreamed_builds_pending": pending_builds if "dreamed" in builds else 0, "memory_dir": str(config.memory_dir),
        "light_pass_calls_per_question": round(sum(sessions) / len(sessions), 1) if sessions and "dreamed" in builds else 0,
        "estimated_input_tokens": est, "estimated_input_tokens_total": sum(est.values()),
        "model": config.model, "grader_model": config.grader_model,
    }


def run(config: EvalConfig, *, progress: Callable[[str], None] = print, llm=None, grader_llm=None, embedder=None) -> dict:
    questions, data_path = prepare(config)
    run_dir = config.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "config": config.as_dict(), "dataset": {"file": FILES[config.dataset][0], "sha256": FILES[config.dataset][1],
                                                 "revision": REVISION, "path": str(data_path)},
        "question_ids": [q.question_id for q in questions], "git_commit": _git_commit(),
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "deviations": DEVIATIONS,
    }
    previous = run_dir / "manifest.json"
    if previous.exists():
        old = json.loads(previous.read_text())
        if old["question_ids"] != manifest["question_ids"] or old["config"]["model"] != config.model:
            raise ValueError(f"{run_dir} holds a run with other questions or another model; use a new `name`")
        manifest["started_at"] = old["started_at"]
        manifest["resumed_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    previous.write_text(json.dumps(manifest, indent=2))

    base = Settings.from_env(llm=config.llm, model=config.model, answer_effort=config.answer_effort,
                             concurrency=max(1, 8 // max(1, config.concurrency)))
    llm = llm or make_llm(base)
    embedder = embedder if embedder is not None else make_embedder(base)
    grader_llm = grader_llm or make_llm(Settings.from_env(llm=config.llm, model=config.grader_model))
    runner = Runner(base, llm, embedder, config.memory_dir, rag_top_k=config.rag_top_k,
                    full_context_tokens=config.full_context_tokens)
    raw = {s: JsonlLog(run_dir / "raw" / f"{s}.jsonl") for s in config.systems}
    grades = {s: JsonlLog(run_dir / "grades" / f"{s}.jsonl") for s in config.systems}

    # 1. answer: one worker per question runs every pending system for it (memory builds stay local)
    done = {s: {k for k, v in raw[s].latest().items() if not v.get("error")} for s in config.systems}
    todo = [q for q in questions if any(q.question_id not in done[s] for s in config.systems)]
    progress(f"answering: {len(todo)} of {len(questions)} questions pending, systems: {', '.join(config.systems)}")
    counter = {"n": 0}
    lock = threading.Lock()

    def answer_all(q: Question) -> None:
        for s in config.systems:
            if q.question_id in done[s]:
                continue
            record = {"question_id": q.question_id, "system": s}
            try:
                r = runner.answer(s, q)
                record.update(response=r.text, usage=r.usage, latency_ms=r.latency_ms, cited_turn_ids=r.cited_turn_ids,
                              retrieved_turn_ids=r.retrieved_turn_ids, abstained=r.abstained, extra=r.extra)
            except Exception as exc:  # recorded and retried next run
                record["error"] = f"{type(exc).__name__}: {exc}"
            raw[s].append(record)
        with lock:
            counter["n"] += 1
            progress(f"  answered {counter['n']}/{len(todo)}: {q.question_id}")

    parallel_map(answer_all, todo, config.concurrency)

    # 2. grade every answer that has no grade yet
    by_id = {q.question_id: q for q in questions}
    jobs = []
    for s in config.systems:
        graded = grades[s].latest()
        for qid, rec in raw[s].latest().items():
            if qid in by_id and not rec.get("error") and (qid not in graded or graded[qid].get("response") != rec["response"]):
                jobs.append((s, rec))
    progress(f"grading: {len(jobs)} answers with {config.grader_model}")

    def grade_one(job: tuple[str, dict]) -> None:
        s, rec = job
        q = by_id[rec["question_id"]]
        try:
            g = grade(grader_llm, question_type=q.question_type, question=q.question, answer=q.answer,
                      response=rec["response"], abstention=q.abstention, effort=config.grader_effort)
            grades[s].append({"question_id": q.question_id, "system": s, "response": rec["response"], **g})
        except Exception as exc:
            progress(f"  grading failed for {s}/{q.question_id}: {exc}")

    parallel_map(grade_one, jobs, max(1, config.concurrency * 2))
    from .report import build_report
    return build_report(run_dir)
