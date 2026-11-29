"""One evaluation run: sample, build memory, answer, grade, report.

Everything is cached under runs/<name>/ and the run resumes where it stopped:

    manifest.json        config, dataset file + SHA-256 + revision, sampled ids, git commit, deviations
    run.log              every progress line with a timestamp, including failures (appended on resume)
    app.log              every log line the run produced: memory builds, dreaming, progress (appended on resume)
    .running             while the run is going: its process id (git-ignored; the console's live view reads it)
    raw/<system>.jsonl   one answer per question (append-only; the last line per question wins)
    grades/<system>.jsonl
    runs/_memory/<dataset>-<backend>-<model>/<build>/<question>.db (+ .json: time, model calls, tokens),
                         shared by every run on the same data and model
    results.json, report.md   rebuilt from the files above by `eval report`

A failed answer is recorded with its error and retried on the next run.
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import threading
from collections.abc import Callable
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from ..concurrency import parallel_map
from ..config import Settings
from ..embeddings import make_embedder
from ..llm import make_llm
from ..logs import FORMAT
from .config import EvalConfig
from .dataset import FILES, LOCOMO_COMMIT, REVISION, Question, download, load_questions, sample_questions
from .grader import grade, grade_locomo
from .mem0_system import Mem0System
from .systems import BUILD_FOR, Runner

LOCOMO_NOTES = [
    "LoCoMo scoring follows Mem0's published method: its binary judge prompt (mem0ai/memory-benchmarks, Apache-2.0, "
    "commit 4b61c5d) on categories 1-4, run with the configured judge model. That judge is lenient (partial lists, "
    "dates within 14 days and durations within 50% count as correct), so token F1 is reported next to it.",
    "Token F1 follows LoCoMo's evaluation (normalised token overlap) without its stemming step.",
    "Adversarial questions (category 5) have no gold answer; they are graded with LongMemEval's abstention prompt "
    "(right when the response says the conversation never mentions it) and reported separately.",
    "Both speakers' turns are ingested as user turns prefixed with the speaker's name; image captions are kept as text. "
    "The question date is the last session's date.",
    "All systems answer with the same model (config `model`), so differences come from memory, not the model.",
]
MEM0_NOTES = [
    "Mem0 (open source, mem0ai) runs inside this harness with the same answer model and judge. It answers with the "
    "prompt Mem0 publishes for LoCoMo. Its open-source add() refuses timestamps (platform-only), so each session's "
    "date is given in the first message and as metadata, and shown with each retrieved memory.",
    "Mem0's internal model calls (fact extraction and updates) are not counted in this harness's token totals.",
]

DEVIATIONS = [
    "Judge: gpt-5.5 (low reasoning effort) instead of gpt-4o-2024-08-06 at temperature 0; official prompts and "
    "the official 'yes' parse, but the reply arrives in a JSON field.",
    "All systems answer with the same model (config `model`), so differences come from memory, not the model.",
    "Haystacks are ingested whole, then dreamed once (light pass oldest session first, then a deep pass), "
    "instead of dreaming after every session.",
    "Empty turns are dropped before ingestion; turn ids are '<session>:t<index>' over the kept turns.",
]


log = logging.getLogger("agent_memory.eval")

# Run folders are committed to git, so key-like strings never reach them. Provider errors
# can echo a (masked) key back, e.g. OpenAI's 401 "Incorrect API key provided: sk-proj-***abcd".
_KEY_LIKE = re.compile(r"\bsk-[A-Za-z0-9_*\-]{8,}")


def redact(text: str) -> str:
    """Replace API-key-like strings (sk-..., including masked ones) before anything is saved."""
    return _KEY_LIKE.sub("sk-[redacted]", text)


class RunLog:
    """The run's own log: progress lines with timestamps, kept next to its results.

    Every line also goes to the caller's progress callback (the terminal, or the
    console's job view) and to the agent_memory.eval logger (logs/agent-memory.log)."""

    def __init__(self, run_dir: Path, name: str, progress: Callable[[str], None]):
        self.path = run_dir / "run.log"
        self.name = name
        self.progress = progress
        self._lock = threading.Lock()

    def __call__(self, line: str, *, level: int = logging.INFO) -> None:
        line = redact(line)
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._lock, self.path.open("a", encoding="utf-8") as f:
            f.write(f"{stamp} {logging.getLevelName(level)} {line.strip()}\n")
        log.log(level, "[%s] %s", self.name, line.strip())
        self.progress(line)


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


class _RedactingFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return redact(super().format(record))


@contextmanager
def _recording(run_dir: Path):
    """While a run is going: mark it running (pid, for the live view) and copy every agent_memory
    log line into the run folder's app.log. In the server, lines from other requests made during
    the run land there too."""
    marker = run_dir / ".running"
    marker.write_text(json.dumps({"pid": os.getpid(), "since": datetime.now(timezone.utc).isoformat(timespec="seconds")}))
    handler = logging.FileHandler(run_dir / "app.log", encoding="utf-8")
    handler.setFormatter(_RedactingFormatter(FORMAT))
    logger = logging.getLogger("agent_memory")
    logger.addHandler(handler)
    try:
        yield
    finally:
        logger.removeHandler(handler)
        handler.close()
        marker.unlink(missing_ok=True)


def _git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def blockers(config: EvalConfig) -> list[str]:
    """Why a run could not start right now: missing keys, a missing optional package."""
    import importlib.util

    out = []
    if config.llm != "offline":
        out += [f"{k} is not set" for k in Settings(llm=config.llm).missing_credentials()]
    if "mem0" in config.systems:
        if importlib.util.find_spec("mem0") is None:
            out.append("the mem0 system needs the mem0ai package: uv sync --extra compare")
        if config.llm == "offline":
            out.append("Mem0 cannot run on the offline stub model")
    return out


def prepare(config: EvalConfig) -> tuple[list[Question], Path]:
    path = download(config.dataset, config.data_dir)
    every = load_questions(path)
    if config.question_ids:  # exact questions, in the order given
        by_id = {q.question_id: q for q in every}
        unknown = [i for i in config.question_ids if i not in by_id]
        if unknown:
            raise ValueError(f"unknown question ids in {config.dataset}: {', '.join(unknown)}")
        return [by_id[i] for i in dict.fromkeys(config.question_ids)], path
    if config.conversations:
        unknown = sorted(set(config.conversations) - {q.memory_key for q in every})
        if unknown:
            raise ValueError(f"unknown conversations in {config.dataset}: {', '.join(unknown)}")
        every = [q for q in every if q.memory_key in config.conversations]
    return sample_questions(every, config.n, config.seed, config.types or None), path


# Input tokens a dreamed memory build reads per token of history. Measured on the first gpt-5.5 LoCoMo builds
# (runs/openai-check): 12x to 20x, mean 16x (243k to 481k input tokens for 18k to 24k-token conversations, plus
# 63k to 94k output tokens). Every session is extracted with the notes so far in its prompt, then verified, paged
# and summarised, so the history is read many times over.
BUILD_INPUT_PER_HISTORY_TOKEN = 16


def plan(config: EvalConfig) -> dict:
    """What a run would do, without any model call: sizes and a token estimate."""
    questions, _ = prepare(config)
    haystack = [q.haystack_tokens() for q in questions]
    sessions = [len(q.sessions) for q in questions]
    memories = {q.memory_key: q for q in questions}  # one memory build per key, shared by its questions
    build_tokens = [q.haystack_tokens() for q in memories.values()]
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
    pending = [k for k in memories if not (config.memory_dir / "dreamed" / f"{k}.json").exists()]
    pending_builds = len(pending)
    if "dreamed" in builds and pending_builds:
        # each turn is read once by extraction, plus verification, pages and the injected context
        est["memory build (dreamed, once per memory)"] = int(sum(memories[k].haystack_tokens() for k in pending)
                                                             * BUILD_INPUT_PER_HISTORY_TOKEN)
    if "mem0" in config.systems:
        todo = [k for k in memories if not (config.memory_dir / "mem0" / k / "build.json").exists()]
        # Mem0 extracts facts per session, then compares each against the store: roughly twice the history, plus prompts
        est["mem0 memory build (once per memory)"] = int(sum(memories[k].haystack_tokens() for k in todo) * 2.5)
        est["mem0"] = 4_000 * len(questions)
    est["grading"] = 400 * len(questions) * len(config.systems)
    return {
        "dataset": config.dataset, "benchmark": questions[0].benchmark if questions else None,
        "questions": len(questions), "memories": len(memories),
        "history_tokens_per_memory": {"mean": round(sum(build_tokens) / len(build_tokens)) if build_tokens else 0},
        "by_stratum": {k: sum(1 for q in questions if q.stratum == k) for k in sorted({q.stratum for q in questions})},
        "sessions_per_question": {"mean": round(sum(sessions) / len(sessions), 1) if sessions else 0, "max": max(sessions, default=0)},
        "haystack_tokens_per_question": {"mean": round(per_q_build), "max": max(haystack, default=0)},
        "systems": config.systems, "memory_builds": builds,
        "dreamed_builds_pending": pending_builds if "dreamed" in builds else 0, "memory_dir": str(config.memory_dir),
        "light_pass_calls_per_question": round(sum(sessions) / len(sessions), 1) if sessions and "dreamed" in builds else 0,
        "estimated_input_tokens": est, "estimated_input_tokens_total": sum(est.values()),
        "model": config.model, "grader_model": config.grader_model, "run_name": config.name,
    }


def run(config: EvalConfig, *, progress: Callable[[str], None] = print, llm=None, grader_llm=None, embedder=None,
        mem0_factory=None) -> dict:
    questions, data_path = prepare(config)
    run_dir = config.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "config": config.as_dict(), "dataset": {"file": FILES[config.dataset][0], "sha256": FILES[config.dataset][1],
                                                 "revision": LOCOMO_COMMIT if config.dataset == "locomo" else REVISION,
                                                 "source": ("github.com/snap-research/locomo" if config.dataset == "locomo"
                                                            else "huggingface.co/datasets/xiaowu0162/longmemeval-cleaned"),
                                                 "path": str(data_path)},
        "question_ids": [q.question_id for q in questions], "git_commit": _git_commit(),
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "deviations": (LOCOMO_NOTES if questions and questions[0].benchmark == "locomo" else DEVIATIONS)
                      + (MEM0_NOTES if "mem0" in config.systems else []),
    }
    previous = run_dir / "manifest.json"
    if previous.exists():
        old = json.loads(previous.read_text())
        if old["question_ids"] != manifest["question_ids"] or old["config"]["model"] != config.model:
            raise ValueError(f"{run_dir} holds a run with other questions or another model; use a new `name`")
        manifest["started_at"] = old["started_at"]
        manifest["resumed_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    previous.write_text(json.dumps(manifest, indent=2))
    say = RunLog(run_dir, config.name, progress)
    with _recording(run_dir):
        say(f"{'resumed' if 'resumed_at' in manifest else 'started'} run {config.name}: {len(questions)} questions, "
            f"{config.llm}/{config.model}, judge {config.grader_model}, saving to {run_dir}")
        try:
            results = _run(config, questions, run_dir, say, llm, grader_llm, embedder, mem0_factory)
        except BaseException as exc:  # Ctrl+C too: the log says the run stopped
            say(f"run failed: {type(exc).__name__}: {exc} (answers and grades saved so far are kept; run again to resume)",
                level=logging.ERROR)
            raise
        accuracy = ", ".join(f"{s} {v['accuracy']:.1%}" if isinstance(v.get("accuracy"), (int, float)) else f"{s} n/a"
                             for s, v in results.get("systems", {}).items())
        say(f"finished: {accuracy}; saved {run_dir / 'results.json'} and {run_dir / 'report.md'}")
    return results


def _run(config: EvalConfig, questions: list[Question], run_dir: Path, progress: RunLog, llm, grader_llm, embedder,
         mem0_factory) -> dict:

    base = Settings.from_env(llm=config.llm, model=config.model, answer_effort=config.answer_effort,
                             concurrency=max(1, 8 // max(1, config.concurrency)))
    llm = llm or make_llm(base)
    embedder = embedder if embedder is not None else make_embedder(base)
    grader_llm = grader_llm or make_llm(Settings.from_env(llm=config.llm, model=config.grader_model))
    mem0 = Mem0System(config.memory_dir / "mem0", backend=base.llm, model=base.resolved_model(),
                      embedding_model=base.embedding_model, factory=mem0_factory)
    runner = Runner(base, llm, embedder, config.memory_dir, rag_top_k=config.rag_top_k,
                    full_context_tokens=config.full_context_tokens, mem0=mem0)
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
                record["error"] = redact(f"{type(exc).__name__}: {exc}")
                progress(f"  answer failed for {s}/{q.question_id}: {record['error']} (retried on the next run)",
                         level=logging.WARNING)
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
            if q.benchmark == "locomo":
                g = grade_locomo(grader_llm, category=q.category, question=q.question, answer=q.answer, response=rec["response"],
                                 abstention=q.abstention, explanation=q.explanation, effort=config.grader_effort)
            else:
                g = grade(grader_llm, question_type=q.question_type, question=q.question, answer=q.answer,
                          response=rec["response"], abstention=q.abstention, effort=config.grader_effort)
            grades[s].append({"question_id": q.question_id, "system": s, "response": rec["response"], **g})
        except Exception as exc:
            progress(f"  grading failed for {s}/{q.question_id}: {exc} (graded on the next run)", level=logging.WARNING)

    parallel_map(grade_one, jobs, max(1, config.concurrency * 2))
    from .report import build_report
    return build_report(run_dir)
