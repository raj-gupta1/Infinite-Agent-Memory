"""LongMemEval (cleaned): pinned download, loading, stratified sampling, and
conversion of a question's haystack into this system's sessions.

Source: https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned (MIT).
Files are pinned to one dataset revision and checked against the SHA-256
Hugging Face publishes for them, so every run reads exactly the same data.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import urllib.request
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from ..ingestion import SessionInput

REPO = "xiaowu0162/longmemeval-cleaned"
REVISION = "98d7416c24c778c2fee6e6f3006e7a073259d48f"  # 2025-09-19
FILES = {  # variant -> (file name, sha256, bytes)
    "oracle": ("longmemeval_oracle.json", "821a2034d219ab45846873dd14c14f12cfe7776e73527a483f9dac095d38620c", 15_388_478),
    "s": ("longmemeval_s_cleaned.json", "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442", 277_383_467),
    "m": ("longmemeval_m_cleaned.json", "9d79e5524794a2e6900a3aa9cb7d9152c5a3e8319c9a87c25494ba1eacee495f", 2_737_100_077),
}
TYPES = ("single-session-user", "single-session-assistant", "single-session-preference",
         "temporal-reasoning", "knowledge-update", "multi-session")


@dataclass
class Question:
    question_id: str
    question_type: str
    question: str
    answer: str
    question_date: str  # ISO 8601
    sessions: list[SessionInput]
    answer_session_ids: list[str]
    evidence_turn_ids: list[str] = field(default_factory=list)  # turns marked has_answer

    @property
    def abstention(self) -> bool:
        return "_abs" in self.question_id

    @property
    def stratum(self) -> str:
        return "abstention" if self.abstention else self.question_type

    def haystack_tokens(self) -> int:
        return sum(len(t.content) for s in self.sessions for t in s.turns) // 4


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(variant: str, data_dir: Path) -> Path:
    """Fetch one file at the pinned revision (once) and verify its hash."""
    if variant not in FILES:
        raise ValueError(f"unknown dataset {variant!r} ({', '.join(FILES)})")
    name, digest, _ = FILES[variant]
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / name
    if path.exists():
        if sha256(path) == digest:
            return path
        raise ValueError(f"{path} does not match the pinned SHA-256; delete it to download again")
    url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{name}"
    part = path.with_suffix(".part")
    with urllib.request.urlopen(url, timeout=60) as response, part.open("wb") as out:
        while block := response.read(1 << 20):
            out.write(block)
    if sha256(part) != digest:
        part.unlink()
        raise ValueError(f"download of {name} does not match the pinned SHA-256")
    part.rename(path)
    return path


_DATE = re.compile(r"(\d{4})/(\d{2})/(\d{2})(?: \(\w+\))?(?: (\d{2}):(\d{2}))?")


def parse_date(text: str) -> str:
    """'2023/05/20 (Sat) 02:21' -> '2023-05-20T02:21:00'."""
    m = _DATE.match(text.strip())
    if not m:
        raise ValueError(f"unrecognised date {text!r}")
    y, mo, d, hh, mm = m.groups()
    return f"{y}-{mo}-{d}T{hh or '00'}:{mm or '00'}:00"


def to_question(raw: dict) -> Question:
    sessions, evidence = [], []
    seen: dict[str, int] = defaultdict(int)
    for sid, date, turns in zip(raw["haystack_session_ids"], raw["haystack_dates"], raw["haystack_sessions"]):
        seen[sid] += 1
        sid = sid if seen[sid] == 1 else f"{sid}#{seen[sid]}"  # ids are unique in practice; stay safe
        kept = [t for t in turns if (t.get("content") or "").strip()]
        for idx, t in enumerate(kept):
            if t.get("has_answer"):
                evidence.append(f"{sid}:t{idx}")  # the system's own turn id scheme (ingestion.turn_id_for)
        sessions.append(SessionInput(session_id=sid, user_id=raw["question_id"], started_at=parse_date(date),
                                     turns=[{"role": t["role"], "content": t["content"]} for t in kept]))
    return Question(question_id=raw["question_id"], question_type=raw["question_type"], question=raw["question"],
                    answer=str(raw["answer"]), question_date=parse_date(raw["question_date"]), sessions=sessions,
                    answer_session_ids=list(raw.get("answer_session_ids") or []), evidence_turn_ids=evidence)


def load_questions(path: Path) -> list[Question]:
    return [to_question(raw) for raw in json.loads(Path(path).read_text())]


def sample_questions(questions: list[Question], n: int | None, seed: int, types: list[str] | None = None) -> list[Question]:
    """Seeded sample, stratified by question type with abstention as its own stratum,
    allocated in proportion to the full set (largest remainder, at least one per stratum)."""
    pool = [q for q in questions if not types or q.question_type in types]
    if not n or n >= len(pool):
        return pool
    strata: dict[str, list[Question]] = defaultdict(list)
    for q in pool:
        strata[q.stratum].append(q)
    names = sorted(strata)
    if n < len(names):
        raise ValueError(f"a stratified sample needs n >= {len(names)} (one per stratum)")
    exact = {k: n * len(strata[k]) / len(pool) for k in names}
    alloc = {k: max(1, int(exact[k])) for k in names}
    while sum(alloc.values()) > n:  # the minimum of one can overshoot
        k = max((k for k in names if alloc[k] > 1), key=lambda k: alloc[k] - exact[k])
        alloc[k] -= 1
    for k in sorted(names, key=lambda k: -(exact[k] - int(exact[k]))):
        if sum(alloc.values()) >= n:
            break
        if alloc[k] < len(strata[k]):
            alloc[k] += 1
    rng = random.Random(seed)
    chosen = {q.question_id for k in names for q in rng.sample(strata[k], min(alloc[k], len(strata[k])))}
    return [q for q in pool if q.question_id in chosen]
