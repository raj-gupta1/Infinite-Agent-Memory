"""Benchmarks: pinned download, loading, stratified sampling, and conversion
of each question's history into this system's sessions.

- LongMemEval (cleaned), https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned (MIT).
  Pinned to one dataset revision, checked against the SHA-256 Hugging Face publishes.
  Each question has its own haystack of sessions, so memory is built per question.
- LoCoMo, https://github.com/snap-research/locomo (CC BY-NC 4.0: non-commercial research
  and evaluation; cite Maharana et al., ACL 2024). Pinned to one repository commit; the
  SHA-256 was computed on download and matches an independent record of the same file.
  Ten long two-person conversations with about 200 questions each, so memory is built
  once per conversation and shared by its questions.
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
LOCOMO_COMMIT = "cbfbc1dba6bc53d00625212a0f22d55ffee7c1fc"  # 2024-08-10, data/locomo10.json
FILES["locomo"] = ("locomo10.json", "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4", 2_805_274)
LOCOMO_CATEGORIES = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop", 5: "adversarial"}
BENCHMARK = {"oracle": "longmemeval", "s": "longmemeval", "m": "longmemeval", "locomo": "locomo"}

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
    benchmark: str = "longmemeval"
    memory_key: str = ""  # whose memory answers it: the question (LongMemEval) or the conversation (LoCoMo)
    abstain: bool = False  # the right answer is to say it was never mentioned
    explanation: str | None = None  # for those: why (LoCoMo gives a distractor answer)
    category: int | None = None  # LoCoMo category number

    def __post_init__(self) -> None:
        self.memory_key = self.memory_key or self.question_id

    @property
    def abstention(self) -> bool:
        return self.abstain or "_abs" in self.question_id

    @property
    def stratum(self) -> str:
        if self.abstention:
            return "adversarial" if self.benchmark == "locomo" else "abstention"
        return self.question_type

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
    url = (f"https://raw.githubusercontent.com/snap-research/locomo/{LOCOMO_COMMIT}/data/{name}" if variant == "locomo"
           else f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{name}")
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


_LOCOMO_DATE = re.compile(r"(\d{1,2}):(\d{2})\s*([ap]m)\s+on\s+(\d{1,2})\s+(\w+),?\s+(\d{4})", re.I)
_MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                                        "september", "october", "november", "december"], 1)}


def parse_locomo_date(text: str) -> str:
    """'1:56 pm on 8 May, 2023' -> '2023-05-08T13:56:00'."""
    m = _LOCOMO_DATE.search(text or "")
    if not m:
        raise ValueError(f"unrecognised LoCoMo date {text!r}")
    hh, mm, ampm, day, month, year = m.groups()
    hour = int(hh) % 12 + (12 if ampm.lower() == "pm" else 0)
    return f"{year}-{_MONTHS[month.lower()]:02d}-{int(day):02d}T{hour:02d}:{mm}:00"


def locomo_questions(raw: list[dict]) -> list[Question]:
    """One LoCoMo conversation -> its sessions (both speakers, names kept) and its questions."""
    out: list[Question] = []
    for conv in raw:
        key, c = conv["sample_id"], conv["conversation"]
        numbers = sorted(int(k.split("_")[1]) for k in c if re.fullmatch(r"session_\d+", k) and c[k])
        sessions, dia = [], {}
        for n in numbers:
            sid = f"{key}-s{n}"
            turns = []
            for t in c[f"session_{n}"]:
                text = (t.get("text") or "").strip()
                if t.get("blip_caption"):
                    text = f"{text} [shares a photo: {t['blip_caption']}]".strip()
                if not text:
                    continue
                dia[t["dia_id"]] = f"{sid}:t{len(turns)}"
                turns.append({"role": "user", "content": f"{t['speaker']}: {text}"})
            sessions.append(SessionInput(session_id=sid, user_id=key, started_at=parse_locomo_date(c[f"session_{n}_date_time"]),
                                         metadata={"speakers": [c["speaker_a"], c["speaker_b"]]}, turns=turns))
        last = max(s.started_at for s in sessions)
        for i, qa in enumerate(conv["qa"]):
            ids = [e.strip() for ev in qa.get("evidence") or [] for e in re.split(r"[;,]", ev) if e.strip()]
            evidence = [dia[e] for e in ids if e in dia]
            category = int(qa["category"])
            out.append(Question(
                question_id=f"{key}-q{i}", question_type=LOCOMO_CATEGORIES[category], question=qa["question"],
                answer="" if qa.get("answer") is None else str(qa["answer"]), question_date=last, sessions=sessions,
                answer_session_ids=sorted({e.rsplit(":t", 1)[0] for e in evidence}), evidence_turn_ids=evidence,
                benchmark="locomo", memory_key=key, abstain=category == 5, category=category,
                explanation=(f"The conversation never says this. A tempting wrong answer would be: {qa['adversarial_answer']}"
                             if category == 5 and qa.get("adversarial_answer") else None)))
    return out


def load_questions(path: Path) -> list[Question]:
    data = json.loads(Path(path).read_text())
    if data and isinstance(data[0], dict) and "conversation" in data[0]:
        return locomo_questions(data)
    return [to_question(raw) for raw in data]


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
