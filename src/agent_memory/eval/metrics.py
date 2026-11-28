"""Scores per system, computed from the raw outputs and the grades."""

from __future__ import annotations

from collections import defaultdict
from statistics import median

from .dataset import Question


def _session(turn_id: str) -> str:
    return turn_id.rsplit(":t", 1)[0]


def _ratio(num: float, den: float) -> float | None:
    return round(num / den, 4) if den else None


def _pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def citation_scores(q: Question, cited: list[str] | None) -> dict | None:
    """Do the cited turns point at the evidence? Session level (answer_session_ids)
    and turn level (turns marked has_answer). None for abstention questions."""
    if cited is None or q.abstention:
        return None
    sessions = {_session(t) for t in cited}
    gold_sessions = set(q.answer_session_ids)
    gold_turns = set(q.evidence_turn_ids)
    return {
        "cited": len(cited),
        "session_precision": _ratio(len(sessions & gold_sessions), len(sessions)),
        "session_recall": _ratio(len(sessions & gold_sessions), len(gold_sessions)),
        "turn_precision": _ratio(len(set(cited) & gold_turns), len(set(cited))) if gold_turns else None,
        "turn_recall": _ratio(len(set(cited) & gold_turns), len(gold_turns)) if gold_turns else None,
    }


def retrieval_recall(q: Question, retrieved: list[str] | None) -> float | None:
    """Share of the evidence sessions that reached the model at all."""
    if retrieved is None or q.abstention or not q.answer_session_ids:
        return None
    got = {_session(t) for t in retrieved}
    return _ratio(len(got & set(q.answer_session_ids)), len(set(q.answer_session_ids)))


def cost(usage: dict, model: str, pricing: dict) -> float | None:
    price = pricing.get(model)
    if not price:
        return None
    return (usage.get("input_tokens", 0) * price.get("input", 0) + usage.get("cache_read_input_tokens", 0)
            * price.get("cached_input", price.get("input", 0)) + usage.get("output_tokens", 0) * price.get("output", 0)) / 1e6


def summarize(system: str, rows: list[dict], questions: dict[str, Question], *, model: str, pricing: dict) -> dict:
    """rows: one per question: {question_id, correct, response fields...}."""
    graded = [r for r in rows if r.get("correct") is not None]
    by_type: dict[str, list[bool]] = defaultdict(list)
    for r in graded:
        by_type[questions[r["question_id"]].stratum].append(r["correct"])
    answerable = [r["correct"] for r in graded if not questions[r["question_id"]].abstention]
    cites = [c for r in graded if (c := citation_scores(questions[r["question_id"]], r.get("cited_turn_ids"))) is not None]
    recalls = [x for r in graded if (x := retrieval_recall(questions[r["question_id"]], r.get("retrieved_turn_ids"))) is not None]

    def mean(key: str) -> float | None:
        vals = [c[key] for c in cites if c.get(key) is not None]
        return round(sum(vals) / len(vals), 4) if vals else None

    f1s = [r["f1"] for r in graded if r.get("f1") is not None]
    latencies = [r["latency_ms"] for r in graded if r.get("latency_ms") is not None]
    answer_usage: dict[str, int] = defaultdict(int)
    for r in graded:
        for k, v in (r.get("usage") or {}).items():
            answer_usage[k] += v
    answer_cost = cost(answer_usage, model, pricing)
    return {
        "system": system,
        "questions": len(rows),
        "graded": len(graded),
        "errors": sum(1 for r in rows if r.get("error")),
        "accuracy": _ratio(sum(r["correct"] for r in graded), len(graded)),
        "accuracy_answerable": _ratio(sum(answerable), len(answerable)),
        "f1": round(sum(f1s) / len(f1s), 4) if f1s else None,
        "by_type": {k: {"n": len(v), "accuracy": _ratio(sum(v), len(v))} for k, v in sorted(by_type.items())},
        "citations": {"answers_with_citations": len([c for c in cites if c["cited"]]), "n": len(cites),
                      **{k: mean(k) for k in ("session_precision", "session_recall", "turn_precision", "turn_recall")}}
        if cites else None,
        "retrieval_session_recall": round(sum(recalls) / len(recalls), 4) if recalls else None,
        "latency_ms": {"p50": round(median(latencies), 1) if latencies else None, "p95": _pct(latencies, 0.95)},
        "answer_tokens_per_question": {k: round(v / len(graded)) for k, v in answer_usage.items()} if graded else {},
        "answer_cost_per_question": round(answer_cost / len(graded), 5) if answer_cost is not None and graded else None,
    }
