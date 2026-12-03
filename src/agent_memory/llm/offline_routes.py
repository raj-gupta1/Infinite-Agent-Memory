"""Offline (rule-based) behaviour for each model route. See offline.py.

These heuristics only exist so the pipeline runs end to end without an API
key. They are deliberately simple and are never used for reported results.
"""

from __future__ import annotations

import re

from .offline import offline_route

_CHANGE = re.compile(r"\b(moved|changed|no longer|instead|switched|now)\b", re.I)
_CAP = re.compile(r"\b[A-Z][a-zA-Z]+\b")
_SKIP = {"I", "I'm", "Hi", "Hello", "Thanks", "Ok", "OK", "My", "We", "The", "Change", "Work"}


def _entity(text: str) -> str:
    sentences = re.split(r"(?<=[.!?:])\s+", text)
    for sentence in sentences:
        words = sentence.split()
        for i, word in enumerate(words):
            token = word.strip(".,!?:;'\"")
            if i > 0 and _CAP.fullmatch(token) and token not in _SKIP:
                return token
    return "user"


@offline_route("echo")
def _echo(payload: dict) -> dict:
    return {"echo": payload.get("text", "")}


@offline_route("extract")
def _extract(payload: dict) -> dict:
    ops = []
    existing = payload.get("existing", [])
    for turn in payload.get("turns", []):
        if turn["role"] != "user" or len(turn["content"].split()) < 6:
            continue
        entity = _entity(turn["content"])
        match = next((n for n in existing if n["entity"].lower() == entity.lower() and entity != "user"), None)
        op = "supersede" if match and _CHANGE.search(turn["content"]) else "add"
        ops.append({
            "op": op, "note_id": match["id"] if op == "supersede" else "", "entity": entity, "kind": "fact",
            "text": turn["content"][:240], "event_date": "", "source_turn_ids": [turn["id"]], "reason": "offline stub",
            "relations": ([] if entity == "user" else
                          [{"subject": "user", "predicate": "mentioned", "object": entity, "object_is_entity": True}]),
        })
    # one episode per topic, titled by its first user message's first words
    text = {t["id"]: t["content"] for t in payload.get("turns", []) if t["role"] == "user"}
    episodes = []
    for topic in payload.get("topics") or [{"topic": "T1", "turn_ids": list(text)}]:
        first = next((text[i] for i in topic["turn_ids"] if i in text), "")
        episodes.append({"topic": topic["topic"], "title": " ".join(first.split()[:6])})
    return {"operations": ops, "episodes": episodes}


@offline_route("verify")
def _verify(payload: dict) -> dict:
    return {"verdicts": [{"note_id": n["id"], "verdict": "supported", "corrected_text": "", "event_date": "",
                          "reason": "offline stub"} for n in payload["notes"]]}


@offline_route("page")
def _page(payload: dict) -> dict:
    pages = []
    for e in payload["entities"]:
        lines = [f"- {n['text']} [{n['id']}]" + ("" if n["status"] == "active" else f" ({n['status']})") for n in e["notes"]]
        if e.get("storylines"):
            lines += ["", "Storylines:", e["storylines"]]
        pages.append({"entity": e["entity"], "title": e["entity"], "body": "\n".join(lines)})
    return {"pages": pages}


@offline_route("core")
def _core(payload: dict) -> dict:
    lines = [f"- {n['text']} [{n['id']}]" for n in payload["notes"] if n["kind"] in ("preference", "rule") or n["entity"] == "user"]
    pages = [p["entity"] for p in payload.get("pages", [])]
    if pages:
        lines.append("Memory pages: " + ", ".join(pages))
    return {"body": "\n".join(lines)}


@offline_route("answer")
def _answer(payload: dict) -> dict:
    """Cite the best-matching user turns as memory segments; abstain when nothing overlaps."""
    from ..text import content_words

    question = payload.get("question", "")
    wanted = content_words(question)
    scored = []
    for rank, turn in enumerate(payload.get("evidence_turns", [])):
        overlap = len(wanted & content_words(turn["content"]))
        if overlap and turn["role"] == "user" and turn["content"].strip() != question.strip():  # not the question itself
            scored.append((-overlap, rank, turn))
    scored.sort(key=lambda item: (item[0], item[1]))
    segments = [{"text": t["content"][:200], "source": "memory", "turn_ids": [t["id"]]} for _, _, t in scored[:2]]
    routing = payload.get("routing") or {}  # no judgement of its own: it agrees with the thread router
    change = {"new": "new", "return": "return"}.get(routing.get("decision"), "same")
    topic = {"change": change, "thread": routing.get("thread", "") if change == "return" else "",
             "title": " ".join(question.split()[:5])}
    if not segments:
        return {"segments": [{"text": "I don't remember that.", "source": "general", "turn_ids": []}], "abstain": True,
                "topic": topic}
    return {"segments": segments, "abstain": False, "topic": topic}


@offline_route("ground")
def _ground(payload: dict) -> dict:
    """Memory segments are supported when their cited turns contain most of their words."""
    from ..text import lexical_support

    verdicts = []
    for seg in payload.get("segments", []):
        about_past = seg["source"] == "memory"
        supported = not about_past or lexical_support(seg["text"], seg.get("cited_text", [])) >= 0.5
        verdicts.append({"index": seg["index"], "about_past": about_past, "supported": supported, "reason": "offline stub"})
    return {"segments": verdicts}


@offline_route("skill")
def _skill(payload: dict) -> dict:
    """One 'user-preferences' skill listing the user's rule and preference notes."""
    notes = payload.get("notes", [])
    if not notes:
        return {"operations": []}
    body = "Follow these standing instructions from the user:\n" + "\n".join(f"- {n['text']} [{n['id']}]" for n in notes)
    current = {k["name"]: k for k in payload.get("skills", [])}
    if current.get("user-preferences", {}).get("body") == body:
        return {"operations": []}
    op = "update" if "user-preferences" in current else "create"
    return {"operations": [{
        "op": op, "name": "user-preferences",
        "description": "Use for any recommendation, plan or formatting request: the user's standing instructions.",
        "body": body, "source_note_ids": [n["id"] for n in notes], "reason": "offline stub",
    }]}


@offline_route("skill_judge")
def _skill_judge(payload: dict) -> dict:
    """Prefer the reply that echoes more of the user's rules; tie otherwise."""
    from ..text import content_words

    rules = set().union(*(content_words(r) for r in payload.get("rules", []))) if payload.get("rules") else set()
    a = len(rules & content_words(payload.get("a", "")))
    b = len(rules & content_words(payload.get("b", "")))
    return {"better": "A" if a > b else "B" if b > a else "tie", "reason": f"rule overlap {a} vs {b}"}


@offline_route("compact")
def _compact(payload: dict) -> dict:
    """Keep the previous briefing and add each new user turn as a cited line."""
    lines = [payload["previous"]] if payload.get("previous") else []
    lines += [f"- {t['content'][:160]} [{t['id']}]" for t in payload.get("turns", []) if t["role"] == "user"]
    return {"summary": "\n".join(lines)}


@offline_route("baseline")
def _baseline(payload: dict) -> dict:
    """Evaluation baselines: echo the history line that shares most words with the question."""
    from ..text import content_words

    wanted = content_words(payload.get("question", ""))
    best, score = None, 0
    for line in (payload.get("history") or "").splitlines():
        overlap = len(wanted & content_words(line))
        if overlap > score:
            best, score = line, overlap
    return {"answer": best.split(": ", 1)[-1][:300] if best else "I don't know."}


@offline_route("judge")
def _judge(payload: dict) -> dict:
    """Evaluation judge stand-in: substring match (abstention: the reply admits not knowing)."""
    response = (payload.get("response") or "").lower()
    if payload.get("abstention"):
        return {"reply": "yes" if any(p in response for p in ("don't know", "don't remember", "don't have a record", "no record", "not mentioned")) else "no"}
    return {"reply": "yes" if (payload.get("answer") or "").lower().strip(" .") in response else "no"}


@offline_route("judge_locomo")
def _judge_locomo(payload: dict) -> dict:
    """Evaluation judge stand-in for LoCoMo: substring match, in Mem0's CORRECT/WRONG format."""
    hit = (payload.get("answer") or "").lower().strip(" .") in (payload.get("response") or "").lower()
    return {"reasoning": "offline substring match", "label": "CORRECT" if hit else "WRONG"}


@offline_route("mem0_answer")
def _mem0_answer(payload: dict) -> dict:
    """Mem0 answer stand-in: the memory that shares most words with the question."""
    return {"reasoning": "offline", **_baseline(payload)}
