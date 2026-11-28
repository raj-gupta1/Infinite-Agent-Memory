import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from agent_memory.app import MemorySystem
from agent_memory.config import Settings
from agent_memory.dreaming import AutoGate, Dreamer, ManualGate, ReplayGate
from agent_memory.ingestion import SessionInput, ingest_sessions
from agent_memory.llm import OfflineLLM, OpenAILLM
from agent_memory.storage import MemoryStore, parse_skill_file

from conftest import ScriptedLLM

REPO_SKILLS = Path(__file__).parent.parent / "skills"
OFFLINE = Settings(llm="offline", retrieval="bm25", skills_dir=REPO_SKILLS)

COOKING = [
    {"session_id": "c1", "user_id": "ana", "started_at": "2026-05-01T18:00:00",
     "turns": [{"role": "user", "content": "Suggest a recipe for dinner tonight please."},
               {"role": "assistant", "content": "Try chicken tikka masala."},
               {"role": "user", "content": "I'm vegetarian, and please always give quantities in grams, not cups."}]},
    {"session_id": "c2", "user_id": "ana", "started_at": "2026-05-08T18:00:00",
     "turns": [{"role": "user", "content": "Can you suggest a recipe for a quick lunch?"}]},
]


def pref_extractor(kw):
    if "Session c1" not in kw["user_content"]:
        return {"operations": []}
    return {"operations": [
        {"op": "add", "note_id": "", "entity": "user", "kind": "preference", "text": "Ana is vegetarian.",
         "event_date": "", "source_turn_ids": ["c1:t2"], "reason": "", "relations": []},
        {"op": "add", "note_id": "", "entity": "user", "kind": "rule", "text": "Give recipe quantities in grams, never cups.",
         "event_date": "", "source_turn_ids": ["c1:t2"], "reason": "", "relations": []},
    ]}


def skill_op(**kw):
    base = {"op": "create", "name": "recipe-suggestions", "description": "Use when suggesting recipes or meals.",
            "body": "Only vegetarian dishes. Quantities in grams.", "source_note_ids": ["N1", "N2"], "reason": ""}
    return {**base, **kw}


def learn(store, skill_ops, gate):
    ingest_sessions(store, [SessionInput.model_validate(s) for s in COOKING])
    llm = ScriptedLLM({"extract": pref_extractor, "verify": {"verdict": "supported", "corrected_text": "", "event_date": "", "reason": ""},
                       "page": {"title": "", "body": ""}, "core": {"body": ""}, "skill": {"operations": skill_ops}})
    dreamer = Dreamer(store, llm, OFFLINE, gate)
    dreamer.light_pass("ana")
    return dreamer.deep_pass("ana")


# ---------------------------------------------------------------------- library

def test_builtin_skills_seed_once(store):
    first = store.skills.sync_global(REPO_SKILLS)
    assert {k.name for k in first} == {"reasoning-about-time", "changed-facts", "knowing-when-to-abstain"}
    assert store.skills.sync_global(REPO_SKILLS) == []
    assert all(k.status == "active" and k.is_global for k in store.skills.active_for("anyone"))


def test_skill_file_needs_a_description(tmp_path):
    bad = tmp_path / "x" / "SKILL.md"
    bad.parent.mkdir()
    bad.write_text("---\nname: x\n---\nbody")
    with pytest.raises(ValueError):
        parse_skill_file(bad)


def test_user_skill_shadows_builtin_and_versions_supersede(store):
    store.skills.sync_global(REPO_SKILLS)
    mine = store.skills.activate(store.skills.propose("ana", "changed-facts", "my version", "body v1").id)
    assert store.skills.find_active("ana", "changed-facts").id == mine.id
    assert store.skills.find_active("bob", "changed-facts").is_global
    v2 = store.skills.activate(store.skills.propose("ana", "changed-facts", "my version", "body v2").id)
    assert v2.version == 2 and store.skills.get(mine.id).status == "superseded"


# ---------------------------------------------------------------------- learning + staging

def test_dreaming_learns_a_gated_skill_with_provenance(store):
    stats = learn(store, [skill_op()], AutoGate())
    assert stats.skills_proposed == 1 and stats.skills_activated == 1
    skill = store.skills.find_active("ana", "recipe-suggestions")
    notes = store.notes.get_many(skill.source_note_ids)
    assert {t for n in notes for t in n.source_turn_ids} == {"c1:t2"}  # skill -> notes -> turns


def test_manual_gate_leaves_proposals_pending(store):
    stats = learn(store, [skill_op()], ManualGate())
    assert stats.skills_pending == 1
    assert store.skills.find_active("ana", "recipe-suggestions") is None
    assert store.skills.list("ana", statuses=("proposed",))[0].name == "recipe-suggestions"


def test_skill_staging_rejects_bad_proposals(store):
    stats = learn(store, [
        skill_op(name="Bad Name!"),
        skill_op(name="no-sources", source_note_ids=["N999"]),
        skill_op(name="leaky", body="api_key: sk-abcdefghijklmnopqrstuvwx"),
        skill_op(name="empty", body=""),
        skill_op(op="retire", name="never-learned"),
    ], AutoGate())
    reasons = sorted(r["reason"] for r in stats.rejected)
    assert reasons == ["bad skill name", "looks like a credential", "no learned skill to retire",
                       "skill cites no rule or preference note", "skill description or body missing or too long"]
    assert stats.skills_activated == 0


# ---------------------------------------------------------------------- replay gate

def gate_with(store, judge, answers):
    llm = ScriptedLLM({"skill_judge": judge})
    return ReplayGate(store, llm, OFFLINE, lambda user, q, now, skills: answers(skills)), llm


def test_replay_gate_accepts_a_skill_that_helps(store):
    learn(store, [], AutoGate())
    candidate = store.skills.propose("ana", "recipe-suggestions", "Use when suggesting recipes or meals.",
                                     "grams", source_note_ids=["N1", "N2"])
    answers = lambda skills: "Lentil curry, 200 grams of lentils." if any(k.name == "recipe-suggestions" for k in skills) else "Beef stew, 2 cups."
    # the judge prefers whichever reply mentions grams, whatever its position
    judge = lambda kw: {"better": "A" if "grams" in kw["user_content"].split("Reply B:")[0].split("Reply A:")[1] else "B", "reason": ""}
    gate, llm = gate_with(store, judge, answers)
    result = gate.evaluate("ana", candidate, [])
    assert result.accepted and result.report["wins"] == len(result.report["cases"]) >= 2
    # positions alternate: the candidate's reply is B in the first case, A in the second
    first, second = [c[1]["user_content"] for c in llm.calls[:2]]
    assert "grams" in first.split("Reply B:")[1] and "grams" in second.split("Reply A:")[1].split("Reply B:")[0]


def test_replay_gate_rejects_a_skill_that_does_not_help(store):
    learn(store, [], AutoGate())
    candidate = store.skills.propose("ana", "recipe-suggestions", "Use when suggesting recipes or meals.", "x", source_note_ids=["N1"])
    gate, _ = gate_with(store, {"better": "tie", "reason": ""}, lambda skills: "same reply")
    result = gate.evaluate("ana", candidate, [])
    assert not result.accepted and not result.pending and result.report["ties"] >= 1


def test_replay_gate_waits_without_past_requests(store):
    candidate = store.skills.propose("zed", "packing-lists", "Use when packing for a trip.", "x")
    gate, _ = gate_with(store, {"better": "B", "reason": ""}, lambda skills: "r")
    assert gate.evaluate("zed", candidate, []).pending


# ---------------------------------------------------------------------- using skills

def test_skills_layout_and_load_skill(store):
    """Built-in index in the frozen first block, learned index in the per-user block;
    load_skill returns the body and the answer record says which skills were used."""
    learn(store, [skill_op()], AutoGate())
    calls = []

    def create(**kw):
        calls.append(json.loads(json.dumps(kw, default=str)))
        if len(calls) == 1:
            call = NS(id="c1", type="function", function=NS(name="load_skill", arguments=json.dumps({"name": "recipe-suggestions"})))
            msg = NS(content=None, tool_calls=[call], refusal=None)
            return NS(choices=[NS(message=msg, finish_reason="tool_calls")], usage=None, model="gpt-5.5")
        msg = NS(content=json.dumps({"segments": [{"text": "Try a lentil curry with 200 g of lentils.", "source": "general",
                                                   "turn_ids": []}], "abstain": False}),
                 tool_calls=None, refusal=None)
        return NS(choices=[NS(message=msg, finish_reason="stop")], usage=None, model="gpt-5.5")

    settings = Settings(retrieval="bm25", skills_dir=REPO_SKILLS, max_tool_rounds=2, verify_claims=False)
    llm = OpenAILLM(settings, client=NS(chat=NS(completions=NS(create=create))))
    answer = MemorySystem(settings, store=store, llm=llm).agent.answer("ana", "What should I cook tonight?")
    system_blocks = [m["content"] for m in calls[0]["messages"] if m["role"] == "system"]
    assert "reasoning-about-time" in system_blocks[0] and "recipe-suggestions" not in system_blocks[0]
    assert "recipe-suggestions" in system_blocks[1]
    assert "load_skill" in {t["function"]["name"] for t in calls[0]["tools"]}
    assert "Only vegetarian dishes" in calls[1]["messages"][-1]["content"]
    record = store.answers.get(answer.id)
    assert record["skills_loaded"] == [store.skills.find_active("ana", "recipe-suggestions").id]


def test_offline_end_to_end_and_cli_approve(tmp_path, capsys):
    from agent_memory.cli import main

    db = tmp_path / "s.db"
    with MemoryStore(db) as store:
        ingest_sessions(store, [SessionInput.model_validate(s) for s in COOKING])
        llm = ScriptedLLM({"extract": pref_extractor, "verify": {"verdict": "supported", "corrected_text": "", "event_date": "", "reason": ""},
                           "page": {"title": "", "body": ""}, "core": {"body": ""}})
        llm.responses["skill"] = lambda kw: OfflineLLM().structured(route="skill", instructions="", user_content="", schema={},
                                                                     effort="", payload=kw["payload"]).data
        system = MemorySystem(Settings(llm="offline", skill_gate="manual", skills_dir=REPO_SKILLS, db_path=db), store=store, llm=llm)
        system.dream("ana")
        pending = store.skills.list("ana", statuses=("proposed",))
        assert [k.name for k in pending] == ["user-preferences"]
    common = ["--db", str(db), "--llm", "offline"]
    assert main([*common, "skills", "approve", pending[0].id]) == 0
    assert "now active" in capsys.readouterr().out
    assert main([*common, "skills", "list", "--user", "ana"]) == 0
    out = capsys.readouterr().out
    assert "user-preferences" in out and "[active, learned]" in out
    assert main([*common, "skills", "show", "user-preferences", "--user", "ana"]) == 0
    assert "Learned from" in capsys.readouterr().out
