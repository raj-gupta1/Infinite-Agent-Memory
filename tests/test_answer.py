import json
from types import SimpleNamespace as NS

from agent_memory.agent import MemoryTools
from agent_memory.app import MemorySystem
from agent_memory.cli import main
from agent_memory.config import Settings
from agent_memory.dreaming import Dreamer
from agent_memory.llm import OfflineLLM
from agent_memory.ingestion import ingest_sessions, load_sessions
from agent_memory.llm import AnthropicLLM
from agent_memory.agent import NO_RECORD, apply_grounding, assemble, check_segments
from agent_memory.agent.provenance import grounding_request
from agent_memory.retrieval import Retriever
from agent_memory.storage import MemoryStore

from conftest import EXAMPLE, ScriptedLLM

SETTINGS = Settings(llm="offline")


def dreamed(store):
    Dreamer(store, OfflineLLM(), SETTINGS).run("alice")
    return store


def test_retrieval_reaches_source_turns(demo_store):
    dreamed(demo_store)
    evidence = Retriever(demo_store, SETTINGS).search("alice", "When is the Atlas launch?")
    assert {"demo-s2:t0", "demo-s3:t0"} <= evidence.turn_ids
    assert evidence.notes[0].status == "active"  # current fact ranked before its history
    assert all(t.user_id == "alice" for t in evidence.turns)


def test_retrieval_respects_budget(demo_store):
    small = Settings(llm="offline", evidence_budget_tokens=40)
    evidence = Retriever(demo_store, small).search("alice", "Atlas launch Biscuit vegetarian marathon")
    assert 1 <= len(evidence.turns) < 5


def seg(text, source="memory", turn_ids=()):
    return {"text": text, "source": source, "turn_ids": list(turn_ids)}


def test_structural_check_and_assembly():
    results = check_segments([seg("Launch is Mar 15", turn_ids=["a"]), seg("Made up", turn_ids=["zzz"]),
                              seg("Bare"), seg("Hope that helps!", "general")], {"a", "b"}, {"a": "launch moved to Mar 15"})
    assert [(r.text, r.kept) for r in results] == [("Launch is Mar 15", True), ("Made up", False), ("Bare", False),
                                                     ("Hope that helps!", True)]
    assert results[1].reason == "cites a turn the model was not shown" and results[2].reason == "memory segment cites no turn"
    text, abstained, claims, rejected = assemble(results, abstain=False)
    assert text == "Launch is Mar 15 Hope that helps!" and not abstained
    assert [c.turn_ids for c in claims] == [["a"]] and [c.text for c in rejected] == ["Made up", "Bare"]


def test_everything_about_the_past_removed_means_abstain():
    results = check_segments([seg("Your dog is Rex", turn_ids=["x"]), seg("Dogs are great.", "general")], {"a"}, {})
    assert assemble(results, abstain=False)[:2] == (NO_RECORD, True)
    assert assemble(check_segments([seg("I don't know.", "general")], set(), {}), abstain=True)[:2] == ("I don't know.", True)


def test_grounding_removes_unsupported_and_disguised_claims():
    results = check_segments([seg("You start in May", turn_ids=["a"]), seg("You told me you hate jazz.", "general"),
                              seg("Good luck!", "general")], {"a"}, {"a": "I start the new job in June"})
    apply_grounding(results, [{"index": 0, "about_past": True, "supported": False, "reason": "turn says June"},
                              {"index": 1, "about_past": True, "supported": False, "reason": "uncited"},
                              {"index": 2, "about_past": False, "supported": True, "reason": ""}])
    assert [r.kept for r in results] == [False, False, True]
    assert results[0].reason.startswith("cited turns do not support it") and results[1].reason.startswith("uncited claim")
    assert assemble(results, abstain=False)[:2] == (NO_RECORD, True)


def test_unsupported_claims_are_removed_and_recorded(demo_store):
    dreamed(demo_store)
    llm = ScriptedLLM({
        "answer": {"abstain": False, "segments": [seg("Atlas launches March 15.", turn_ids=["demo-s3:t0"]),
                                                  seg("Biscuit is a poodle.", turn_ids=["demo-s9:t9"]),
                                                  seg("You mentioned you love jazz.", "general")]},
        "ground": lambda kw: {"segments": [{"index": s["index"], "about_past": True, "supported": s["source"] == "memory",
                                            "reason": "test"} for s in kw["payload"]["segments"]]},
    })
    answer = MemorySystem(Settings(llm="offline", max_tool_rounds=0), store=demo_store, llm=llm).agent.answer("alice", "When does Atlas launch?")
    assert answer.answer == "Atlas launches March 15."
    assert [c.turn_ids for c in answer.claims] == [["demo-s3:t0"]]
    assert [c.text for c in answer.rejected_claims] == ["Biscuit is a poodle.", "You mentioned you love jazz."]
    record = demo_store.answers.get(answer.id)
    assert "poodle" in record["model_answer"] and record["grounding"]["status"] == "checked"
    assert record["rejected_claims"][1]["reason"].startswith("uncited claim about the past")


def test_grounding_check_sees_when_each_cited_turn_was_said(demo_store):
    """A turn saying "this week" supports a date only if the check knows when the turn was said
    (LoCoMo conv-26-q53: a correct date was removed because the check saw no dates)."""
    results = check_segments([seg("You applied by 23 August 2023.", turn_ids=["a"])], {"a"}, {"a": "I applied this week!"})
    assert "cites [a] (said on 2023-08-23): I applied this week!" in grounding_request(results, {"a": "I applied this week!"},
                                                                                         {"a": "2023-08-23"})
    dreamed(demo_store)
    llm = ScriptedLLM({"answer": {"abstain": False, "segments": [seg("Atlas launches March 15.", turn_ids=["demo-s3:t0"])]},
                       "ground": {"segments": [{"index": 0, "about_past": True, "supported": True, "reason": ""}]}})
    MemorySystem(Settings(llm="offline", max_tool_rounds=0), store=demo_store, llm=llm).agent.answer("alice", "When does Atlas launch?")
    ground = next(kw for route, kw in llm.calls if route == "ground")
    said = demo_store.transcripts.get_turns(["demo-s3:t0"])[0].ts
    assert said and f"cites [demo-s3:t0] (said on {said}):" in ground["user_content"]


def test_saying_memory_lacks_something_is_kept_without_a_citation(demo_store):
    """A question that assumes something never said: the reply says so (not_found), unchecked, and the
    user sees it even when every memory segment is removed (LoCoMo conv-42-q252)."""
    dreamed(demo_store)
    llm = ScriptedLLM({
        "answer": {"abstain": True, "segments": [seg("I don't have a record of you owning a cat.", "not_found"),
                                                 seg("Biscuit is a poodle.", turn_ids=["demo-s3:t0"])]},
        "ground": lambda kw: {"segments": [{"index": s["index"], "about_past": True, "supported": False, "reason": "test"}
                                           for s in kw["payload"]["segments"]]},
    })
    answer = MemorySystem(Settings(llm="offline", max_tool_rounds=0), store=demo_store, llm=llm).agent.answer("alice", "When does Atlas launch?")
    ground = next(kw for route, kw in llm.calls if route == "ground")
    assert [s["source"] for s in ground["payload"]["segments"]] == ["memory"]  # the absence is not sent to the check
    assert answer.answer == "I don't have a record of you owning a cat." and answer.abstained
    assert [c.text for c in answer.rejected_claims] == ["Biscuit is a poodle."]


def test_grounding_can_be_turned_off(demo_store):
    llm = ScriptedLLM({"answer": {"abstain": False, "segments": [seg("Atlas launches March 15.", turn_ids=["demo-s3:t0"])]}})
    settings = Settings(llm="offline", max_tool_rounds=0, verify_claims=False)
    answer = MemorySystem(settings, store=demo_store, llm=llm).agent.answer("alice", "When does Atlas launch?")
    assert [route for route, _ in llm.calls] == ["answer"] and answer.claims


def test_memory_used_across_restart(tmp_path):
    db = tmp_path / "memory.db"
    with MemoryStore(db) as store:
        ingest_sessions(store, load_sessions(EXAMPLE))
        dreamed(store)
    with MemoryStore(db) as store:  # a new process
        answer = MemorySystem(SETTINGS, store=store, llm=OfflineLLM()).agent.answer("alice", "When is the Atlas launch now?")
        assert not answer.abstained
        assert any("demo-s3:t0" in c.turn_ids for c in answer.claims)
        assert answer.id and store.answers.get(answer.id)["question"] == "When is the Atlas launch now?"


def test_tool_search_evidence_becomes_citable(demo_store):
    """The model's memory_search call finds a turn the first retrieval did not
    show; citing it must be accepted because it was shown via the tool."""
    dreamed(demo_store)
    tool_use = NS(content=[NS(type="tool_use", id="tu1", name="memory_search", input={"query": "half marathon training"})],
                  stop_reason="tool_use", usage=NS(input_tokens=1, output_tokens=1, cache_creation_input_tokens=0, cache_read_input_tokens=0),
                  model="claude-opus-5-5")
    final = NS(content=[NS(type="text", text=json.dumps({"abstain": False, "segments": [
        {"text": "You are training for a half marathon in May.", "source": "memory", "turn_ids": ["demo-s2:t2"]}]}))],
               stop_reason="end_turn", usage=tool_use.usage, model="claude-opus-5-5")
    calls = []
    client = NS(beta=NS(messages=NS(create=lambda **kw: calls.append(kw) or [tool_use, final][len(calls) - 1])))
    # BM25 only: the question shares no words with the marathon turn, so only the tool finds it
    settings = Settings(max_tool_rounds=1, retrieval="bm25", verify_claims=False)
    agent = MemorySystem(settings, store=demo_store, llm=AnthropicLLM(settings, client=client)).agent
    answer = agent.answer("alice", "What sport am I preparing for?")
    assert [c.turn_ids for c in answer.claims] == [["demo-s2:t2"]]
    assert "demo-s2:t2" not in calls[0]["messages"][-1]["content"]  # not in the first evidence
    record = demo_store.answers.get(answer.id)
    assert record["tool_calls"][0]["query"] == "half marathon training"


def test_memory_write_staging(demo_store):
    from agent_memory.retrieval import Evidence

    system = MemorySystem(SETTINGS, store=demo_store, llm=OfflineLLM())

    def tools(session_turn_ids):
        return MemoryTools(demo_store, system.retriever, SETTINGS, "alice", Evidence(), session_turn_ids)

    assert tools({"live:t0"}).write({"text": "x", "source_turn_ids": ["demo-s1:t0"]}).startswith("refused")
    assert tools({"demo-s1:t0"}).write({"text": "token: abcdefghijkl", "source_turn_ids": ["demo-s1:t0"]}).startswith("refused")
    t = tools({"demo-s1:t0"})
    result = t.write({"text": "Alice adopted Biscuit.", "entity": "Biscuit", "kind": "fact", "source_turn_ids": ["demo-s1:t0"]})
    assert result.startswith("saved") and demo_store.notes.get(result.split()[1]).confidence == "unconfirmed"
    assert t.written == [result.split()[1]]


def test_chat_sessions_use_memory_across_processes(tmp_path, capsys):
    db = str(tmp_path / "chat.db")
    common = ["--db", db, "--llm", "offline"]
    assert main([*common, "chat", "--user", "sam", "--session", "c1",
                 "--message", "My daughter Priya starts kindergarten in September."]) == 0
    first = capsys.readouterr().out
    assert "session ended; dreaming: light=True" in first
    # a second process, a new session: the fact comes back with its source turn
    assert main([*common, "chat", "--user", "sam", "--session", "c2", "--message", "When does Priya start kindergarten?"]) == 0
    second = capsys.readouterr().out
    assert "c1:t0" in second
    assert main([*common, "trace"]) == 0
    trace = capsys.readouterr().out
    assert "[c1:t0] session c1" in trace and "Priya starts kindergarten" in trace


def test_ask_abstains_without_memory(tmp_path, capsys):
    assert main(["--db", str(tmp_path / "e.db"), "--llm", "offline", "ask", "--user", "nobody", "What is my dog's name?"]) == 0
    assert "don't remember" in capsys.readouterr().out


def test_without_compaction_old_turns_leave_the_prompt_but_stay_retrievable(store):
    """The fallback when compaction is off (or fails): a recent window plus retrieval."""
    from agent_memory.agent.tools import recent_window
    from agent_memory.domain import Session
    from agent_memory.ingestion import log_turn

    session = Session(id="long", user_id="kim", started_at="2026-06-01T09:00:00")
    history = [log_turn(store, session, "user", "My locker combination hint is the blue heron.")]
    for i in range(40):
        history.append(log_turn(store, session, "user" if i % 2 else "assistant", f"filler message number {i} " + "x " * 60))
    window = recent_window(history, 500)
    assert window[-1] == history[-1] and history[0] not in window and len(window) < len(history)

    current = log_turn(store, session, "user", "What was my locker combination hint?")
    llm = ScriptedLLM({"answer": lambda kw: {"abstain": False, "segments": [
        {"text": "Your hint is the blue heron.", "source": "memory", "turn_ids": ["long:t0"]}]}})
    settings = Settings(llm="offline", retrieval="bm25", history_budget_tokens=500, max_tool_rounds=0, verify_claims=False,
                        compaction=False)
    answer = MemorySystem(settings, store=store, llm=llm).agent.answer("kim", current.content, history=history, current_turn=current)
    sent = llm.calls[0][1]["history"]
    assert all("blue heron" not in m["content"] for m in sent)  # not resent verbatim...
    assert "long:t0" in llm.calls[0][1]["user_content"]  # ...but retrieved as evidence
    assert [c.turn_ids for c in answer.claims] == [["long:t0"]]
    record = store.answers.get(answer.id)
    assert record["history_window"]["dropped"] > 0
