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
from agent_memory.agent import NO_RECORD, check_claims, final_answer_text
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


def test_check_claims_and_final_text():
    supported, rejected = check_claims(
        [{"text": "Launch is Mar 15", "turn_ids": ["a"]}, {"text": "Made up", "turn_ids": ["zzz"]}, {"text": "Bare", "turn_ids": []}],
        {"a", "b"},
    )
    assert [c.text for c in supported] == ["Launch is Mar 15"]
    assert [c.text for c in rejected] == ["Made up", "Bare"]
    assert final_answer_text("Launch is Mar 15, and also made up.", False, supported, rejected) == ("Launch is Mar 15", False)
    assert final_answer_text("x", False, [], rejected) == (NO_RECORD, True)
    assert final_answer_text("I don't know.", True, [], []) == ("I don't know.", True)


def test_unsupported_claims_are_removed_and_recorded(demo_store):
    dreamed(demo_store)
    llm = ScriptedLLM({"answer": {"answer": "Atlas launches March 15 and Biscuit is a poodle.", "abstain": False, "claims": [
        {"text": "Atlas launches March 15.", "turn_ids": ["demo-s3:t0"]},
        {"text": "Biscuit is a poodle.", "turn_ids": ["demo-s9:t9"]},
    ]}})
    answer = MemorySystem(Settings(llm="offline", max_tool_rounds=0), store=demo_store, llm=llm).agent.answer("alice", "When does Atlas launch?")
    assert answer.answer == "Atlas launches March 15."
    assert [c.turn_ids for c in answer.claims] == [["demo-s3:t0"]]
    assert answer.rejected_claims[0].text == "Biscuit is a poodle."
    record = demo_store.answers.get(answer.id)
    assert record["model_answer"].endswith("poodle.") and record["claims"][0]["turn_ids"] == ["demo-s3:t0"]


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
    final = NS(content=[NS(type="text", text=json.dumps({"answer": "You are training for a half marathon in May.", "abstain": False,
                                                          "claims": [{"text": "Training for a half marathon in May.", "turn_ids": ["demo-s2:t2"]}]}))],
               stop_reason="end_turn", usage=tool_use.usage, model="claude-opus-5-5")
    calls = []
    client = NS(beta=NS(messages=NS(create=lambda **kw: calls.append(kw) or [tool_use, final][len(calls) - 1])))
    # BM25 only: the question shares no words with the marathon turn, so only the tool finds it
    settings = Settings(max_tool_rounds=1, retrieval="bm25")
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
