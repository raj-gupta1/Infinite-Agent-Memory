from agent_memory.agent.compaction import Compactor, keep_known_citations
from agent_memory.app import MemorySystem
from agent_memory.config import Settings
from agent_memory.domain import Session
from agent_memory.ingestion import log_turn
from agent_memory.llm import LLMError, OfflineLLM
from agent_memory.storage import MemoryStore

from conftest import ScriptedLLM

SETTINGS = Settings(llm="offline", retrieval="bm25", history_budget_tokens=400, compact_keep_tokens=150,
                    max_tool_rounds=0, verify_claims=False)


def long_session(store, n=30, sid="talk"):
    session = Session(id=sid, user_id="kim", started_at="2026-07-01T09:00:00")
    turns = [log_turn(store, session, "user", "We are planning the Lisbon offsite for the design team in October.")]
    for i in range(1, n):
        role = "assistant" if i % 2 else "user"
        turns.append(log_turn(store, session, role, f"Detail {i}: agenda item number {i} for the offsite discussion " + "and so on " * 8))
    return session, turns


def test_long_session_compacts_once_then_reuses_the_summary(store):
    _, turns = long_session(store)
    compactor = Compactor(store, OfflineLLM(), SETTINGS)
    first = compactor.prepare("talk", turns)
    assert first.compacted_now and first.summary and first.summary_turn_ids[0] == "talk:t0"
    assert first.window[-1] == turns[-1] and turns[0] not in first.window
    assert "[talk:t0]" in first.summary and "Lisbon" in first.summary
    # one more short turn: still within budget, so the same summary is reused (prompt prefix unchanged)
    extra = log_turn(store, Session(id="talk", user_id="kim"), "user", "ok")
    again = compactor.prepare("talk", [*turns, extra])
    assert not again.compacted_now and again.version == first.version and again.summary == first.summary


def test_compaction_is_incremental(store):
    session, turns = long_session(store, n=30)
    compactor = Compactor(store, OfflineLLM(), SETTINGS)
    first = compactor.prepare("talk", turns)
    for i in range(30):
        turns.append(log_turn(store, session, "user" if i % 2 else "assistant", f"Later point {i} about catering " + "words " * 10))
    second = compactor.prepare("talk", turns)
    assert second.compacted_now and second.version == first.version + 1
    assert "Lisbon" in second.summary  # the previous briefing is folded in
    assert set(first.summary_turn_ids) < set(second.summary_turn_ids)


def test_summary_may_only_cite_compacted_turns():
    text = "- Offsite in Lisbon [talk:t0, other:t9]\n- Made up [nowhere:t1]"
    assert keep_known_citations(text, {"talk:t0"}) == "- Offsite in Lisbon [talk:t0]\n- Made up "


def test_compacted_facts_stay_citable_and_the_prompt_carries_the_summary(store):
    _, turns = long_session(store)
    current = log_turn(store, Session(id="talk", user_id="kim"), "user", "Where is the offsite again?")
    llm = ScriptedLLM({
        "compact": lambda kw: OfflineLLM().structured(route="compact", instructions="", user_content="", schema={},
                                                      effort="", payload=kw["payload"]).data,
        "answer": {"abstain": False, "segments": [{"text": "It is in Lisbon.", "source": "memory", "turn_ids": ["talk:t0"]}]},
    })
    answer = MemorySystem(SETTINGS, store=store, llm=llm).agent.answer("kim", current.content, history=turns, current_turn=current)
    assert [c.turn_ids for c in answer.claims] == [["talk:t0"]]  # cites a turn that now lives only in the summary
    sent = next(kw for route, kw in llm.calls if route == "answer")["history"]
    assert sent[0]["content"].startswith("[Earlier in this session, compacted") and "Lisbon" in sent[0]["content"]
    assert "Detail 1:" not in "".join(m["content"] for m in sent[1:])  # old turns are not resent verbatim
    record = store.answers.get(answer.id)
    assert record["compaction"]["compacted_now"] and record["compaction"]["summarised_turns"] > 0


def test_failed_compaction_falls_back_to_a_window(store):
    _, turns = long_session(store)

    class Failing(OfflineLLM):
        def structured(self, **kw):
            if kw["route"] == "compact":
                raise LLMError("boom")
            return super().structured(**kw)

    ctx = Compactor(store, Failing(), SETTINGS).prepare("talk", turns)
    assert not ctx.compacted_now and ctx.summary is None and ctx.note.startswith("compaction failed")
    assert ctx.window[-1] == turns[-1] and len(ctx.window) < len(turns)


def test_compaction_survives_restart_and_is_forgotten_with_its_session(tmp_path):
    db = tmp_path / "c.db"
    with MemoryStore(db) as store:
        _, turns = long_session(store)
        Compactor(store, OfflineLLM(), SETTINGS).prepare("talk", turns)
    with MemoryStore(db) as store:
        assert store.compactions.latest("talk") is not None
        MemorySystem(SETTINGS, store=store).forget("kim", "talk")
        assert store.compactions.latest("talk") is None
