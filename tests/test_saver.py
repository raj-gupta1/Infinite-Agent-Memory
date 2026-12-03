"""Batched saving: the memory saver's triggers, the turn-index marker, and the API flow (no API calls)."""

import sqlite3
import time
from datetime import datetime, timedelta, timezone

from fastapi.testclient import TestClient

from agent_memory.api import create_app
from agent_memory.api.runtime import Runtime
from agent_memory.app import MemorySystem
from agent_memory.config import Settings
from agent_memory.domain import Session
from agent_memory.dreaming.saver import MemorySaver, user_lock
from agent_memory.ingestion import log_turn
from agent_memory.llm import OfflineLLM
from agent_memory.storage import MemoryStore

from test_api import settings as api_settings

LONG = "We are planning the Lisbon trip in June with Priya and the kids, flying from Mumbai via Frankfurt. " * 3


def chat(store, session_id, user="ana"):
    session = Session(id=session_id, user_id=user, started_at="2026-12-01T10:00:00+00:00")
    with store.transaction():
        store.transcripts.add_session(session)
    return session


def exchange(store, session, text="hello"):
    log_turn(store, session, "user", text)
    log_turn(store, session, "assistant", "noted")


def saver(store, **kw):
    return MemorySaver(store, Settings(llm="offline", **kw))


def test_saves_after_enough_exchanges(store):
    s = chat(store, "c1")
    exchange(store, s)
    decision = saver(store, save_after_exchanges=2).after_reply("ana", "c1")
    assert decision.session_ids == [] and "1 of 2 exchanges" in decision.reason
    exchange(store, s)
    assert saver(store, save_after_exchanges=2).after_reply("ana", "c1").session_ids == ["c1"]


def test_saves_after_enough_tokens(store):
    s = chat(store, "c1")
    exchange(store, s, LONG)
    decision = saver(store, save_after_tokens=50).after_reply("ana", "c1")
    assert decision.session_ids == ["c1"] and "tokens" in decision.reason


def test_moving_to_another_chat_saves_the_one_left(store):
    a, b = chat(store, "a"), chat(store, "b")
    exchange(store, a, LONG)
    exchange(store, b)
    decision = saver(store, save_min_tokens=50).after_reply("ana", "b")
    assert decision.session_ids == ["a"] and "moved on" in decision.reason
    tiny = chat(store, "tiny")
    exchange(store, tiny, "thanks!")  # below the minimum: waits
    assert "tiny" not in saver(store, save_min_tokens=50).after_reply("ana", "b").session_ids


def test_idle_chats_are_found_for_every_user(store):
    exchange(store, chat(store, "a"), LONG)
    exchange(store, chat(store, "z", user="zoe"), LONG)
    later = datetime.now(timezone.utc) + timedelta(minutes=6)
    assert saver(store, save_min_tokens=50).idle() == {}
    assert saver(store, save_min_tokens=50).idle(later) == {"ana": ["a"], "zoe": ["z"]}


def test_modes(store):
    exchange(store, chat(store, "c1"))
    assert saver(store, save_mode="every_reply").after_reply("ana", "c1").session_ids == ["c1"]
    assert saver(store, save_mode="manual").after_reply("ana", "c1").session_ids == []
    assert saver(store, save_mode="manual", save_min_tokens=0).idle(datetime.now(timezone.utc) + timedelta(days=1)) == {}


def test_turns_logged_while_a_save_runs_are_saved_next_time(store):
    """The marker is the last turn the pass read, not the time it finished."""
    s = chat(store, "c1")
    exchange(store, s, "My daughter Priya starts kindergarten in September.")

    class LogsDuringExtraction(OfflineLLM):
        def structured(self, **kw):
            if kw["route"] == "extract":
                log_turn(store, s, "user", "Also, Biscuit has a vet visit on Friday.")  # arrives mid-save
            return super().structured(**kw)

    system = MemorySystem(Settings(llm="offline", retrieval="bm25"), store=store, llm=LogsDuringExtraction())
    system.dreamer.light_pass("ana")
    left = store.runs.unprocessed_turns("c1", "light")
    assert [t.content for t in left] == ["Also, Biscuit has a vet visit on Friday."]
    assert saver(store).state("c1").unsaved_exchanges == 1


def test_databases_from_before_schema_7_get_the_column(tmp_path):
    path = tmp_path / "old.db"
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE processed_sessions (session_id TEXT NOT NULL, pass TEXT NOT NULL, run_id TEXT NOT NULL,"
               " at TEXT NOT NULL, PRIMARY KEY (session_id, pass))")
    db.commit()
    db.close()
    store = MemoryStore(path)
    s = chat(store, "c1")
    exchange(store, s)
    store.runs.mark_processed("c1", "light", "old-run")  # a row as written before: no turn index, a timestamp
    assert store.runs.unprocessed_turns("c1", "light") == []
    exchange(store, s, "later")
    assert [t.content for t in store.runs.unprocessed_turns("c1", "light")] == ["later", "noted"]


def wait_for(c, job_id):
    for _ in range(200):
        job = c.get(f"/v1/jobs/{job_id}").json()
        if job["status"] in ("succeeded", "failed"):
            return job
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_api_saves_in_a_batch_after_the_threshold(tmp_path):
    with TestClient(create_app(runtime=Runtime(api_settings(tmp_path, save_after_exchanges=2)))) as c:
        c.post("/v1/users/sam/sessions", json={"session_id": "s1"})
        first = c.post("/v1/users/sam/sessions/s1/messages", json={"content": "My daughter Priya starts kindergarten in September."}).json()
        assert first["memory"]["saving"] is False and first["memory"]["unsaved_exchanges"] == 1
        second = c.post("/v1/users/sam/sessions/s1/messages", json={"content": "Biscuit has a vet visit on Friday."}).json()
        memory = second["memory"]
        assert memory["saving"] is True and memory["job_id"] and "2 exchanges" in memory["reason"]
        job = wait_for(c, memory["job_id"])
        assert job["status"] == "succeeded" and job["kind"] == "save"
        light = job["result"]["runs"][0]
        assert light["kind"] == "light" and light["sessions"] == 1  # one extraction call for both exchanges
        assert job["result"]["meter"]["requests"] >= 1
        detail = c.get("/v1/users/sam/sessions/s1").json()["memory"]
        assert detail["unsaved_turns"] == 0 and detail["saving"] is False


def test_one_save_per_user_at_a_time(tmp_path):
    runtime = Runtime(api_settings(tmp_path))
    with TestClient(create_app(runtime=runtime)) as c:
        c.post("/v1/users/sam/sessions", json={"session_id": "s1"})
        c.post("/v1/users/sam/sessions/s1/messages", json={"content": "hello"})
        with user_lock("sam"):  # a save of sam is running: the job waits for it
            first = runtime.saves.start("sam", ["s1"], "test")
            again = runtime.saves.start("sam", ["s1"], "test")
            assert again["id"] == first["id"]
        assert wait_for(c, first["id"])["status"] == "succeeded"


def test_session_reports_when_the_idle_sweep_will_save_it(tmp_path):
    with TestClient(create_app(runtime=Runtime(api_settings(tmp_path, save_min_tokens=1)))) as c:
        c.post("/v1/users/sam/sessions", json={"session_id": "s1"})
        reply = c.post("/v1/users/sam/sessions/s1/messages", json={"content": "Biscuit has a vet visit on Friday."}).json()
        assert 300 < reply["memory"]["idle_save_in_seconds"] <= 360  # idle time + one sweep interval
        detail = c.get("/v1/users/sam/sessions/s1").json()
        assert detail["cache"]["likely_expired"] is False and detail["cache"]["prefix_tokens"] > 500
    with TestClient(create_app(runtime=Runtime(api_settings(tmp_path, save_mode="manual")))) as c:
        assert c.get("/v1/users/sam/sessions/s1").json()["memory"]["idle_save_in_seconds"] is None
