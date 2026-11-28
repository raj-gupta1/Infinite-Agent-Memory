import json

import pytest

from agent_memory.ingestion import SessionInput, ingest_sessions, load_sessions, log_turn
from agent_memory.domain import Note, Session
from agent_memory.storage import ConflictError, MemoryStore
from agent_memory.text import fts_query

SESSIONS = [
    {
        "session_id": "s1",
        "user_id": "alice",
        "started_at": "2026-03-01T10:00:00",
        "turns": [
            {"role": "user", "content": "I just adopted a beagle named Biscuit."},
            {"role": "assistant", "content": "Congratulations on Biscuit!"},
        ],
    },
    {
        "session_id": "s2",
        "user_id": "alice",
        "started_at": "2026-03-08T09:00:00",
        "turns": [{"role": "user", "content": "We moved the Atlas launch to March 15."}],
    },
    {
        "session_id": "b1",
        "user_id": "bob",
        "turns": [{"role": "user", "content": "My beagle is called Rex."}],
    },
]


def _ingest(store):
    return ingest_sessions(store, [SessionInput.model_validate(s) for s in SESSIONS])


def test_memory_survives_restart(tmp_path):
    db = tmp_path / "memory.db"
    with MemoryStore(db) as store:
        report = _ingest(store)
        assert report.sessions_added == 3 and report.turns_added == 4
        turn = store.transcripts.get_turns(["s1:t0"])[0]
        store.notes.add(Note(id="new", user_id="alice", entity="Biscuit", kind="fact",
                            text="Alice has a beagle named Biscuit.", source_turn_ids=[turn.id]))
        store.core.set("alice", "Has a beagle named Biscuit.", ["N1"], run_id="r1")

    # a new process: open the same file again
    with MemoryStore(db) as store:
        assert [s.id for s in store.transcripts.list_sessions("alice")] == ["s1", "s2"]
        assert store.notes.get("N1").source_turn_ids == ["s1:t0"]
        assert store.core.get("alice").body == "Has a beagle named Biscuit."
        hits = store.transcripts.search("alice", "beagle", k=5)
        assert [t.id for t, _ in hits] == ["s1:t0"]  # bob's beagle is not visible to alice


def test_ingest_is_idempotent_and_append_only(tmp_path):
    with MemoryStore(tmp_path / "m.db") as store:
        _ingest(store)
        again = _ingest(store)
        assert again.sessions_added == 0 and again.turns_added == 0
        changed = json.loads(json.dumps(SESSIONS[0]))
        changed["turns"][0]["content"] = "I adopted a cat."
        with pytest.raises(ConflictError):
            ingest_sessions(store, [SessionInput.model_validate(changed)])


def test_load_sessions_json_and_jsonl(tmp_path):
    (tmp_path / "a.json").write_text(json.dumps(SESSIONS))
    (tmp_path / "b.jsonl").write_text("\n".join(json.dumps(s) for s in SESSIONS))
    assert len(load_sessions(tmp_path / "a.json")) == 3
    assert len(load_sessions(tmp_path / "b.jsonl")) == 3


def test_note_requires_real_sources(tmp_path):
    with MemoryStore(tmp_path / "m.db") as store:
        _ingest(store)
        with pytest.raises(ValueError):
            store.notes.add(Note(id="x", user_id="alice", entity="x", kind="fact", text="x", source_turn_ids=[]))
        with pytest.raises(ValueError):
            store.notes.add(Note(id="x", user_id="alice", entity="x", kind="fact", text="x", source_turn_ids=["nope"]))


def test_note_versions_and_optimistic_concurrency(tmp_path):
    with MemoryStore(tmp_path / "m.db") as store:
        _ingest(store)
        n = store.notes.add(Note(id="x", user_id="alice", entity="Atlas", kind="plan",
                                text="Atlas launches Feb 28.", source_turn_ids=["s1:t0"]))
        n2 = store.notes.update(n.id, expected_version=1, op="supersede", status="superseded", valid_to="2026-03-08")
        assert n2.version == 2 and n2.status == "superseded"
        with pytest.raises(ConflictError):
            store.notes.update(n.id, expected_version=1, op="confirm", confidence="verified")
        history = store.notes.history(n.id)
        assert [h["op"] for h in history] == ["create", "supersede"]
        assert store.notes.search("alice", "Atlas", k=5) == []  # superseded notes are hidden by default
        assert len(store.notes.search("alice", "Atlas", k=5, include_inactive=True)) == 1


def test_core_memory_is_versioned(tmp_path):
    with MemoryStore(tmp_path / "m.db") as store:
        store.core.set("alice", "v1", [], run_id="r1")
        store.core.set("alice", "v2", [], run_id="r2")
        assert store.core.get("alice").body == "v2"
        assert store.core.get("alice", version=1).body == "v1"


def test_log_turn_appends(tmp_path):
    with MemoryStore(tmp_path / "m.db") as store:
        session = Session(id="live", user_id="alice", started_at="2026-03-09T12:00:00")
        t0 = log_turn(store, session, "user", "hello")
        t1 = log_turn(store, session, "assistant", "hi")
        assert (t0.id, t1.id) == ("live:t0", "live:t1")


def test_fts_query_is_safe():
    assert fts_query("what's the \"Atlas\" launch date?? AND OR NOT") == '"atlas" OR "launch" OR "date" OR "not"'
    assert fts_query("the a of") is None


def test_cli_ingest_and_stats(tmp_path, capsys):
    from pathlib import Path

    from agent_memory.cli import main

    example = Path(__file__).parent.parent / "examples" / "sessions.json"
    db = str(tmp_path / "cli.db")
    assert main(["--db", db, "ingest", str(example)]) == 0
    assert '"turns_added": 12' in capsys.readouterr().out
    assert main(["--db", db, "stats", "--user", "alice"]) == 0
    assert '"sessions": 3' in capsys.readouterr().out


def test_a_connection_can_be_handed_to_another_thread(tmp_path):
    """The API opens a request's connection in one pool thread and may run the
    endpoint in another (one after the other, never at once)."""
    import threading

    store = MemoryStore(tmp_path / "m.db")
    seen = []
    worker = threading.Thread(target=lambda: seen.append(store.transcripts.list_users()))
    worker.start()
    worker.join()
    assert seen == [[]]
    store.close()
