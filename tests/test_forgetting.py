from agent_memory.app import MemorySystem
from agent_memory.config import Settings
from agent_memory.domain import Note
from agent_memory.ingestion import SessionInput, ingest_sessions

OFFLINE = Settings(llm="offline")


def built(store):
    system = MemorySystem(OFFLINE, store=store)
    system.dream("alice")
    system.sync_index("alice")
    mixed = store.notes.add(Note(id="x", user_id="alice", entity="Biscuit", kind="fact",
                                 text="Biscuit was adopted in March and is healthy.", source_turn_ids=["demo-s1:t0", "demo-s3:t2"]))
    answer = system.ask("alice", "Why did the Atlas launch move?")
    return system, mixed, answer


def counts(store, user="alice"):
    return {t: store.count(t, user) for t in ("sessions", "turns", "notes", "pages", "answers")}


def test_forget_session_cascades_through_every_layer(demo_store):
    system, mixed, answer = built(demo_store)
    assert any(t.startswith("demo-s3") for t in answer.evidence_turn_ids)
    report = system.forget("alice", "demo-s3")
    assert report.sessions == 1 and report.turns == 4 and report.notes >= 2 and report.answers == 1

    store = demo_store
    assert store.transcripts.get_session("demo-s3") is None
    assert store.transcripts.search("alice", "QA blocker", k=5) == []
    assert store.notes.get(mixed.id) is None  # cited a forgotten turn, so it goes even though it also cites s1
    remaining = store.notes.for_user("alice", status=None)
    assert remaining and not any(t.startswith("demo-s3") for n in remaining for t in n.source_turn_ids)
    assert not any("March 15" in n.text for n in remaining)
    assert not any(t.startswith("demo-s3") for r in store.graph.relations_for_user("alice", status=None) for t in r.source_turn_ids)
    assert store.answers.get(answer.id) is None
    core = store.core.get("alice")
    assert core is None or not set(core.source_note_ids) - {n.id for n in remaining}
    # the surviving session the mixed note cited is queued for re-extraction
    assert "demo-s1" in [s.id for s in store.runs.unprocessed_sessions("alice", "light")]
    # vectors for the forgotten turns are gone, and search no longer returns them
    assert not any(i.startswith("demo-s3") for i in store.vectors.indexed("alice", "turn", system.index.model))
    hits = system.index.search("alice", "turn", system.index.embed_query("QA found a blocker"), k=10)
    assert not any(i.startswith("demo-s3") for i, _ in hits)


def test_dry_run_changes_nothing(demo_store):
    system, _, _ = built(demo_store)
    before = counts(demo_store)
    report = system.forget("alice", "demo-s3", dry_run=True)
    assert report.dry_run and report.turns == 4
    assert counts(demo_store) == before


def test_forget_user_leaves_other_users_alone(demo_store):
    ingest_sessions(demo_store, [SessionInput.model_validate({
        "session_id": "b1", "user_id": "bob",
        "turns": [{"role": "user", "content": "Hi! I just adopted a beagle puppy. His name is Biscuit."}]})])  # same text as alice's
    system = MemorySystem(OFFLINE, store=demo_store)
    for user in ("alice", "bob"):
        system.dream(user)
        system.sync_index(user)
    system.ask("alice", "What is my dog called?")
    report = system.forget("alice")
    assert counts(demo_store) == {"sessions": 0, "turns": 0, "notes": 0, "pages": 0, "answers": 0}
    assert demo_store.graph.relations_for_user("alice", status=None) == [] and demo_store.core.get("alice") is None
    assert report.vectors > 0
    assert counts(demo_store, "bob")["turns"] == 1 and demo_store.notes.for_user("bob")
    # bob's identical turn still has its vector: shared cache entries are kept while referenced
    hits = system.index.search("bob", "turn", system.index.embed_query("beagle puppy Biscuit"), k=3)
    assert hits and hits[0][0] == "b1:t0"


def test_cli_forget_is_a_dry_run_unless_confirmed(tmp_path, capsys):
    from agent_memory.cli import main

    from conftest import EXAMPLE

    common = ["--db", str(tmp_path / "f.db"), "--llm", "offline"]
    main([*common, "ingest", str(EXAMPLE)])
    capsys.readouterr()
    assert main([*common, "forget", "--user", "alice", "--session", "demo-s2"]) == 0
    assert "dry run" in capsys.readouterr().err
    assert main([*common, "stats", "--user", "alice"]) == 0 and '"sessions": 3' in capsys.readouterr().out
    assert main([*common, "forget", "--user", "alice", "--session", "demo-s2", "--yes"]) == 0
    capsys.readouterr()
    assert main([*common, "stats", "--user", "alice"]) == 0 and '"sessions": 2' in capsys.readouterr().out
    assert main([*common, "forget", "--user", "bob", "--session", "demo-s1", "--yes"]) == 1  # not bob's session


def test_answers_that_only_saw_a_forgotten_turn_are_kept_and_scrubbed(demo_store):
    """An answer is deleted when it stated something from the forgotten session. One that only
    had it among its evidence, or in its trace's candidate lists, is kept with those ids removed."""
    used = demo_store.answers.save({"user_id": "alice", "question": "q1", "answer": "a", "evidence_turn_ids": ["demo-s2:t0"],
                                    "claims": [{"text": "a", "turn_ids": ["demo-s2:t0"]}]})
    mentioned = demo_store.answers.save({
        "user_id": "alice", "question": "q2", "answer": "b", "evidence_turn_ids": ["demo-s2:t1", "demo-s3:t0"], "claims": [],
        "pipeline": [{"step": "signals", "title": "Search signals", "at_ms": 1.0, "data": {"rankings": {"turn": [{"signal": "bm25", "ids": ["demo-s2:t0"]}]}}},
                     {"step": "context", "title": "Prompt assembly", "at_ms": 2.0, "data": {"text": "[N1] -> demo-s2:t01, demo-s3:t0"}},
                     {"step": "answer", "title": "Answer", "at_ms": 3.0, "data": {"answer": "b"}}]})
    report = demo_store.forgetting.forget_session("demo-s2")
    assert demo_store.answers.get(used) is None and report.answers == 1
    kept = demo_store.answers.get(mentioned)
    assert kept is not None and report.answer_traces_redacted == 1
    assert kept["evidence_turn_ids"] == ["demo-s3:t0"]
    assert kept["pipeline"][0]["data"] == {"redacted": "mentioned forgotten content"}
    assert kept["pipeline"][1]["data"]["text"].startswith("[N1]")  # demo-s2:t01 is a different turn id
    assert kept["pipeline"][2]["data"] == {"answer": "b"}
