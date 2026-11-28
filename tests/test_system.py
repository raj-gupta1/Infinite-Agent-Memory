import os

from agent_memory.app import MemorySystem, for_each_user
from agent_memory.config import Settings, load_dotenv
from agent_memory.dreaming import AdaptivePolicy, DreamScheduler, DreamStats, FixedPolicy
from agent_memory.ingestion import SessionInput, ingest_sessions, load_sessions
from agent_memory.llm import OfflineLLM
from agent_memory.storage import MemoryStore

from conftest import EXAMPLE, ScriptedLLM

OFFLINE = Settings(llm="offline")


# ---------------------------------------------------------------------- .env

def test_load_dotenv_rules(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text('# comment\nexport AM_A=1\nAM_B="two words"\nAM_C=3 # trailing\nAM_EMPTY=\nAM_SET=from-file\nnot a line\n')
    monkeypatch.setenv("AM_SET", "from-shell")
    for key in ("AM_A", "AM_B", "AM_C", "AM_EMPTY"):
        monkeypatch.delenv(key, raising=False)
    loaded = load_dotenv(env)
    assert loaded == {"AM_A": "1", "AM_B": "two words", "AM_C": "3"}
    assert os.environ["AM_SET"] == "from-shell"  # the shell wins
    assert "AM_EMPTY" not in os.environ  # an empty value never hides a real one
    assert load_dotenv(tmp_path / "missing.env") == {}


def test_default_model_is_gpt_5_5():
    assert Settings().resolved_model() == "gpt-5.5"
    assert Settings.from_env().resolved_model() == "gpt-5.5"


# ---------------------------------------------------------------------- scheduler

def _sessions(user, n, start=0):
    return [SessionInput.model_validate({
        "session_id": f"{user}-s{i}", "user_id": user, "started_at": f"2026-01-{i + 1:02d}T10:00:00",
        "turns": [{"role": "user", "content": f"Update number {i}: my project Orion milestone {i} is done today."}],
    }) for i in range(start, start + n)]


def test_fixed_policy_runs_deep_every_n_sessions(store):
    system = MemorySystem(Settings(llm="offline", dream_policy="fixed", dream_every_n=3), store=store, llm=OfflineLLM())
    deep_after = []
    for i in range(6):
        ingest_sessions(store, _sessions("u", 1, start=i))
        outcome = system.end_session("u")
        assert outcome.decision.light
        if outcome.decision.deep:
            deep_after.append(i + 1)
    assert deep_after == [3, 6]


def test_adaptive_threshold_learns_and_persists(tmp_path):
    db = tmp_path / "m.db"
    settings = Settings(llm="offline", dream_policy="adaptive", dream_every_n=5, db_path=db)
    # every note is extracted unconfirmed and then found unsupported: memory drifts -> dream sooner
    drifting = ScriptedLLM({
        "extract": lambda kw: {"operations": [{"op": "add", "note_id": "", "entity": "Orion", "kind": "fact",
                                                "text": f"Unrelated claim {i} about Mars.", "event_date": "",
                                                "source_turn_ids": [line.split("]")[0][1:]], "reason": ""}
                                               for i, line in enumerate(l for l in kw["user_content"].splitlines() if l.startswith("[u-s"))]},
        "verify": {"verdict": "unsupported", "corrected_text": "", "event_date": "", "reason": "no"},
        "page": {"title": "", "body": ""}, "core": {"body": ""},
    })
    with MemoryStore(db) as store:
        system = MemorySystem(settings, store=store, llm=drifting)
        thresholds = []
        for i in range(8):
            ingest_sessions(store, _sessions("u", 1, start=i))
            out = system.end_session("u")
            if out.decision.deep:
                thresholds.append(out.threshold_after)
        assert thresholds and thresholds[0] < 5  # shortened after a pass that corrected a lot
        assert thresholds == sorted(thresholds, reverse=True)
        learned = system.scheduler.threshold("u")
    with MemoryStore(db) as store:  # a new process remembers what was learned
        assert DreamScheduler(store, None, settings).threshold("u") == learned


def test_adaptive_policy_bounds_and_no_signal():
    policy = AdaptivePolicy(min_n=2, max_n=20)
    calm = DreamStats(run_id="r", kind="deep", checked=10, verified=10)
    noisy = DreamStats(run_id="r", kind="deep", checked=10, corrected=5)
    tiny = DreamStats(run_id="r", kind="deep", checked=1, corrected=1)
    assert policy.adapt(5, calm) == 6.5
    assert policy.adapt(5, noisy) == 3.5
    assert policy.adapt(5, tiny) == 5  # too few checks to learn from
    assert policy.adapt(19, calm) == 20 and policy.adapt(2.5, noisy) == 2
    assert FixedPolicy().adapt(5, noisy) == 5


# ---------------------------------------------------------------------- speed

def test_parallel_deep_pass_matches_sequential(tmp_path):
    results = []
    for workers in (1, 8):
        with MemoryStore(tmp_path / f"w{workers}.db") as store:
            ingest_sessions(store, load_sessions(EXAMPLE))
            system = MemorySystem(Settings(llm="offline", concurrency=workers), store=store, llm=OfflineLLM())
            system.dream("alice")
            results.append(([n.text for n in store.notes.for_user("alice", status=None)],
                            [(p.entity, p.body) for p in store.pages.for_user("alice")], store.core.get("alice").body))
    assert results[0] == results[1]


def test_for_each_user_runs_users_in_parallel(tmp_path):
    db = tmp_path / "many.db"
    with MemoryStore(db) as store:
        for user in ("a", "b", "c", "d"):
            ingest_sessions(store, _sessions(user, 2))
    settings = Settings(llm="offline", db_path=db, concurrency=4)
    counts = for_each_user(settings, ["a", "b", "c", "d"], lambda system, user: (system.dream(user), system.store.count("notes", user))[1])
    assert counts == [2, 2, 2, 2]
    with MemoryStore(db) as store:
        assert store.count("notes") == 8


def test_read_only_commands_need_no_api_key(tmp_path, capsys, monkeypatch):
    from agent_memory.cli import main

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    db = str(tmp_path / "r.db")
    assert main(["--db", db, "ingest", str(EXAMPLE)]) == 0  # default backend openai, but nothing calls it
    assert main(["--db", db, "notes", "--user", "alice"]) == 0
    assert main(["--db", db, "stats"]) == 0
    capsys.readouterr()
