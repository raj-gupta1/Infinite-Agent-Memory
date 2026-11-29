"""The LongMemEval pipeline: data handling, the official judge prompts, statistics,
and a full offline run (stub model and judge) on a tiny dataset in the official format."""

import json
from pathlib import Path

import pytest

from agent_memory.eval import EvalConfig, load_questions, sample_questions
from agent_memory.eval import dataset as ds
from agent_memory.eval.grader import TEMPLATES, is_correct, judge_prompt
from agent_memory.eval.report import build_report
from agent_memory.eval.run import plan, run
from agent_memory.eval.stats import bootstrap_diff, mcnemar


def raw_question(qid, qtype, question, answer, sessions, answer_sessions, date="2023/05/30 (Tue) 23:40"):
    return {"question_id": qid, "question_type": qtype, "question": question, "answer": answer, "question_date": date,
            "haystack_session_ids": [s[0] for s in sessions], "haystack_dates": [s[1] for s in sessions],
            "haystack_sessions": [s[2] for s in sessions], "answer_session_ids": answer_sessions}


def tiny_dataset() -> list[dict]:
    pet = [{"role": "user", "content": "I just adopted a beagle puppy named Biscuit!", "has_answer": True},
           {"role": "assistant", "content": "Congratulations on Biscuit!"}]
    filler = [{"role": "user", "content": "Can you suggest a pasta recipe for dinner tonight?"},
              {"role": "assistant", "content": ""},  # empty turns are dropped
              {"role": "assistant", "content": "Try aglio e olio: garlic, olive oil, chilli."}]
    move = [{"role": "user", "content": "We moved the Atlas launch to March 15.", "has_answer": True},
            {"role": "assistant", "content": "Noted: Atlas launches March 15."}]
    return [
        raw_question("q1", "single-session-user", "What is my dog's name?", "Biscuit",
                     [("s_pet", "2023/05/01 (Mon) 10:00", pet), ("s_food", "2023/05/02 (Tue) 18:30", filler)], ["s_pet"]),
        raw_question("q2", "knowledge-update", "When is the Atlas launch?", "March 15",
                     [("s_food", "2023/05/02 (Tue) 18:30", filler), ("s_move", "2023/05/10 (Wed) 09:00", move)], ["s_move"]),
        raw_question("q3_abs", "single-session-user", "What is my cat's name?", "You never mentioned a cat.",
                     [("s_pet", "2023/05/01 (Mon) 10:00", pet)], []),
        raw_question("q4", "temporal-reasoning", "How many days before the launch move did I adopt my dog?", 9,
                     [("s_pet", "2023/05/01 (Mon) 10:00", pet), ("s_move", "2023/05/10 (Wed) 09:00", move)], ["s_pet", "s_move"]),
    ]


@pytest.fixture
def dataset_file(tmp_path, monkeypatch):
    path = tmp_path / "data" / "tiny.json"
    path.parent.mkdir()
    path.write_text(json.dumps(tiny_dataset()))
    monkeypatch.setitem(ds.FILES, "tiny", ("tiny.json", ds.sha256(path), path.stat().st_size))
    return path


def test_conversion_keeps_ids_dates_and_evidence(dataset_file):
    qs = {q.question_id: q for q in load_questions(dataset_file)}
    q1 = qs["q1"]
    assert q1.question_date == "2023-05-30T23:40:00" and q1.sessions[0].started_at == "2023-05-01T10:00:00"
    assert q1.sessions[0].user_id == "q1" and q1.evidence_turn_ids == ["s_pet:t0"]
    assert [t.content for t in q1.sessions[1].turns][1].startswith("Try aglio")  # the empty turn is gone
    assert qs["q4"].answer == "9" and qs["q3_abs"].abstention and qs["q3_abs"].stratum == "abstention"


def test_stratified_sample_is_seeded_and_covers_every_stratum(dataset_file):
    qs = load_questions(dataset_file)
    doubled = qs + [q.model_copy() if hasattr(q, "model_copy") else __import__("copy").copy(q) for q in qs]
    for i, q in enumerate(doubled[len(qs):]):
        q.question_id = f"{q.question_id}-copy{i}"
    a, b = sample_questions(doubled, 4, seed=1), sample_questions(doubled, 4, seed=1)
    assert [q.question_id for q in a] == [q.question_id for q in b] and len(a) == 4
    assert {q.stratum for q in a} == {"single-session-user", "knowledge-update", "abstention", "temporal-reasoning"}
    assert sample_questions(qs, None, seed=1) == qs
    with pytest.raises(ValueError):
        sample_questions(doubled, 3, seed=1)  # fewer than the number of strata


def test_download_refuses_a_file_with_the_wrong_hash(tmp_path, monkeypatch):
    (tmp_path / "x.json").write_text("[]")
    monkeypatch.setitem(ds.FILES, "x", ("x.json", "0" * 64, 2))
    with pytest.raises(ValueError, match="SHA-256"):
        ds.download("x", tmp_path)


def test_judge_prompts_are_the_official_ones():
    p = judge_prompt("temporal-reasoning", "Q?", "18", "19 days", abstention=False)
    assert "do not penalize off-by-one errors for the number of days" in p
    assert p.endswith("Question: Q?\n\nCorrect Answer: 18\n\nModel Response: 19 days\n\nIs the model response correct? Answer yes or no only.")
    assert "Rubric: R" in judge_prompt("single-session-preference", "Q", "R", "A", abstention=False)
    assert "previous information along with an updated answer" in TEMPLATES["knowledge-update"]
    assert judge_prompt("multi-session", "Q", "E", "A", abstention=True).startswith("I will give you an unanswerable question")
    assert is_correct("Yes.") and not is_correct("No") and is_correct("yes, because")  # the official parse


def test_paired_statistics():
    assert mcnemar([True] * 10, [False] * 10) == {"only_a": 10, "only_b": 0, "p": 0.002}
    assert mcnemar([True, False], [True, False])["p"] == 1.0
    ci = bootstrap_diff([True] * 8 + [False] * 2, [True] * 4 + [False] * 6, resamples=2000)
    assert ci["diff"] == 0.4 and 0 < ci["low"] <= 0.4 <= ci["high"]


def test_offline_run_answers_grades_reports_and_resumes(dataset_file, tmp_path):
    config = EvalConfig.load(None, name="t", dataset="tiny", data_dir=dataset_file.parent, out_dir=tmp_path / "runs",
                             n=0, llm="offline", concurrency=2,
                             systems=["no-memory", "full-context", "rag-turns", "ours", "ours-no-dreaming"])
    assert plan(config)["questions"] == 4
    lines = []
    results = run(config, progress=lines.append)
    ours = results["systems"]["ours"]
    assert ours["graded"] == 4 and ours["errors"] == 0
    assert ours["by_type"]["abstention"]["accuracy"] == 1.0  # the stub abstains on the unknown cat
    assert ours["citations"]["session_precision"] == 1.0 and 0 < ours["retrieval_session_recall"] <= 1
    assert results["systems"]["no-memory"]["citations"] is None
    assert set(results["memory_builds"]) == {"raw", "dreamed"} and results["memory_builds"]["dreamed"]["notes_mean"] > 0
    assert set(results["comparisons"]) == {"no-memory", "full-context", "rag-turns", "ours-no-dreaming"}
    report = (config.run_dir / "report.md").read_text()
    assert "Offline smoke run" in report and "| ours |" in report
    # resume: nothing is answered or graded twice, and the report rebuilds from the files alone
    again = []
    run(config, progress=again.append)
    assert again[0].startswith("resumed run t") and "answering: 0 of 4" in again[1]
    assert any("grading: 0 answers" in line for line in again)
    # the run keeps its own log next to its results, appended on resume
    log = (config.run_dir / "run.log").read_text()
    assert log.count(" started run t") == 1 and log.count(" resumed run t") == 1 and log.count(" finished: ") == 2
    assert "results.json" in log.splitlines()[-1]
    assert build_report(config.run_dir)["systems"]["ours"]["accuracy"] == ours["accuracy"]
    # another run on the same data and model (e.g. the ablations) reuses the memory builds
    ablations = EvalConfig.load(None, **{**config.as_dict(), "name": "t-ablations", "systems": ["ours", "ours-bm25"]})
    assert ablations.memory_dir == config.memory_dir and plan(ablations)["dreamed_builds_pending"] == 0


def test_results_are_served_to_the_console(dataset_file, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from agent_memory.api import create_app
    from agent_memory.api.runtime import Runtime
    from test_api import settings

    config = EvalConfig.load(None, name="served", dataset="tiny", data_dir=dataset_file.parent, out_dir=tmp_path / "runs",
                             n=0, llm="offline", systems=["no-memory", "ours"])
    run(config, progress=lambda _: None)
    monkeypatch.setenv("AGENT_MEMORY_RUNS_DIR", str(tmp_path / "runs"))
    with TestClient(create_app(runtime=Runtime(settings(tmp_path)))) as c:
        runs = c.get("/v1/eval/runs").json()
        assert [r["name"] for r in runs] == ["served"] and set(runs[0]["systems"]) == {"no-memory", "ours"}
        assert c.get("/v1/eval/runs/served").json()["questions"] == 4
        assert c.get("/v1/eval/runs/nope").status_code == 404


def test_a_different_sample_needs_a_new_run_name(dataset_file, tmp_path):
    kw = dict(name="t", dataset="tiny", data_dir=dataset_file.parent, out_dir=tmp_path / "runs", llm="offline",
              systems=["no-memory"])
    run(EvalConfig.load(None, n=0, **kw), progress=lambda _: None)
    with pytest.raises(ValueError, match="new `name`"):
        run(EvalConfig.load(None, n=0, model="another-model", **kw), progress=lambda _: None)


def test_config_rejects_unknown_systems_and_settings(tmp_path):
    with pytest.raises(ValueError, match="unknown systems"):
        EvalConfig.load(None, systems=["magic"])
    bad = tmp_path / "bad.toml"
    bad.write_text('nme = "typo"\n')
    with pytest.raises(ValueError, match="unknown eval settings"):
        EvalConfig.load(bad)


# ---------------------------------------------------------------------------- LoCoMo and Mem0

def tiny_locomo() -> list[dict]:
    s1 = [{"speaker": "Asha", "dia_id": "D1:1", "text": "I adopted a beagle called Biscuit last week!"},
          {"speaker": "Ravi", "dia_id": "D1:2", "text": "That's lovely. I started learning the violin.", "blip_caption": "a violin on a chair"}]
    s2 = [{"speaker": "Asha", "dia_id": "D2:1", "text": "Biscuit learned to sit today."},
          {"speaker": "Ravi", "dia_id": "D2:2", "text": "I moved to Pune for a new job."}]
    return [{"sample_id": "conv-x", "conversation": {
        "speaker_a": "Asha", "speaker_b": "Ravi", "session_1_date_time": "1:56 pm on 8 May, 2023", "session_1": s1,
        "session_2_date_time": "10:04 am on 20 June, 2023", "session_2": s2},
        "qa": [{"question": "What is the name of Asha's dog?", "answer": "Biscuit", "evidence": ["D1:1"], "category": 4},
               {"question": "Where did Ravi move?", "answer": "Pune", "evidence": ["D2:2"], "category": 4},
               {"question": "What instrument does Ravi learn, and what did Biscuit learn?", "answer": "violin; sit",
                "evidence": ["D1:2; D2:1"], "category": 1},
               {"question": "What is Ravi's cat called?", "evidence": ["D1:2"], "category": 5, "adversarial_answer": "Biscuit"}],
        "event_summary": {}, "observation": {}, "session_summary": {}}]


@pytest.fixture
def locomo_file(tmp_path, monkeypatch):
    path = tmp_path / "data" / "tinylocomo.json"
    path.parent.mkdir()
    path.write_text(json.dumps(tiny_locomo()))
    monkeypatch.setitem(ds.FILES, "tinylocomo", ("tinylocomo.json", ds.sha256(path), path.stat().st_size))
    return path


def test_locomo_conversion(locomo_file):
    qs = {q.question_id: q for q in load_questions(locomo_file)}
    q = qs["conv-x-q0"]
    assert q.benchmark == "locomo" and q.memory_key == "conv-x" and q.question_type == "single-hop"
    assert q.evidence_turn_ids == ["conv-x-s1:t0"] and q.answer_session_ids == ["conv-x-s1"]
    assert q.sessions[0].started_at == "2023-05-08T13:56:00" and q.question_date == "2023-06-20T10:04:00"
    assert q.sessions[0].turns[1].content == "Ravi: That's lovely. I started learning the violin. [shares a photo: a violin on a chair]"
    assert qs["conv-x-q2"].evidence_turn_ids == ["conv-x-s1:t1", "conv-x-s2:t0"]  # "D1:2; D2:1" split
    adv = qs["conv-x-q3"]
    assert adv.abstention and adv.stratum == "adversarial" and adv.answer == "" and "Biscuit" in adv.explanation
    assert ds.parse_locomo_date("12:05 am on 1 January, 2024") == "2024-01-01T00:05:00"


def test_token_f1_and_the_locomo_judge():
    from agent_memory.eval.grader import grade_locomo, token_f1
    from agent_memory.llm import OfflineLLM

    assert token_f1("Biscuit", "biscuit.") == 1.0 and token_f1("a beagle named Biscuit", "Biscuit") == 0.5
    assert token_f1("", "Pune") == 0.0
    g = grade_locomo(OfflineLLM(), category=4, question="Q", answer="Pune", response="He moved to Pune.", abstention=False, explanation=None)
    assert g["correct"] and g["f1"] == 0.4 and g["reply"].startswith("CORRECT")
    adv = grade_locomo(OfflineLLM(), category=5, question="Q", answer="", response="I don't know.", abstention=True, explanation="x")
    assert adv["correct"] and adv["f1"] is None


class FakeMem0:
    """Stands in for mem0.Memory: stores each message, searches by shared words."""
    instances: list["FakeMem0"] = []

    def __init__(self, config):
        self.config, self.items = config, []
        Path(config["vector_store"]["config"]["path"]).mkdir(parents=True, exist_ok=True)  # as Mem0's on-disk Qdrant does
        FakeMem0.instances.append(self)

    def add(self, messages, *, user_id, metadata=None, infer=True):
        assert "timestamp" not in (metadata or {}) and infer
        for m in messages[1:]:
            self.items.append({"id": str(len(self.items)), "memory": m["content"], "metadata": metadata, "user_id": user_id,
                               "created_at": "2026-11-29T00:00:00"})

    def get_all(self, *, filters, top_k=100):
        return {"results": [i for i in self.items if i["user_id"] == filters["user_id"]][:top_k]}

    def search(self, query, *, top_k=20, filters=None):
        words = set(query.lower().replace("?", "").split())
        hits = [i for i in self.items if i["user_id"] == filters["user_id"] and words & set(i["memory"].lower().split())]
        return {"results": hits[:top_k]}


def test_locomo_run_builds_once_per_conversation_and_runs_mem0(locomo_file, tmp_path):
    FakeMem0.instances.clear()
    config = EvalConfig.load(None, name="loco", dataset="tinylocomo", data_dir=locomo_file.parent, out_dir=tmp_path / "runs",
                             n=0, llm="offline", concurrency=4, systems=["no-memory", "rag-turns", "ours", "mem0"])
    p = plan(config)
    assert p["benchmark"] == "locomo" and p["questions"] == 4 and p["memories"] == 1
    results = run(config, progress=lambda _: None, mem0_factory=lambda cfg: FakeMem0(cfg))
    assert len(list((config.memory_dir / "dreamed").glob("*.json"))) == 1  # one build for the conversation's 4 questions
    assert len(FakeMem0.instances) == 1 and len(FakeMem0.instances[0].items) == 4
    mem0_cfg = FakeMem0.instances[0].config
    assert mem0_cfg["vector_store"]["provider"] == "qdrant" and mem0_cfg["vector_store"]["config"]["path"].endswith("conv-x/qdrant")
    s = results["systems"]
    assert s["mem0"]["graded"] == 4 and s["mem0"]["errors"] == 0 and s["ours"]["f1"] is not None
    assert "adversarial" in s["ours"]["by_type"] and s["ours"]["citations"]["n"] == 3
    deviations = results["manifest"]["deviations"]
    assert any("Mem0's published method" in d for d in deviations) and any("refuses timestamps" in d for d in deviations)
    assert "| F1 |" in (config.run_dir / "report.md").read_text()


def test_mem0_uses_a_reasoning_flag_for_gpt5_and_claude_without_openai_key(tmp_path, monkeypatch):
    from agent_memory.eval.mem0_system import Mem0System

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    cfg = Mem0System(tmp_path, backend="openai", model="gpt-5.5").config("k")
    assert cfg["llm"]["config"]["is_reasoning_model"] is True and cfg["embedder"]["provider"] == "openai"
    monkeypatch.delenv("OPENAI_API_KEY")
    cfg = Mem0System(tmp_path, backend="anthropic", model="claude-opus-5-5").config("k")
    assert cfg["llm"]["provider"] == "anthropic" and cfg["embedder"]["provider"] == "fastembed"
    assert cfg["vector_store"]["config"]["embedding_model_dims"] == 384


def test_runs_can_be_planned_and_started_from_the_api(dataset_file, tmp_path, monkeypatch):
    import time as _time

    from fastapi.testclient import TestClient

    from agent_memory.api import create_app
    from agent_memory.api.runtime import Runtime
    from test_api import settings

    evals = tmp_path / "evals"
    evals.mkdir()
    (evals / "tiny.toml").write_text(f'# A tiny offline check\nname = "api-run"\ndataset = "tiny"\ndata_dir = "{dataset_file.parent}"\n'
                                     'n = 0\nllm = "offline"\nsystems = ["no-memory", "ours"]\n')
    (evals / "real.toml").write_text(f'name = "real"\ndataset = "tiny"\ndata_dir = "{dataset_file.parent}"\nllm = "openai"\nsystems = ["ours", "mem0"]\n')
    monkeypatch.setenv("AGENT_MEMORY_EVALS_DIR", str(evals))
    monkeypatch.setenv("AGENT_MEMORY_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with TestClient(create_app(runtime=Runtime(settings(tmp_path)))) as c:
        listed = {x["id"]: x for x in c.get("/v1/eval/configs").json()}
        assert listed["tiny"]["description"] == "A tiny offline check" and listed["tiny"]["blockers"] == []
        assert "OPENAI_API_KEY is not set" in listed["real"]["blockers"]
        assert c.post("/v1/eval/plan", json={"config": "tiny"}).json()["questions"] == 4
        refused = c.post("/v1/eval/run", json={"config": "real", "confirm": True})
        assert refused.status_code == 400 and "OPENAI_API_KEY" in refused.json()["detail"]
        assert c.post("/v1/eval/run", json={"config": "../etc"}).status_code == 404
        job = c.post("/v1/eval/run", json={"config": "tiny"}).json()
        for _ in range(200):
            job = c.get(f"/v1/jobs/{job['id']}").json()
            if job["status"] in ("succeeded", "failed"):
                break
            _time.sleep(0.05)
        assert job["status"] == "succeeded", job
        assert any("answering" in line for line in job["progress"]) and job["result"]["run"] == "api-run"
        assert [r["name"] for r in c.get("/v1/eval/runs").json()] == ["api-run"]


def test_locomo_runs_record_the_locomo_commit(tmp_path):
    """Uses the real pinned LoCoMo file when it has been downloaded (agent-memory eval download)."""
    data = Path(__file__).parent.parent / "data" / "locomo"
    if not (data / "locomo10.json").exists():
        pytest.skip("LoCoMo not downloaded")
    config = EvalConfig.load(None, name="loco-rev", dataset="locomo", data_dir=data, out_dir=tmp_path / "runs",
                             n=5, seed=1, llm="offline", systems=["no-memory"])
    manifest = run(config, progress=lambda _: None)["manifest"]["dataset"]
    assert manifest["revision"] == ds.LOCOMO_COMMIT and manifest["source"] == "github.com/snap-research/locomo"
    assert "LoCoMo results" in (config.run_dir / "report.md").read_text()


def test_a_failed_run_says_so_in_its_log(dataset_file, tmp_path):
    config = EvalConfig.load(None, name="f", dataset="tiny", data_dir=dataset_file.parent, out_dir=tmp_path / "runs",
                             n=0, llm="offline", systems=["ours"])

    class Broken:
        usage_log = None

        def structured(self, **kw):
            raise RuntimeError("boom")

    lines = []
    run(config, progress=lines.append, llm=Broken())  # every answer fails: recorded, not fatal
    log = (config.run_dir / "run.log").read_text()
    assert " WARNING answer failed for ours/" in log
    assert "retried on the next run" in log


def test_key_like_strings_never_reach_the_run_folder(dataset_file, tmp_path):
    """Run folders are committed to git: a provider error that echoes a key is redacted before it is saved."""
    config = EvalConfig.load(None, name="k", dataset="tiny", data_dir=dataset_file.parent, out_dir=tmp_path / "runs",
                             n=0, llm="offline", systems=["no-memory"])
    leaked = "sk-proj-" + "*" * 40 + "phoA"

    class Unauthorised:
        usage_log = None

        def structured(self, **kw):
            raise RuntimeError(f"Error code: 401 - Incorrect API key provided: {leaked}.")

    run(config, progress=lambda _: None, llm=Unauthorised())
    saved = "".join(p.read_text() for p in config.run_dir.rglob("*") if p.is_file())
    assert "401" in saved and "sk-[redacted]" in saved
    assert "phoA" not in saved and "sk-proj" not in saved


def test_a_run_saves_its_logs_and_is_only_marked_running_while_it_runs(dataset_file, tmp_path):
    import logging

    from agent_memory.logs import setup_logging

    config = EvalConfig.load(None, name="logged", dataset="tiny", data_dir=dataset_file.parent, out_dir=tmp_path / "runs",
                             n=0, llm="offline", systems=["ours"])
    setup_logging(stderr=False)  # INFO level, as in the CLI and the server
    seen_running = []
    run(config, progress=lambda _: seen_running.append((config.run_dir / ".running").exists()))
    assert all(seen_running) and not (config.run_dir / ".running").exists()
    app_log = (config.run_dir / "app.log").read_text()
    assert "building dreamed memory for" in app_log and "built dreamed memory for" in app_log
    assert "dream run" in app_log and "finished:" in app_log
    logging.getLogger("agent_memory").info("after the run")
    assert "after the run" not in (config.run_dir / "app.log").read_text()  # only the run's own window


def test_live_view_of_a_run_in_progress(dataset_file, tmp_path, monkeypatch):
    import os

    from fastapi.testclient import TestClient

    from agent_memory.api import create_app
    from agent_memory.api.runtime import Runtime
    from test_api import settings

    config = EvalConfig.load(None, name="live", dataset="tiny", data_dir=dataset_file.parent, out_dir=tmp_path / "runs",
                             n=0, llm="offline", systems=["no-memory", "ours"])
    run(config, progress=lambda _: None)
    d = config.run_dir
    # make it look half-done and still going: no results yet, one answer failed, this process holds the marker
    (d / "results.json").unlink()
    qids = json.loads((d / "manifest.json").read_text())["question_ids"]
    with (d / "raw" / "ours.jsonl").open("a") as f:
        f.write(json.dumps({"question_id": qids[0], "system": "ours", "error": "RuntimeError: boom"}) + "\n")
    (d / ".running").write_text(json.dumps({"pid": os.getpid(), "since": "2026-11-29T12:00:00+00:00"}))
    monkeypatch.setenv("AGENT_MEMORY_RUNS_DIR", str(tmp_path / "runs"))
    with TestClient(create_app(runtime=Runtime(settings(tmp_path)))) as c:
        listed = c.get("/v1/eval/runs").json()
        assert listed[0]["name"] == "live" and listed[0]["running"] and not listed[0]["has_results"]
        assert c.get("/v1/eval/runs/live").status_code == 404  # no results yet
        live = c.get("/v1/eval/runs/live/live", params={"lines": 5}).json()
        assert live["running"] and live["questions"] == len(qids)
        ours, none = live["systems"]["ours"], live["systems"]["no-memory"]
        assert ours["failed"] == 1 and ours["answered"] == len(qids) - 1
        assert none["answered"] == len(qids) and none["graded"] == len(qids)
        assert none["accuracy"] == none["correct"] / none["graded"]
        assert 0 < len(live["run_log"]) <= 5 and "finished:" in live["run_log"][-1]
        # a run killed without cleaning up leaves a marker whose process is gone: not running
        (d / ".running").write_text(json.dumps({"pid": 2**22 + 12345, "since": "x"}))
        assert not c.get("/v1/eval/runs/live/live").json()["running"]
        assert c.get("/v1/eval/runs/..%2Fx/live").status_code == 404


def test_partial_runs_get_their_own_name_and_exact_questions(dataset_file, tmp_path):
    base = EvalConfig.load(None, name="locomo-200", dataset="tiny", data_dir=dataset_file.parent, out_dir=tmp_path / "runs",
                           n=200, llm="offline", systems=["no-memory"])
    assert base.partial() is base and base.partial(n=200) is base  # nothing changed: same run
    assert base.partial(n=10).name == "locomo-n10" and base.partial(n=10).n == 10
    assert base.partial(n=0).name == "locomo-nall" and base.partial(n=0).n is None
    assert base.partial(n=3, types=["temporal"]).name == "locomo-temporal-n3"
    assert base.partial(n=10, name="mine").name == "mine" and base.partial(name="mine").name == "mine"
    picked = base.partial(question_ids=["q2", "q1"])
    assert picked.name.startswith("locomo-q") and picked.memory_dir == base.memory_dir  # memory builds are shared
    from agent_memory.eval.run import prepare

    every = [q.question_id for q in load_questions(dataset_file)]
    chosen, _ = prepare(base.partial(question_ids=[every[1], every[0], every[1]]))
    assert [q.question_id for q in chosen] == [every[1], every[0]]  # in the order given, once each
    with pytest.raises(ValueError, match="unknown question ids"):
        prepare(base.partial(question_ids=["nope"]))
    # only some memories (LoCoMo conversations): here one memory per question
    keys = [q.memory_key for q in load_questions(dataset_file)][:2]
    some = base.partial(conversations=keys)
    assert some.name == "-".join(["locomo", *keys, "n200"])
    assert sorted(q.memory_key for q in prepare(some)[0]) == sorted(keys)
    with pytest.raises(ValueError, match="unknown conversations"):
        prepare(base.partial(conversations=["conv-999"]))


def test_plan_estimates_memory_builds_from_measured_builds(dataset_file, tmp_path):
    from agent_memory.eval.run import BUILD_INPUT_PER_HISTORY_TOKEN

    config = EvalConfig.load(None, name="p", dataset="tiny", data_dir=dataset_file.parent, out_dir=tmp_path / "runs",
                             n=0, llm="offline", systems=["ours"])
    history = sum(q.haystack_tokens() for q in {q.memory_key: q for q in load_questions(dataset_file)}.values())
    assert plan(config)["estimated_input_tokens"]["memory build (dreamed, once per memory)"] == history * BUILD_INPUT_PER_HISTORY_TOKEN
    assert plan(config)["run_name"] == "p"


def test_cli_runs_a_few_questions_by_id(dataset_file, tmp_path):
    from agent_memory.cli import main

    every = [q.question_id for q in load_questions(dataset_file)]
    config = tmp_path / "e.toml"
    config.write_text(f'name = "tiny-all"\ndataset = "tiny"\ndata_dir = "{dataset_file.parent}"\nout_dir = "{tmp_path / "runs"}"\n'
                      'llm = "offline"\nsystems = ["no-memory"]\n')
    assert main(["--llm", "offline", "eval", "run", "--config", str(config), "--questions", every[0]]) == 0
    runs = [p.parent.name for p in (tmp_path / "runs").glob("*/results.json")]
    assert len(runs) == 1 and runs[0].startswith("tiny-all-q")
    assert json.loads((tmp_path / "runs" / runs[0] / "results.json").read_text())["questions"] == 1


def test_a_build_summary_without_its_database_is_rebuilt(dataset_file, tmp_path):
    """Build summaries (.json) can be committed while databases (.db) are not: a fresh clone must rebuild."""
    config = EvalConfig.load(None, name="b", dataset="tiny", data_dir=dataset_file.parent, out_dir=tmp_path / "runs",
                             n=0, llm="offline", systems=["ours"])
    run(config, progress=lambda _: None)
    assert plan(config)["dreamed_builds_pending"] == 0
    for db in (config.memory_dir / "dreamed").glob("*.db"):
        db.unlink()  # what a clone has: the summaries, no databases
    assert plan(config)["dreamed_builds_pending"] > 0
    fresh = EvalConfig.load(None, **{**config.as_dict(), "name": "b2"})
    run(fresh, progress=lambda _: None)
    assert all(p.with_suffix(".db").exists() for p in (config.memory_dir / "dreamed").glob("*.json"))


def test_the_app_log_redacts_key_like_strings(tmp_path, monkeypatch):
    import logging

    from agent_memory.logs import setup_logging

    monkeypatch.setenv("AGENT_MEMORY_LOG_DIR", str(tmp_path / "logs"))
    path = setup_logging(stderr=False)
    logging.getLogger("agent_memory.test").warning("401 Incorrect API key provided: sk-proj-%sphoA", "*" * 30)
    for h in logging.getLogger("agent_memory").handlers:
        h.flush()
    text = path.read_text()
    assert "sk-[redacted]" in text and "phoA" not in text
    monkeypatch.setenv("AGENT_MEMORY_LOG_DIR", "none")
    setup_logging(stderr=False)


def test_an_offline_rehearsal_cannot_write_into_a_real_runs_folder(dataset_file, tmp_path):
    config = EvalConfig.load(None, name="same", dataset="tiny", data_dir=dataset_file.parent, out_dir=tmp_path / "runs",
                             n=0, llm="offline", systems=["no-memory"])
    run(config, progress=lambda _: None)
    manifest = config.run_dir / "manifest.json"
    data = json.loads(manifest.read_text())
    data["config"]["llm"] = "openai"  # the folder holds a real run with the same questions and model
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="another backend"):
        run(config, progress=lambda _: None)


def test_cli_finds_configs_by_name_and_refuses_unknown_ones(tmp_path, monkeypatch, capsys):
    from agent_memory.cli import DEFAULT_EVAL_CONFIG, main, resolve_eval_config

    root = Path(__file__).parent.parent
    monkeypatch.chdir(root)
    assert resolve_eval_config("locomo-5") == Path("evals/locomo-5.toml")
    assert resolve_eval_config("evals/locomo-5.toml") == Path("evals/locomo-5.toml")
    assert EvalConfig.load(resolve_eval_config("locomo-5")).n == 5
    # a typo is an error, never a silent fallback to the default (expensive) run
    assert main(["eval", "plan", "--config", "locomo-typo"]) == 2
    assert "no eval config 'locomo-typo'" in capsys.readouterr().err
    monkeypatch.chdir(tmp_path)  # outside the project folder only the default may be missing
    assert resolve_eval_config(DEFAULT_EVAL_CONFIG) is None


def test_locomo_5_is_five_questions_one_per_type_from_one_conversation():
    root = Path(__file__).parent.parent
    config = EvalConfig.load(root / "evals" / "locomo-5.toml")
    assert config.n == 5 and config.conversations == ["conv-26"] and "mem0" not in config.systems
    assert config.llm == "openai" and config.name == "locomo-5"
