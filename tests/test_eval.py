"""The LongMemEval pipeline: data handling, the official judge prompts, statistics,
and a full offline run (stub model and judge) on a tiny dataset in the official format."""

import json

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
    assert "answering: 0 of 4" in again[0] and any("grading: 0 answers" in line for line in again)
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
