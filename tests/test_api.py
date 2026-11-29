import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agent_memory.api import create_app
from agent_memory.api.runtime import Runtime
from agent_memory.config import Settings

from conftest import EXAMPLE

ROOT = Path(__file__).parent.parent


def settings(tmp_path, **kw):
    return Settings(llm="offline", db_path=tmp_path / "api.db", skills_dir=ROOT / "skills", **kw)


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(runtime=Runtime(settings(tmp_path)))) as c:
        yield c


def load_example(client):
    sessions = json.loads(EXAMPLE.read_text())
    return client.post("/v1/ingest", json={"sessions": sessions})


def test_health_ready_and_request_id(client):
    assert client.get("/healthz").json()["status"] == "ok"
    ready = client.get("/readyz").json()
    assert ready["status"] == "ready" and ready["llm"] == "offline"
    r = client.get("/healthz", headers={"X-Request-ID": "abc123"})
    assert r.headers["X-Request-ID"] == "abc123" and "X-Process-Time-Ms" in r.headers


def test_ingest_is_idempotent_and_conflicts_are_problems(client):
    first = load_example(client).json()
    assert first["sessions_added"] == 3 and first["turns_added"] == 12
    assert load_example(client).json()["turns_added"] == 0
    changed = json.loads(EXAMPLE.read_text())[:1]
    changed[0]["turns"][0]["content"] = "something else"
    r = client.post("/v1/ingest", json={"sessions": changed})
    assert r.status_code == 409 and r.headers["content-type"].startswith("application/problem+json")
    assert r.json()["title"] == "Conflict" and r.json()["request_id"]


def test_validation_errors_are_problems(client):
    r = client.post("/v1/ingest", json={"sessions": []})
    assert r.status_code == 422 and r.json()["title"] == "Invalid request"


def test_live_sessions_use_memory_across_sessions_and_restarts(tmp_path):
    s = settings(tmp_path)
    with TestClient(create_app(runtime=Runtime(s))) as c:
        assert c.post("/v1/users/sam/sessions", json={"session_id": "s1"}).status_code == 201
        msg = c.post("/v1/users/sam/sessions/s1/messages", json={"content": "My daughter Priya starts kindergarten in September."})
        assert msg.status_code == 200 and msg.json()["user_turn_id"] == "s1:t0"
        end = c.post("/v1/users/sam/sessions/s1/end", json={"dream": "auto"}).json()
        assert end["decision"]["light"] is True
    # a new app on the same database: a restart
    with TestClient(create_app(runtime=Runtime(s))) as c:
        c.post("/v1/users/sam/sessions", json={"session_id": "s2"})
        reply = c.post("/v1/users/sam/sessions/s2/messages", json={"content": "When does Priya start kindergarten?"}).json()
        cited = {t for claim in reply["answer"]["claims"] for t in claim["turn_ids"]}
        assert "s1:t0" in cited
        trace = c.get(f"/v1/users/sam/answers/{reply['answer']['id']}").json()
        assert any(src["id"] == "s1:t0" for claim in trace["claims"] for src in claim["sources"])
        detail = c.get("/v1/users/sam/sessions/s2").json()
        assert [t["role"] for t in detail["transcript"]] == ["user", "assistant"]
        # ownership: another user cannot read sam's session or answer
        assert c.get("/v1/users/eve/sessions/s2").status_code == 404
        assert c.get(f"/v1/users/eve/answers/{reply['answer']['id']}").status_code == 404
        assert c.post("/v1/users/eve/sessions/s2/messages", json={"content": "hi"}).status_code == 404


def test_memory_inspection_endpoints(client):
    load_example(client)
    assert client.get("/v1/users/alice/core").status_code == 404  # no injected context before dreaming
    done = client.post("/v1/users/alice/dream", json={"mode": "deep"}).json()
    assert [r["kind"] for r in done["runs"]] == ["light", "deep"]
    notes = client.get("/v1/users/alice/notes", params={"status": "all", "limit": 2}).json()
    assert notes["total"] >= 5 and len(notes["items"]) == 2
    note_id = notes["items"][0]["id"]
    detail = client.get(f"/v1/users/alice/notes/{note_id}").json()
    assert detail["sources"] and detail["history"][0]["op"] == "create"
    assert client.get(f"/v1/users/bob/notes/{note_id}").status_code == 404
    assert client.get("/v1/users/alice/graph").json()["relations"]
    assert client.get("/v1/users/alice/pages").json()
    assert client.get("/v1/users/alice/core").json()["version"] == 1
    assert client.get("/v1/users/alice/stats").json()["sessions"] == 3
    asked = client.post("/v1/users/alice/ask", json={"question": "When is the Atlas launch now?"}).json()
    assert asked["claims"] and asked["id"].startswith("A")


def test_background_dreaming_job(client):
    load_example(client)
    queued = client.post("/v1/users/alice/dream", json={"mode": "light", "background": True})
    assert queued.status_code == 202 and queued.json()["status"] in ("queued", "running", "succeeded")
    job_id = queued.json()["id"]
    for _ in range(100):
        job = client.get(f"/v1/jobs/{job_id}").json()
        if job["status"] in ("succeeded", "failed"):
            break
        time.sleep(0.02)
    assert job["status"] == "succeeded" and job["result"]["runs"][0]["sessions"] == 3
    assert client.get("/v1/jobs/nope").status_code == 404


def test_skills_endpoints(tmp_path):
    from agent_memory.app import MemorySystem
    from agent_memory.domain import Note
    from agent_memory.storage import MemoryStore

    s = settings(tmp_path, skill_gate="manual")
    with TestClient(create_app(runtime=Runtime(s))) as c:
        assert {k["name"] for k in c.get("/v1/skills").json()} == {"reasoning-about-time", "changed-facts", "knowing-when-to-abstain"}
        load_example(c)
    with MemoryStore(s.db_path) as store:  # give alice a rule note so dreaming proposes a skill
        store.notes.add(Note(id="x", user_id="alice", entity="user", kind="rule", text="Always answer in metric units.",
                             source_turn_ids=["demo-s1:t2"]))
        MemorySystem(s, store=store).dreamer.deep_pass("alice")
    with TestClient(create_app(runtime=Runtime(s))) as c:
        proposed = [k for k in c.get("/v1/users/alice/skills", params={"all": True}).json() if k["status"] == "proposed"]
        assert proposed
        approved = c.post(f"/v1/users/alice/skills/{proposed[0]['id']}/approve", json={"reason": "looks right"}).json()
        assert approved["status"] == "active" and approved["gate_report"]["reason"] == "looks right"
        assert c.post(f"/v1/users/alice/skills/{proposed[0]['id']}/approve", json={}).status_code == 400
        assert c.get(f"/v1/users/bob/skills/{proposed[0]['id']}").status_code == 404


def test_forget_endpoints_default_to_dry_run(client):
    load_example(client)
    dry = client.delete("/v1/users/alice/sessions/demo-s2").json()
    assert dry["dry_run"] and dry["turns"] == 4
    assert client.get("/v1/users/alice/stats").json()["sessions"] == 3
    real = client.delete("/v1/users/alice/sessions/demo-s2", params={"dry_run": False}).json()
    assert not real["dry_run"] and client.get("/v1/users/alice/stats").json()["sessions"] == 2
    gone = client.delete("/v1/users/alice", params={"dry_run": False}).json()
    assert gone["sessions"] == 2 and client.get("/v1/users/alice/stats").json()["turns"] == 0


def test_api_key(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_MEMORY_API_KEY", "s3cret")
    with TestClient(create_app(runtime=Runtime(settings(tmp_path)))) as c:
        assert c.get("/healthz").status_code == 200  # probes stay open
        r = c.get("/v1/users/alice/stats")
        assert r.status_code == 401 and r.headers["WWW-Authenticate"] == "Bearer"
        assert c.get("/v1/users/alice/stats", headers={"Authorization": "Bearer wrong"}).status_code == 401
        assert c.get("/v1/users/alice/stats", headers={"Authorization": "Bearer s3cret"}).status_code == 200
        assert c.get("/v1/users/alice/stats", headers={"X-API-Key": "s3cret"}).status_code == 200


def test_openapi_docs_are_in_sync(client):
    """docs/openapi.json is generated from the code; regenerate with
    `uv run agent-memory --llm offline openapi > docs/openapi.json`."""
    committed = json.loads((ROOT / "docs" / "openapi.json").read_text())
    assert committed == client.get("/openapi.json").json()


def test_server_start_names_the_folder_it_read_env_from(tmp_path, monkeypatch, caplog):
    """Started from the wrong folder, the server finds no .env; its log must say which folder it looked in."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    with caplog.at_level("WARNING", logger="agent_memory.api"):
        with TestClient(create_app(runtime=Runtime(Settings(llm="openai", db_path=tmp_path / "k.db", skills_dir=ROOT / "skills")))):
            pass
    warning = " ".join(r.getMessage() for r in caplog.records if r.levelname == "WARNING")
    assert "OPENAI_API_KEY not set" in warning and str(tmp_path / ".env") in warning and "not found" in warning
    assert "not the project folder" in warning


def test_readiness_names_missing_keys_without_revealing_any(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with TestClient(create_app(runtime=Runtime(Settings(llm="openai", db_path=tmp_path / "k.db", skills_dir=ROOT / "skills")))) as c:
        assert c.get("/readyz").json()["missing_credentials"] == ["OPENAI_API_KEY"]
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-real")
    with TestClient(create_app(runtime=Runtime(Settings(llm="openai", db_path=tmp_path / "k.db", skills_dir=ROOT / "skills")))) as c:
        body = c.get("/readyz").text
        assert '"missing_credentials":[]' in body and "sk-test" not in body
    with TestClient(create_app(runtime=Runtime(settings(tmp_path)))) as c:
        assert c.get("/readyz").json()["missing_credentials"] == []  # offline needs no key


def test_chats_are_titled_by_their_first_message(client):
    client.post("/v1/users/sam/sessions", json={"session_id": "s1"})
    assert client.get("/v1/users/sam/sessions").json()["items"][0]["title"] is None
    client.post("/v1/users/sam/sessions/s1/messages", json={"content": "Plan   my trip to Lisbon in June, please"})
    item = client.get("/v1/users/sam/sessions").json()["items"][0]
    assert item["title"] == "Plan my trip to Lisbon in June, please" and item["turns"] == 2 and item["last_at"]
    answers = client.get("/v1/users/sam/answers").json()["items"]
    assert answers[0]["turn_id"] == "s1:t0"


def test_compact_on_request_and_context_usage(client):
    client.post("/v1/users/sam/sessions", json={"session_id": "s1"})
    assert client.post("/v1/users/sam/sessions/s1/compact", json={}).json()["compacted"] is False  # nothing yet
    for text in ("My daughter Priya starts kindergarten in September.", "I'm vegetarian.", "We moved to Lisbon in June."):
        client.post("/v1/users/sam/sessions/s1/messages", json={"content": text})
    before = client.get("/v1/users/sam/sessions/s1").json()["context"]
    assert before["verbatim_turns"] == 6 and before["summarised_turns"] == 0 and before["budget_tokens"] == 6000
    done = client.post("/v1/users/sam/sessions/s1/compact", json={"keep_turns": 2}).json()
    assert done["compacted"] and done["compaction"]["summarised_turn_ids"] == ["s1:t0", "s1:t1", "s1:t2", "s1:t3"]
    assert done["context"]["verbatim_turns"] == 2 and done["context"]["summarised_turns"] == 4
    # the next message uses the summary, and compacted turns stay citable
    reply = client.post("/v1/users/sam/sessions/s1/messages", json={"content": "When does Priya start kindergarten?"}).json()
    assert reply["compaction"]["summarised_turns"] == 4
    assert client.post("/v1/users/eve/sessions/s1/compact", json={}).status_code == 404


def test_add_a_note_to_memory_and_extract_it_now(client):
    r = client.post("/v1/users/sam/memory", json={"title": "About me", "text": "I work at a fintech startup in Bengaluru.\n\nMy manager is Rohan and we ship every second Thursday."})
    assert r.status_code == 201
    doc = r.json()
    assert doc["turns_added"] == 2 and doc["title"] == "About me" and doc["session_id"].startswith("doc-")
    listed = client.get("/v1/users/sam/sessions").json()["items"]
    assert listed[0]["kind"] == "document" and listed[0]["title"] == "About me"
    # searchable at once (it is transcript), and dreaming can extract just this session
    client.post("/v1/users/sam/sessions", json={"session_id": "chat"})
    client.post("/v1/users/sam/sessions/chat/messages", json={"content": "Rohan wants the deck tomorrow."})
    done = client.post("/v1/users/sam/dream", json={"mode": "light", "session_ids": [doc["session_id"]]}).json()
    assert done["runs"][0]["sessions"] == 1  # the open chat was left alone
    assert client.get("/v1/users/sam/notes").json()["total"] >= 1


def test_a_chat_that_continues_after_dreaming_is_extracted_again(client):
    client.post("/v1/users/sam/sessions", json={"session_id": "s1"})
    client.post("/v1/users/sam/sessions/s1/messages", json={"content": "My daughter Priya starts kindergarten in September."})
    first = client.post("/v1/users/sam/sessions/s1/end", json={"dream": "light"}).json()
    assert first["runs"][0]["sessions"] == 1
    assert client.post("/v1/users/sam/sessions/s1/end", json={"dream": "light"}).json()["runs"][0]["sessions"] == 0  # nothing new
    client.post("/v1/users/sam/sessions/s1/messages", json={"content": "Also, my son Arjun just started learning the violin."})
    again = client.post("/v1/users/sam/sessions/s1/end", json={"dream": "light"}).json()["runs"][0]
    assert again["sessions"] == 1 and again["added"] >= 1
    texts = [n["text"] for n in client.get("/v1/users/sam/notes").json()["items"]]
    assert sum("Priya" in t for t in texts) == 1  # the first turns were not extracted a second time


def test_activity_shows_answers_memory_changes_and_prompt_versions(client):
    load_example(client)
    client.post("/v1/users/alice/dream", json={"mode": "deep"})
    client.post("/v1/users/alice/sessions", json={"session_id": "live"})
    reply = client.post("/v1/users/alice/sessions/live/messages", json={"content": "When is the Atlas launch now?"}).json()
    items = client.get("/v1/users/alice/activity").json()["items"]
    kinds = [i["type"] for i in items]
    assert kinds[0] == "answer" and "dream" in kinds and "core" in kinds
    answer = items[0]
    assert answer["id"] == reply["answer"]["id"] and answer["core_version"] == 1 and answer["prompt_tokens"]["instructions"] > 0
    light = next(i for i in items if i["type"] == "dream" and i["kind"] == "light")
    assert light["changes"] and {"op", "text", "note_id", "source_turn_ids"} <= set(light["changes"][0])
    core = next(i for i in items if i["type"] == "core")
    assert core["version"] == 1 and core["previous_body"] == "" and core["body"]
    # the exact prompt is in the answer's trace: instructions, injected context, session, message
    prompt = next(e for e in client.get(f"/v1/users/alice/answers/{answer['id']}").json()["pipeline"] if e["step"] == "context")["data"]["prompt"]
    assert set(prompt) == {"instructions", "injected", "session", "message"} and "When is the Atlas launch now?" in prompt["message"]
    assert client.get("/v1/users/bob/activity").json()["items"] == []
