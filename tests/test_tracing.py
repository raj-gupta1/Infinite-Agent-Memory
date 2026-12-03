"""The pipeline trace: recorded with every answer, streamed live over SSE."""

import json

from fastapi.testclient import TestClient

from agent_memory.api import create_app
from agent_memory.api.runtime import Runtime
from agent_memory.tracing import NULL, Trace

from test_api import load_example, settings


def read_sse(response) -> list[tuple[str, dict]]:
    events, name = [], None
    for line in response.iter_lines():
        if line.startswith("event: "):
            name = line[7:]
        elif line.startswith("data: "):
            events.append((name, json.loads(line[6:])))
    return events


def test_trace_records_and_sinks_and_survives_a_broken_listener():
    seen = []
    t = Trace(sink=seen.append)
    with t.span("model", "Answer model", route="answer") as out:
        out["tokens"] = 5
    t.emit("answer", "Answer", text="hi")
    assert [e["step"] for e in t.events] == ["model", "answer"] and seen == t.events
    assert t.events[0]["data"]["tokens"] == 5 and "duration_ms" in t.events[0]["data"]

    def broken(event):
        raise RuntimeError("listener went away")

    t2 = Trace(sink=broken)
    t2.emit("a", "A")
    t2.emit("b", "B")  # the pipeline keeps going and keeps recording
    assert len(t2.events) == 2 and t2.sink is None
    NULL.emit("x", "X")
    assert NULL.events == []


def test_every_answer_stores_its_pipeline(tmp_path):
    with TestClient(create_app(runtime=Runtime(settings(tmp_path)))) as c:
        load_example(c)
        c.post("/v1/users/alice/dream", json={"mode": "deep"})
        asked = c.post("/v1/users/alice/ask", json={"question": "When is the Atlas launch now?"}).json()
        trace = c.get(f"/v1/users/alice/answers/{asked['id']}").json()
        steps = [e["step"] for e in trace["pipeline"]]
        assert steps[:2] == ["message", "signals"]
        for step in ("fusion", "context", "model", "check", "ground", "answer"):
            assert step in steps
        signals = next(e for e in trace["pipeline"] if e["step"] == "signals")["data"]["rankings"]
        assert {r["signal"] for r in signals["note"]} >= {"bm25", "graph", "vector"}
        context = next(e for e in trace["pipeline"] if e["step"] == "context")["data"]
        assert [b["name"] for b in context["blocks"]] == ["instructions", "injected", "session", "message"]
        listed = c.get("/v1/users/alice/answers").json()
        assert listed["total"] == 1 and listed["items"][0]["has_pipeline"]


def test_message_stream_shows_each_step_live_then_the_result(tmp_path):
    with TestClient(create_app(runtime=Runtime(settings(tmp_path)))) as c:
        c.post("/v1/users/sam/sessions", json={"session_id": "s1"})
        c.post("/v1/users/sam/sessions/s1/messages", json={"content": "My daughter Priya starts kindergarten in September."})
        with c.stream("POST", "/v1/users/sam/sessions/s1/messages/stream",
                      json={"content": "When does Priya start kindergarten?"}) as r:
            assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
            events = read_sse(r)
        names = [n for n, _ in events]
        assert names[-1] == "done" and set(names[:-1]) == {"step"}
        steps = [d["step"] for n, d in events if n == "step"]
        assert steps[0] == "logged" and steps[-2:] == ["logged", "saver"]  # then the memory saver decides
        for step in ("message", "session", "signals", "fusion", "context", "model", "check", "ground", "answer"):
            assert step in steps
        done = events[-1][1]
        assert done["user_turn_id"] == "s1:t2" and done["reply_turn_id"] == "s1:t3"
        assert "s1:t0" in {t for claim in done["answer"]["claims"] for t in claim["turn_ids"]}
        # the stream logged the turns like the plain call does
        assert len(c.get("/v1/users/sam/sessions/s1").json()["transcript"]) == 4
        # ownership is checked before streaming starts
        assert c.post("/v1/users/eve/sessions/s1/messages/stream", json={"content": "hi"}).status_code == 404


def test_dream_stream_shows_extraction_and_each_deep_step(tmp_path):
    with TestClient(create_app(runtime=Runtime(settings(tmp_path)))) as c:
        load_example(c)
        with c.stream("POST", "/v1/users/alice/dream/stream", json={"mode": "deep"}) as r:
            events = read_sse(r)
        steps = [d["step"] for n, d in events if n == "step"]
        assert steps.count("extract") == 3
        for step in ("light", "light_done", "deep", "verify", "pages", "skills", "core", "deep_done", "index"):
            assert step in steps
        extract = next(d for n, d in events if n == "step" and d["step"] == "extract")["data"]
        assert extract["proposed"] and "added" in extract["applied"]
        core = next(d for n, d in events if n == "step" and d["step"] == "core")["data"]
        assert core["version"] == 1 and core["body"]
        assert events[-1][0] == "done" and [run["kind"] for run in events[-1][1]["runs"]] == ["light", "deep"]
        history = c.get("/v1/users/alice/dream/runs").json()
        assert [run["kind"] for run in history["runs"]] == ["deep", "light"] and history["policy"] == "adaptive"
        assert "debt" in history["signals"]


def test_auto_dream_stream_traces_the_scheduler(tmp_path):
    with TestClient(create_app(runtime=Runtime(settings(tmp_path)))) as c:
        load_example(c)
        with c.stream("POST", "/v1/users/alice/sessions/demo-s3/end/stream", json={"dream": "auto"}) as r:
            events = read_sse(r)
        schedule = [d for n, d in events if n == "step" and d["step"] == "schedule"]
        assert schedule and "debt" in schedule[0]["data"]["signals"]
        assert events[-1][0] == "done" and events[-1][1]["decision"]["light"] is True


def test_stream_errors_arrive_as_an_error_event(tmp_path):
    from agent_memory.llm import LLMError

    class Failing:
        from agent_memory.llm.base import UsageLog
        usage_log = UsageLog()

        def structured(self, **kw):
            raise LLMError("upstream timed out")

    with TestClient(create_app(runtime=Runtime(settings(tmp_path), llm=Failing()))) as c:
        c.post("/v1/users/sam/sessions", json={"session_id": "s1"})
        with c.stream("POST", "/v1/users/sam/sessions/s1/messages/stream", json={"content": "hello there"}) as r:
            events = read_sse(r)
        assert events[-1] == ("error", {"title": "Model call failed", "status": 502, "detail": "upstream timed out"})


def test_users_and_turn_lookup(tmp_path):
    with TestClient(create_app(runtime=Runtime(settings(tmp_path)))) as c:
        load_example(c)
        assert c.get("/v1/users").json() == [{"user_id": "alice", "sessions": 3, "turns": 12, "notes": 0}]
        turns = c.get("/v1/users/alice/turns", params={"ids": "demo-s1:t0,demo-s2:t1"}).json()
        assert [t["id"] for t in turns] == ["demo-s1:t0", "demo-s2:t1"]
        assert c.get("/v1/users/bob/turns", params={"ids": "demo-s1:t0"}).json() == []


def test_web_console_is_served(tmp_path):
    with TestClient(create_app(runtime=Runtime(settings(tmp_path)))) as c:
        home = c.get("/", follow_redirects=False)
        assert home.status_code == 307 and home.headers["location"] == "/ui/"
        page = c.get("/ui/")
        assert page.status_code == 200 and "Agent Memory Console" in page.text
        assert c.get("/ui/app.js").status_code == 200 and c.get("/ui/sample-data.json").json()[0]["user_id"] == "demo"
