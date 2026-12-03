"""Call meter: requests and tokens per answer and per memory update (no API calls)."""

import json

from fastapi.testclient import TestClient

from agent_memory.api import create_app
from agent_memory.api.runtime import Runtime
from agent_memory.concurrency import parallel_map
from agent_memory.config import Settings
from agent_memory.llm import OpenAILLM, UsageLog
from agent_memory.meter import CallMeter, metered, record_embedding

from test_api import settings
from test_openai_llm import SCHEMA, SEARCH_TOOL, FakeOpenAI, function_call, reply


def test_tool_rounds_count_as_requests():
    """Two tool rounds plus the final answer: one step, three billed requests."""
    client = FakeOpenAI([reply(calls=[function_call("c1", "memory_search", {"query": "a"})]),
                         reply(calls=[function_call("c2", "memory_search", {"query": "b"})]),
                         reply('{"answer": "ok"}')])
    llm = OpenAILLM(Settings(), client=client)
    with metered() as meter:
        llm.structured(route="answer", instructions="S", user_content="Q", schema=SCHEMA, effort="medium",
                       tools=[SEARCH_TOOL], tool_handler=lambda name, args: "found", max_tool_rounds=2)
    by_route = llm.usage_log.as_dict()["answer"]
    assert by_route["calls"] == 1 and by_route["requests"] == 3
    summary = meter.summary()
    assert summary["requests"] == 3 and summary["steps"] == 1
    # three responses of 1200 prompt tokens (1024 cached) and 50 output tokens each
    assert summary["input_tokens"] == 3600 and summary["cached_input_tokens"] == 3072 and summary["output_tokens"] == 150
    assert summary["calls"][0]["model"] == "gpt-5.5"


def test_nothing_is_recorded_without_an_open_meter():
    log = UsageLog()
    log.add("answer", {"input_tokens": 5})
    with metered() as meter:
        pass
    assert meter.summary()["requests"] == 0 and log.as_dict()["answer"]["requests"] == 1


def test_meters_nest_and_an_open_meter_is_not_counted_twice():
    outer, inner = CallMeter(), CallMeter()
    with metered(outer), metered(inner), metered(outer):
        UsageLog().add("ground", {"input_tokens": 10, "output_tokens": 2})
        record_embedding(requests=1, texts=3, input_tokens=7)
    for m in (outer, inner):
        s = m.summary()
        assert (s["requests"], s["input_tokens"], s["embedding_requests"], s["embedding_tokens"]) == (1, 10, 1, 7)


def test_parallel_steps_are_counted():
    def call(i):
        UsageLog().add("verify", {"input_tokens": i})
        return i

    with metered() as meter:
        assert parallel_map(call, [1, 2, 3, 4], workers=4) == [1, 2, 3, 4]
    assert meter.summary()["requests"] == 4 and meter.summary()["input_tokens"] == 10


def test_chat_reply_and_memory_update_carry_their_meters(tmp_path):
    with TestClient(create_app(runtime=Runtime(settings(tmp_path)))) as c:
        c.post("/v1/users/sam/sessions", json={"session_id": "s1"})
        msg = c.post("/v1/users/sam/sessions/s1/messages", json={"content": "My daughter Priya starts kindergarten in September."}).json()
        meter = msg["answer"]["meter"]
        routes = [step["route"] for step in meter["calls"]]
        assert "answer" in routes and meter["requests"] == len(routes)  # offline: one simulated request per step
        stored = c.get(f"/v1/users/sam/answers/{msg['answer']['id']}").json()
        assert stored["record"]["meter"] == meter  # reopened chats show the same numbers

        end = c.post("/v1/users/sam/sessions/s1/end", json={"dream": "light"}).json()
        assert [s["route"] for s in end["meter"]["calls"]] == ["extract"]
        assert end["runs"][0]["calls"]["requests"] == 1 and end["runs"][0]["summary"]["model_requests"] == 1
        json.dumps(end)  # the run's stats stay serialisable
