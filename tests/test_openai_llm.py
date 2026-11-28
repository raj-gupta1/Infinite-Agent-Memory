import json
from types import SimpleNamespace as NS

import pytest

from agent_memory.app import MemorySystem
from agent_memory.config import Settings
from agent_memory.dreaming import Dreamer
from agent_memory.llm import OfflineLLM
from agent_memory.llm import LLMError, RefusalError, make_llm
from agent_memory.llm import OpenAILLM

SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"], "additionalProperties": False}
USAGE = NS(prompt_tokens=1200, completion_tokens=50, prompt_tokens_details=NS(cached_tokens=1024, cache_write_tokens=0),
           completion_tokens_details=NS(reasoning_tokens=30))


def reply(content=None, finish="stop", tool_calls=None, refusal=None):
    message = NS(content=content, tool_calls=tool_calls, refusal=refusal, role="assistant")
    return NS(choices=[NS(message=message, finish_reason=finish)], usage=USAGE, model="gpt-5.5")


def tool_call(cid, name, args):
    return NS(id=cid, type="function", function=NS(name=name, arguments=json.dumps(args)))


class FakeOpenAI:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(json.loads(json.dumps(kwargs, default=str)))  # snapshot: messages list is mutated later
        return self.responses.pop(0)


def test_request_layout_and_strict_schema():
    client = FakeOpenAI([reply(json.dumps({"answer": "ok"}))])
    llm = OpenAILLM(Settings(), client=client)
    result = llm.structured(route="answer", instructions="STATIC", injected="CORE", user_content="Q?",
                            history=[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}],
                            schema=SCHEMA, effort="medium")
    assert result.data == {"answer": "ok"}
    call = client.calls[0]
    assert call["model"] == "gpt-5.5"
    # stable prefix first (instructions, injected context), then history, then the volatile message
    assert [(m["role"], m["content"]) for m in call["messages"]] == [
        ("system", "STATIC"), ("system", "CORE"), ("user", "hi"), ("assistant", "hello"), ("user", "Q?")]
    assert call["response_format"]["json_schema"] == {"name": "answer", "schema": SCHEMA, "strict": True}
    assert call["reasoning_effort"] == "medium"
    assert call["prompt_cache_key"].startswith("am-answer-")
    assert "temperature" not in call and "tools" not in call
    usage = llm.usage_log.as_dict()["answer"]
    assert usage["cache_read_input_tokens"] == 1024 and usage["input_tokens"] == 176 and usage["reasoning_tokens"] == 30


def test_cache_key_is_stable_per_prefix():
    client = FakeOpenAI([reply('{"answer": "a"}'), reply('{"answer": "b"}'), reply('{"answer": "c"}')])
    llm = OpenAILLM(Settings(), client=client)
    for question, core in (("Q1", "CORE"), ("Q2", "CORE"), ("Q3", "OTHER CORE")):
        llm.structured(route="answer", instructions="S", injected=core, user_content=question, schema=SCHEMA, effort="low")
    keys = [c["prompt_cache_key"] for c in client.calls]
    assert keys[0] == keys[1] != keys[2]


def test_reasoning_effort_can_be_disabled_and_model_overridden():
    client = FakeOpenAI([reply('{"answer": "ok"}')])
    OpenAILLM(Settings(model="gpt-5.4-mini", reasoning=False), client=client).structured(
        route="r", instructions="S", user_content="Q", schema=SCHEMA, effort="medium")
    assert client.calls[0]["model"] == "gpt-5.4-mini" and "reasoning_effort" not in client.calls[0]


def test_tool_loop_then_forced_answer():
    client = FakeOpenAI([reply(None, finish="tool_calls", tool_calls=[tool_call("c1", "memory_search", {"query": "atlas"})]),
                         reply('{"answer": "Mar 15"}')])
    seen = []
    result = OpenAILLM(Settings(), client=client).structured(
        route="answer", instructions="S", user_content="Q", schema=SCHEMA, effort="medium",
        tools=[{"name": "memory_search", "description": "d", "input_schema": {"type": "object", "properties": {"query": {"type": "string"}},
                                                                             "required": ["query"], "additionalProperties": False}}],
        tool_handler=lambda name, args: seen.append((name, args)) or "found it", max_tool_rounds=1)
    assert result.data == {"answer": "Mar 15"} and seen == [("memory_search", {"query": "atlas"})]
    first, second = client.calls
    assert first["tools"][0]["type"] == "function" and first["tools"][0]["function"]["strict"] is True
    assert second["tool_choice"] == "none"
    assert second["messages"][-2]["tool_calls"][0]["id"] == "c1"
    assert second["messages"][-1] == {"role": "tool", "tool_call_id": "c1", "content": "found it"}
    assert result.tool_calls == [{"name": "memory_search", "input": {"query": "atlas"}}]


def test_refusal_truncation_and_bad_json():
    with pytest.raises(RefusalError):
        OpenAILLM(Settings(), client=FakeOpenAI([reply(None, refusal="I can't help with that.")])).structured(
            route="r", instructions="S", user_content="Q", schema=SCHEMA, effort="low")
    with pytest.raises(LLMError):
        OpenAILLM(Settings(), client=FakeOpenAI([reply('{"answer": "cut', finish="length")])).structured(
            route="r", instructions="S", user_content="Q", schema=SCHEMA, effort="low")
    with pytest.raises(LLMError):
        OpenAILLM(Settings(), client=FakeOpenAI([reply("not json")])).structured(
            route="r", instructions="S", user_content="Q", schema=SCHEMA, effort="low")


def test_make_llm_picks_backend(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    assert type(make_llm(Settings())).__name__ == "OpenAILLM"
    assert type(make_llm(Settings(llm="offline"))).__name__ == "OfflineLLM"
    with pytest.raises(ValueError):
        make_llm(Settings(llm="nope"))


def test_agent_end_to_end_on_openai_backend(demo_store):
    """Full answer path through the OpenAI backend: tool-found evidence is citable."""
    Dreamer(demo_store, OfflineLLM(), Settings(llm="offline")).run("alice")
    client = FakeOpenAI([
        reply(None, finish="tool_calls", tool_calls=[tool_call("c1", "memory_search", {"query": "half marathon training"})]),
        reply(json.dumps({"abstain": False, "segments": [
            {"text": "You are training for a half marathon in May.", "source": "memory", "turn_ids": ["demo-s2:t2"]}]})),
        reply(json.dumps({"segments": [{"index": 0, "about_past": True, "supported": True, "reason": "turn says so"}]})),
    ])
    settings = Settings(max_tool_rounds=1, retrieval="bm25")
    answer = MemorySystem(settings, store=demo_store, llm=OpenAILLM(settings, client=client)).agent.answer("alice", "What sport am I preparing for?")
    assert [c.turn_ids for c in answer.claims] == [["demo-s2:t2"]]
    assert demo_store.answers.get(answer.id)["model"] == "gpt-5.5"
