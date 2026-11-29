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
USAGE = NS(input_tokens=1200, output_tokens=50, input_tokens_details=NS(cached_tokens=1024),
           output_tokens_details=NS(reasoning_tokens=30))


class Item(NS):
    """A Responses API output item: attributes, and model_dump like the SDK's models."""

    def model_dump(self, exclude_none=False):
        return {k: v for k, v in vars(self).items() if not (exclude_none and v is None)}


def message(text=None, refusal=None):
    part = Item(type="refusal", refusal=refusal) if refusal else Item(type="output_text", text=text)
    return Item(type="message", role="assistant", content=[part])


def reply(text=None, *, calls=(), refusal=None, status="completed", reason=None):
    output = [Item(type="reasoning", id="rs_1", encrypted_content="enc")] if calls else []
    output += list(calls)
    if text is not None or refusal:
        output.append(message(text, refusal))
    return NS(output=output, status=status, incomplete_details=NS(reason=reason) if reason else None,
              usage=USAGE, model="gpt-5.5")


def function_call(cid, name, args):
    return Item(type="function_call", call_id=cid, name=name, arguments=json.dumps(args))


class FakeOpenAI:
    def __init__(self, responses):
        self.responses_queue = list(responses)
        self.calls = []
        self.responses = NS(create=self._create)

    def _create(self, **kwargs):
        self.calls.append(json.loads(json.dumps(kwargs, default=str)))  # snapshot: the input list is mutated later
        return self.responses_queue.pop(0)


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
    assert [(m["role"], m["content"]) for m in call["input"]] == [
        ("system", "STATIC"), ("system", "CORE"), ("user", "hi"), ("assistant", "hello"), ("user", "Q?")]
    assert call["text"]["format"] == {"type": "json_schema", "name": "answer", "schema": SCHEMA, "strict": True}
    assert call["reasoning"] == {"effort": "medium"} and call["include"] == ["reasoning.encrypted_content"]
    assert call["store"] is False  # nothing kept on OpenAI's side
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
    assert client.calls[0]["model"] == "gpt-5.4-mini" and "reasoning" not in client.calls[0]


SEARCH_TOOL = {"name": "memory_search", "description": "d", "input_schema": {
    "type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"], "additionalProperties": False}}


def test_tool_loop_then_forced_answer():
    client = FakeOpenAI([reply(calls=[function_call("c1", "memory_search", {"query": "atlas"})]),
                         reply('{"answer": "Mar 15"}')])
    seen = []
    result = OpenAILLM(Settings(), client=client).structured(
        route="answer", instructions="S", user_content="Q", schema=SCHEMA, effort="medium", tools=[SEARCH_TOOL],
        tool_handler=lambda name, args: seen.append((name, args)) or "found it", max_tool_rounds=1)
    assert result.data == {"answer": "Mar 15"} and seen == [("memory_search", {"query": "atlas"})]
    first, second = client.calls
    assert first["tools"][0] == {"type": "function", "name": "memory_search", "description": "d",
                                 "parameters": SEARCH_TOOL["input_schema"], "strict": True}
    assert second["tool_choice"] == "none"
    # the model's reasoning and its call go back as they were, then the tool's output
    assert [i.get("type") for i in second["input"][-3:]] == ["reasoning", "function_call", "function_call_output"]
    assert second["input"][-3]["encrypted_content"] == "enc"
    assert second["input"][-1] == {"type": "function_call_output", "call_id": "c1", "output": "found it"}
    assert result.tool_calls == [{"name": "memory_search", "input": {"query": "atlas"}}]


def test_tools_and_reasoning_effort_go_in_the_same_request():
    """gpt-5.5 refuses this combination on Chat Completions (400); the Responses API accepts it."""
    client = FakeOpenAI([reply('{"answer": "ok"}')])
    OpenAILLM(Settings(), client=client).structured(
        route="answer", instructions="S", user_content="Q", schema=SCHEMA, effort="medium", tools=[SEARCH_TOOL],
        tool_handler=lambda name, args: "", max_tool_rounds=2)
    call = client.calls[0]
    assert call["reasoning"] == {"effort": "medium"} and call["tools"] and "tool_choice" not in call


def test_refusal_truncation_and_bad_json():
    with pytest.raises(RefusalError):
        OpenAILLM(Settings(), client=FakeOpenAI([reply(refusal="I can't help with that.")])).structured(
            route="r", instructions="S", user_content="Q", schema=SCHEMA, effort="low")
    with pytest.raises(LLMError, match="max_output_tokens"):
        OpenAILLM(Settings(), client=FakeOpenAI([reply('{"answer": "cut', status="incomplete", reason="max_output_tokens")])).structured(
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
        reply(calls=[function_call("c1", "memory_search", {"query": "half marathon training"})]),
        reply(json.dumps({"abstain": False, "segments": [
            {"text": "You are training for a half marathon in May.", "source": "memory", "turn_ids": ["demo-s2:t2"]}]})),
        reply(json.dumps({"segments": [{"index": 0, "about_past": True, "supported": True, "reason": "turn says so"}]})),
    ])
    settings = Settings(max_tool_rounds=1, retrieval="bm25")
    answer = MemorySystem(settings, store=demo_store, llm=OpenAILLM(settings, client=client)).agent.answer("alice", "What sport am I preparing for?")
    assert [c.turn_ids for c in answer.claims] == [["demo-s2:t2"]]
    assert demo_store.answers.get(answer.id)["model"] == "gpt-5.5"
