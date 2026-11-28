import json
from types import SimpleNamespace as NS

import pytest

from agent_memory.config import Settings
from agent_memory.fake_llm import OfflineLLM
from agent_memory.llm import FALLBACK_BETA, AnthropicLLM, LLMError, RefusalError

SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"], "additionalProperties": False}
USAGE = NS(input_tokens=10, output_tokens=5, cache_creation_input_tokens=100, cache_read_input_tokens=900)


def text_response(payload, stop="end_turn"):
    return NS(content=[NS(type="thinking", thinking=""), NS(type="text", text=json.dumps(payload))],
              stop_reason=stop, usage=USAGE, model="claude-opus-5-5")


class FakeClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []
        self.beta = NS(messages=NS(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return self.responses.pop(0)


def test_request_layout_for_caching():
    client = FakeClient([text_response({"answer": "ok"})])
    llm = AnthropicLLM(Settings(), client=client)
    result = llm.structured(route="answer", instructions="STATIC", injected="CORE", user_content="Q?",
                            schema=SCHEMA, effort="medium")
    assert result.data == {"answer": "ok"}
    call = client.calls[0]
    # frozen instructions first, then injected context, both cache breakpoints
    assert [b["text"] for b in call["system"]] == ["STATIC", "CORE"]
    assert all(b["cache_control"] == {"type": "ephemeral"} for b in call["system"])
    # volatile content only in messages; automatic caching for the tail
    assert call["messages"] == [{"role": "user", "content": "Q?"}]
    assert call["cache_control"] == {"type": "ephemeral"}
    assert call["output_config"]["effort"] == "medium"
    assert call["output_config"]["format"]["schema"] == SCHEMA
    assert call["betas"] == [FALLBACK_BETA] and call["fallbacks"] == "default"
    assert "temperature" not in call and "thinking" not in call
    assert llm.usage_log.as_dict()["answer"]["cache_read_input_tokens"] == 900


def test_no_fallback_param_for_haiku():
    client = FakeClient([text_response({"answer": "ok"})])
    AnthropicLLM(Settings(model="claude-haiku-5-5"), client=client).structured(
        route="r", instructions="S", user_content="Q", schema=SCHEMA, effort="low")
    assert "fallbacks" not in client.calls[0] and "betas" not in client.calls[0]


def test_tool_loop_then_forced_answer():
    tool_use = NS(content=[NS(type="tool_use", id="tu1", name="memory_search", input={"query": "atlas"})],
                  stop_reason="tool_use", usage=USAGE, model="claude-opus-5-5")
    client = FakeClient([tool_use, text_response({"answer": "Mar 15"})])
    seen = []

    def handler(name, args):
        seen.append((name, args))
        return "result text"

    result = AnthropicLLM(Settings(), client=client).structured(
        route="answer", instructions="S", user_content="Q", schema=SCHEMA, effort="medium",
        tools=[{"name": "memory_search", "description": "d", "input_schema": {"type": "object"}}],
        tool_handler=handler, max_tool_rounds=1)
    assert result.data == {"answer": "Mar 15"}
    assert seen == [("memory_search", {"query": "atlas"})]
    second = client.calls[1]
    assert second["tool_choice"] == {"type": "none"}  # budget used up: must answer now
    assert second["messages"][-1]["content"][0]["type"] == "tool_result"
    assert result.usage["input_tokens"] == 20  # summed over both calls


def test_refusal_and_truncation_raise():
    with pytest.raises(RefusalError):
        AnthropicLLM(Settings(), client=FakeClient([text_response({}, stop="refusal")])).structured(
            route="r", instructions="S", user_content="Q", schema=SCHEMA, effort="low")
    with pytest.raises(LLMError):
        AnthropicLLM(Settings(), client=FakeClient([text_response({}, stop="max_tokens")])).structured(
            route="r", instructions="S", user_content="Q", schema=SCHEMA, effort="low")


def test_offline_llm_routes():
    llm = OfflineLLM()
    assert llm.structured(route="echo", instructions="", user_content="", schema={}, effort="low",
                          payload={"text": "hi"}).data == {"echo": "hi"}
    with pytest.raises(LLMError):
        llm.structured(route="missing", instructions="", user_content="", schema={}, effort="low")
