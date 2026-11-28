"""Model access: one interface; OpenAI (openai_llm.py), Claude (below) and an offline stub.

Every call returns JSON that matches a schema (structured outputs), so the
rest of the system never parses free text.

Prompt layout follows the caching plan in docs/ARCHITECTURE.md section 6.
The API renders tools -> system -> messages and caches by prefix, so:

    system[0]  route instructions (frozen text)      cache breakpoint 1, shared by all users
    system[1]  injected context for this user        cache breakpoint 2, changes only when dreaming runs
    messages   volatile content: evidence, question  automatic caching for the growing tail

Nothing volatile (dates, ids, retrieved text) is ever put in `system`.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from .config import DEFAULT_MODELS, Settings

FALLBACK_BETA = "server-side-fallback-2026-07-01"

ToolHandler = Callable[[str, dict], str]


class LLMError(RuntimeError):
    """The model call did not produce a usable structured result."""


class RefusalError(LLMError):
    pass


@dataclass
class LLMResult:
    data: dict
    usage: dict
    model: str
    stop_reason: str
    tool_calls: list[dict] = field(default_factory=list)


@dataclass
class UsageLog:
    """Token usage summed per route, so runs can report cost and cache hits."""

    by_route: dict[str, dict[str, int]] = field(default_factory=lambda: defaultdict(lambda: defaultdict(int)))

    def add(self, route: str, usage: dict) -> None:
        bucket = self.by_route[route]
        bucket["calls"] += 1
        for key, value in usage.items():
            if isinstance(value, int):
                bucket[key] += value

    def as_dict(self) -> dict:
        return {route: dict(values) for route, values in self.by_route.items()}


class LLM(Protocol):
    usage_log: UsageLog

    def structured(
        self,
        *,
        route: str,
        instructions: str,
        user_content: str,
        schema: dict,
        effort: str,
        injected: str | None = None,
        history: list[dict] | None = None,
        tools: list[dict] | None = None,
        tool_handler: ToolHandler | None = None,
        max_tool_rounds: int = 0,
        payload: dict | None = None,
    ) -> LLMResult: ...


def _usage_dict(usage: Any) -> dict:
    keys = ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
    return {k: int(getattr(usage, k, 0) or 0) for k in keys}


def _first_text(content: list[Any]) -> str:
    for block in content:
        if getattr(block, "type", None) == "text":
            return block.text
    raise LLMError("response had no text block")


class AnthropicLLM:
    """Claude via the Messages API (beta surface, for server-side fallbacks)."""

    def __init__(self, settings: Settings, client: Any | None = None):
        if client is None:
            import anthropic

            client = anthropic.Anthropic(max_retries=4)
        self.client = client
        self.settings = settings
        self.model = settings.model or DEFAULT_MODELS["anthropic"]
        self.usage_log = UsageLog()

    def _fallback_kwargs(self) -> dict:
        # Server-side fallback re-runs a declined request on a recommended
        # model instead of returning a refusal. Haiku models have no
        # server-side fallback, so the parameter is left off for them.
        if not self.settings.use_fallbacks or "haiku" in self.model:
            return {}
        return {"betas": [FALLBACK_BETA], "fallbacks": "default"}

    def structured(
        self,
        *,
        route: str,
        instructions: str,
        user_content: str,
        schema: dict,
        effort: str,
        injected: str | None = None,
        history: list[dict] | None = None,
        tools: list[dict] | None = None,
        tool_handler: ToolHandler | None = None,
        max_tool_rounds: int = 0,
        payload: dict | None = None,
    ) -> LLMResult:
        system: list[dict] = [{"type": "text", "text": instructions, "cache_control": {"type": "ephemeral"}}]
        if injected:
            system.append({"type": "text", "text": injected, "cache_control": {"type": "ephemeral"}})
        messages: list[dict] = list(history or []) + [{"role": "user", "content": user_content}]
        tool_calls: list[dict] = []
        total: dict[str, int] = defaultdict(int)
        rounds = 0
        while True:
            kwargs: dict[str, Any] = dict(
                model=self.model,
                max_tokens=self.settings.max_tokens,
                system=system,
                messages=messages,
                cache_control={"type": "ephemeral"},  # automatic caching for the growing tail
                output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}},
                **self._fallback_kwargs(),
            )
            if tools:
                kwargs["tools"] = tools
                if rounds >= max_tool_rounds:
                    kwargs["tool_choice"] = {"type": "none"}
            response = self.client.beta.messages.create(**kwargs)
            usage = _usage_dict(response.usage)
            for k, v in usage.items():
                total[k] += v
            if response.stop_reason == "refusal":
                self.usage_log.add(route, usage)
                raise RefusalError(f"{route}: model declined ({getattr(response, 'stop_details', None)})")
            if response.stop_reason == "max_tokens":
                self.usage_log.add(route, usage)
                raise LLMError(f"{route}: hit max_tokens before finishing")
            if response.stop_reason == "tool_use" and tools and tool_handler and rounds < max_tool_rounds:
                rounds += 1
                messages.append({"role": "assistant", "content": response.content})
                results = []
                for block in response.content:
                    if getattr(block, "type", None) != "tool_use":
                        continue
                    try:
                        output = tool_handler(block.name, dict(block.input))
                        results.append({"type": "tool_result", "tool_use_id": block.id, "content": output})
                    except Exception as exc:  # report tool errors back to the model instead of crashing
                        output = f"error: {exc}"
                        results.append({"type": "tool_result", "tool_use_id": block.id, "content": output, "is_error": True})
                    tool_calls.append({"name": block.name, "input": dict(block.input)})
                messages.append({"role": "user", "content": results})
                continue
            self.usage_log.add(route, dict(total))
            text = _first_text(response.content)
            try:
                data = json.loads(text)
            except json.JSONDecodeError as exc:
                raise LLMError(f"{route}: response was not valid JSON") from exc
            return LLMResult(data=data, usage=dict(total), model=getattr(response, "model", self.model),
                             stop_reason=response.stop_reason, tool_calls=tool_calls)


def make_llm(settings: Settings) -> LLM:
    if settings.llm == "offline":
        from .fake_llm import OfflineLLM

        return OfflineLLM()
    if settings.llm == "openai":
        from .openai_llm import OpenAILLM

        return OpenAILLM(settings)
    if settings.llm == "anthropic":
        return AnthropicLLM(settings)
    raise ValueError(f"unknown llm backend {settings.llm!r} (openai, anthropic or offline)")
