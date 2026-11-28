"""OpenAI backend (Chat Completions) for the LLM interface in base.py.

Same contract as the Claude backend: one structured() call per route returns
JSON that matches the route's schema (strict structured outputs), with an
optional bounded tool loop.

Prompt caching on OpenAI is automatic for prompt prefixes of 1024+ tokens, so
the layout is what matters, and it is the same as for Claude:

    system   route instructions (frozen text)        identical for every call on the route
    system   injected context for this user          changes only when dreaming runs
    ...      session history, then the volatile message (evidence + question)

`prompt_cache_key` is set from a hash of the two stable blocks so requests
sharing a prefix are routed to the same cache.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from typing import Any

from ..config import DEFAULT_MODELS, Settings
from .base import LLMError, LLMResult, RefusalError, ToolHandler, UsageLog


def _usage_dict(usage: Any) -> dict:
    """Map OpenAI usage onto the same keys the Claude backend reports."""
    if usage is None:
        return {}
    prompt = int(getattr(usage, "prompt_tokens", 0) or 0)
    details = getattr(usage, "prompt_tokens_details", None)
    cached = int(getattr(details, "cached_tokens", 0) or 0) if details else 0
    written = int(getattr(details, "cache_write_tokens", 0) or 0) if details else 0
    completion_details = getattr(usage, "completion_tokens_details", None)
    reasoning = int(getattr(completion_details, "reasoning_tokens", 0) or 0) if completion_details else 0
    return {
        "input_tokens": prompt - cached,  # uncached prompt tokens, as in the Claude backend
        "cache_read_input_tokens": cached,
        "cache_creation_input_tokens": written,
        "output_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
        "reasoning_tokens": reasoning,
    }


def to_openai_tool(tool: dict) -> dict:
    """Tools are defined once (name/description/input_schema); OpenAI wants function tools."""
    return {
        "type": "function",
        "function": {
            "name": tool["name"],
            "description": tool.get("description", ""),
            "parameters": tool["input_schema"],
            "strict": True,
        },
    }


class OpenAILLM:
    def __init__(self, settings: Settings, client: Any | None = None):
        if client is None:
            import openai

            client = openai.OpenAI(max_retries=4)  # reads OPENAI_API_KEY
        self.client = client
        self.settings = settings
        self.model = settings.model or DEFAULT_MODELS["openai"]
        self.usage_log = UsageLog()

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
        messages: list[dict] = [{"role": "system", "content": instructions}]
        if injected:
            messages.append({"role": "system", "content": injected})
        messages += list(history or [])
        messages.append({"role": "user", "content": user_content})
        prefix = hashlib.sha256((self.model + instructions + (injected or "")).encode()).hexdigest()[:16]
        tool_calls_log: list[dict] = []
        total: dict[str, int] = defaultdict(int)
        rounds = 0
        while True:
            kwargs: dict[str, Any] = dict(
                model=self.model,
                messages=messages,
                max_completion_tokens=self.settings.max_tokens,
                response_format={"type": "json_schema", "json_schema": {"name": route, "schema": schema, "strict": True}},
                prompt_cache_key=f"am-{route}-{prefix}",
            )
            if effort and self.settings.reasoning:
                kwargs["reasoning_effort"] = effort
            if tools:
                kwargs["tools"] = [to_openai_tool(t) for t in tools]
                if rounds >= max_tool_rounds:
                    kwargs["tool_choice"] = "none"
            response = self.client.chat.completions.create(**kwargs)
            usage = _usage_dict(getattr(response, "usage", None))
            for k, v in usage.items():
                total[k] += v
            choice = response.choices[0]
            message = choice.message
            if getattr(message, "refusal", None) or choice.finish_reason == "content_filter":
                self.usage_log.add(route, dict(total))
                raise RefusalError(f"{route}: model declined ({getattr(message, 'refusal', None) or choice.finish_reason})")
            if choice.finish_reason == "length":
                self.usage_log.add(route, dict(total))
                raise LLMError(f"{route}: hit max_completion_tokens before finishing")
            calls = list(getattr(message, "tool_calls", None) or [])
            if calls and tools and tool_handler and rounds < max_tool_rounds:
                rounds += 1
                messages.append({
                    "role": "assistant",
                    "content": message.content,
                    "tool_calls": [
                        {"id": c.id, "type": "function", "function": {"name": c.function.name, "arguments": c.function.arguments}}
                        for c in calls
                    ],
                })
                for c in calls:
                    try:
                        args = json.loads(c.function.arguments or "{}")
                        output = tool_handler(c.function.name, args)
                    except Exception as exc:  # report tool errors back to the model instead of crashing
                        args, output = {}, f"error: {exc}"
                    tool_calls_log.append({"name": c.function.name, "input": args})
                    messages.append({"role": "tool", "tool_call_id": c.id, "content": output})
                continue
            self.usage_log.add(route, dict(total))
            if not message.content:
                raise LLMError(f"{route}: response had no content")
            try:
                data = json.loads(message.content)
            except json.JSONDecodeError as exc:
                raise LLMError(f"{route}: response was not valid JSON") from exc
            return LLMResult(data=data, usage=dict(total), model=getattr(response, "model", self.model),
                             stop_reason=choice.finish_reason, tool_calls=tool_calls_log)
