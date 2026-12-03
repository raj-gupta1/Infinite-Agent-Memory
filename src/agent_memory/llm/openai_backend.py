"""OpenAI backend (Responses API) for the LLM interface in base.py.

Same contract as the Claude backend: one structured() call per route returns
JSON that matches the route's schema (strict structured outputs), with an
optional bounded tool loop.

The Responses API, not Chat Completions: reasoning models such as gpt-5.5
refuse function tools together with reasoning_effort on Chat Completions, and
the answer route needs both (memory_search plus the configured effort).

Prompt caching on OpenAI is automatic for prompt prefixes of 1024+ tokens, so
the layout is what matters, and it is the same as for Claude:

    system   route instructions (frozen text)        identical for every call on the route
    system   injected context for this user          changes only when dreaming runs
    ...      session history, then the volatile message (evidence + question)

`prompt_cache_key` is set from a hash of the two stable blocks so requests
sharing a prefix are routed to the same cache.

Nothing is stored on OpenAI's side (store=False). Within a tool loop the
model's reasoning is passed back as encrypted content, which is how a
stateless request keeps its reasoning across rounds.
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
    prompt = int(getattr(usage, "input_tokens", 0) or 0)
    details = getattr(usage, "input_tokens_details", None)
    cached = int(getattr(details, "cached_tokens", 0) or 0) if details else 0
    output_details = getattr(usage, "output_tokens_details", None)
    reasoning = int(getattr(output_details, "reasoning_tokens", 0) or 0) if output_details else 0
    return {
        "input_tokens": prompt - cached,  # uncached prompt tokens, as in the Claude backend
        "cache_read_input_tokens": cached,
        "cache_creation_input_tokens": 0,  # OpenAI does not bill cache writes separately
        "output_tokens": int(getattr(usage, "output_tokens", 0) or 0),  # includes reasoning tokens
        "reasoning_tokens": reasoning,
    }


def to_openai_tool(tool: dict) -> dict:
    """Tools are defined once (name/description/input_schema); OpenAI wants function tools."""
    return {
        "type": "function",
        "name": tool["name"],
        "description": tool.get("description", ""),
        "parameters": tool["input_schema"],
        "strict": True,
    }


def _as_input(item: Any) -> Any:
    """An output item, passed back as input on the next round (plain dicts as they are)."""
    if hasattr(item, "model_dump"):
        return item.model_dump(exclude_none=True)
    return item


def _parts(output: list, kind: str) -> list:
    """Content parts of one kind (output_text, refusal) across the response's message items."""
    return [part for item in output if getattr(item, "type", None) == "message"
            for part in (getattr(item, "content", None) or []) if getattr(part, "type", None) == kind]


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
        model: str | None = None,
    ) -> LLMResult:
        model = model or self.model
        items: list[Any] = [{"role": "system", "content": instructions}]
        if injected:
            items.append({"role": "system", "content": injected})
        items += [{"role": m["role"], "content": m["content"]} for m in history or []]
        items.append({"role": "user", "content": user_content})
        prefix = hashlib.sha256((model + instructions + (injected or "")).encode()).hexdigest()[:16]
        tool_calls_log: list[dict] = []
        total: dict[str, int] = defaultdict(int)
        rounds = 0
        while True:
            kwargs: dict[str, Any] = dict(
                model=model,
                input=items,
                max_output_tokens=self.settings.max_tokens,
                text={"format": {"type": "json_schema", "name": route, "schema": schema, "strict": True}},
                prompt_cache_key=f"am-{route}-{prefix}",
                store=False,
            )
            if effort and self.settings.reasoning:
                kwargs["reasoning"] = {"effort": effort}
                kwargs["include"] = ["reasoning.encrypted_content"]  # reasoning carried across tool rounds
            if tools:
                kwargs["tools"] = [to_openai_tool(t) for t in tools]
                if rounds >= max_tool_rounds:
                    kwargs["tool_choice"] = "none"
            response = self.client.responses.create(**kwargs)
            for k, v in _usage_dict(getattr(response, "usage", None)).items():
                total[k] += v
            output = list(getattr(response, "output", None) or [])
            details = getattr(response, "incomplete_details", None)
            reason = getattr(details, "reason", None) if details else None
            refusals = _parts(output, "refusal")
            if refusals or reason == "content_filter":
                self.usage_log.add(route, dict(total), requests=rounds + 1, model=getattr(response, "model", None) or model)
                said = getattr(refusals[0], "refusal", None) if refusals else None
                raise RefusalError(f"{route}: model declined ({said or reason})")
            if getattr(response, "status", None) == "incomplete":
                self.usage_log.add(route, dict(total), requests=rounds + 1, model=getattr(response, "model", None) or model)
                raise LLMError(f"{route}: response incomplete ({reason or 'unknown reason'}) before finishing")
            calls = [item for item in output if getattr(item, "type", None) == "function_call"]
            if calls and tools and tool_handler and rounds < max_tool_rounds:
                rounds += 1
                items += [_as_input(item) for item in output]  # reasoning and the calls, as the model produced them
                for c in calls:
                    try:
                        args = json.loads(c.arguments or "{}")
                        result = tool_handler(c.name, args)
                    except Exception as exc:  # report tool errors back to the model instead of crashing
                        args, result = {}, f"error: {exc}"
                    tool_calls_log.append({"name": c.name, "input": args})
                    items.append({"type": "function_call_output", "call_id": c.call_id, "output": result})
                continue
            self.usage_log.add(route, dict(total), requests=rounds + 1, model=getattr(response, "model", None) or model)
            text = "".join(getattr(part, "text", "") for part in _parts(output, "output_text"))
            if not text:
                raise LLMError(f"{route}: response had no content")
            try:
                data = json.loads(text)
            except json.JSONDecodeError as exc:
                raise LLMError(f"{route}: response was not valid JSON") from exc
            return LLMResult(data=data, usage=dict(total), model=getattr(response, "model", model),
                             stop_reason=getattr(response, "status", None) or "completed", tool_calls=tool_calls_log)
