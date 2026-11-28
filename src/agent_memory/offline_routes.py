"""Offline (rule-based) behaviour for each model route. See fake_llm.py."""

from __future__ import annotations

from .fake_llm import offline_route


@offline_route("echo")
def _echo(payload: dict) -> dict:
    return {"echo": payload.get("text", "")}
