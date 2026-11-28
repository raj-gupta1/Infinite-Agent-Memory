"""FastAPI dependencies: the request-scoped memory system and authentication."""

from __future__ import annotations

import hmac
import os
from collections.abc import Iterator
from typing import Annotated

from fastapi import Depends, Header, HTTPException, Request, status

from ..app import MemorySystem
from .runtime import Runtime


def get_runtime(request: Request) -> Runtime:
    return request.app.state.runtime


def get_system(runtime: Annotated[Runtime, Depends(get_runtime)]) -> Iterator[MemorySystem]:
    """One MemorySystem per request: its own SQLite connection, closed afterwards."""
    system = runtime.system()
    try:
        yield system
    finally:
        system.close()


def require_api_key(authorization: Annotated[str | None, Header()] = None,
                    x_api_key: Annotated[str | None, Header()] = None) -> None:
    """If AGENT_MEMORY_API_KEY is set, every /v1 call must present it as
    `Authorization: Bearer <key>` or `X-API-Key: <key>`. Unset = open (local use)."""
    expected = os.environ.get("AGENT_MEMORY_API_KEY")
    if not expected:
        return
    supplied = x_api_key or (authorization[7:] if authorization and authorization.lower().startswith("bearer ") else None)
    if not supplied or not hmac.compare_digest(supplied, expected):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "missing or wrong API key", headers={"WWW-Authenticate": "Bearer"})


System = Annotated[MemorySystem, Depends(get_system)]
RuntimeDep = Annotated[Runtime, Depends(get_runtime)]
