"""Every error is an RFC 7807 problem document with the request id in it."""

from __future__ import annotations

import logging

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from ..llm import LLMError, RefusalError
from ..storage import ConflictError

PROBLEM = "application/problem+json"
log = logging.getLogger("agent_memory.api")


class NotFound(Exception):
    def __init__(self, what: str):
        super().__init__(f"{what} not found")


def problem(request: Request, status: int, title: str, detail: str | None = None, headers: dict | None = None) -> JSONResponse:
    body = {"type": "about:blank", "title": title, "status": status, "detail": detail,
            "request_id": getattr(request.state, "request_id", None)}
    return JSONResponse(body, status_code=status, media_type=PROBLEM, headers=headers)


def install(app: FastAPI) -> None:
    @app.exception_handler(NotFound)
    async def not_found(request: Request, exc: NotFound):
        return problem(request, 404, "Not found", str(exc))

    @app.exception_handler(ConflictError)
    async def conflict(request: Request, exc: ConflictError):
        return problem(request, 409, "Conflict", str(exc))

    @app.exception_handler(RefusalError)
    async def refused(request: Request, exc: RefusalError):
        log.warning("%s %s: model declined (request %s): %s", request.method, request.url.path,
                    getattr(request.state, "request_id", None), exc)
        return problem(request, 502, "The model declined the request", str(exc))

    @app.exception_handler(LLMError)
    async def model_error(request: Request, exc: LLMError):
        log.warning("%s %s: model call failed (request %s): %s", request.method, request.url.path,
                    getattr(request.state, "request_id", None), exc)
        return problem(request, 502, "Model call failed", str(exc))

    @app.exception_handler(ValueError)
    async def bad_value(request: Request, exc: ValueError):
        return problem(request, 400, "Bad request", str(exc))

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException):
        return problem(request, exc.status_code, str(exc.detail), None, getattr(exc, "headers", None))

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, exc: RequestValidationError):
        detail = "; ".join(f"{'.'.join(str(p) for p in e.get('loc', []))}: {e.get('msg')}" for e in exc.errors())
        return problem(request, 422, "Invalid request", detail)
