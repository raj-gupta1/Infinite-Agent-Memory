"""HTTP API for the memory system (FastAPI). See app.py and docs/API.md."""

from .app import create_app

__all__ = ["create_app"]
