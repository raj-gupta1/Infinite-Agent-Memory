# Infinite Agent Memory

Persistent, provenance-first memory for LLM agents. Interactions are logged as
transcripts; a Dreaming agent turns them into verified notes, wiki pages and a
small injected context; every answer about the past cites the source turns it
relies on.

Status: memory architecture in progress (see `docs/ARCHITECTURE.md`). Setup and
usage instructions are filled in as features land.

## Setup

```bash
uv sync
uv run agent-memory --help
```
