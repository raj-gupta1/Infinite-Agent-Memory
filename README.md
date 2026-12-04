# Infinite Agent Memory

Persistent, provenance-first memory for LLM agents:

- **Ingestion:** interactions are ingested as append-only transcripts.
- **Dreaming agent:** an offline job that turns transcripts into versioned notes, wiki pages and a small
  injected context.
- **Answers:** every answer about the past cites the exact turns it rests on, and code removes any claim that
  can't be traced.

- **Web console:** a chat app that shows every step of the pipeline live, plus a guided demo on sample data
  (see [Run it locally](#run-it-locally)).

- Design: [DESIGN.md](DESIGN.md)
- Architecture notes: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- Dreaming agent explainer (open in a browser): [docs/dreaming-agent.html](docs/dreaming-agent.html)
- What a message costs and when memory is saved: [DESIGN.md section 8](DESIGN.md#8-cost-per-message-and-when-memory-is-saved) (call meter, leaner answer, batched saving, idle notice) and [LLM calls per message](docs/LLM-CALLS.md)
- Topic threads (keep unrelated turns of a long chat out of the answer) and the batched deep pass: [DESIGN.md section 9](DESIGN.md#9-topic-threads-and-the-batched-deep-pass), designed in [docs/CONTEXT-THREADS.md](docs/CONTEXT-THREADS.md)
- Evaluation: [EVAL.md](EVAL.md) (LongMemEval and LoCoMo, against baselines and Mem0, same model and judge), [how many questions to run, and when](#evaluating-how-many-questions-and-when), current results in [docs/RESULTS.md](docs/RESULTS.md), next steps in [docs/IMPROVEMENTS.md](docs/IMPROVEMENTS.md)

## Run it locally

You need [uv](https://docs.astral.sh/uv/) (`brew install uv` on a Mac) and, for real answers, an OpenAI API
key.

**1. Get the code and install it.** Run every command from the project folder, `Infinite-Agent-Memory`.
From its parent folder, `uv run agent-memory` fails with "Failed to spawn: agent-memory".

```bash
git clone https://github.com/raj-gupta1/Infinite-Agent-Memory.git
cd Infinite-Agent-Memory
uv sync                    # installs Python 3.12 and the dependencies into .venv
```

**2. Add your OpenAI key.** This is what gives you the full system: real extraction, real answers, real
embeddings.

```bash
cp .env.example .env       # if .env doesn't exist yet
# then edit .env and set:  OPENAI_API_KEY=sk-...
```

`.env` is git-ignored and never committed. The defaults use `gpt-5.5` for answers and dreaming, and
`text-embedding-3-small` for vector search.

**3. Start the server and open the console.**

```bash
uv run agent-memory serve
```

Open **http://127.0.0.1:8000/ui**. The terminal prints the address and warns you if the key is missing.
Stop the server with Ctrl+C. Memory is kept in `.memory/memory.db`, so restarting loses nothing.

**4. See it work.** The console has two separate profiles. Switch between them with the profile button at the
bottom left of the sidebar:

| Profile | For | What it has |
|---|---|---|
| **You** | your own memory | Chats, Memory, Dreaming, Data, and **Evaluation** with real runs (your model and judge; they cost money). No sample data, no demo pages |
| **Demo · Kalki** | showing the system on sample data | The **Guided demo** (ask box and ten steps), **How it works** (a live view of what memory does), **Evaluation** with free practice runs on the offline stub model, and Memory, Dreaming, Data for Kalki's sample conversations. No chats of its own: questions go through the guided demo |


Nothing crosses between them: each has its own chats, notes, graph and dreaming history.

Switch to **Demo · Kalki**. The **Guided demo** page opens with **Ask Kalki's memory**:
- If memory is empty, click **Load and build memory** first.
- Then type a question, or tell it something new. You see the answer with its citations, every pipeline stage
  that produced it, and then what memory learned from it.

Below the ask box, **Run all steps** walks through ten steps. Step 1 loads Kalki's six sample conversations,
or your own if you paste them. The ten steps are:
1. load the conversations;
2. dream them into memory;
3. inspect the notes and the injected context;
4. ask about a fact that changed;
5. ask a question that needs two hops through the graph;
6. check that a standing preference is applied unasked;
7. ask about something never said: the agent declines;
8. tell it something new: memory updates right away;
9. a fresh chat that remembers it;
10. forget a conversation.

Each step shows its pipeline filling in stage by stage, then the result.

Then switch to **You** and chat:
- **New chat** starts a chat. Each message shows its pipeline in the right-hand panel, live.
- **Memory is saved in batches.** After each reply the memory saver (plain code, no model) decides whether to
  save: a chat with 8 unsaved exchanges or ~3,000 unsaved tokens, chats you moved away from, and chats idle for
  5 minutes are saved in the background (the light pass extracts notes and graph links; the deep pass runs too
  when the scheduler says it is due). Under the latest reply you see `1 exchange not saved to memory yet` with
  **Save now**, or "Saving to memory…" that turns into what was remembered. "Remember that…" is saved at once.
  Only the turns after the last save are read again. The demo profile still saves after every reply.
- **Calls and tokens** show under every reply (`2 calls · 9.8k in / 0.5k out`); click for each step.
- **Topics:** once a chat is long, a message on another topic starts a new thread, and the chat shows a
  divider ("New topic T2 · Laptop battery", "Back to T1 · Goa beach trip"). The model then sees the current
  topic in full and one line per other topic, which it can open again. No extra model call.
- **Idle notice:** a chat left longer than the prompt cache lives says so above the message box, like Claude
  Code: "Idle 2h 10m. The prompt cache has likely expired, so your next message will re-cache about 1.1k
  tokens."
- **Add to memory** (the + in the message box) stores notes, a document, or past conversations:
  - paste text or upload a `.txt`, `.md` or `.json` file (in the demo profile you can also pick a ready-made sample);
  - each paragraph becomes a citable piece of memory, and dreaming runs on it at once;
  - documents appear in the sidebar with a book icon, and you can ask about them right away.
- The trash icon on a chat deletes it, and memory forgets it too. You see a preview of what will be
  deleted first.
- **Data** loads your own past conversations (JSON) into your profile.

| Run | What you get |
|---|---|
| `uv run agent-memory serve` (key in `.env`) | The full system: `gpt-5.5` answers and dreaming, OpenAI embeddings |
| `uv run agent-memory --llm offline serve` | No key needed. Every step still runs, but answers come from simple rules, not a language model. Useful for a first look at the interface, not for judging quality |
| `uv run agent-memory --llm anthropic serve` (`ANTHROPIC_API_KEY` in `.env`) | Claude (`claude-opus-5-5`) for answers and dreaming. Claude has no embeddings API, so without an OpenAI key vector search uses the local embedder; keyword search and the graph are unchanged |
| `uv run agent-memory serve --port 8080` | Another port, if 8000 is taken |

If the console shows a yellow banner, the server is missing its key: fix `.env`, then restart `serve`.

## Setup

Requires [uv](https://docs.astral.sh/uv/). It installs Python 3.12 and the dependencies: `openai`,
`anthropic` (optional backend), `pydantic`, `numpy`, `fastapi` and `uvicorn`; `pytest` and `httpx` for
development.

```bash
uv sync
uv run pytest          # 213 tests, offline, a few seconds
uv run --group ui playwright install chromium   # once, for the browser tests
uv run --group ui pytest tests/test_console_ui.py   # 31 browser tests of the console (both profiles, every page)
cp .env.example .env   # then put your OpenAI key in .env
```

Configuration lives in `.env`, which is git-ignored. `.env.example` lists every setting. Variables exported
in your shell override the file. The default backend is OpenAI with `gpt-5.5` for the model and
`text-embedding-3-small` for embeddings.

- If the model doesn't accept `reasoning_effort`, set `AGENT_MEMORY_REASONING=0`.
- To use Claude instead, set `AGENT_MEMORY_LLM=anthropic` and `ANTHROPIC_API_KEY`. Without `OPENAI_API_KEY`, embeddings then
  fall back to the local embedder.

Without a key, add `--llm offline` (or `export AGENT_MEMORY_LLM=offline`) to use the deterministic stub
model. It runs every command end to end, but its answers are crude. It exists for tests and demos, not for
results.

## Quick start

```bash
# 1. Ingest three example sessions for user "alice"
uv run agent-memory ingest examples/sessions.json

# 2. Run the Dreaming agent: light pass (extract notes) + deep pass (verify, pages, injected context).
#    Use --auto to let the scheduler decide whether a deep pass is due, or --all-users to process every
#    user in parallel.
uv run agent-memory dream --user alice

# 3. Inspect memory
uv run agent-memory notes --user alice --all     # notes with their source turns; superseded ones marked
uv run agent-memory note N3                      # one note: sources and version history
uv run agent-memory pages --user alice
uv run agent-memory core --user alice            # the injected context
uv run agent-memory graph --user alice           # entities and dated relations

# 4. Ask a question; every claim cites turn ids
uv run agent-memory ask --user alice "When is the Atlas launch now?"

# 5. Show the evidence behind the last answer
uv run agent-memory trace
```

### Live sessions and persistence across restarts

```bash
# Session 1: tell the agent something; the session is logged and dreaming runs when it ends
uv run agent-memory chat --user sam --message "My daughter Priya starts kindergarten in September."

# Later, in a new process: memory comes back with the source turn
uv run agent-memory chat --user sam --message "When does Priya start kindergarten?"
```

Run `chat` without `--message` for an interactive session (type `exit` to end it). When a session ends, the
dreaming scheduler decides what runs (see below). `--dream none|light|deep` overrides it.

### Procedural memory (skills)

Skills are procedures for kinds of requests: a name, a one-line "when to use it", and a body of instructions.
- **Built-in skills:** live in `skills/<name>/SKILL.md` and apply to every user. Three ship with the project:
  reasoning about time, handling changed facts, knowing when to abstain.
- **Learned skills:** written by the deep pass from a user's rule and preference notes (for example "Kalki is
  vegetarian" plus "use grams, not cups" becomes a recipe-suggestions skill). Each cites the notes, and
  through them the turns, it was learned from.
- **Loading:** the three built-in skills (about 500 tokens) sit in full in the frozen first block, so using one
  costs no extra round (`AGENT_MEMORY_INLINE_SKILLS=0` turns them back into an index). Learned skills, which
  differ per user, sit as names and descriptions in the per-user block; the agent reads a full body with the
  `load_skill` tool, only when needed. Both blocks stay prompt-cache hits.
- **The gate:** a learned skill starts as a proposal and goes live only if it passes the gate
  (`AGENT_MEMORY_SKILL_GATE`):
  - `replay` (default): re-answers a few of the user's past requests with and without the skill. A judge
    compares the replies against the user's stated rules, with the A/B order alternating per case, and the
    skill is accepted only if it wins more comparisons than it loses.
  - `manual`: waits for `agent-memory skills approve ID`.
  - `auto`: accepts without a check.

  The decision and its reasons are stored with the skill (`agent-memory skills show NAME --user U`).

### Long sessions: compaction

When a live session's turns pass `AGENT_MEMORY_HISTORY_BUDGET`, the older ones are replaced in the prompt by a
running summary, and the newest `AGENT_MEMORY_COMPACT_KEEP` tokens stay verbatim. This works like the
compaction in Claude's apps, with three differences:
- **It stays traceable.** Every summary line cites the turns it came from, and those turns stay citable.
- **Nothing is lost.** The original turns remain in the transcript layer.
- **It's stored per session.** The summary survives restarts and changes only when a new compaction happens,
  so the prompt stays cacheable between compactions.
- **It's per topic.** In a long chat that moved between topics, each topic thread is compacted on its own, so
  a summary never mixes topics and going back to a topic brings back its own summary.

You can also compact on request, like `/compact` in Claude's apps: the console's **Compact** button, or
`POST /v1/users/{user}/sessions/{session}/compact`. That folds everything but the last two turns into the
summary (of the current topic, in a chat with several). The console shows how much of the budget the session uses, and marks the place in the chat where
the summary takes over.

`chat` prints a note when it compacts. If the summary call fails, the session falls back to a window of
recent turns.

### When dreaming runs

- **Light pass:** after every session. It costs one model call per new session and keeps notes current.
- **Deep pass:** runs when the scheduler's policy says it is due (`AGENT_MEMORY_DREAM_POLICY`):
  - `fixed`: every `AGENT_MEMORY_DREAM_EVERY_N` sessions.
  - `adaptive` (default): when the "memory debt" reaches a threshold. Debt counts sessions since the last
    deep pass, plus weighted counts of unconfirmed notes and changed notes. The threshold adapts per user:
    - many corrections in a deep pass: deep passes come sooner;
    - almost none: they come later.

    The threshold is stored in the database, so what is learned survives restarts. The starting threshold
    is `AGENT_MEMORY_DREAM_EVERY_N`. The full rules are in
    [dreaming/scheduler.py](src/agent_memory/dreaming/scheduler.py).
- **Batches:** the deep pass verifies ten notes per call and writes five pages per call. With
  `AGENT_MEMORY_DEEP_BATCH_API=1` (OpenAI, opt-in), a deep pass the scheduler starts sends its verify calls to
  the Batch API at about half price; the server collects the results when they are back (or run
  `agent-memory dream --all-users --collect`), then finishes the pass. "Dream now" stays direct.
- **Cost:** `agent-memory dream --user <id> --plan` estimates the work and input tokens of a run without
  calling the model. `AGENT_MEMORY_DREAM_TOKEN_BUDGET` caps the tokens each pass may spend. Work that does not
  fit waits for the next run. Each run stores a one-line summary (inputs expected and processed, failures,
  tokens used) and logs it.

## Evaluating: how many questions, and when

Each step up costs more, so start small and go up only when the step below passes. Commands run from the project
folder; each asks before spending (`--yes` skips the question), and `eval plan` with the same options shows the
size, the token estimate and the run name without calling a model. Step-by-step setup (key, console, watching a
run): [EVAL.md](EVAL.md#testing-on-your-machine-step-by-step). Current results: [docs/RESULTS.md](docs/RESULTS.md).

### Your first evaluation: 5 questions

Five LoCoMo questions (one of each type) from one conversation, answered by four systems and graded by the judge.
About 460k input tokens and 20 to 25 minutes the first time (most of it building memory for that conversation
once); about 180k tokens and 2 to 3 minutes after that.

**Before you start** (once): `uv sync`, then put your key in `.env` in the project folder (the folder with
`evals/` and `pyproject.toml`): `OPENAI_API_KEY=sk-...`. Run every command below from that folder.

**One command**

```bash
uv run agent-memory eval run --config locomo-5
```

It prints the plan (questions, token estimate), asks before spending (`--yes` skips the question), shows progress
as it goes and prints the report at the end. Results land in `runs/locomo-5/`. The config is
[evals/locomo-5.toml](evals/locomo-5.toml).

**Step by step, from the command line**

```bash
# 1. Free rehearsal of the whole pipeline (offline stub model, no key, about a minute)
uv run agent-memory --llm offline eval run --config evals/smoke-locomo.toml

# 2. See what the real run will do: questions, run name, token estimate. No model calls.
uv run agent-memory eval plan --config locomo-5

# 3. Run it (asks before spending; add --yes to skip the question)
uv run agent-memory eval run --config locomo-5

# 4. In a second terminal, watch it (Ctrl+C stops watching, not the run)
tail -F runs/locomo-5/run.log

# 5. Read the results, then save them in git
cat runs/locomo-5/report.md
git add runs/locomo-5 && git commit -m "Eval: locomo-5 results"
```

`locomo-5` is the same as `--config locomo --conversations conv-26 --n 5 --systems no-memory,full-context,rag-turns,ours`
(saved as `runs/locomo-conv-26-n5` instead). The run is saved in `runs/locomo-5/`: `report.md` (the tables), `results.json`, every answer
(`raw/<system>.jsonl`), every verdict (`grades/<system>.jsonl`) and both logs. If it stops (Ctrl+C, a lost
connection, an API error), run step 3 again: it skips what is done and retries what failed. Other ways to pick
five questions: `--n 5` alone (five conversations to build, so dearer the first time), `--types temporal --n 5`,
or `--questions conv-26-q53,conv-42-q252,...` for exact ids.

**From the console (UI)**

1. Start the server from the project folder: `uv run agent-memory serve`. (Started from another folder it finds
   no `.env`, configs or results; its terminal says so.)
2. Open <http://127.0.0.1:8000/ui/#/eval>. Use the **You** profile (switch at the bottom left of the sidebar);
   the **Demo · Kalki** profile only has free practice runs.
3. Under **Run an evaluation**, pick `locomo-quick`, type `5` in **questions**, and click **Plan and estimate**: it
   shows the questions by type, the token estimate and the run name (`runs/locomo-quick-n5`).
4. Click **Run** and confirm. While it runs, **Results** shows it live: answered, failed and graded per system,
   accuracy so far, the run log and all logs, refreshed every few seconds. A run started from the command line
   shows there live as well.
5. When it finishes, the page switches to the full results (accuracy by type, comparison with ours, citations,
   latency and tokens); **Logs** under them has the saved logs. Pick other runs in the **Run** menu.

`locomo-quick` samples from two conversations (`conv-26`, `conv-42`), so its five questions differ from
`locomo-5`'s; both are fine first checks. The console also lists `locomo-5` itself: pick it and click **Run** for
exactly the command-line run.

### How many questions, and when

| Step | When | Command | Questions | First time | Again (memory built) |
|---|---|---|---|---|---|
| 1. Dry run, free | After changing evaluation code, before spending anything | `uv run agent-memory --llm offline eval run --config evals/smoke-locomo.toml` | 20 | free, about a minute | free |
| 2. Exact questions | After fixing a specific failure: rerun just those questions | `uv run agent-memory eval run --config evals/locomo.toml --questions conv-26-q53,conv-42-q252 --systems ours` | 1 to 5 | plus 20 min and about 0.35M tokens per conversation not built yet | about 15k input tokens and 10 to 20 s per question |
| 3. Quick check | After any change to answering, retrieval or dreaming | `uv run agent-memory eval run --config evals/locomo-quick.toml` | 10, from 2 conversations | about 1.0M input tokens, 20 to 25 min | about 0.4M, 2 to 3 min |
| 4. Medium | Before saying one system or setting is better | `uv run agent-memory eval run --config evals/locomo.toml --n 50 --systems no-memory,full-context,rag-turns,ours` | 50 | about 5.4M, about an hour | about 2M, 5 to 10 min |
| 5. Full | For numbers you report (README, a presentation) | `uv sync --extra compare`, then `uv run agent-memory eval run --config evals/locomo.toml` | 200 (with Mem0) | about 12.8M, 1.5 to 2 hours | about 9M, 30 to 45 min |

Rules of thumb:

- **Small runs find bugs, they do not rank systems.** With 10 questions, one answer is 10 points. Read the
  failures (`runs/<name>/report.md`, `grades/<system>.jsonl`) rather than the percentages. Claim a difference
  only from 50 or more questions, and check the report's McNemar p and confidence interval.
- **Memory builds dominate a first run** (12 to 19 minutes and about 0.35M input tokens per LoCoMo
  conversation) and are cached in `runs/_memory/`, shared by every run on the same data and model. The
  databases there (`.db`) are not in git, so each machine builds its own once (a build summary pulled from git
  without its database counts as not built). `--conversations conv-26,conv-42` keeps a run to
  conversations already built.
- **`full-context` is the most expensive baseline** (about half the answer tokens: it sends the whole
  conversation every time). Leave it out of routine checks (`--systems rag-turns,ours`) and keep it for steps
  4 and 5.
- **Partial runs get their own folder** (`locomo-n50`, `locomo-temporal-n5`, `locomo-q1a2b3c`), so they never mix
  with the full run. Commit the folder when it finishes: `git add runs/<name>`.
- **LongMemEval is far bigger**: every question has its own 115k-token history to build (about 126M input tokens
  for 60 questions). Use a small `--n` until build cost comes down ([docs/IMPROVEMENTS.md](docs/IMPROVEMENTS.md)).

Times are estimates from the first real runs with `gpt-5.5` (builds run four at a time); token figures come from
`eval plan`, calibrated on measured builds.

## Web console

A chat app served by the API at `/ui` (how to start it: [Run it locally](#run-it-locally)). It is a plain
browser client of the HTTP API: nothing in it is simulated.

Every page has its own address (`#/chat/<id>`, `#/memory`, `#/dreaming`, `#/data`, `#/eval`, `#/how`,
`#/demo`). You can open a page in its own browser tab, Back and Forward work, and a reload stays on the page.
The sidebar hides with the button at its top left, and that choice is remembered.

- **Chats (sidebar).** **New chat** starts a session. The list shows every session of the current user,
  titled by its first message.
  - Click a chat to reopen it. Past answers come back with their citations and pipelines.
  - The trash icon deletes a chat and makes memory forget it, after a preview of what goes.
  - Two separate profiles, switched at the bottom left: **You** and **Demo · Kalki** (see
    [Run it locally](#run-it-locally)). Anything you add goes into the current profile only.
  - Notes and documents added with **+ Add to memory** appear with a book icon.
- **Conversation.** Each message runs the real pipeline.
  - In a reply, claims about the past are highlighted. Numbered markers open the turn each claim cites.
  - Under each reply: **Sources** lists the cited turns; **Removed by provenance check** shows what the
    checks dropped and why; **Pipeline** replays every step; a banner marks a declined answer.
  - After each reply, memory updates from it in the background: the scheduler runs the light pass, and the deep
    pass when it is due. The line under the reply says what was learned; click it for the dreaming pipeline.
  - **Context meter** (top bar): how much of the session budget the next prompt uses. **Compact** summarises
    the earlier turns now, and a "Conversation compacted" marker shows where the summary takes over. Long
    sessions are also compacted automatically.
- **Pipeline panel.** One connected view of the stages: Log, Compact, Search, Fuse, Prompt, Model, Check,
  Ground, Answer. They run down the panel as cards on a rail, every stage always shown. The expand button
  makes the panel wider.
  - Each card fills in as the server finishes that stage, streamed over server-sent events.
  - A card shows its key result inline (search counts, evidence against the token budget, the prompt blocks
    in cache order, kept and removed segments, grounding verdicts, the answer) and when it ran.
  - **Details** opens everything, and a dashed card says why that stage was skipped.
  - Before any message, the panel explains each stage.
  - For a memory update, or after adding to memory, it shows the dreaming flow: Schedule, Extract, Verify, Pages,
    Skills, Injected, Index.

  The stages, in order:
  1. the turn is logged;
  2. session context: whether the session was compacted, and what stays verbatim;
  3. each search signal (BM25, vectors, graph) with its ranked ids;
  4. the fused evidence with scores and the token budget used;
  5. the prompt blocks in cache order (instructions, injected context, session, message) with their sizes;
  6. tool calls as they happen;
  7. the model's raw segments and token usage, including cache reads;
  8. the structural check and the grounding check, with every removal and its reason;
  9. the final answer, and the logged reply.

- **Guided demo** (demo profile, no chat list).
  - **Ask Kalki's memory** at the top takes any question or new fact. It shows the answer, its pipeline, and
    then the memory update.
  - Below it are ten guided steps, each with what to watch for. Step 1 loads Kalki's sample conversations or
    your own.
  - **Reset demo** clears the demo profile only.
- **Memory.** The injected context, notes (filter, history, sources), the graph (click an entity), wiki pages
  and skills (approve or reject proposals).
- **Dreaming.** The scheduler's signals, memory debt against the learned threshold, and what it would run now.
  You can also run a pass and watch each step: every extracted session with its proposed, applied and
  rejected operations, the verification verdicts, pages, skills and the recompiled injected context. Run
  history is listed below.
- **Data.** Ingest sessions (the two samples, a file, or pasted JSON). Forget a session or a user, with a dry
  run first.
- **How it works** (demo profile). A live timeline of what memory does, newest first, refreshing every 5
  seconds:
  - **Each answer:** the question, the evidence it used, the size of each prompt block, and a tag when the
    prompt changed since the previous answer. **Show the prompt** opens the four blocks as sent
    (instructions, injected context, the session so far, this message with its evidence), and **Show the
    pipeline** replays every stage.
  - **Each memory update:** what was learned, replaced by a newer fact, confirmed, verified or dropped, with the
    note and the turns it cites.
  - **Each new injected context:** the block that goes into every prompt, with a line-by-line diff against the
    previous version.

  The Prompt stage of the chat's pipeline panel shows the same four blocks.
- **Evaluation.** In your profile, real runs; in the demo profile, free practice runs on the stub model. Pick a config, see its plan and token estimate, start a run (a real one asks
  first) and follow its progress; then the results: accuracy per system and type, F1, paired significance,
  citations, latency and tokens. See [EVAL.md](EVAL.md).

A banner says when the server has no API key, or runs the offline stub. The same trace is stored with every
answer: `agent-memory trace --pipeline` prints it, and `GET /v1/users/{user}/answers/{id}` returns it.

## Walkthrough

```bash
uv run python scripts/demo.py --offline   # no API key: deterministic stub model (crude answers, full flow)
uv run python scripts/demo.py             # with the model configured in .env
```

Every step runs `agent-memory` as a separate process on one fresh database, so persistence across restarts
is shown rather than assumed. The steps:
1. Two sessions, then a restart: facts come back with turn-level citations.
2. A two-hop question through the memory graph ("my daughter" leads to Priya, then to her school).
3. A changed fact: the newer value wins, and the old one stays as history.
4. An abstention: a question about something never said.
5. Forgetting a session, with the dry-run report first.
6. A deep dreaming pass: injected context and learned skills.

## HTTP API

```bash
uv run agent-memory serve            # FastAPI on http://127.0.0.1:8000; Swagger UI at /docs
```

33 endpoints under `/v1`:
- ingest past sessions;
- run live sessions (messages are answered from memory, with citations and compaction);
- ask a one-off question and trace any answer, including its pipeline;
- watch messages, questions and dreaming live: each has a `/stream` variant that sends the pipeline's steps
  as server-sent events;
- inspect users, turns, notes, the graph, pages, the injected context, skills and dreaming history;
- run dreaming, synchronously or as background jobs;
- forget a session or user;
- read evaluation results.

Errors are RFC 7807 documents, and auth is optional (`AGENT_MEMORY_API_KEY`). The full reference, with curl
examples, is in [docs/API.md](docs/API.md); the schema is in [docs/openapi.json](docs/openapi.json).

## Python API

The CLI is a thin layer over `MemorySystem`, which you can use directly:

```python
from agent_memory.app import MemorySystem
from agent_memory.config import Settings, load_dotenv

load_dotenv()  # read .env (OPENAI_API_KEY, model, ...)
with MemorySystem(Settings.from_env()) as memory:
    memory.ingest("examples/sessions.json")           # or a list of SessionInput
    memory.dream("alice")                             # light + deep pass, then index vectors
    answer = memory.ask("alice", "When is the Atlas launch now?")
    print(answer.answer)
    for claim in answer.claims:                       # every fact about the past, with its source turns
        print(claim.text, claim.turn_ids)
    print(memory.store.answers.get(answer.id)["segments"])  # what the provenance check kept and removed
    memory.end_session("alice")                       # after a live session: the scheduler decides what dreams
    memory.forget("alice", "demo-s1", dry_run=True)   # what deleting a session would remove
```

`tests/test_readme.py` runs this example offline, so it stays correct.

## How the brief maps to the code

| Requirement | Where |
|---|---|
| Ingest interactions across sessions | `ingestion/`, `agent-memory ingest`, `chat` (live turns) |
| Memory architecture: what to retain and how | `DESIGN.md`, `docs/ARCHITECTURE.md`; transcripts, notes, graph, pages, injected context, skills |
| Persist across runs; use in future responses | `storage/` (one SQLite file); `agent/`; `tests/test_store.py::test_memory_survives_restart`, `scripts/demo.py` |
| Context budget as histories grow | In-session compaction (cited running summary), retrieval evidence budget, small injected context, prompt caching |
| Claim-level provenance | `agent/provenance.py` (segments, structural + grounding checks), `agent-memory trace` |
| What to forget | `storage/forgetting.py`, `agent-memory forget` |
| Example API/CLI calls | `docs/API.md` (HTTP + curl), "Python API" above, "Commands" below |
| Evaluation pipeline | `eval/`, `agent-memory eval`, the console's Evaluation page, [EVAL.md](EVAL.md): LongMemEval and LoCoMo; baselines, ablations and Mem0 run in the same harness; official/published judge prompts with `gpt-5.5`, token F1, citation scoring against gold evidence, paired significance tests |
| (Beyond the brief) Watching it work | `tracing.py`, the `/stream` endpoints, the web console at `/ui` |

## Commands

| Command | What it does |
|---|---|
| `ingest PATH` | Load sessions (JSON list or JSONL) into transcripts. Idempotent |
| `index [--user U]` | Embed new or changed turns, notes and pages for vector search (also runs lazily before each search) |
| `dream --user U \| --all-users [--light-only \| --auto \| --plan \| --collect]` | Run the Dreaming agent (`--auto`: the scheduler decides; `--plan`: estimate only; `--collect`: finish deep passes whose Batch API results are back). Prints per-run stats and token usage, including cache reads |
| `ask --user U "question" [--now DATE] [--json]` | Answer from memory with claim-level citations |
| `chat --user U [--message M ...] [--dream auto\|none\|light\|deep]` | A live session. Every turn is logged; dreaming is scheduled at the end |
| `trace [ANSWER_ID] [--pipeline]` | Each claim with its source turns, session dates and derived notes; `--pipeline` adds every step with its timing |
| `eval plan\|run\|report\|download [--config F\|NAME] [--name N] [--n N] [--types A,B] [--questions ID,ID] [--conversations C,C] [--systems A,B]` | LongMemEval or LoCoMo: estimate, run (answer, grade, report; resumable), or rebuild a report. `--n`, `--types`, `--questions` and `--conversations` run part of a config under its own name. See [how many to run](#evaluating-how-many-questions-and-when) |
| `skills list\|show\|approve\|reject\|sync [NAME\|ID] [--user U] [--all]` | Procedural memory: built-in and learned skills, their source notes and gate reports; approve or reject pending proposals |
| `graph --user U [--query TEXT] [--all]` | The memory graph: entities, aliases and dated relations (or the neighbourhood of what TEXT mentions) |
| `forget --user U [--session S] [--yes]` | Delete a session or a user and everything derived from it (a dry run unless `--yes`) |
| `notes`, `note ID`, `pages`, `core`, `stats` | Inspect what memory holds |
| `serve [--host H] [--port P]` | Run the HTTP API (docs at `/docs`) and the web console (`/ui`) |
| `openapi` | Print the HTTP API's OpenAPI schema |
| `config` | Print the resolved configuration |

Global options:
- `--db PATH` (default `.memory/memory.db`, or `$AGENT_MEMORY_DB`);
- `--llm openai|anthropic|offline` (default `openai`, or `$AGENT_MEMORY_LLM`);
- `--retrieval hybrid|bm25|vector` (default `hybrid`, or `$AGENT_MEMORY_RETRIEVAL`).

Other settings come from `.env` or the environment, all read in `src/agent_memory/config.py`:
- `AGENT_MEMORY_MODEL` and `AGENT_MEMORY_REASONING`;
- `AGENT_MEMORY_ANSWER_EFFORT` and `AGENT_MEMORY_DREAM_EFFORT`;
- `AGENT_MEMORY_CORE_BUDGET`;
- `AGENT_MEMORY_EVIDENCE_BUDGET`;
- `AGENT_MEMORY_MAX_TOOL_ROUNDS` (extra tool rounds per answer; default 1), `AGENT_MEMORY_VERIFY_CLAIMS` (the
  grounding check, 1 or 0), `AGENT_MEMORY_SMALL_MODEL` (the model for the grounding check; default
  `gpt-5.4-mini`, or `claude-haiku-5-5` on Claude), `AGENT_MEMORY_INLINE_SKILLS` (1 or 0) and
  `AGENT_MEMORY_HISTORY_BUDGET` (a live session's turns are compacted when they pass this; default 6000 tokens),
  `AGENT_MEMORY_COMPACTION` (1 or 0) and `AGENT_MEMORY_COMPACT_KEEP` (recent turns kept verbatim; default 2000);
- `AGENT_MEMORY_THREADS` (topic threads and the standalone search query, 1 or 0), `AGENT_MEMORY_THREADS_MIN_TOKENS`
  (2000: shorter chats stay one thread), `AGENT_MEMORY_THREAD_NEW_BELOW` (0.20), `AGENT_MEMORY_THREAD_RETURN_ABOVE`
  (0.40) and `AGENT_MEMORY_THREAD_RETURN_MARGIN` (0.10): routing thresholds, not tuned yet;
- `AGENT_MEMORY_STORYLINES` (link episodes across chats into storylines, 1 or 0),
  `AGENT_MEMORY_STORYLINE_LINK_ABOVE` (0.55) and `AGENT_MEMORY_STORYLINE_SHARED_ENTITY` (0.40, when an episode
  and a storyline share an entity): linking thresholds, not tuned yet (halved with the offline embedder);
- `AGENT_MEMORY_EMBEDDER` (`openai`, `offline` or `none`), `AGENT_MEMORY_EMBEDDING_MODEL` (default
  `text-embedding-3-small`) and `AGENT_MEMORY_EMBEDDING_DIMS`;
- `AGENT_MEMORY_VECTOR_FLOOR` (0.20): vector hits less similar than this are dropped;
- `AGENT_MEMORY_GRAPH` (1 or 0) and `AGENT_MEMORY_GRAPH_HOPS` (default 2);
- `AGENT_MEMORY_SKILLS` (1 or 0), `AGENT_MEMORY_SKILLS_DIR` (default `skills`), `AGENT_MEMORY_SKILL_GATE`
  (`replay`, `manual` or `auto`) and `AGENT_MEMORY_SKILL_GATE_CASES`;
- `AGENT_MEMORY_DREAM_POLICY`, `AGENT_MEMORY_DREAM_EVERY_N` and `AGENT_MEMORY_DREAM_TOKEN_BUDGET` (tokens per
  dreaming pass; 0 = no limit);
- `AGENT_MEMORY_VERIFY_BATCH` (10 notes per verify call) and `AGENT_MEMORY_PAGE_BATCH` (5 entities per page call);
  `AGENT_MEMORY_DEEP_BATCH_API` (0; 1 sends scheduled deep passes' verify calls to the OpenAI Batch API) and
  `AGENT_MEMORY_BATCH_POLL_SECONDS` (300: how often the server asks whether a batch is done);
- `AGENT_MEMORY_SAVE_MODE` (`batched`, `every_reply` or `manual`), `AGENT_MEMORY_SAVE_AFTER_EXCHANGES` (8),
  `AGENT_MEMORY_SAVE_AFTER_TOKENS` (3000), `AGENT_MEMORY_SAVE_IDLE_SECONDS` (300), `AGENT_MEMORY_SAVE_MIN_TOKENS`
  (200) and `AGENT_MEMORY_SAVE_SWEEP_SECONDS` (60; 0 = no idle sweep): when chats are saved to memory;
- `AGENT_MEMORY_CACHE_TTL_SECONDS` (300): how long the provider keeps a prompt prefix cached, for the idle notice;
- `AGENT_MEMORY_CONCURRENCY` (parallel model and embedding calls; default 8);
- `AGENT_MEMORY_LOG_DIR` (default `logs`; `none` = terminal only) and `AGENT_MEMORY_LOG_LEVEL` (default `INFO`).

### Logs

The server and every command write to the terminal and to `logs/agent-memory.log` (committed to git, rotated at
5 MB, five old files kept). Follow it live with:

```bash
tail -f logs/agent-memory.log
```

It records server start and stop, background jobs (start, finish, failure with traceback), model calls that
fail or are refused (with the request id that the API's error reply also carries), one summary line per
dreaming run, and evaluation progress. It holds ids, counts and error messages, never prompts, answers or keys
(anything shaped like an API key, even a masked one echoed back by a provider, is redacted before it is written).
Each evaluation run also keeps its own `runs/<name>/run.log` beside its results (see [EVAL.md](EVAL.md)).

## Input format

```json
{"session_id": "s1", "user_id": "alice", "started_at": "2026-03-01T10:00:00",
 "turns": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
```

- Turn ids default to `<session_id>:t<index>`. A turn may carry its own `id` (benchmark adapters use this to
  keep gold-evidence ids).
- `ts` per turn is optional and defaults to the session's `started_at`.

## Layout

One package per architecture component. Dependencies point inward: `domain` and `config` depend on nothing,
`storage` depends on `domain`, and the use-case packages depend on interfaces, never on each other's
internals. `app.py` is the only place that wires concrete classes together.

```
src/agent_memory/
  config.py            settings from .env / environment (every knob in one place)
  domain/              data types: Session, Turn, Note, Page, CoreMemory, Claim, Answer
  storage/             one SQLite file; one repository per memory layer over a shared Database
    database.py          connection, WAL, busy timeout, transactions
    transcripts.py       sessions + turns (append-only, BM25)
    notes.py             notes, source links, version history, optimistic concurrency
    representations.py   wiki pages and injected context (versioned)
    graph.py             memory graph: entities, aliases, dated relations, bounded neighbourhood walk
    skills.py            procedural memory: versioned skills (built-in and learned)
    vectors.py           embedding cache + per-user vector index
    runs.py              dreaming runs, processed sessions, scheduler state
    batches.py           deep-pass work waiting on the Batch API (schema v8)
    threads.py           topic threads per chat, and which thread each message is in (schema v9)
    episodes.py          episodes (one per topic of a chat) and storylines across chats (schema v11)
    compactions.py       running summaries of long live sessions, per topic thread (versioned; v10)
    answers.py           answer records for provenance tracing
    forgetting.py        delete a session or user with a full cascade (dry-run capable)
  ingestion/           sessions in (idempotent), live turn logging
  llm/                 LLM interface (base.py) + OpenAI, Claude and offline backends; batch.py: deferred calls
  embeddings/          Embedder interface + OpenAI (text-embedding-3-small) and offline embedders; VectorIndex
  retrieval/           hybrid BM25 + vector retrieval, RRF fusion, evidence rendering
  dreaming/            the Dreaming agent
    extraction.py        light pass: extract + reconcile notes per session; an episode per topic
    verification.py      deep pass: verify unconfirmed notes against transcripts (10 per call)
    storylines.py        deep pass: link episodes across chats into storylines (no model call)
    representations.py   deep pass: rebuild wiki pages (5 per call), told by storyline
    skills.py            deep pass: learn skills from rule and preference notes
    skill_gate.py        replay A/B gate (or manual / auto) before a learned skill goes live
    injected.py          deep pass: recompile the injected context within budget
    staging.py           plain-code checks on everything the model proposes
    scheduler.py         when to dream: fixed or adaptive (learned) policy
    deferred.py          a scheduled deep pass through the Batch API: submit, then collect
    saver.py             memory saver: when a live chat is saved (batched)
    dreamer.py           orchestrates the passes
  agent/               answering: answerer, tools, provenance (segments + grounding), compaction,
                       topic threads (threads.py)
  tracing.py           pipeline trace: one event per step, stored with each answer, streamable
  api/                 HTTP API (FastAPI): schemas, routers per resource, problem+json errors, auth, jobs,
                       server-sent events (streaming.py)
  ui/                  web console (static HTML, CSS and JS; a client of the API)
  eval/                LongMemEval and LoCoMo: dataset, systems, grader, metrics, statistics, runs, reports
  app.py               composition root (MemorySystem) + parallel runner for many users
  cli.py               thin command-line layer over MemorySystem
skills/                built-in skills (one SKILL.md per skill)
evals/                 evaluation configs (TOML): full runs, quick check, ablations, offline smoke tests
scripts/demo.py        scripted walkthrough (separate processes, one database)
docs/                  architecture notes, diagrams, API.md, openapi.json, RESULTS.md, IMPROVEMENTS.md
runs/                  evaluation results, one folder per run (answers, grades, report, logs); memory databases git-ignored
examples/              sample sessions
tests/                 offline test suite
```

## Performance

- **Model calls overlap.** Deep-pass steps make their model calls in parallel (`AGENT_MEMORY_CONCURRENCY`),
  then apply results in order on one connection, so the output is identical to a sequential run. A test
  checks this.
- **Users run in parallel.** `dream --all-users` and `app.for_each_user` process users concurrently. Each
  worker has its own SQLite connection to the same file; WAL mode lets them read concurrently, and a busy
  timeout queues their writes.
- **Embeddings are batched and cached** by content hash, so identical text is never embedded twice.
- **Vector search is an exact numpy scan** with an O(n) top-k selection.
- **SQLite runs in WAL mode with `synchronous=NORMAL`** for fast commits.
- **The light pass for one user stays sequential.** A later session can supersede an earlier one, so order
  matters.

## Cost and runtime

- Ingestion and dreaming make one model call per session (light pass), plus calls for verification, pages and
  the injected context (deep pass). In a live chat the light pass runs per batch (about one call per 8
  exchanges), not per reply.
- An answer is one call, plus up to `AGENT_MEMORY_MAX_TOOL_ROUNDS` extra tool rounds (default 1), plus one
  grounding call on the small model unless `AGENT_MEMORY_VERIFY_CLAIMS=0`. The console shows each reply's
  calls and tokens.
- `dream` prints token usage per route, including cache reads, so real costs show up as you run.
- `agent-memory eval plan` estimates the tokens of a benchmark run before anything is spent. Measured on the
  first real runs: building memory for one LoCoMo conversation takes 12 to 19 minutes and about 0.35M input
  tokens; an answer from ours takes about 10 s and 15k input tokens. Details in
  [docs/RESULTS.md](docs/RESULTS.md#time-and-cost).

## Branches

- `main` holds releases.
- `development` is the integration branch.
- Each piece of work happens on a `feature/*` branch and is merged into `development` with a merge commit.
