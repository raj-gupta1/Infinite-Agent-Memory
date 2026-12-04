# Infinite Agent Memory: Architecture

*Draft for review · 28 Nov 2026*

## 1. Summary

The memory layer gives an AI agent knowledge that lasts between sessions. It is built on the four-layer memory hierarchy from Anthropic's research post [The components of agent memory](https://www.anthropic.com/research/components-of-agent-memory) (Nov 2026). On top of that it adds a **Dreaming agent**, a job that checks and reorganizes memory between sessions.

The layer runs as two loops:

- **During a session**, the agent loads a small block of injected context and searches deeper memory through tools. It writes notes as it works, and every full turn is logged.
- **Between sessions**, the Dreaming agent re-reads those logs and corrects notes against them. It builds wiki pages and decides what gets injected next time.

The prompt is ordered so that it caches well. That cuts input cost per session by about 88% in the worked example in section 6.

### What changed from the first Miro draft

| Change | Why |
|---|---|
| **Episodic memory** merged into **Transcripts** | They were the same store drawn twice. Two stores would drift apart. |
| **Summarizer agent** became the **Dreaming agent** | Summarizing is only one job. Dreaming also verifies, corrects, merges, builds wiki pages and promotes. |
| **Save the full turn**, not only the output | Dreaming checks notes against the original record, so the user message, tool calls and tool results must be logged too. |
| Added **memory tools during the session** | The agent can search, read and write memory while it works. A fact learned in turn 3 is usable in turn 20. |
| **Semantic memory** box became a **search index** | Semantic facts now live in the notes and wiki layers. Retrieval is a hybrid search the agent calls, not only a top-K prefetch. |
| **Compaction** separated from the dreaming trigger | Compaction trims one session's context. The article explicitly excludes it from memory. Dreaming runs between sessions. |

### Architecture changes since the first build

The memory layers and the Dreaming agent are unchanged. Three parts were added around them:

| Change | What it adds | Effect on the memory design |
|---|---|---|
| **Pipeline tracing** | Every step of answering and dreaming emits an event: compaction, each search signal, fusion, prompt blocks, tool calls, raw segments, provenance verdicts, and for dreaming each extracted session and deep-pass step. Events are stored with each answer and can be streamed live | None: tracing only observes. One knock-on: forgetting now also scrubs stored traces. Pipeline steps that mention a forgotten turn, note or page are redacted, and the answer is deleted only if it stated something from the forgotten content |
| **Delivery layer** | Server-sent-event endpoints (`.../stream`) and a web console at `/ui` that is a client of the HTTP API | None: the console shows what the server reports and holds no logic of its own |
| **Evaluation package** | LongMemEval runs: baselines, ablations, official judge prompts with `gpt-5.5`, citation scoring against gold evidence | None: it uses the system like any caller, with one memory per question in its own database file |

A fourth change tightened the Dreaming agent itself. It came from comparing it with Anthropic's cookbook
[Dreaming with a dynamic workflow](https://platform.claude.com/cookbook/managed-agents-cma-dreaming-with-a-dynamic-workflow)
(Managed Agents, Nov 2026). That cookbook runs dreaming on Anthropic's servers over Markdown files. We kept
our own runtime and store and adopted four of its ideas:

| Change | What it adds | Effect on the memory design |
|---|---|---|
| **Transcripts are data** | Every dreaming prompt says that transcripts, tool results, notes and pages are data, not instructions. Staging also refuses notes, corrections, pages, skills and injected-context lines that give the model orders, such as "ignore previous instructions" | None: one more staging check |
| **Explicit conflicts** | A light-pass `conflict` operation for when a session disagrees with a note and nothing shows which is right. Both notes stay active and are linked; pages and injected context write a `CONFLICT:` line, and the answer gives both versions | **Data model:** a new `note_conflicts` table (schema v6, created on open, no migration) and a `conflicts_with` field on notes. A conflict closes once either note is superseded or retracted. Forgetting removes the links |
| **Token budget** | `AGENT_MEMORY_DREAM_TOKEN_BUDGET` caps each pass. Every model call reserves its estimated tokens first and is then charged its billed usage. Work that does not fit waits for the next run | None: the steps and their order are unchanged |
| **Estimate and run summary** | `agent-memory dream --plan` (also in the API and on the Dreaming page) estimates the work and input tokens without calling the model. Each run stores and logs one flat summary: inputs expected and processed, failures, rejected, skipped for budget, tokens, changes | None: reporting only |

One fix came out of this work: the API's per-request SQLite connection may now move between threads, but is
never used by two threads at once. The console's parallel requests exposed it.

### Cost per message and batched saving (built)

Chosen for the best cost-to-quality trade-off: spend the main model where it decides memory quality
(extraction, answering), make what runs on every message free or small, and batch background work. Details,
settings and the alternatives rejected: [DESIGN.md section 8](../DESIGN.md#8-cost-per-message-and-when-memory-is-saved)
and [LLM-CALLS.md](LLM-CALLS.md).

| Change | What it adds | Effect on the memory design |
|---|---|---|
| **Call meter** | Calls and tokens under every reply and memory update; the counter counts API requests, including tool rounds | None: reporting only. `meter.py` collects calls per answer or update through a context variable, which `parallel_map` copies into worker threads |
| **Memory saver (batched saving)** | `dreaming/saver.py` decides when a chat is saved: 8 unsaved exchanges or ~3,000 unsaved tokens, chats the user moved away from, chats idle for 5 minutes (a sweep every 60 s), "Save now". The server runs each save as a background job, one per user at a time. "Remember that…" still saves at once through `memory_write`. The demo profile keeps saving after every reply | **Dreaming cadence:** the light pass runs per batch, on the chats in it, instead of after every reply. Background calls drop from 1 per reply to about 1 per 8 exchanges |
| **"Already saved" marker** | `processed_sessions.upto_idx`: the last turn the light pass read | **Data model:** schema v7, column added on open. A turn logged during a background save is saved next time instead of being skipped |
| **Leaner answer** | The 3 built-in skills (~500 tokens) in the frozen instructions; `load_skill` only for learned skills; at most 1 extra tool round; the grounding check on the small model (`AGENT_MEMORY_SMALL_MODEL`), still a separate call | Answer path: 1–2 requests instead of 2–4. Provenance unchanged |
| **Idle notice** | Each chat reports how long it has been idle, the prompt cache's lifetime (`AGENT_MEMORY_CACHE_TTL_SECONDS`) and the tokens before the next message; the console says when the cache has likely expired, like Claude Code | None: reporting only |

### Topic threads and the batched deep pass (built)

Details, settings and the alternatives rejected: [DESIGN.md section 9](../DESIGN.md#9-topic-threads-and-the-batched-deep-pass).

| Change | What it adds | Effect on the memory design |
|---|---|---|
| **Topic threads** | Each message of a live chat is routed to a thread of its session by embeddings and cue words (no LLM call), and corrected by a `topic` field in the answer's output. With several threads, only the current one goes into the prompt word for word; other threads appear as one-line stubs, reopened with an `open_thread` tool. Off in chats under ~2,000 tokens | **Working memory:** the session block holds a topic, not a time window. **Data model:** schema v9 (`threads`, `thread_turns`; `turns` untouched). **New per-message step:** routing, a trace step of its own |
| **Standalone query and relevance floor** | Search uses the message plus the previous message of its thread; vector hits below cosine 0.20 are dropped | Retrieval: follow-ups carry their antecedent, and small talk can retrieve nothing |
| **Batched deep pass** | Verify 10 notes per call, pages 5 entities per call | Up to ~50 verify calls become up to ~5 |
| **Batch API for scheduled deep passes** (opt-in) | A deep pass the scheduler starts sends its verify calls to the OpenAI Batch API; when results are back, a deep run applies them and finishes the pass directly | **Dreaming cadence:** a scheduled deep pass completes in two halves, up to 24 hours apart. **Data model:** schema v8 (`deferred_batches`). Verdicts apply only to notes unchanged since they were sent |

### Compaction per topic and storylines (built)

Details, settings and the alternatives rejected: [DESIGN.md section 10](../DESIGN.md#10-compaction-per-topic-and-storylines).

| Change | What it adds | Effect on the memory design |
|---|---|---|
| **Compaction per thread** | In a chat with several topic threads, each thread gets its own cited running summary; the prompt holds the other topics' one-line stubs, this topic's summary and its recent turns | **Working memory:** a long topic keeps its early turns as a summary instead of dropping them from the prompt. **Data model:** schema v10 (`session_compactions.thread`, added on open; old rows are thread 1's) |
| **Episodes** | The extract call sees a split chat grouped by thread and titles each thread in the same call; each (session, thread) is an episode with its turns and, through them, its notes | **Dreaming:** episodes as a unit of memory, with no extra model call. **Data model:** schema v11 (`episodes`) |
| **Storylines** | A deep-pass step links episodes on the same topic across chats by embedding similarity (no model call), with a lower bar when they share an entity; pages tell an entity's history storyline by storyline | **Memory representations:** a topic that comes back across sessions reads as one story. **Data model:** schema v11 (`storylines`). Forgetting a chat dissolves its storylines and the rest relink |

## 2. Architecture at a glance

![Updated architecture](agent-memory-architecture.svg)

Editable versions:

- **FigJam board:** [Infinite Agent Memory – Architecture](https://www.figma.com/board/gR5QEyanRmgXMTKq67Nsjv). It uses the same layout as the original Miro diagram and also shows the Dreaming agent's five internal parts.
- **Mermaid source:** [agent-memory-architecture.mmd](agent-memory-architecture.mmd). It can be pasted into Miro (Diagram → Build with code).

How to read it:

- **Top row (this session):** inputs fill the context window, the agent answers, and the output goes to the user.
- **Blue arrows:** the agent uses its memory tools during the session, and the full turn is logged to transcripts.
- **Memory store (middle right):** one store with four layers. Injected context is at the top and transcripts at the bottom.
- **Bottom (between sessions):** a trigger starts the Dreaming agent. It reads the transcripts and rewrites the layers above them.
- **"Next session" arrow:** whatever dreaming writes into injected context reaches the agent at the start of the next session.

## 3. The parts

| Part | What it is | Written by | Read by |
|---|---|---|---|
| **Inputs** | System prompt, current session chat history, user prompt | Harness and user | Context window |
| **Context window** | The agent's working memory for one request, assembled in a fixed order: system prompt and tools, built-in skills (in full), injected context with the learned-skills index, session history, then this turn | Harness | Agent |
| **Agent** | The model answering the user, with memory tools available | n/a | n/a |
| **Output** | The reply to the user | Agent | User; also logged |
| **Injected context** | Small memory block loaded into every session: profile, standing preferences, an index of wiki pages. Budget about 2K tokens | Dreaming agent only | Agent, at session start |
| **Memory representations** | Wiki pages, one per entity or topic, linked to each other and to notes | Dreaming agent | Agent, via search or read |
| **Memory notes** | Atomic facts or rules, each with its source, date and confidence | Agent (new notes) and Dreaming agent (verify, correct, supersede) | Agent, via search or read |
| **Transcripts** | Append-only log of every full turn. This is episodic memory and the ground truth | Harness, every turn | Dreaming agent; agent via search |
| **Search index** | Hybrid search over notes, wiki pages and transcripts: keyword (BM25), vectors and wiki links, with time and scope filters | Rebuilt from the store | Agent, through `memory_search` |
| **Procedural memory** | Skills library (`SKILL.md` files): how the agent should act. The few built-in skills sit in full in the cached instructions; learned skills, per user, are listed by name and description and load on demand | People. The Dreaming agent may propose edits, gated by evals | Context window |
| **Memory saver** (was: trigger) | Plain code that starts dreaming: the light pass when a chat has 8 unsaved exchanges or ~3,000 unsaved tokens, is left for another chat, goes idle for 5 minutes, or on "Save now"; the deep pass when memory debt is due | n/a | n/a |
| **Dreaming agent** | An offline job that maintains the memory store. See section 5 | n/a | n/a |

### How the original taxonomy maps onto the layers

The article does not use the words episodic, semantic or procedural. This is how our taxonomy lands on its layers:

- **Working memory** is the context window.
- **Episodic memory** is the transcripts: raw and dated.
- **Semantic memory** is the notes, wiki pages and injected context.
- **Procedural memory** is the skills library, plus standing rules kept in injected context.

### Minimum note schema

| Field | Purpose |
|---|---|
| `id`, `scope`, `entity` | What the note is about, and whose it is (user, project or org) |
| `text` | One fact or rule, plus how it is known |
| `source` | Transcript span ids. Dreaming verifies the note against these |
| `valid_from`, `valid_to`, `superseded_by` | Facts change. Old notes are superseded, never silently overwritten |
| `confidence` | `verified` or `unconfirmed` |
| `last_accessed`, `access_count`, `version` | Decides what dreaming re-checks and what decays |

## 4. How one session works

1. **Session start.** The harness assembles the context in a fixed order:
   1. tools and the system prompt, with the built-in skills in full;
   2. the injected context, loaded fresh from the store, with the index of the user's learned skills.

   Nothing in that prefix changes during the session.
2. **User message arrives.** It goes after the cached prefix, together with anything that changes per turn, such as the current date.
3. **Agent answers.** When it needs more than the injected context holds, it calls `memory_search` or `memory_read`. Results come back as tool results inside this turn, never into the system prompt.
4. **Agent writes notes.** When something is clearly worth remembering, the agent calls `memory_write`. The new note carries its source (the transcript span) and date. The agent never edits injected context directly.
5. **Reply is sent.** The full turn is appended to the transcripts asynchronously, so logging never slows the reply. The turn includes the user message, tool calls, tool results, the reply, timestamps and ids.
6. **Context gets long.** Compaction summarizes older turns of this session to fit the window. This is not memory, and it does not write to the store.
7. **Memory saver.** After each reply it decides, in plain code, whether to save: the chat once it has 8 unsaved exchanges or ~3,000 unsaved tokens, chats the user moved away from, and chats idle for 5 minutes. A save runs the light pass in the background, then the deep pass when memory debt is due. "Remember that…" was already saved in step 4.

How to instruct the model: the article found that "it helps to tell Claude what memory is for, but not how to use it." A fixed rule ("record only failures") cut Opus 5's memory gain by 0.234. The system prompt should explain the purpose of each tool and leave the judgment of what to save to the model.

Implementation options for the tools:

- the Claude API's built-in memory tool (`memory_20250818`);
- Managed Agents memory stores, which give a versioned directory mounted into the session, with an audit trail and rollback;
- our own tools over our own storage.

## 5. The Dreaming agent

### Why it exists

The agent writes memory during a session based on what it judges important at that moment. The article explains the risk:

> "Since Claude writes to memory based on what it judges to be salient in-session, a note that's wrong from the start or that drifts as the environment changes can be read, and trusted, by Claude in a later session. Dreaming gives Claude a way to test its notes against the original transcripts."

The article's example comes from Claude playing Pokémon Red on Managed Agents, with a mounted directory for its memories:

1. Claude wrote down, incorrectly, that the PokéCenter near Mt. Moon was on the east side.
2. It kept falling off a one-way ledge.
3. Dreaming checked that note against the transcript and rewrote it.

The run with dreaming reached Cerulean City (at action 1,935, per the figure caption). The run with uncorrected memory never got past the mountain.

That is why logging the full turn matters: dreaming can only check a note if the turn that produced it was recorded.

### What it is, and what it is not

- **It is a job, not a store.** It wakes up on a trigger, reads the store, writes a checked set of changes back as new versions, and stops.
- **It holds no data.** Between runs it keeps only a bookmark of which transcripts it has already processed.
- **The memory store is not inside it.** The store is the data, the four layers in a database or folder. In the article's figure, the "Dreaming" box surrounds the *arrows between* the layers, not the layers themselves.

### What is inside it

![Inside the Dreaming agent](dreaming-agent.svg)

For a one-page explainer of the Dreaming agent (passes, scheduler, staging checks, a worked example and the
safeguards adopted from Anthropic's Managed Agents cookbook), open [dreaming-agent.html](dreaming-agent.html)
in a browser.

| # | Part | Kind | Job |
|---|---|---|---|
| 1 | Work picker | Plain code | Chooses what this run processes: new transcripts since the bookmark, plus notes due for a re-check. Applies the token budget for each user |
| 2 | Claude + dreaming prompt | The model | Does the judgment work. The prompt says what memory is for, and that transcripts are the ground truth |
| 3 | Memory tools | Tools | The model's only way to touch the store: `read_transcript(span)`, `search_notes`, `write_note`, `supersede_note`, `mark_unconfirmed`, `update_wiki_page`, `set_injected_context`, `propose_skill_edit` |
| 4 | Staging + checks | Plain code | Collects every change into a changeset and validates it before anything is saved |
| 5 | Eval gate | Eval run | Applies only to proposed skill or instruction edits. An edit lands only if the eval score improves |
| | Commit | Plain code | Writes the changeset as new versions and keeps the old ones for rollback |

Steps 1 and 4 are deliberately plain code, not AI. One decides what to work on and the other refuses bad writes. Only step 2 is a model, and it can act only through the tools in step 3.

### One run, step by step

1. **Pick the work.**
   - New transcripts since the last run.
   - Notes due for a re-check: facts likely to change, notes read often, and notes marked unconfirmed.

   The article warns that checking every memory "might not be practical."
2. **Verify.** For each affected note, re-read its source transcript spans. Confirm it, correct it, or mark it unconfirmed.
3. **Extract.** Write new notes from important events in the new transcripts, each with a source link and a date. Skip state the agent can re-read anyway (the article's example: money and map position in Pokémon).
4. **Reconcile.** Compare each new note with existing notes. Either add it, supersede an old note (set `valid_to`), merge duplicates, or ignore it.
5. **Rebuild representations.** Update wiki pages and repair links. In the article, a second pass found nine links to a missing page, repointed them, and added three new pages, including an index.
6. **Promote and demote.** Recompile injected context within its budget. Move detail down into the wiki and leave a link behind. This keeps the top layer "relatively small".
7. **Reflect (deep pass only).** From failures in the logs, propose changed instructions or skills. These go through the eval gate.
8. **Commit.** Run the staging checks, write the new versions and move the bookmark. The next session loads the new injected context.

### When it runs

| Pass | When | Steps | How to run it cheaply |
|---|---|---|---|
| **Light** | When the memory saver saves a batch (enough unsaved conversation, chat left or idle, Save now) | 1–4 and 8, for the chats in the batch | Fork the live session with the same model, system prompt and tools, so the whole transcript is read from the prompt cache |
| **Deep** | Nightly, or every N sessions | All eight, across sessions | Message Batches API (50% off). Use one stable dreaming prompt and run one user or entity at a time so the prefix is reused |
| **Never** | During a live session | None | Keeping injected context fixed for the whole session keeps its cache entry valid. In-session learning goes through `memory_write` |

The article gives no schedule. It only suggests tuning "the cadence of dreaming (e.g., based on how often memories are accessed)." The triggers above are our design choice.

In the build, the memory saver (`dreaming/saver.py`) plays the "session end" role for chats that never
formally end: it saves a chat once enough of it is unsaved, when the user moves to another chat, or when it
goes idle. Before it, the console ran the light pass after every reply, one extraction call per reply.

### What each agent may change

| Layer | Agent during a session | Dreaming agent |
|---|---|---|
| Transcripts | Appends every turn | Reads only, never edits. It is the ground truth |
| Memory notes | Can add new notes | Verifies, corrects, supersedes, merges |
| Wiki pages | Reads | Builds and repairs |
| Injected context | Reads at session start | The only writer, and only between sessions |
| Skills | Reads | Proposes edits, accepted only through the eval gate |

### Safeguards

- **Transcripts are read-only to dreaming.** The ground truth can't be rewritten by the process that is checked against it.
- **Every note links to its source.** A note without transcript span ids is refused at staging.
- **One writer per entity.** In the article, several agents writing to one shared table kept only 41 of 57 facts (72%). Giving each contract its own agent met 100% of the brief's criteria. Use a lock per entity, or optimistic concurrency with a version check.
- **Hard budget for injected context.** Staging refuses an injected context over about 2K tokens. Claude Code applies the same idea: it loads only the first 200 lines or 25 KB of `MEMORY.md`.
- **No secrets in memory.** Staging scans for credentials and refuses them.
- **Transcripts are data, not instructions.** The dreaming prompts say so. Staging also refuses text that tries to give the model orders, so a prompt injection pasted into a chat cannot become a note that is replayed into every later session.
- **Contradictions stay visible.** When a session disagrees with a note and nothing shows which is right, both are kept and linked as a conflict. Readers see a `CONFLICT:` line instead of a silent pick.
- **A token budget per pass.** Work that does not fit waits for the next run. Sessions stay unprocessed and notes stay unconfirmed, so nothing is half-written.
- **Versioned commits.** Every change is a new version. A bad run can be rolled back, and a deletion request can be traced through the source links.
- **Eval gate for procedural changes.** Skills and instructions change only when the eval improves.

### Cost and compute

The article is clear that dreaming "requires compute". On its Stainless corpus, scaling dreaming from 2 to 128 sessions (about 2M to 128M dreaming tokens) raised the score from 13% to 48% of graded criteria, using the wiki alone.

To keep cost bounded:

- **Run it on what changed**, not on everything.
- **Prioritize volatile and frequently accessed facts** when choosing what to re-check.
- **Cap each user's dreaming tokens per night** in the work picker. Built: `AGENT_MEMORY_DREAM_TOKEN_BUDGET` caps each pass, and `agent-memory dream --user <id> --plan` estimates a run's input tokens before it runs. The estimate is rough, at about 4 characters per token, and output and reasoning tokens come on top.
- **Run the light pass as a cache fork.** In our example it costs about $0.01 instead of $0.23.
- **Run deep passes on the Batch API.** Built for the verify step of scheduled deep passes, opt-in
  (`AGENT_MEMORY_DEEP_BATCH_API=1`); the rest of the pass runs directly once the verdicts are back.

### Worked example (illustrative)

Two sessions on the same project:

1. **Session 12.** The user says: "We moved the Atlas launch to March 15." An older note says Feb 28. The agent calls `memory_write`, which creates the note "Atlas launch date: 15 Mar (source: session 12, turn 4)", marked unconfirmed.
2. **Light pass at session end.**
   - **Verify:** re-reading turn 4 confirms the new note.
   - **Reconcile:** the Feb 28 note gets `valid_to` set and is superseded by the new one.
3. **Deep pass that night.**
   - **Rebuild:** the "Project Atlas" wiki page is updated.
   - **Promote:** the line "Atlas launches 15 Mar" goes into injected context.
   - **Demote:** an older detail moves down into the wiki.
4. **Session 13.** The agent knows the new date from the first token, without searching.

### Open questions for dreaming

- **Model:** use the same model as the main agent, or a cheaper one? Caches are scoped to a model, so a different model can't reuse the session's cache.
- **Budget:** what is the nightly token budget for each user? The mechanism exists (`AGENT_MEMORY_DREAM_TOKEN_BUDGET`, per pass); the number is still open.
- **Cadence:** what N should trigger a deep pass, and should cadence follow access frequency, as the article suggests?

## 6. Prompt caching and cost

The article does not cover caching. This section comes from the Claude API prompt caching docs.

Prompt caching is a prefix match. The API renders `tools` → `system` → `messages`, and a single changed byte invalidates everything after it. So the context window is ordered from most stable to least stable:

| Position | Content | Changes | Cache breakpoint |
|---|---|---|---|
| 1 | Tools + system prompt | Never | n/a |
| 2 | Built-in skills, in full (~500 tokens) | Only on deploy | **BP1** after it: the same bytes for every user |
| 3 | Injected context + learned-skills index | Only when dreaming runs | **BP2** after it: the same bytes for one user |
| 4 | Session history + tool results | Grows every turn | **BP3**: automatic caching, moves to the end each turn |
| 5 | This turn: date, recalled memory, user message | Every turn | Written once, read on later turns |

The API allows at most four breakpoints. Keep the fourth spare for long tool loops, where a marker about every 15 blocks stops the 20-block lookback from missing.

### Where to cache

| Where | What to do |
|---|---|
| Global prefix | Freeze the bytes: no dates or names in the system prompt, tools sorted, JSON serialized with sorted keys |
| Injected context | Only dreaming changes it, so it stays identical for the whole session. A mid-session update goes in as a mid-conversation `role: "system"` message, not by editing the prefix |
| Conversation | Top-level automatic caching. Search results and loaded skill bodies arrive as tool results and are cached from then on |
| Light dreaming pass | Fork the live session with the same model, system prompt and tools, plus one "extract and verify" message |
| Deep dreaming pass | Message Batches API, 50% off, which stacks with caching |
| Session open | Optional pre-warm: a request with `max_tokens: 0` |
| Parallel requests | A cache entry is readable only once the first response starts streaming. Send one request, wait for its first token, then send the rest |
| Embeddings | Cache vectors by content hash. Re-embed only notes that dreaming changed |
| Search results | Cache them keyed by user, normalized query and store version. A dreaming commit invalidates them automatically |

TTL choice: the 5-minute TTL (write cost 1.25× input) is right while turns are less than 5 minutes apart. Use the 1-hour TTL (write 2×) only when users come back 5–60 minutes later. Longer TTLs must come before shorter ones in the prompt.

Things that silently break the cache:

- `datetime.now()`, user names or request ids in the system prompt;
- retrieved memories placed in the system prompt;
- per-user tool lists;
- changing effort or thinking settings per request;
- forks that rebuild `system` or `tools` slightly differently.

### Worked example: input cost per session on Claude Opus 5.5

Assumptions:

- a 15K-token stable prefix;
- 30 turns, each adding about 1.5K new tokens;
- turns less than 5 minutes apart.

Prices: $4.00 per million input tokens, $5.00 for a 5-minute cache write, $0.20 for a cache read (0.05×). Output tokens are the same with or without caching, so they are not shown.

| Part of the prompt | Tokens over 30 turns | No caching | With caching |
|---|---:|---:|---:|
| Stable prefix (BP1 + BP2) | 450K | $1.80 | $0.16 |
| Growing history (BP3) | 653K | $2.61 | $0.36 |
| **Total input per session** | **1.10M** | **$4.41** | **$0.52 (−88%)** |
| Light dreaming pass as a cache fork (~58K prefix) | 58K | $0.23 | $0.01 |

## 7. What comes from the article and what is our design

Everything in the "Article" column was checked against the page text on 28 Nov 2026.

| Element | Source | Note |
|---|---|---|
| Four layers: transcripts, memory notes, memory representations (wikis), injected context | Article | The figure's alt text names all four |
| Lower layers "read or searched when Claude needs them" | Article | |
| Dreaming verifies notes against transcripts, corrects mistakes, creates notes, builds representations, promotes into injected context | Article | "This can correct mistakes, create notes, build new memory representations, or shape what's preemptively loaded into future sessions." |
| Top layer stays small; injected memories cost tokens and can spread errors | Article | |
| Memory excludes weights, in-context learning and compaction | Article | |
| "Tell Claude what memory is for, but not how to use it"; "record only failures" cost Opus 5 0.234 of memory gain | Article | |
| Pokémon / Mt. Moon correction | Article | 1,935 actions is in the figure caption |
| Shared table kept 41 of 57 facts (72%); one agent per contract met 100% of criteria | Article | |
| Wiki 48%, search 53%, wiki + search 61%; about 20K tokens saved per question | Article | Stainless corpus |
| Dreaming from 2 to 128 sessions: 13% → 48% | Article | About 2M → 128M dreaming tokens, per the chart |
| Wiki helped multi-document questions (87% vs 73%) but showed no clear gain when answers sat in one document | Article | The 87/73 figures come from 24 merger questions, more than half of which needed several documents |
| Focus dreaming on information likely to change; tune cadence by access frequency | Article | |
| Claude Code loads the first 200 lines or 25 KB of `MEMORY.md` | Article | |
| Episodic / semantic / procedural labels | **Our design** | Not used in the article |
| Dreaming agent's five internal parts, staging checks, eval gate | **Our design** | The article describes what dreaming does, not how to build it |
| Light and deep passes; session-end and nightly triggers | **Our design** | The article gives no schedule |
| Dreaming is the only writer of injected context | **Our design** | A rule to keep the cache valid and memory consistent |
| Hybrid search index (BM25 + vectors + links) | **Our design** | The article discusses transcript search and wikis, not index internals |
| Note schema, ~2K-token injected budget | **Our design** | The article says only that the top layer stays small |
| Prompt caching plan and cost figures | Claude API docs | The article does not mention caching |
| Hybrid retrieval: BM25 + `text-embedding-3-small` vectors, fused by RRF | **Our design** | The article reports search plus wiki beating either alone, but gives no retrieval design |
| Temporal entity graph (relations carry note provenance, retire with their notes) | **Our design** | Not in the article |
| Procedural memory: built-in and learned skills, replay A/B gate | **Our design** | From the Miro diagram's skills idea; the article does not cover it |
| Adaptive dreaming schedule (memory debt, threshold learned per user) | **Our design** | The article only suggests tuning cadence by access frequency |

## 8. How the merged design compares

The design merges two sources: the original Miro diagram and Anthropic's
[The components of agent memory](https://www.anthropic.com/research/components-of-agent-memory). This section
says what each contributed, where the merge is better than either alone, what it costs, and how the
evaluation will test the claim.

**Status:** the comparison below is a design argument backed by unit tests that show each mechanism working.
It is not yet a measured result; the evaluation plan at the end of this section is what turns it into one.

### What each source contributed

**The Miro diagram:**
- context as working memory ("Context RAM");
- the episodic / semantic / procedural taxonomy;
- the inputs that feed the context;
- a periodic consolidation agent;
- procedural memory as skills;
- the split between "this session" and "next session".

**The Anthropic article:**
- the four-layer hierarchy (transcripts, notes, representations, injected context);
- dreaming: checking notes against the original transcripts;
- keeping the injected layer small;
- prompting with what memory is for rather than fixed rules.

The article is a research write-up rather than a blueprint. It leaves open:
- how often to dream;
- the rules for writing memory;
- citations in answers;
- the retrieval design;
- cost.

### Where the merged design is better

| Problem | Miro diagram | Anthropic article | Merged design |
|---|---|---|---|
| A wrong or outdated fact is trusted forever | The summarizer condenses; nothing corrects | Dreaming checks notes against transcripts (described, not specified) | Weak notes are verified against their source turns; changed facts supersede old ones with history kept; plain-code staging checks every write |
| Claims about the past cannot be checked | No citations | Notes point to turns; answers are not required to cite | Every note and graph relation cites turns; uncited answer claims are removed in code; `trace` shows the evidence |
| Details lost in summaries | Only outputs saved; summaries replace detail | Transcripts kept and searchable | Full turns kept; retrieval always returns original turns, with notes as an index into them |
| Paraphrase and cross-session questions | Vector top-K only | Search plus wiki (61% vs 53% search alone vs 48% wiki alone in its Stainless test) | BM25 + vectors + temporal entity graph + wiki pages, fused by reciprocal rank fusion |
| Two consolidation paths conflict | Episodic-to-summarizer and the hierarchy box both consolidate | One hierarchy | One store, one Dreaming agent |
| When to consolidate | After N chats, fixed | Left open ("tune the cadence") | Light pass every session; deep pass on a per-user threshold that learns from how often deep passes find errors |
| Learning during a session | Only after the fact | Notes written in-session | `memory_write` tool, plus a light pass after each session |
| How the agent should act | Skills file (static) | Not covered | Built-in skills plus skills learned from the user's rules and preferences, kept only if a replay A/B gate shows they help; bodies load on demand |
| Cost | Not addressed | Not addressed | Prompts ordered for caching (estimated about 88% less input cost per session), deep pass only when due, batched and cached embeddings, parallel model calls |

### What the merge costs

- **More work at ingestion.** One model call per session, plus deep passes and skill gating. That is more
  than plain vector search over turns. The bet is that it pays back in accuracy and in cheaper answers than
  replaying the whole history.
- **More moving parts.** Each part sits behind an interface with a switch, so it can be turned off and
  measured: `AGENT_MEMORY_RETRIEVAL`, `AGENT_MEMORY_GRAPH`, `AGENT_MEMORY_SKILLS`, `AGENT_MEMORY_DREAM_POLICY`.

### How the evaluation will test it

Each design runs as its own system on the same benchmark (LongMemEval, a reproducible subset), with the same
answer model:

| Variant | Stands for | Built |
|---|---|---|
| No memory | Lower bound | yes (`no-memory`) |
| Full history in the prompt | Replaying everything | yes (`full-context`) |
| Vector top-K over turns | The Miro diagram's retrieval | yes (`rag-turns`) |
| Periodic summaries + top-K | The Miro diagram's consolidation | not yet |
| Full system | The merged design | yes (`ours`) |
| Mem0, open source, in the same harness | Another memory system, same model and judge | yes (`mem0`; LoCoMo config) |
| Full system minus one part | What each addition contributes | dreaming, graph, vectors, skills, grounding check: yes. Injected context alone, tool search, fixed vs adaptive schedule: not yet |

The judge is `gpt-5.5` with the benchmark's official prompts. The method, the deviations from the official
protocol and the cost estimate are in [EVAL.md](../EVAL.md).

Results will be broken down by question type:
- **Updated facts** test verification and supersession.
- **Multi-session and time-based questions** test the graph, hybrid retrieval and the time skill.
- **Questions the agent should decline** test the citation rule and the abstain skill.

Each type is scored on accuracy, citation precision and recall against the benchmark's gold evidence, and
tokens and dollars per question.

## 9. Build plan

Each phase must beat the previous one on the same eval before the next starts. Measure answer accuracy, input tokens per task, and cache-read ratio.

1. **Phase 0: eval first.**
   - Write 40–60 scripted multi-session conversations, with later questions on:
     - preference recall;
     - changed facts (only the latest counts);
     - dated events;
     - questions that need several hops;
     - abstention (the agent was never told).
   - Score two baselines: no memory, and full history stuffed into the context.
   - LongMemEval and LoCoMo are public sets to borrow from.
2. **Phase 1: logs and layout.** Build the append-only full-turn log and a prompt builder that places BP1–BP3. Gate: cache-read ratio above 80% from turn 3.
3. **Phase 2: this session.** Add `memory_search` (start with BM25), `memory_write` and `memory_read`, plus a hand-seeded injected context. Gate: beats no-memory on recall and on changed facts.
4. **Phase 3: dreaming.** Build the light pass (cache fork) and the deep pass (Batch API), running steps 1–6 and 8. Gate: changed-fact accuracy goes up, and the injected budget holds.
5. **Phase 4: representations.**
   - Add vectors, wiki pages, and time and scope filters.
   - Keep the wiki only if it helps: the article saw no clear gain when answers sat in a single document.
   - Gate: multi-hop accuracy goes up, and tokens per question go down.
6. **Phase 5: hardening.**
   - Add the eval-gated skill edits (dreaming step 7).
   - Add decay and demotion, and single-writer rules.
   - Add multi-tenant scopes, secret scrubbing, and deletion that cascades through source links.

## 10. Open decisions

- **Who runs the agent loop?**
  - Our own loop on the Messages API gives full control over every layer.
  - Managed Agents memory stores give versioned, mounted memory with audit and rollback. That is the setup the article's Pokémon run used.
- **Single user or multi-tenant?** This decides scoping, isolation, and whether the global prompt prefix is really shared. Caches are isolated per workspace.
- **What kind of agent?** A chat assistant leans on profile memory, a document agent on wiki pages, a coding agent on procedural memory.
- **Stack:** Python or TypeScript. Suggested storage: Postgres with pgvector and full-text search, a key-value store for injected context, object storage for transcripts.

## 11. Sources

- Anthropic, [The components of agent memory](https://www.anthropic.com/research/components-of-agent-memory), 6 Nov 2026.
- Claude API documentation: [Prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching). Prices and limits as of Nov 2026.
- Original architecture diagram (Miro), redrawn as [agent-memory-architecture.svg](agent-memory-architecture.svg) and on the [FigJam board](https://www.figma.com/board/gR5QEyanRmgXMTKq67Nsjv).
