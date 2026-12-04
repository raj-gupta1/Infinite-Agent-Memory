# LLM calls per message: before, and the chosen design

How many model calls one chat message caused, and the design chosen to cut
them with the best cost-to-quality trade-off. Counts in section 1 come from the
code as of `development` at b9ec974, before the changes. Status: **all built**:
the call meter (3.5), the leaner answer (3.1) and batched saving (3.2), see
[DESIGN.md section 8](../DESIGN.md#8-cost-per-message-and-when-memory-is-saved); topic threads
(3.3) and the batched deep pass (3.4), see
[DESIGN.md section 9](../DESIGN.md#9-topic-threads-and-the-batched-deep-pass). Nothing here
was measured with a paid run.

## 1. What ran before

### While you wait (the answer)

| Step | Route | Calls | When |
|---|---|---|---|
| Query embedding | embeddings | 1 embedding request (cached by text hash) | every message — not a chat-model call |
| Compaction | `compact` | 0–1 | only when the session's uncompacted turns exceed 6,000 tokens |
| Answer | `answer` | **1–3** API requests | 1, plus one per tool round (`memory_search`, `load_skill`); at most 2 rounds (`AGENT_MEMORY_MAX_TOOL_ROUNDS`). Each round resends the whole prompt (prompt caching makes the repeat cheaper, not free) |
| Grounding check | `ground` | 0–1 | skipped when the answer makes no memory claims |

**Typical: 2–4 calls in a row, worst case 5.** That matches the 5–19 s
answer times seen so far (baselines: 1 call, 3–5 s).

### After the reply (background)

The console ends every exchange with dreaming in `auto` mode
([ui/app.js:965](../src/agent_memory/ui/app.js#L965)), so memory updates
after each reply:

| Step | Route | Calls | When |
|---|---|---|---|
| Light pass: extraction | `extract` | 1 per session with new turns → **1 per reply** in chat | every reply |
| Note embeddings | embeddings | 1 request for new notes | every reply that adds notes |
| Deep pass: verify | `verify` | **1 per unconfirmed note, up to 50** | when the scheduler's learned threshold trips |
| Deep pass: wiki pages | `page` | 1 per entity whose notes changed | same |
| Deep pass: skills | `skill`, `skill_judge` | a few (candidate + A/B judge) | same, when rule/preference notes changed |
| Deep pass: injected context | `core` | 1 | same |

So a normal message costs about **3–5 calls**, and the message that trips a
deep pass can cost **dozens**, mostly `verify`.

### Measurement (fixed by the call meter)

Before the meter, `UsageLog` added one "call" per `structured()` call, so an
answer with two tool rounds (3 API requests) counted as 1, and only the demo
profile's "How it works" page showed usage. Both are fixed: see 3.5.

## 2. The principle

Spend the expensive model where it decides memory quality, and only rarely;
make everything that runs on every message free or small.

- **Extraction decides memory quality.** It keeps the main model, but runs in
  batches, so it is rare.
- **Checks are narrow.** Grounding ("does this turn support this claim?") and
  topic routing get a small model or no model.
- **Nothing extra while the user waits**, beyond the answer and its
  independent check.
- **Background work nobody waits for** is batched and, when scheduled, sent
  at the discounted batch price.

## 3. The chosen design

### 3.1 While you wait: 1–2 calls (built)

| Change | Before | After | Why it is safe for quality |
|---|---|---|---|
| **Built-in skills in the instructions** | 3 skills behind `load_skill` (an extra round when used) | Their ~500 tokens join the frozen, cached first block; `load_skill` stays for learned skills only | The model sees the same text, earlier and cheaper. Cached, so the extra prefix costs little per message |
| **One search round** | up to 2 `memory_search` rounds | up to 1 (`AGENT_MEMORY_MAX_TOOL_ROUNDS=1`) | The standalone search query (3.3) makes the first-pass evidence better, so a second round is rarely needed. Multi-hop questions still get one follow-up search |
| **Grounding on a small model** | main model | `AGENT_MEMORY_SMALL_MODEL` (a small model from the same provider) | It stays a separate, independent check; it is a narrow yes/no task per claim, which small models do well |
| **Topic routing without an LLM call** | — (not built) | Embedding arithmetic on the vector already computed for retrieval; the answer call labels the topic in a `topic` field of its output | No call added. See 3.3 |

Result: **1 answer call** (+1 only when it searches again) and **1 small
grounding call** when the answer makes memory claims. Typical: 2 calls, one
of them small. Today: 2–4 on the main model.

### 3.2 Saving to memory: batched, not after every reply (built)

| Trigger | What happens |
|---|---|
| "Remember that…" | Saved at once by `memory_write` inside the answer call (exists today). No extra call |
| Enough unsaved conversation (8 exchanges, or ~3,000 tokens of unsaved turns) | Light pass on the unsaved turns: **1 extraction call** for all of them |
| Chat idle for 5 minutes, or you switch to another chat | Same, if at least ~200 tokens are unsaved. Smaller leftovers wait for the next trigger |
| Next session start / nightly sweep | Catches anything still unsaved, so nothing is lost |
| "Save now" button | Runs the light pass immediately |

The decision ("is there enough unsaved conversation?") is a token count on the
server, after each reply. It is free. The trigger moves from the console to
the server, so the API and CLI behave the same.

Why batching is not worse for memory, and often better: the current chat is
already in the prompt, so the conversation loses nothing while turns wait; and
extraction that sees several exchanges at once has the whole arc ("I'm moving
to Pune… actually Bangalore") instead of fragments, which means fewer notes
to correct later.

Small talk needs no filter: it adds almost no tokens, so it never triggers a
save on its own and rides along in the next batch.

**Profiles.** The demo profile (Kalki) keeps saving after every reply, because
the showcase is watching memory change. The "You" profile uses batching; the
latest reply shows `1 exchange not saved to memory yet` with "Save now", or
"Saving to memory…" for a save the reply started.

### 3.3 Topic threads: free in the common case (built)

From [CONTEXT-THREADS.md](CONTEXT-THREADS.md), with the cost choices made:

- **Off in short chats.** Threads switch on once the session passes ~2,000
  tokens. Below that, everything fits and old turns barely distract.
- **Routing by embeddings only.** Compare the message's retrieval vector with
  each thread's centroid. When unsure, continue the current thread (today's
  behaviour).
- **Free correction from the answer call.** The answer's output gets a
  `topic` field (`same` / `new` / `return:<thread>`, plus a short title). It
  costs a few output tokens and fixes any wrong embedding decision from the
  next message on.
- **Standalone search query without an LLM:** the message plus the previous
  user turn of the active thread.

No LLM call is added for topics, in any case.

As built: routing embeds the message on its own (one embedding request, cached by text), since retrieval now
embeds the standalone query instead; in short chats nothing is embedded. The thresholds are starting values,
not tuned. Details and what differs from the design: [DESIGN.md section 9](../DESIGN.md#topic-threads).

Later, also with no call added: each thread is compacted on its own (one `compact` call when a thread passes
the budget, as for a session); the `extract` call titles one episode per thread in its output; and the deep pass
links episodes across chats into storylines with one embedding request, no model call. See
[DESIGN.md section 10](../DESIGN.md#10-compaction-per-topic-and-storylines).

### 3.4 Deep pass: fewer calls, half price when scheduled (built)

| Change | Before | After |
|---|---|---|
| Verify in batches | 1 call per unconfirmed note, up to 50 | 10 notes per call, up to 5 calls |
| Wiki pages in batches | 1 call per changed entity | up to 5 entities per call |
| Scheduled deep pass | direct API | OpenAI Batch API (about half price, results within 24 h) |
| "Dream now" from the console | direct API | unchanged (someone is watching) |

A batch that fails is retried as a batch; notes stay unconfirmed until it
succeeds, as today with the token budget.

As built: verify and pages are batched (`AGENT_MEMORY_VERIFY_BATCH`, `AGENT_MEMORY_PAGE_BATCH`). The Batch API
carries the **verify step** of a scheduled deep pass; pages, skills and injected context run directly once the
verdicts are back, because they depend on them. It is **opt-in** (`AGENT_MEMORY_DEEP_BATCH_API=1`) until it
has run once against the real API, and OpenAI only. See
[DESIGN.md section 9](../DESIGN.md#scheduled-deep-passes-through-the-batch-api-opt-in).

### 3.5 Call meter (built)

Every reply shows a pill such as `2 calls · 9.8k in / 0.5k out`; clicking it
opens a table with each step (answer, grounding check, compaction,
embeddings), its model, calls, input (and how much was cached) and output.
The memory pill next to it adds what the background update cost
(`Remembered: +1 note · 1 call, 3.1k tokens`), and the dreaming pipeline ends
with a **Cost** stage. Reopened chats show the same numbers, because the meter
is stored with each answer.

How it works ([meter.py](../src/agent_memory/meter.py)): an answer, or a memory
update, opens a meter; every backend reports each call to the open meters
through `UsageLog.add`, with the number of API requests it made (tool rounds
included); embedding backends report their requests; `parallel_map` copies the
caller's context into worker threads, so parallel deep-pass steps are counted.
The API returns it as `answer.meter` and as `meter` on dreaming results
([API.md](API.md#responses-worth-knowing)). It costs no API calls.

## 4. Result

| | Before | Now (built) |
|---|---|---|
| Calls while you wait | 2–4, main model, worst 5 | 1–2: answer (main) + grounding (small) |
| Background calls | 1 per reply | ~1 per 8 exchanges |
| Topic handling | none | no LLM call |
| Deep pass | up to ~50 `verify` + 1 per page + skills + core | up to ~5 `verify` + up to ~6 page calls + skills + core; scheduled verify at batch price (opt-in) |

## 5. Alternatives considered and not chosen

| Alternative | Why not |
|---|---|
| Small LLM call to classify each message's topic | A call on every message for a decision embeddings and the answer's own `topic` field already make |
| Grounding merged into the answer call | Saves a call but removes the independent check that the provenance story rests on |
| Extraction inside the answer call (the answer also returns memory candidates) | Makes the answer you wait for longer and mixes two jobs; batching saves more |
| Extraction on a small model | Extraction decides memory quality, and after batching it is rare; the saving is small and the risk is wrong or missing notes |
| A heuristic filter that skips "unimportant" messages | Risky ("I'm vegetarian" is short and important); batching makes it unnecessary |
| Saving only at session end | The chat has no end button, and a long-open chat would never save; the token and idle triggers cover it |

## 6. Build order

1. **Call meter**, counting API requests. Free. **Done.**
2. **Batched saving** (server-side triggers, "Save now", demo profile
   unchanged) and **built-in skills inlined + one search round**. Biggest
   saving for least risk. **Done.**
3. **Small model for grounding.** **Done** (with step 2). Also done: the
   "already saved" marker became the last turn read (schema v7), and the
   console warns when a chat's prompt cache has likely expired.
4. **Deep-pass batching**, then the Batch API for scheduled runs. **Done**
   (Batch API opt-in; its table is schema v8).
5. **Topic threads** (schema v9), per [CONTEXT-THREADS.md](CONTEXT-THREADS.md). **Done**, with
   compaction per thread (schema v10) and thread-aware dreaming, episodes and storylines (4.6 there; schema
   v11). Neither adds a model call.

Each step is checked with the free offline backend and the existing tests; a
paid comparison runs only if you approve the spend.
