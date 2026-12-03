# LLM calls per message

How many model calls one chat message causes today, how to see them, and
which of them could be merged or cut. Counts come from the code as of
`development` at b9ec974; nothing here was measured with a paid run.

## 1. What runs today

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

## 2. How to see the count

What exists now:

- **Trace per answer.** Each answer stores its pipeline (`answers.pipeline`):
  the `model` span has usage and the tool calls, `ground` has its usage. The
  "How it works" page shows it — but only in the demo profile.
- **Usage per route.** `UsageLog` sums tokens and calls per route; the CLI
  prints it after `dream` and `index`.

Gaps:

1. `UsageLog` adds **one "call" per `structured()` call**, so an answer with two
   tool rounds (3 API requests) is counted as 1
   ([openai_backend.py:157](../src/agent_memory/llm/openai_backend.py#L157)).
   It should count requests.
2. The "You" profile has no per-message view.

Proposed **call meter**: under each reply, a small pill
`4 calls · 11.2k in / 0.6k out` with two parts — *answer* (what you waited
for) and *memory update* (background) — and a click-through to the per-step
list. Counting happens in the backend's request loop; the answer record and
the dream run each store their own totals. No extra API cost.

## 3. Can several things be done in one call?

Yes, but only some. The rule:

- **Merge** when two steps need the same input and the same model, and
  neither one judges the other.
- **Keep separate** when one step checks the other (a model checking its own
  claims in the same breath is a weaker check), when they suit different
  models, or when one is in the user's wait and the other is not.

### Options, best first

| # | Change | Calls saved | Trade-off |
|---|---|---|---|
| A | **Debounce the light pass**: extract after N exchanges, a quiet minute, or leaving the chat — one call covers several exchanges | ~1 per message → ~1 per N | Long-term memory lags a few turns. The current session is already in the prompt, so the chat itself loses nothing |
| B | **Batch the deep pass**: verify ~10 notes per call; several wiki pages per call | verify up to 50 → up to 5 | Bigger prompts; one bad response affects a batch (retry the batch) |
| C | **Deep pass via the OpenAI Batch API** | none, but about half the price | Results within 24 h instead of minutes; fine for background work nobody waits on |
| D | **Fewer tool rounds**: put the 3 built-in skills in the cached instructions (no `load_skill` round); better first-pass evidence; `max_tool_rounds` 2 → 1 | 0–2 per message | Slightly larger cached prefix; rare questions that needed a second search lose it |
| E | **Grounding on a smaller model**, and skipped when every memory claim quotes its turn word for word (a code check) | 0–1 per message, and cheaper when it runs | None worth noting; it stays a separate, independent check |
| F | Topic threads ([CONTEXT-THREADS.md](CONTEXT-THREADS.md)): route by embeddings, LLM only when unsure, and the same call rewrites the query | adds 0 normally, 1 when unsure | — |

Not recommended now:

- **Merging grounding into the answer call.** Saves a call but removes the
  independent check that the provenance story rests on.
- **Extraction inside the answer call** (the answer returns memory
  candidates too). Saves the background call but makes the answer you wait for
  longer and mixes two jobs; option A gets most of the saving without that.

### Effect if A–E are done

| | Today | After A–E |
|---|---|---|
| While you wait | 2–4 (up to 5) | 1–2 (answer + small-model grounding) |
| Background per message | 1 | ~1 per N messages |
| Deep pass | up to ~50 `verify` + pages + skills + core | ~10 calls, at about half price |

## 4. Suggested order

1. Call meter, with the counter fixed to count requests — so every later
   change shows its saving. Free (no API spend).
2. A (debounce) and D (inline skills, one tool round) — biggest saving for
   least risk.
3. B and C for the deep pass.
4. E (small-model grounding).
