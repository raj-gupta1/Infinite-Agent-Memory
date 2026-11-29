# What to improve next

Ideas that follow from the first real evaluation ([RESULTS.md](RESULTS.md)), most useful first in each group. Each
says why it matters and how to check it worked. None of these is built yet unless marked done.

## Measure first

The biggest gap is evidence, not code: 5 questions cannot rank the systems.

1. **Run 50 LoCoMo questions** with the four systems (about 5.4M input tokens from scratch, an hour the first
   time). It is the smallest run where a difference of 15 to 20 points has a fair chance of standing out from
   luck. Commit the run folder.
2. **Read every failure of ours** in that run (`runs/<name>/grades/ours.jsonl`, and the answer records for what the
   grounding check removed and why) and sort them: retrieval missed the turn, the model misread it, the check
   removed a true sentence, or the question needs outside knowledge. Fix the largest group first.
3. **Add Mem0 as a competitor** (`uv sync --extra compare`) for the full 200-question run, so the headline
   compares against a published memory system, not only baselines.
4. **Set prices** in the configs (`[pricing."gpt-5.5"]`) so reports show dollars, not just tokens.

## Accuracy

- **Watch the grounding check for false removals.** It removed both correct answers in the first run (fixed for
  dates and for "not in memory" statements). Count, per run, how many removed sentences were actually true;
  if it stays high, loosen the check's instructions or give it more of each cited session.
- **Open-domain questions.** LoCoMo's open-domain questions combine the conversation with world knowledge
  ("which national park could they mean?" when the park is described, not named). Ours answers "no record of a
  park being named", which is true but unhelpful. Let the answer add a clearly marked inference (a general
  segment built on cited memory segments) instead of stopping at what was said. Check: open-domain accuracy in
  the 50-question run.
- **Shorter answers.** Ours explains and qualifies, which lowers token F1 (0.21 against rag-turns' 0.30) even when
  the judge marks it right. A one-line answer first, then the support, would help F1 and readability. Check: F1
  rises while accuracy holds.

## Speed

An answer from ours takes about 10 s (up to 19 s) against 3 to 5 s for the baselines, because it makes two to four
model calls in a row.

- **Put the short built-in skills in the prompt.** Loading `reasoning-about-time` or `knowing-when-to-abstain`
  costs a full extra model call (2 to 4 s). They are a few hundred tokens each; including them in the cached
  instructions removes that round. Check: fewer tool rounds and lower median latency, same accuracy.
- **Run the grounding check on a smaller, faster model.** It takes 2 to 10 s and only compares sentences with
  cited turns. Check: latency drops, and its removals agree with the current check on a saved run.
- **Skip the check when support is obvious.** Each memory sentence already gets a lexical support score against
  its cited turns; sentences that quote their turn closely could skip the model check. Check: same removals on a
  saved run, fewer calls.

## Cost of building memory

A build reads about 16 input tokens per token of history (243k to 481k per LoCoMo conversation) and writes 63k to
94k output tokens.

- **Lower the dreaming effort** (`AGENT_MEMORY_DREAM_EFFORT=low`) and compare answer accuracy on the same
  questions. Most of the output tokens are reasoning.
- **Send less context to each extraction call.** Each session is extracted with the notes so far in the prompt,
  which grows with the history. Retrieving only the related notes would keep each call small.
- **Check the dreaming planner's own estimate** (`agent-memory dream --plan`) against real usage, as was done for
  the evaluation planner (done: `eval plan` now uses the measured 16x, it assumed 1.6x before).

## Evaluation coverage

- **LongMemEval** tests what LoCoMo cannot: histories longer than the context window, where full-context must
  drop sessions. It is expensive with the current builds (about 126M input tokens for 60 questions, since every
  question has its own 115k-token history to build), so run it with a small `--n` first, or after the build
  cost comes down.
- **The periodic-summary baseline** and the remaining ablations (injected context only, tool search, fixed vs
  adaptive dreaming) are designed but not built.
- **A nightly or pre-release smoke run** (`evals/smoke-locomo.toml`, offline and free) would catch a broken
  pipeline before anyone spends on a real run.

## Done

- Grounding check sees turn dates; `not_found` statements are kept (both first-run misses).
- OpenAI calls use the Responses API (tools and reasoning together).
- Partial runs: `--n`, `--types`, `--questions`, `--conversations`, the console's questions box, `evals/locomo-quick.toml`.
- Runs are committed with their logs; the console shows a run live.
- `eval plan` estimates memory builds from measured usage.
