# Evaluation results

What we have measured so far, what it means, and what it does not show yet. Method and caveats: [EVAL.md](../EVAL.md).
What to improve next: [IMPROVEMENTS.md](IMPROVEMENTS.md). Every number here comes from a run folder under `runs/`,
committed with its raw answers, grades and logs.

_Last updated 2026-11-29._

## Summary

- **The evaluation works end to end with a real model.** Four systems answered the same LoCoMo questions with
  `gpt-5.5`, a `gpt-5.5` judge graded them, and every answer, grade and log line is saved in git.
- **On 5 questions, our memory now ties the best baselines at 80%.** The first run scored 40%; both misses were
  our own grounding check deleting correct answers. With that fixed, the same 5 questions score 4 of 5, like
  full-context and rag-turns. no-memory scores 20%.
- **5 questions cannot rank the systems.** One question is 20 points. The statistics agree (McNemar p = 0.5 on
  the first run). The run shows that the pipeline works and where answers fail, not which system is better.
- **Ours is the only system that cites its sources**, and its citations mostly point at the right turns (79%
  recall, 66% precision at turn level, after the fix).
- **Ours is slower and uses more tokens than rag-turns**: about 10 s and 15k input tokens per answer, against
  3.5 s and 1.3k. It makes several model calls per answer (see [Time and cost](#time-and-cost)).
- **Next:** a 50-question run (about 5.4M input tokens from scratch) is the smallest run that can show real
  differences. See [How many questions to run](../README.md#evaluating-how-many-questions-and-when).

## Setup

| | |
|---|---|
| Benchmark | LoCoMo (`locomo10.json`, revision `cbfbc1dba6`): long two-person conversations, about 21k tokens each |
| Questions | 5, stratified by type (one each: single-hop, multi-hop, temporal, open-domain, adversarial), seed 7 |
| Answer model and judge | `gpt-5.5` for every system; the judge is Mem0's published LoCoMo prompt (categories 1-4) and LongMemEval's abstention prompt (adversarial) |
| Answer path of ours | as it was then: up to two extra tool rounds, built-in skills loaded by a tool round, grounding on `gpt-5.5`, no relevance floor on vector hits, one verify call per note in memory builds. The current default (one round, skills in the prompt, grounding on the small model, DESIGN.md section 8; the vector floor and batched verify, section 9; storylines on wiki pages, section 10) has not been run yet |
| Systems | **no-memory** (question only), **full-context** (the whole conversation in the prompt), **rag-turns** (the 20 most relevant turns), **ours** (dreamed memory: notes, pages, graph, retrieval, grounding check) |

## Results

| System | Accuracy | Categories 1-4 | Token F1 | Citations | Latency (median) | Input tokens per answer |
|---|---|---|---|---|---|---|
| no-memory | 20% (1/5) | 0% | 0.05 | none | 3.1 s | 135 |
| full-context | 80% (4/5) | 75% | 0.17 | none | 4.7 s | 21,287 |
| rag-turns | 80% (4/5) | 75% | 0.30 | none | 3.5 s | 1,260 |
| ours, first run | 40% (2/5) | 50% | 0.16 | 3 of 4 answers | 9.7 s | 15,172 (5,837 cached) |
| **ours, after the fix** | **80% (4/5)** | **75%** | **0.21** | **4 of 4 answers** | **10.0 s** | **15,366 (9,011 cached)** |

Runs: `runs/openai-check` (all four systems), `runs/openai-check-ours-after-fix` (ours again on the same 5
questions after the fix; the baselines do not use the changed code, so their answers stand).
`runs/fix-check-grounding` rechecked the two missed questions alone first (2 of 2).

**Reading the columns.** *Accuracy* is the judge's verdict over all questions. *Categories 1-4* leaves out the
adversarial question, the subset Mem0 and Zep report. *Token F1* is word overlap with the gold answer: stricter,
and it favours short answers, which is why rag-turns leads it while ours (longer, explained answers) trails.
*Citations*: ours is the only system that says which conversation turns each fact comes from.

### Question by question

| Question (type) | Gold answer | no-memory | full-context | rag-turns | ours, first | ours, after |
|---|---|---|---|---|---|---|
| When did Caroline apply to adoption agencies? (temporal) | the week of 23 August 2023 | ✗ | ✓ | ✓ | ✗ | ✓ |
| What is Joanna allergic to? (multi-hop) | reptiles, animals with fur, cockroaches, dairy | ✗ | ✓ | ✓ | ✓ | ✓ |
| What project is Nate working on in his notebook on 9 November 2022? (adversarial: it was Joanna's notebook) | say it was never mentioned | ✓ | ✓ | ✓ | ✗ | ✓ |
| Which national park could Audrey and Andrew be referring to? (open-domain) | Voyageurs National Park | ✗ | ✗ | ✗ | ✗ | ✗ |
| What was the main focus of the retreat session that stood out to Jolene? (single-hop) | releasing expectations and judgments, savouring the present | ✗ | ✓ | ✓ | ✓ | ✓ |

## What it means

**Were we successful?** As an engineering milestone, yes: the full pipeline (memory builds, four systems,
grading, statistics, report, logs) runs on a real model and every result is saved. As evidence that the memory
design is better, not yet: on 5 questions it ties the strong baselines, and 5 questions cannot separate them.

**What the first run taught us.** Both of the first run's misses were the grounding check (the step that
removes any sentence its cited turns do not support) deleting correct sentences, not retrieval failing:

1. *Temporal question.* The answer "Caroline applied by 23 August 2023" cited her turn "I applied to adoption
   agencies *this week*". The check rejected it: it was shown the turn's text but not the date it was said, so
   "this week" could not support a date. Fix: the check now sees each cited turn's date.
2. *Adversarial question.* The model wrote "I don't have a record of Nate working on a project in his notebook",
   which is the right answer. The check removed it as an uncited claim about the past, although an absence
   cannot be cited. Fix: a `not_found` segment type for saying what memory does not show; the check skips it.

This is the point of running real questions: the check is meant to stop invented facts, and here it was
stopping true ones. It is worth watching how often it removes correct sentences in larger runs (each removal
and its reason is saved in the answer record).

**The question nobody got right** (open-domain) needs outside knowledge combined with the conversation: the
speakers describe a park without naming it. Ours said it had no record of a park being named, which is true but
not what the question wants. See [IMPROVEMENTS.md](IMPROVEMENTS.md#accuracy).

**Why full-context is so strong here.** A LoCoMo conversation (about 21k tokens) fits in the model's context, so
full-context sees everything. Memory systems earn their keep when history is too long to fit or too costly to
resend; on LoCoMo the fair target is rag-turns (80% at 1.3k input tokens per answer), and the case for ours is
accuracy at least as good, plus citations, at a cost that does not grow with the history.

## Time and cost

Measured on these runs (`gpt-5.5`, medium reasoning for answers):

| Part | Measured | Why |
|---|---|---|
| Memory build for ours, once per conversation | 12 to 19 min; 81 to 141 model calls; 243k to 481k input and 63k to 94k output tokens | Dreaming reads every session in order (19 to 30 per conversation), with the notes so far in each prompt, then verifies notes and writes pages and the injected context. About 16 input tokens per token of history. Cached in `runs/_memory/` and shared by every later run on the same data and model |
| One answer, baselines | 3.1 to 4.7 s | One model call |
| One answer, ours | 5 to 19 s (median 10 s) | Two to four calls in a row: the answer; one more per tool round (loading a skill such as `reasoning-about-time`, or `memory_search`); the grounding check (2 to 10 s). Retrieval takes under a second |
| Grading | seconds | One short judge call per answer, in parallel |

The first run took about 40 minutes, almost all of it building memory for 4 conversations. Re-running the same
5 questions afterwards took about a minute. Ways to make answers faster are in
[IMPROVEMENTS.md](IMPROVEMENTS.md#speed).

## What we can and cannot claim

| Claim | Status |
|---|---|
| The pipeline runs end to end with a real model, and results are reproducible from saved files | Shown |
| Ours answers with citations that mostly point at the right turns | Shown on 5 questions (79% turn recall) |
| Ours is as accurate as full-context and rag-turns on LoCoMo | Consistent with 5 questions; needs 50 or more |
| Ours beats Mem0 | Not measured (Mem0 needs `uv sync --extra compare`) |
| Ours helps when history does not fit in context (LongMemEval) | Not measured |

## Next run to make

A **50-question LoCoMo run** with the four systems: `uv run agent-memory eval run --config evals/locomo.toml --n 50
--systems no-memory,full-context,rag-turns,ours`. About 5.4M input tokens from scratch (3.4M of it building the
10 conversations once), roughly an hour the first time. Then the full 200 with Mem0 for reported numbers.
