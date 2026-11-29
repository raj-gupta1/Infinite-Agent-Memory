# LoCoMo results: openai-check

Dataset `locomo10.json` (revision `cbfbc1dba6`, SHA-256 `79fa87e90f04…`), 5 questions (seed 7, stratified by type). Answer model `gpt-5.5`, judge `gpt-5.5`. Code commit `43cc2f1a0b`.

## Accuracy

| System | Accuracy | Answerable | F1 | adversarial | multi-hop | open-domain | single-hop | temporal | Errors |
|---|---|---|---|---|---|---|---|---|---|
| no-memory | **20.0%** (5) | 0.0% | 0.048 | 100.0% (1) | 0.0% (1) | 0.0% (1) | 0.0% (1) | 0.0% (1) | 0 |
| full-context | **80.0%** (5) | 75.0% | 0.173 | 100.0% (1) | 100.0% (1) | 0.0% (1) | 100.0% (1) | 100.0% (1) | 0 |
| rag-turns | **80.0%** (5) | 75.0% | 0.296 | 100.0% (1) | 100.0% (1) | 0.0% (1) | 100.0% (1) | 100.0% (1) | 0 |
| ours | **40.0%** (5) | 50.0% | 0.158 | 0.0% (1) | 100.0% (1) | 0.0% (1) | 100.0% (1) | 0.0% (1) | 0 |

## Compared with `ours` (paired, same questions)

| System | Δ accuracy (ref − system) | 95% bootstrap CI | McNemar p | only ref right / only system right |
|---|---|---|---|---|
| no-memory | 20.0% | [-40.0%, 80.0%] | 1.0 | 2 / 1 |
| full-context | -40.0% | [-80.0%, 0.0%] | 0.5 | 0 / 2 |
| rag-turns | -40.0% | [-80.0%, 0.0%] | 0.5 | 0 / 2 |

## Citations (answerable questions)

Session level: cited sessions vs the benchmark's evidence sessions. Turn level: cited turns vs turns marked `has_answer`.

| System | Answers citing | Session precision | Session recall | Turn precision | Turn recall |
|---|---|---|---|---|---|
| ours | 3/4 | 66.7% | 54.2% | 58.3% | 54.2% |

## Retrieval, latency, tokens

| System | Evidence sessions reaching the model | Latency p50 / p95 | Input tokens / question (uncached + cached) | Output / question | Cost / question |
|---|---|---|---|---|---|
| no-memory | — | 3132.4 / 3391.8 ms | 135 + 0 | 73 | — |
| full-context | — | 4685.1 / 4987.4 ms | 21287 + 0 | 202 | — |
| rag-turns | 87.5% | 3456.7 / 3992.6 ms | 1260 + 0 | 108 | — |
| ours | 100.0% | 9719.2 / 19240.3 ms | 9335 + 5837 | 605 | — |

## Deviations from the official protocol

- LoCoMo scoring follows Mem0's published method: its binary judge prompt (mem0ai/memory-benchmarks, Apache-2.0, commit 4b61c5d) on categories 1-4, run with the configured judge model. That judge is lenient (partial lists, dates within 14 days and durations within 50% count as correct), so token F1 is reported next to it.
- Token F1 follows LoCoMo's evaluation (normalised token overlap) without its stemming step.
- Adversarial questions (category 5) have no gold answer; they are graded with LongMemEval's abstention prompt (right when the response says the conversation never mentions it) and reported separately.
- Both speakers' turns are ingested as user turns prefixed with the speaker's name; image captions are kept as text. The question date is the last session's date.
- All systems answer with the same model (config `model`), so differences come from memory, not the model.
