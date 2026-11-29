# LoCoMo results: fix-check-grounding

Dataset `locomo10.json` (revision `cbfbc1dba6`, SHA-256 `79fa87e90f04…`), 2 questions (seed 7, stratified by type). Answer model `gpt-5.5`, judge `gpt-5.5`. Code commit `cead0b9aaa`.

## Accuracy

| System | Accuracy | Answerable | F1 | adversarial | temporal | Errors |
|---|---|---|---|---|---|---|
| ours | **100.0%** (2) | 100.0% | 0.216 | 100.0% (1) | 100.0% (1) | 0 |

## Citations (answerable questions)

Session level: cited sessions vs the benchmark's evidence sessions. Turn level: cited turns vs turns marked `has_answer`.

| System | Answers citing | Session precision | Session recall | Turn precision | Turn recall |
|---|---|---|---|---|---|
| ours | 1/1 | 100.0% | 100.0% | 100.0% | 100.0% |

## Retrieval, latency, tokens

| System | Evidence sessions reaching the model | Latency p50 / p95 | Input tokens / question (uncached + cached) | Output / question | Cost / question |
|---|---|---|---|---|---|
| ours | 100.0% | 10814.0 / 11469.5 ms | 10204 + 8192 | 445 | — |

## Deviations from the official protocol

- LoCoMo scoring follows Mem0's published method: its binary judge prompt (mem0ai/memory-benchmarks, Apache-2.0, commit 4b61c5d) on categories 1-4, run with the configured judge model. That judge is lenient (partial lists, dates within 14 days and durations within 50% count as correct), so token F1 is reported next to it.
- Token F1 follows LoCoMo's evaluation (normalised token overlap) without its stemming step.
- Adversarial questions (category 5) have no gold answer; they are graded with LongMemEval's abstention prompt (right when the response says the conversation never mentions it) and reported separately.
- Both speakers' turns are ingested as user turns prefixed with the speaker's name; image captions are kept as text. The question date is the last session's date.
- All systems answer with the same model (config `model`), so differences come from memory, not the model.
