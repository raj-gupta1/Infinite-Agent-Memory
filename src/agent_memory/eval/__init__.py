"""Evaluation on LongMemEval: does this memory answer questions about long chat
histories better than simpler designs, at what cost, and with what citations?

    agent-memory eval plan    --config evals/longmemeval.toml   # sizes and token estimate, no model calls
    agent-memory eval run     --config evals/longmemeval.toml   # answer, grade, report (resumable)
    agent-memory eval report  runs/<name>                       # rebuild the report from raw outputs

See EVAL.md for the method, the baselines and the deviations from the
official protocol.
"""

from .config import EvalConfig
from .dataset import Question, load_questions, sample_questions

__all__ = ["EvalConfig", "Question", "load_questions", "sample_questions"]
