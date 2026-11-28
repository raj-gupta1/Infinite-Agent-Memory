"""LLM judge with LongMemEval's official prompts.

The prompt templates are copied verbatim from the benchmark's evaluation
script (get_anscheck_prompt in LongMemEval's evaluate_qa.py), and the verdict
is parsed the same way: correct when 'yes' appears in the judge's reply.

Deviations from the official protocol (recorded in every run's manifest and
in EVAL.md):
- judge model: gpt-5.5 at low reasoning effort, not gpt-4o-2024-08-06 at
  temperature 0 (reasoning models take no temperature);
- the judge replies through this system's structured-output call, so its
  yes/no text arrives inside a JSON field instead of as bare text; the text
  itself is parsed exactly as the official script does.
"""

from __future__ import annotations

import re
import string
from collections import Counter

from ..llm import LLM
from .third_party import mem0_locomo_prompts as mem0_prompts

_CORE = ("I will give you a question, a correct answer, and a response from a model. Please answer yes if the "
         "response contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct "
         "answer or contains all the intermediate steps to get the correct answer, you should also answer yes. If the "
         "response only contains a subset of the information required by the answer, answer no. ")
_TAIL = "\n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."

TEMPLATES = {
    "single-session-user": _CORE + _TAIL,
    "single-session-assistant": _CORE + _TAIL,
    "multi-session": _CORE + _TAIL,
    "temporal-reasoning": _CORE + "In addition, do not penalize off-by-one errors for the number of days. If the "
    "question asks for the number of days/weeks/months, etc., and the model makes off-by-one errors (e.g., predicting "
    "19 days when the answer is 18), the model's response is still correct. " + _TAIL,
    "knowledge-update": "I will give you a question, a correct answer, and a response from a model. Please answer yes "
    "if the response contains the correct answer. Otherwise, answer no. If the response contains some previous "
    "information along with an updated answer, the response should be considered as correct as long as the updated "
    "answer is the required answer." + _TAIL,
    "single-session-preference": "I will give you a question, a rubric for desired personalized response, and a "
    "response from a model. Please answer yes if the response satisfies the desired response. Otherwise, answer no. "
    "The model does not need to reflect all the points in the rubric. The response is correct as long as it recalls "
    "and utilizes the user's personal information correctly.\n\nQuestion: {}\n\nRubric: {}\n\nModel Response: {}\n\n"
    "Is the model response correct? Answer yes or no only.",
}
ABSTENTION = ("I will give you an unanswerable question, an explanation, and a response from a model. Please answer "
              "yes if the model correctly identifies the question as unanswerable. The model could say that the "
              "information is incomplete, or some other information is given but the asked information is not."
              "\n\nQuestion: {}\n\nExplanation: {}\n\nModel Response: {}\n\nDoes the model correctly identify the "
              "question as unanswerable? Answer yes or no only.")

JUDGE_INSTRUCTIONS = "You are grading an answer. Follow the user's instructions exactly and put your reply in `reply`."
JUDGE_SCHEMA = {"type": "object", "properties": {"reply": {"type": "string"}}, "required": ["reply"],
                "additionalProperties": False}


def judge_prompt(question_type: str, question: str, answer: str, response: str, abstention: bool) -> str:
    template = ABSTENTION if abstention else TEMPLATES[question_type]
    return template.format(question, answer, response)


def is_correct(reply: str) -> bool:
    return "yes" in reply.lower()  # the official parse


LOCOMO_JUDGE_SCHEMA = {"type": "object", "properties": {"reasoning": {"type": "string"},
                                                        "label": {"type": "string", "enum": ["CORRECT", "WRONG"]}},
                       "required": ["reasoning", "label"], "additionalProperties": False}


def _normalise(text: str) -> list[str]:
    text = "".join(ch for ch in str(text).lower() if ch not in set(string.punctuation))
    return re.sub(r"\b(a|an|the|and)\b", " ", text).split()


def token_f1(prediction: str, gold: str) -> float:
    """LoCoMo's QA metric: token-overlap F1 between the normalised answer and the gold answer
    (as in its evaluation script, without the stemming step)."""
    p, g = _normalise(prediction), _normalise(gold)
    common = sum((Counter(p) & Counter(g)).values())
    if not p or not g or not common:
        return 0.0
    precision, recall = common / len(p), common / len(g)
    return round(2 * precision * recall / (precision + recall), 4)


def grade_locomo(llm: LLM, *, category: int | None, question: str, answer: str, response: str, abstention: bool,
                 explanation: str | None, effort: str = "low") -> dict:
    """LoCoMo, the way Mem0 reports it: Mem0's binary judge (CORRECT/WRONG) on categories 1-4, plus
    token F1. Adversarial questions (category 5) have no gold answer: the response is right when it
    says the conversation never mentions it (LongMemEval's abstention prompt and parse)."""
    if abstention:
        prompt = ABSTENTION.format(question, explanation or "The conversation never mentions this.", response)
        result = llm.structured(route="judge", instructions=JUDGE_INSTRUCTIONS, user_content=prompt, schema=JUDGE_SCHEMA,
                                effort=effort, payload={"answer": "", "response": response, "abstention": True})
        reply = str(result.data.get("reply", ""))
        return {"correct": is_correct(reply), "reply": reply, "judge_model": result.model, "usage": result.usage, "f1": None}
    gold = mem0_prompts.preprocess_answer(category or 0, answer)
    prompt = mem0_prompts.get_judge_prompt(category or 0, question, gold, response)
    result = llm.structured(route="judge_locomo", instructions=mem0_prompts.JUDGE_SYSTEM_PROMPT, user_content=prompt,
                            schema=LOCOMO_JUDGE_SCHEMA, effort=effort, payload={"answer": gold, "response": response})
    label = str(result.data.get("label", "")).upper()
    return {"correct": label == "CORRECT", "reply": f"{label}: {result.data.get('reasoning', '')}", "judge_model": result.model,
            "usage": result.usage, "f1": token_f1(response, gold)}


def grade(llm: LLM, *, question_type: str, question: str, answer: str, response: str, abstention: bool,
          effort: str = "low") -> dict:
    prompt = judge_prompt(question_type, question, answer, response, abstention)
    result = llm.structured(route="judge", instructions=JUDGE_INSTRUCTIONS, user_content=prompt, schema=JUDGE_SCHEMA,
                            effort=effort, payload={"answer": answer, "response": response, "abstention": abstention})
    reply = str(result.data.get("reply", ""))
    return {"correct": is_correct(reply), "reply": reply, "judge_model": result.model, "usage": result.usage}
