# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Ported from SGLang (https://github.com/sgl-project/sglang) at commit
# 20a491d1d311553bbab3f22e19bbafb86ef3c0cc:
#   python/sglang/test/simple_eval_common.py   (templates, answer patterns)
#   python/sglang/test/simple_eval_gpqa.py     (GPQA choice permutation)
#   python/sglang/test/simple_eval_mmlu.py     (multiple-choice scoring)
#   python/sglang/test/simple_eval_longbench_v2.py (template, answer extraction)
#   python/sglang/test/few_shot_gsm8k.py       (few-shot prompt, answer value)
# which are themselves adapted from https://github.com/openai/simple-evals/ (MIT).
#
# Changes for testkit: the prompt builders and scorers are kept verbatim; the
# samplers, HTML reports and thread pools are dropped (testkit's multi-process
# load generator sends the requests), MMLU-Pro uses the same multiple-choice
# template widened to ten options (A-J), and inputs are read from the offline
# data cache instead of URLs.

from __future__ import annotations

import ast
import csv
import random
import re
from typing import Optional

# --------------------------------------------------------------------------
# simple_eval_common.py

QUERY_TEMPLATE_MULTICHOICE = """
Answer the following multiple choice question. The last line of your response should be of the following format: 'Answer: $LETTER' (without quotes) where LETTER is one of ABCD. Think step by step before answering.

{Question}

A) {A}
B) {B}
C) {C}
D) {D}
""".strip()

ANSWER_PATTERN_MULTICHOICE = r"(?i)Answer\s*:\s*([A-D])"
ANSWER_PATTERN = r"(?i)Answer\s*:\s*([^\n]+)"


def format_multichoice_question(row):
    return QUERY_TEMPLATE_MULTICHOICE.format(**row)


# --------------------------------------------------------------------------
# simple_eval_gpqa.py


def gpqa_examples(csv_path: str, num_examples: Optional[int] = None, n_repeats: int = 1) -> list[dict]:
    with open(csv_path, newline="", encoding="utf-8") as fh:
        examples = list(csv.DictReader(fh))
    rng = random.Random(0)
    if num_examples:
        assert n_repeats == 1, "n_repeats only supported for num_examples"
        examples = rng.sample(examples, num_examples)
    examples = examples * n_repeats
    examples = [example | {"permutation": rng.sample(range(4), 4)} for example in examples]
    return examples


def gpqa_prompt(row: dict) -> tuple[str, str]:
    """(user prompt, correct letter)."""
    choices = [row["Correct Answer"], row["Incorrect Answer 1"], row["Incorrect Answer 2"], row["Incorrect Answer 3"]]
    choices = [choices[i] for i in row["permutation"]]
    correct_index = choices.index(row["Correct Answer"])
    correct_answer = "ABCD"[correct_index]
    choices_dict = dict(A=choices[0], B=choices[1], C=choices[2], D=choices[3], Question=row["Question"])
    return format_multichoice_question(choices_dict), correct_answer


def score_multichoice(response_text: Optional[str], correct_answer: str, pattern: str = ANSWER_PATTERN_MULTICHOICE) -> float:
    match = re.search(pattern, response_text or "")
    extracted_answer = match.group(1) if match else None
    return 1.0 if extracted_answer == correct_answer else 0.0


# --------------------------------------------------------------------------
# MMLU-Pro: the simple-evals multiple-choice template with ten options.

LETTERS10 = "ABCDEFGHIJ"
ANSWER_PATTERN_MULTICHOICE10 = r"(?i)Answer\s*:\s*([A-J])"


def mmlu_pro_prompt(row: dict) -> tuple[str, str]:
    opts = list(row["options"])
    letters = LETTERS10[: len(opts)]
    body = "\n".join(f"{letters[i]}) {o}" for i, o in enumerate(opts))
    prompt = (
        "Answer the following multiple choice question. The last line of your response should be of the "
        f"following format: 'Answer: $LETTER' (without quotes) where LETTER is one of {letters}. "
        "Think step by step before answering.\n\n" + row["question"] + "\n\n" + body
    )
    return prompt, letters[int(row["answer_index"])]


# --------------------------------------------------------------------------
# simple_eval_longbench_v2.py


def format_longbench_v2_question(row: dict) -> str:
    """Format a LongBench-v2 question using the official template."""
    context = row.get("context", "")
    question = row.get("question", "")
    choice_A = row.get("A", row.get("choice_A", ""))
    choice_B = row.get("B", row.get("choice_B", ""))
    choice_C = row.get("C", row.get("choice_C", ""))
    choice_D = row.get("D", row.get("choice_D", ""))
    prompt = f"""
Please read the following text and answer the question below.
<text>
{context.strip()}
</text>

What is the correct answer to this question: {question.strip()}
Choices:
(A) {choice_A.strip()}
(B) {choice_B.strip()}
(C) {choice_C.strip()}
(D) {choice_D.strip()}

Format your response as follows: "The correct answer is (insert answer here)"."""
    return prompt


def extract_longbench_v2_answer(response: str) -> Optional[str]:
    """Extract answer from model response using official LongBench-v2 method."""
    response = (response or "").replace("*", "")
    match = re.search(r"The correct answer is \(([A-D])\)", response, re.IGNORECASE)
    if match:
        return match.group(1).upper()
    match = re.search(r"The correct answer is ([A-D])", response, re.IGNORECASE)
    if match:
        return match.group(1).upper()
    match = re.search(ANSWER_PATTERN_MULTICHOICE, response)
    if match:
        return match.group(1).upper()
    match = re.search(r"answer\s+is\s*\(?([A-D])\)?", response, re.IGNORECASE)
    if match:
        return match.group(1).upper()
    return None


# --------------------------------------------------------------------------
# few_shot_gsm8k.py

INVALID = -9999999
GSM8K_STOP = ["Question", "Assistant:", "<|separator|>"]


def get_one_example(lines, i, include_answer):
    ret = "Question: " + lines[i]["question"] + "\nAnswer:"
    if include_answer:
        ret += " " + lines[i]["answer"]
    return ret


def get_few_shot_examples(lines, k):
    ret = ""
    for i in range(k):
        ret += get_one_example(lines, i, True) + "\n\n"
    return ret


def get_answer_value(answer_str):
    answer_str = answer_str.replace(",", "")
    numbers = re.findall(r"\d+", answer_str)
    if len(numbers) < 1:
        return INVALID
    try:
        return ast.literal_eval(numbers[-1])
    except SyntaxError:
        return INVALID


# How a GSM8K reply is scored. The first "#### N" answer line is the answer: what follows it may be
# the model writing on past its answer (another question, a re-solved example) and is not scored. A
# reply without an answer line (a chat reply) is scored by its last number, as before. References
# carry the rule in their provenance; a run compares only with a reference scored the same way.
GSM8K_SCORING = "first answer line, else last number (v2)"
GSM8K_ANSWER_LINE = re.compile(r"#### (\-?[0-9\.\,]+)")


def gsm8k_answer(text: Optional[str]):
    """The scored value of a GSM8K reply (the part after any think block)."""
    text = text or ""
    m = GSM8K_ANSWER_LINE.search(text)
    return get_answer_value(m.group(1) if m else text)


def gsm8k_prompts(lines: list[dict], num_questions: int, num_shots: int = 5) -> list[tuple[str, int]]:
    """SGLang few_shot_gsm8k: the first ``num_shots`` test items are the shots (as upstream)."""
    few_shot_examples = get_few_shot_examples(lines, num_shots)
    out = []
    for i in range(len(lines[:num_questions])):
        label = get_answer_value(lines[i]["answer"])
        assert label != INVALID
        out.append((few_shot_examples + get_one_example(lines, i, False), label))
    return out
