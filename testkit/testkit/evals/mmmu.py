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
# 20a491d1d311553bbab3f22e19bbafb86ef3c0cc, benchmark/mmmu (itself adapted from the MMMU eval):
#   data_utils.py    construct_prompt, with prompt_format.yaml's formats as yaml.safe_load reads them
#   bench_sglang.py  _get_prefix_suffix (image_1 goes where the prompt's first "<...>" was)
#   eval_utils.py    _EXPLICIT_ANSWER_PATTERNS, _parse_explicit_multi_choice_answer,
#                    parse_multi_choice_response, check_is_number, normalize_str,
#                    extract_numbers, parse_open_response, eval_multi_choice, eval_open
# Changes: the parser's last-resort random choice draws from a caller-owned random.Random (seeded
# 42 per run, items in order: the same draws as SGLang's random.seed(42)); options are parsed with
# ast.literal_eval instead of eval; a gold answer written as a list literal is parsed first
# (SGLang passes the raw string to eval_open, which then iterates over its characters).
"""MMMU prompts and scoring."""

from __future__ import annotations

import ast
import random
import re

# prompt_format.yaml after yaml.safe_load: its double-quoted scalars fold each blank line into one
# newline (the text of the shared MMMU corpus of the vision release gate, 2026-11-22).
MC_FORMAT = "{}\n{}\nAnswer with the option's letter from the given choices directly."
OPEN_FORMAT = "{}\nAnswer the question using a single word or phrase."


def construct_prompt(row: dict) -> tuple[str, list[str] | None, dict | None]:
    """(prompt, all_choices, index2ans); the last two are None for an open question."""
    if row["question_type"] == "multiple-choice":
        options = list(ast.literal_eval(row["options"])) if isinstance(row["options"], str) else list(row["options"])
        choices = [chr(ord("A") + k) for k in range(len(options))]
        example = "".join(f"({c}) {o}\n" for c, o in zip(choices, options))
        return MC_FORMAT.format(row["question"], example), choices, dict(zip(choices, options))
    return OPEN_FORMAT.format(row["question"]), None, None


def get_prefix_suffix(prompt: str) -> tuple[str, str]:
    """Split the prompt into prefix and suffix."""
    prefix = prompt.split("<")[0]
    suffix = prompt.split(">", 1)[1]
    return prefix, suffix


def message_content(prompt: str, image: dict) -> list[dict]:
    """OpenAI content parts: prefix, image_1, suffix (empty text parts left out)."""
    prefix, suffix = get_prefix_suffix(prompt)
    url = f"data:{image['mime']};base64,{image['b64']}"
    parts = [{"type": "text", "text": prefix}] if prefix else []
    parts.append({"type": "image_url", "image_url": {"url": url}})
    if suffix:
        parts.append({"type": "text", "text": suffix})
    return parts


def gold(answer: str):
    text = answer.strip()
    if text.startswith("["):
        try:
            return ast.literal_eval(text)
        except (ValueError, SyntaxError):
            pass
    return answer


def score(response: str, row: dict, rng: random.Random) -> float:
    _, all_choices, index2ans = construct_prompt(row)
    if row["question_type"] == "multiple-choice":
        pred = parse_multi_choice_response(response, all_choices, index2ans, rng)
        return 1.0 if eval_multi_choice(gold(row["answer"]), pred) else 0.0
    return 1.0 if eval_open(gold(row["answer"]), parse_open_response(response)) else 0.0


_EXPLICIT_ANSWER_PATTERNS = (
    # "answer: X" / "Final answer: X" (with optional bold/parens)
    r"\banswer\s*:\s*\*{0,2}\s*\(?([A-Z])\)?\s*\*{0,2}(?![A-Za-z])",
    # bare "X" / "(X)" on its own line at the end of the response
    r"(?:^|\n)\s*\*{0,2}\s*\(?([A-Z])\)?\s*\*{0,2}\s*\.?\s*$",
    # "\boxed{X}" (LaTeX boxed answer, common in math/CoT outputs)
    r"\\boxed\{\s*\*{0,2}\s*\(?([A-Z])\)?\s*\*{0,2}\s*\}",
    # "(the) answer is X" / "(the) correct answer is X"
    r"\b(?:the\s+)?answer\s+is\s*\*{0,2}\s*\(?([A-Z])\)?\s*\*{0,2}(?![A-Za-z])",
)


def _parse_explicit_multi_choice_answer(response, all_choices):
    choice_map = {choice.upper(): choice for choice in all_choices}
    matches = []
    for pattern in _EXPLICIT_ANSWER_PATTERNS:
        for match in re.finditer(pattern, response, flags=re.IGNORECASE):
            candidate = match.group(1).upper()
            if candidate in choice_map:
                matches.append((match.start(1), choice_map[candidate]))
    return max(matches)[1] if matches else None


def parse_multi_choice_response(response, all_choices, index2ans, rng: random.Random):
    """The predicted index (A, B, C, ...) of a generated response."""
    explicit_answer = _parse_explicit_multi_choice_answer(response, all_choices)
    if explicit_answer is not None:
        return explicit_answer

    for char in [",", ".", "!", "?", ";", ":", "'"]:
        response = response.strip(char)
    response = " " + response + " "  # add space to avoid partial match

    index_ans = True
    ans_with_brack = False
    candidates = []
    for choice in all_choices:  # e.g., (A) (B) (C) (D)
        if f"({choice})" in response:
            candidates.append(choice)
            ans_with_brack = True

    if len(candidates) == 0:
        for choice in all_choices:  # e.g., A B C D
            if f" {choice} " in response:
                candidates.append(choice)

    # no candidate yet: a reply longer than 5 words may name the option's content
    if len(candidates) == 0 and len(response.split()) > 5:
        for index, ans in index2ans.items():
            if ans.lower() in response.lower():
                candidates.append(index)
                index_ans = False  # it's content ans.

    if len(candidates) == 0:  # still not get answer, randomly choose one.
        pred_index = rng.choice(all_choices)
    elif len(candidates) > 1:
        start_indexes = []
        if index_ans:
            if ans_with_brack:
                for can in candidates:
                    start_indexes.append(response.rfind(f"({can})"))  # -1 will be ignored anyway
            else:
                for can in candidates:
                    start_indexes.append(response.rfind(f" {can} "))
        else:
            for can in candidates:
                start_indexes.append(response.lower().rfind(index2ans[can].lower()))
        # get the last one (first of equal maxima, as np.argmax)
        pred_index = candidates[max(range(len(start_indexes)), key=lambda i: (start_indexes[i], -i))]
    else:  # if only one candidate, use it.
        pred_index = candidates[0]

    return pred_index


def check_is_number(string):
    try:
        float(string.replace(",", ""))
        return True
    except ValueError:
        return False


def normalize_str(string):
    """Lower case, and a float rounded to 2 decimals when the string is a number."""
    string = string.strip()
    if check_is_number(string):
        string = string.replace(",", "")
        string = float(string)
        string = round(string, 2)
        return [string]
    string = string.lower()
    if len(string) == 1:
        return [" " + string, string + " "]  # avoid trivial matches
    return [string]


def extract_numbers(string):
    # Pattern for numbers with commas
    pattern_commas = r"-?\b\d{1,3}(?:,\d{3})+\b"
    # Pattern for scientific notation
    pattern_scientific = r"-?\d+(?:\.\d+)?[eE][+-]?\d+"
    # Pattern for simple numbers without commas
    pattern_simple = r"-?(?:\d+\.\d+|\.\d+|\d+\b)(?![eE][+-]?\d+)(?![,\d])"
    return re.findall(pattern_commas, string) + re.findall(pattern_scientific, string) + re.findall(pattern_simple, string)


def parse_open_response(response):
    """Predicted strings or numbers of a generated response."""

    def get_key_subresponses(response):
        response = response.strip().strip(".").lower()
        sub_responses = re.split(r"\.\s(?=[A-Z])|\n", response)
        indicators_of_keys = ["could be ", "so ", "is ", "thus ", "therefore ", "final ", "answer ", "result "]
        key_responses = []
        for index, resp in enumerate(sub_responses):
            # the last one may be just an equation
            if index == len(sub_responses) - 1:
                indicators_of_keys.extend(["="])
            shortest_key_response = None  # the shortest tail that may hold the answer
            for indicator in indicators_of_keys:
                if indicator in resp:
                    if not shortest_key_response:
                        shortest_key_response = resp.split(indicator)[-1].strip()
                    elif len(resp.split(indicator)[-1].strip()) < len(shortest_key_response):
                        shortest_key_response = resp.split(indicator)[-1].strip()
            if shortest_key_response:
                if shortest_key_response.strip() not in [":", ",", ".", "!", "?", ";", ":", "'"]:
                    key_responses.append(shortest_key_response)
        if len(key_responses) == 0:  # did not found any
            return [response]
        return key_responses

    key_responses = get_key_subresponses(response)
    pred_list = key_responses.copy()  # keep the original string response
    for resp in key_responses:
        pred_list.extend(extract_numbers(resp))
    tmp_pred_list = []
    for p in pred_list:
        tmp_pred_list.extend(normalize_str(p))
    return list(set(tmp_pred_list))


def eval_multi_choice(gold_i, pred_i):
    # for case like Answer: A, Answer is A, answer is A, answer: A
    for _exp in ["Answer:", "Answer is ", "answer is ", "answer: "]:
        if _exp in pred_i:
            pred_i = pred_i.split(_exp)[1].strip()
            break
    # for case like (A), (B), (C), (D) ......
    if "(" in pred_i and ")" in pred_i:
        m = re.search(r"\(([A-Z])\)", pred_i)
        if m:
            pred_i = m.group(1)
    # only they are exactly the same, we consider it as correct
    if isinstance(gold_i, list):
        return any(answer == pred_i for answer in gold_i)
    return gold_i == pred_i


def eval_open(gold_i, pred_i):
    if isinstance(gold_i, list):
        norm_answers = []
        for answer in gold_i:
            norm_answers.extend(normalize_str(answer))
    else:
        norm_answers = normalize_str(gold_i)
    for pred in pred_i:  # pred is already normalized in parse response phase
        if isinstance(pred, str):  # a string: is a string answer inside it
            for norm_ans in norm_answers:
                if isinstance(norm_ans, str) and norm_ans in pred:
                    return True
        elif pred in norm_answers:  # a float number
            return True
    return False
