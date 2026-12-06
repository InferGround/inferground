"""Structured-output mask parity fixtures, from llguidance 1.9.1 as SGLang
0.5.22's llguidance backend drives it (`constrained/llguidance_backend.py`):
the LLTokenizer is built from the checkpoint's tokenizer.json with the model's
vocabulary size and EOS ids, and JSON schemas get SGLang's whitespace defaults.

Each case is a constraint and a valid output; the output's HF token ids are
fed one at a time and the fixture records, before each token, the packed
mask's popcount and sha256 (little-endian u32 words, `ceil(vocab / 32)` per
row). Draft cases record the rows `fill_next_token_bitmask_par_with_draft_tokens`
writes for a draft chain whose last token is illegal. The token-byte table is
summarised by a digest so the Rust port of the HF-to-trie conversion is
checked too.

Output: fixtures/grammar_<family>.json
"""

import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "inferground-hf-tokenizer", "tests", "parity"))
import common  # noqa: E402

import torch  # noqa: E402
from llguidance import LLExecutor, LLMatcher, LLTokenizer  # noqa: E402
from llguidance.torch import allocate_token_bitmask, fill_next_token_bitmask_par_with_draft_tokens  # noqa: E402

# (n_vocab, eos ids) as SGLang passes them: config vocab size, model EOS set.
MODEL = {
    "glm": (154880, [154820, 154827, 154829]),
    "deepseek_v4": (129280, [1]),
    "deepseek_v41": (129280, [1]),
}

SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "age": {"type": "integer"},
        "tags": {"type": "array", "items": {"type": "string"}},
        "address": {
            "type": "object",
            "properties": {"city": {"type": "string"}, "zip": {"type": "string", "pattern": "^[0-9]{5}$"}},
            "required": ["city"],
        },
    },
    "required": ["name", "age"],
}

CASES = [
    ("json_schema", json.dumps(SCHEMA), '{"name": "\u5f20\u4e09", "age": 30, "tags": ["a", "😀"], "address": {"city": "\u5317\u4eac", "zip": "10001"}}'),
    ("json_schema", json.dumps(SCHEMA), '{\n  "name": "Bob",\n  "age": -7\n}'),
    ("json_object", None, '{"k": [1, 2.5, null, true], "nested": {"x": "y"}}'),
    ("regex", r"\d{3}-\d{4}", "555-1234"),
    ("regex", r"(yes|no|maybe)( because .{1,40})?", "maybe because \u4e2d\u6587 reasons"),
    ("json_schema", json.dumps({"type": "string", "enum": ["red", "green", "blue"]}), '"green"'),
]


def serialized(kind, spec):
    defaults = {"whitespace_flexible": True, "whitespace_pattern": None}
    if kind == "json_schema":
        return LLMatcher.grammar_from_json_schema(spec, defaults=defaults)
    if kind == "json_object":
        return LLMatcher.grammar_from_json_schema('{"type": "object"}', defaults=defaults)
    return LLMatcher.grammar_from_regex(spec)


def bitmask_words(matcher, n_vocab):
    """`compute_bitmask()` carries one spare word; SGLang's torch bitmask
    (`allocate_token_bitmask`) has exactly ceil(n_vocab / 32)."""
    words = list(memoryview(matcher.compute_bitmask()).cast("I"))[: (n_vocab + 31) // 32]
    return torch.tensor(words, dtype=torch.int64) & 0xFFFFFFFF


def mask_digest(words):
    raw = words.numpy().astype("<u4").tobytes()
    ones = int(sum(bin(b).count("1") for b in raw))
    return [ones, hashlib.sha256(raw).hexdigest()]


def generate(family):
    path = os.path.join(common.MODEL_DIRS[family], "tokenizer.json")
    tokenizer_json = open(path, encoding="utf-8").read()
    n_vocab, eos = MODEL[family]
    lltok = LLTokenizer(tokenizer_json, n_vocab=n_vocab, eos_token=eos)
    hf = common.load_hf_tokenizer(family)
    table = hashlib.sha256()
    specials = []
    for t in range(lltok.vocab_size):
        b = lltok.decode_bytes([t])
        table.update(len(b).to_bytes(4, "little") + b)
        if lltok.is_special_token(t):
            specials.append(t)
    executor = LLExecutor()
    cases = []
    for kind, spec, output in CASES:
        grammar = serialized(kind, spec)
        ids = hf.encode(output, add_special_tokens=False)
        matcher = LLMatcher(lltok, grammar, log_level=0)
        steps = []
        for t in ids:
            words = bitmask_words(matcher, n_vocab)
            ones, digest = mask_digest(words)
            allowed = bool((int(words[t // 32]) >> (t % 32)) & 1)
            steps.append([ones, digest, allowed])
            matcher.consume_token(t)
        final = bitmask_words(matcher, n_vocab)
        case = {
            "kind": kind,
            "spec": spec,
            "output": output,
            "ids": ids,
            "steps": steps,
            "final": mask_digest(final),
            "accepting": matcher.is_accepting(),
            "error": matcher.get_error() if matcher.is_error() else None,
        }
        # Draft chain from the middle of the output; the last token is illegal.
        start = len(ids) // 2
        draft_matcher = LLMatcher(lltok, grammar, log_level=0)
        draft_matcher.consume_tokens(ids[:start])
        bad = next(t for t in range(n_vocab) if not ((int(torch.tensor(list(memoryview(draft_matcher.compute_bitmask()).cast("I")))[t // 32]) >> (t % 32)) & 1))
        draft = ids[start : start + 3] + [bad]
        rows = len(draft) + 1
        bitmask = allocate_token_bitmask(rows, n_vocab)
        fill_next_token_bitmask_par_with_draft_tokens(executor, [(draft_matcher, 0, draft)], bitmask)
        case["draft"] = {
            "prefix": start,
            "tokens": draft,
            "rows": [mask_digest(bitmask[r].to(torch.int64) & 0xFFFFFFFF) for r in range(rows)],
            "validate": draft_matcher.validate_tokens(draft),
        }
        cases.append(case)
    common.write_fixture_to(
        os.path.join(HERE, "fixtures", f"grammar_{family}.json"),
        {
            "family": family,
            "llguidance": "1.9.1",
            "sglang": common.sglang_version(),
            "tokenizer_sha256": common.file_sha256(path),
            "n_vocab": n_vocab,
            "eos": eos,
            "token_table_sha256": table.hexdigest(),
            "special_tokens": specials,
            "cases": cases,
        },
    )


if __name__ == "__main__":
    for family in sys.argv[1:] or list(MODEL):
        generate(family)
