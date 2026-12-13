"""Tokenizer round-trip and incremental-detokenization parity fixtures.

For each format family: 1000 deterministic texts mixing Chinese, emoji
(ZWJ sequences, flags, skin tones), code, rare CJK, combining marks and odd
whitespace. Each case records the HF tokenizer's ids (add_special_tokens=False),
both decodes when they differ from the text, and the chunks SGLang 0.5.22's
DetokenizerManager streams when the ids arrive in random 1-4 token steps
(speculative decoding emits several tokens per step).

Output: fixtures/tokenize_<family>.json
"""

import os
import random
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

from sglang.srt.managers.detokenizer_manager import DetokenizerManager  # noqa: E402

PIECES = [
    "\u4f60\u597d\uff0c\u4e16\u754c\uff01",
    "\u4eca\u5929\u5929\u6c14\u5f88\u597d\uff0c\u6211\u4eec\u53bb\u516c\u56ed\u6563\u6b65\u5427\u3002",
    "\u6df1\u5ea6\u5b66\u4e60\u6a21\u578b\u7684\u63a8\u7406\u901f\u5ea6\u53d6\u51b3\u4e8e\u663e\u5b58\u5e26\u5bbd\u3002",
    "\u300c\u5f15\u53f7\u300d\u4e0e\u300a\u4e66\u540d\u53f7\u300b\u3001\u5168\u89d2\u6807\u70b9\uff1a\uff1b\uff1f\uff01",
    "𠀀𠀁𪚥 \u751f\u50fb\u5b57",
    "\u65e5\u672c\u8a9eのテキストとカタカナ",
    "한국어 문장입니다.",
    "Hello, world!",
    "The quick brown fox jumps over the lazy dog.",
    "  leading spaces and trailing   ",
    "tabs\tand\nnewlines\r\n",
    "😀😃😄😁",
    "👨‍👩‍👧‍👦 family",
    "👍🏽👋🏿",
    "🇨🇳🇺🇸🇯🇵",
    "❤️‍🔥 ✨ 🧑‍💻",
    "é ä combining",
    "​ zero width ‍ joiner",
    "def add(a, b):\n    return a + b\n",
    "fn main() { println!(\"{}\", 1 + 2); }",
    '{"key": [1, 2.5, null, true], "\u4e2d\u6587": "\u503c"}',
    "SELECT * FROM t WHERE x > 10;",
    "<div class=\"x\">&amp;</div>",
    "1234567890 3.14159 -42 1e-9",
    "https://example.com/path?q=1&r=2",
    "$ cargo test --release -- --nocapture",
    "    indented\n        more\n",
    "Ünïcödé ñ ß ø å",
    "Ελληνικά Кириллица עברית العربية",
    "math: ∑ x² ≤ ∞, √2 ≈ 1.414",
]


# Special-token spellings each family's outputs contain (reasoning, tool
# calls, turn markers); one text in ten carries some.
SPECIAL_PIECES = {
    "glm": ["<think>", "</think>", "<tool_call>", "<arg_key>", "</arg_value>", "<|user|>", "<|endoftext|>"],
    "deepseek_v4": ["<think>", "</think>", "<\uff5cDSML\uff5ctool_calls>", "\uff5cDSML\uff5c", "<\uff5cend▁of▁sentence\uff5c>", "<\uff5cUser\uff5c>"],
    "deepseek_v41": ["<think>", "</think>", "<\uff5cDSML\uff5c calls>", "\uff5cDSML\uff5c", "<\uff5cend▁of▁sentence\uff5c>", "<\uff5cSystem\uff5c>"],
    "hy4": [
        "<think:opensource>",
        "</think:opensource>",
        "<tool_calls:opensource>",
        "<tool_call:opensource>",
        "</arg_value:opensource>",
        "<tool_response:opensource>",
        "<\uff5chy_end:opensource\uff5c>",
        "<\uff5chy_image▁pad:opensource\uff5c>",
        "<\uff5chy_EOT\uff5c>",
    ],
    "mimo": [
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "<function=",
        "</parameter>",
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<|vision_start|><|image_pad|><|vision_end|>",
        "<|mimo_audio_eod|>",
    ],
}


def make_texts(seed, n, specials):
    rng = random.Random(seed)
    texts = []
    for i in range(n):
        k = rng.randint(1, 6)
        pool = PIECES + specials if i % 10 == 9 else PIECES
        parts = [rng.choice(pool) for _ in range(k)]
        sep = rng.choice(["", " ", "\n", ""])
        texts.append(sep.join(parts))
    return texts


def detokenizer(tokenizer):
    manager = object.__new__(DetokenizerManager)
    manager.tokenizer = tokenizer
    manager.decode_status = {}
    manager.disable_tokenizer_batch_decode = False
    manager.vocab_size = len(tokenizer)
    manager.is_tool_call_parser_gpt_oss = False
    return manager


def stream(manager, rid, prompt_tail, steps, skip_special):
    """Feed `steps` (lists of ids) through DetokenizerManager; the last step finishes."""
    out = []
    for i, step in enumerate(steps):
        first = i == 0
        last = i == len(steps) - 1
        recv = SimpleNamespace(
            rids=[rid],
            decoded_texts=[""],
            decode_ids=[(prompt_tail + step) if first else step],
            read_offsets=[len(prompt_tail)],
            finished_reasons=[{"type": "length"} if last else None],
            no_stop_trim=[False],
            skip_special_tokens=[skip_special],
            spaces_between_special_tokens=[True],
        )
        out.append(manager._decode_batch_token_id_output(recv)[0])
    return out


def generate(family):
    tok = common.load_hf_tokenizer(family)
    # SGLang 74c6c8e (the Hy4 reference) and 0.5.23 (the MiMo one) rebuilt
    # DetokenizerManager around per-request states; those families record
    # encode / decode only, and the streaming detokenizer, which does not
    # depend on the model, is checked on the others.
    manager = None if family in common.OTHER_MODEL_DIR_VARS else detokenizer(tok)
    rng = random.Random(1234)
    prompt = tok.encode("Answer briefly: ", add_special_tokens=False)
    tail = prompt[-5:]
    cases = []
    for i, text in enumerate(make_texts(20261118, 1000, SPECIAL_PIECES[family])):
        ids = tok.encode(text, add_special_tokens=False)
        steps, pos = [], 0
        while pos < len(ids):
            n = rng.randint(1, 4)
            steps.append(ids[pos : pos + n])
            pos += n
        case = {"text": text, "ids": ids, "steps": [len(s) for s in steps]}
        decoded = tok.decode(ids, skip_special_tokens=False)
        if decoded != text:
            case["decoded"] = decoded
        decoded_skip = tok.decode(ids, skip_special_tokens=True)
        if decoded_skip != decoded:
            case["decoded_skip"] = decoded_skip
        if steps and manager is not None:
            case["stream"] = stream(manager, f"r{i}", tail, steps, True)
        cases.append(case)
    common.write_fixture(
        f"tokenize_{family}.json",
        {
            "family": family,
            "sglang": common.sglang_version(),
            **common.checkpoint_info(family),
            "prompt_tail": tail,
            "cases": cases,
        },
        compact=True,
        ascii=family in common.OTHER_MODEL_DIR_VARS,
    )


if __name__ == "__main__":
    for family in sys.argv[1:] or list(common.MODEL_DIRS):
        generate(family)
