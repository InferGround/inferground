"""Hy4 tool-call and reasoning parser parity fixtures, against SGLang 74c6c8e.

The Hy4 reference launch resolves `--tool-call-parser auto` and
`--reasoning-parser auto` to `hunyuan` (`gen_chat_hy4.py` records it). Each case
is a model output in the Hy4 dialect (the checkpoint's `:opensource` token
suffix, no `<tool_sep>`); SGLang's FunctionCallParser and ReasoningParser,
built with the checkpoint's tokenizer, parse it whole (`unary`) and streamed in
three chunkings: one character at a time, one token at a time, and seeded
random chunks. The inputs follow SGLang's `test_hunyuan_detector.py` and the
vLLM 5790aa8 `tool/hy.rs` tests, in the Hy4 dialect.

Run with the interpreter of the SGLang environment:
    IG_PARITY_HY4_DIR=/path/to/Hy4 $SGLANG_VENV/bin/python -I gen_parsers_hy4.py
Output: fixtures/parsers_hy4.json
"""

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import common  # noqa: E402
from gen_parsers import TOOLS, calls_json, chunkings, unstreamed  # noqa: E402

S = ":opensource"
TC, ETC = f"<tool_calls{S}>", f"</tool_calls{S}>"
C, EC = f"<tool_call{S}>", f"</tool_call{S}>"
K, EK = f"<arg_key{S}>", f"</arg_key{S}>"
V, EV = f"<arg_value{S}>", f"</arg_value{S}>"
T, ET = f"<think{S}>", f"</think{S}>"

EXTRA_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "record",
            "parameters": {
                "type": "object",
                "properties": {
                    "count": {"type": "string"},
                    " count ": {"type": "integer"},
                    "maybe": {"type": ["string", "null"]},
                    "ratio": {"type": "float"},
                    "n": {"type": "int64"},
                    "ref": {"$ref": "#/$defs/num"},
                },
                "$defs": {"num": {"type": "number"}},
            },
        },
    },
]


def call(name, args=()):
    return C + name + "".join(f"{K}{k}{EK}{V}{v}{EV}" for k, v in args) + EC


def block(*calls):
    return TC + "".join(calls) + ETC


TOOL_TEXTS = [
    "Just an answer, no tools. \u4f60\u597d\uff01",
    block(call("get_weather", [("city", "\u5317\u4eac"), ("days", "3")])),
    "\u8ba9\u6211\u67e5\u4e00\u4e0b\u3002" + block(call("get_weather", [("city", "Paris"), ("unit", "c"), ("detail", "true")])),
    block(call("get_weather", [("city", "A")]), call("search", [("query", "rust async"), ("top_k", "5")])),
    block(call("ping")),
    block(call("get_weather", [("city", "Beijing")]), call("ping")),
    block(call("search", [("query", 'say "hi"\\n and \\\\ back'), ("filters", '{"lang": "zh", "n": [1, 2]}'), ("tags", '["a", "b"]')])),
    block(call("search", [("top_k", "2.5"), ("query", "1234")])),
    block(call("unknown_tool", [("x", "1")])),
    block(call("get_weather", [("city", "A")]), call("unknown_tool"), call("ping")),
    block(call("shape", [("kind", "circle"), ("size", "3")])),
    block(call("get_weather", [("city", "  spaced  "), ("days", "seven")])),
    block(call("get_weather", [("city", "Rome"), ("city", "Milan")])),
    block(call("record", [("count", "2"), (" count ", "7"), ("maybe", "null"), ("ratio", "1.5"), ("n", "12"), ("ref", "3")])),
    TC + C + "get_weather" + K + "city" + EK + "\n" + V + "\u4e0a\u6d77" + EV + EC + ETC,
    "Checking." + block(call("ping")) + " trailing text",
    block(call("get_weather", [("city", "Rome")])) + "\n" + block(call("ping")),
    call("get_weather", [("city", "bare")]),
    call("get_weather", [("city", "bare")]) + " after " + call("ping"),
    TC + C + "get_weather" + K + "city" + EK + V + "Bei",
    TC + C + "get_weather",
    TC + C + "get_weather" + K + "city" + EK + "Beijing" + EC + ETC,
    "Text before " + TC + C + "search" + K + "query" + EK + V + "x" + EV,
    "mentions " + EC + " without opening",
    "emoji \U0001f600\U0001f44d\U0001f3fd and \u4e2d\u6587 " + block(call("search", [("query", "emoji \U0001f600\U0001f44d\U0001f3fd and \u4e2d\u6587")])),
    block(call("get_weather", [("city", "multi\nline\tvalue")])),
    "partial marker at the end <tool_ca",
]

REASONING_TEXTS = [
    f"{T}Let me think.{ET}The answer is 42.",
    f"Thinking without the open tag.{ET}Answer.",
    f"plan the call{ET}" + block(call("get_weather", [("city", "A")])),
    "reasoning that leads straight to a call" + block(call("ping")),
    "truncated reasoning that never ends",
    f"{ET}Empty reasoning, then answer.",
    "No reasoning markers at all.",
    f"\u4e2d\u6587\u63a8\u7406 \U0001f600{ET}\u4e2d\u6587\u56de\u7b54",
    "ends with a partial </think:open",
    f"first{ET}answer {T}again{ET} more",
    f"{T}{T}nested{ET}x",
]


def tool_case(tok, tools_json, text, chunks_by_kind):
    from sglang.srt.entrypoints.openai.protocol import Tool
    from sglang.srt.function_call.function_call_parser import FunctionCallParser

    tools = [Tool(**t) for t in tools_json]
    unary = FunctionCallParser(tools, "hunyuan", tokenizer=tok).parse_non_stream(text)
    case = {"text": text, "unary": [unary[0], calls_json(unary[1])], "stream": {}}
    for kind, chunks in chunks_by_kind.items():
        parser = FunctionCallParser(tools, "hunyuan", tokenizer=tok)
        steps = [list(parser.parse_stream_chunk(c)) for c in chunks]
        end = parser.parse_stream_end()
        case["stream"][kind] = {
            "chunks": chunks,
            "steps": [[n, calls_json(c)] for n, c in steps],
            "end": [end[0], calls_json(end[1])],
            "unstreamed": unstreamed(parser.detector),
        }
    return case


def reasoning_case(tok, text, chunks_by_kind, force):
    from sglang.srt.parser.reasoning_parser import ReasoningParser

    def parser():
        return ReasoningParser("hunyuan", stream_reasoning=True, force_reasoning=force, tokenizer=tok)

    unary = parser().parse_non_stream(text)
    case = {"text": text, "force_reasoning": force, "unary": [unary[0] or "", unary[1] or ""], "stream": {}}
    for kind, chunks in chunks_by_kind.items():
        p = parser()
        steps = [[r or "", n or ""] for r, n in (p.parse_stream_chunk(c) for c in chunks)]
        end = p.parse_stream_end()
        case["stream"][kind] = {"chunks": chunks, "steps": steps, "end": [end[0] or "", end[1] or ""]}
    return case


def main():
    from transformers import AutoTokenizer
    import sglang

    d = os.environ.get("IG_PARITY_HY4_DIR")
    if not d:
        raise SystemExit("set IG_PARITY_HY4_DIR to the Hy4 checkpoint directory")
    tok = AutoTokenizer.from_pretrained(d, local_files_only=True)
    rng = random.Random(4)
    tools = TOOLS + EXTRA_TOOLS
    tool_cases = [tool_case(tok, tools, text, chunkings(text, tok, rng)) for text in TOOL_TEXTS]
    reasoning_cases = [
        reasoning_case(tok, text, chunkings(text, tok, rng), force)
        for text in REASONING_TEXTS
        for force in (True, False)
    ]
    common.write_fixture(
        "parsers_hy4.json",
        {
            "family": "hy4",
            "reference": f"SGLang {sglang.__version__} (74c6c8e)",
            "tokenizer_sha256": common.file_sha256(os.path.join(d, "tokenizer.json")),
            "tool_parser": "hunyuan",
            "reasoning_parser": "hunyuan",
            "tools": tools,
            "tool_cases": tool_cases,
            "reasoning_cases": reasoning_cases,
        },
        ascii=True,
    )


if __name__ == "__main__":
    main()
