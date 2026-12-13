"""MiMo tool-call and reasoning parser parity fixtures, against SGLang 0.5.23.

The MiMo reference launch runs `--tool-call-parser mimo --reasoning-parser
mimo`. Each case is a model output in MiMo's format; SGLang's FunctionCallParser
and ReasoningParser, built with the checkpoint's tokenizer, parse it whole
(`unary`) and streamed in three chunkings: one character at a time, one token at
a time, and seeded random chunks. The inputs follow SGLang's MiMo detector and
the expected outputs the ticket lists, plus edge cases of the value conversion.

Run with the interpreter of the SGLang 0.5.23 environment:
    IG_PARITY_MIMO_DIR=/path/to/MiMo $SGLANG_VENV/bin/python -I gen_parsers_mimo.py
Output: fixtures/parsers_mimo.json
"""

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import common  # noqa: E402
from gen_parsers import TOOLS, calls_json, chunkings, unstreamed  # noqa: E402

EXTRA_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "record",
            "parameters": {
                "type": "object",
                "properties": {
                    "count": {"type": "string"},
                    "n": {"type": "int64"},
                    "ratio": {"type": "float"},
                    "flag": {"type": "bool"},
                    "items": {"type": "list"},
                    "conf": {"type": "dict"},
                    "anything": {},
                    "ref": {"$ref": "#/$defs/num"},
                    "maybe": {"type": "null"},
                },
                "$defs": {"num": {"type": "number"}},
            },
        },
    },
    {
        "type": "function",
        "function": {"name": "run", "parameters": {"type": "object", "properties": {"args": {"type": "object"}}}},
    },
    {
        "type": "function",
        "function": {"name": "execute_bash", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}},
    },
]


def call(name, args=(), nl=False):
    sep = "\n" if nl else ""
    body = "".join(f"{sep}<parameter={k}>{v}</parameter>" for k, v in args)
    return f"<tool_call>{sep}<function={name}>{body}{sep}</function>{sep}</tool_call>"


TOOL_TEXTS = [
    "Just an answer, no tools. \u4f60\u597d\uff01",
    call("get_weather", [("city", "Beijing"), ("unit", "c")]),
    "Checking both." + call("search", [("query", "MiMo V2.6"), ("top_k", "5")])
    + call("run", [("args", '{"verbose": true, "paths": ["a.py", "b.py"]}')]),
    call("execute_bash", [("command", "pwd && ls")], nl=True),
    call("get_weather", [("city", "  spaced  "), ("days", "seven"), ("detail", "Yes")]),
    call("get_weather", [("city", "a &amp; b &lt;c&gt; &#x4e2d; &copy &notit; &#0; &#xD800;"), ("days", " 12 ")]),
    call("search", [("top_k", "2.0"), ("query", "null"), ("filters", "{'a': (1, 2)}"), ("tags", "not json")]),
    call("search", [("top_k", "1e3"), ("filters", "[1, 2]"), ("tags", '["x"]')]),
    call("search", [("top_k", "nan"), ("query", "NULL")]),
    call("record", [("count", "2"), ("n", "-7"), ("ratio", "0.5"), ("flag", "TRUE"), ("items", "[1, 'a']"),
                    ("conf", '{"k": null}'), ("anything", "[1, 2]"), ("ref", "3"), ("maybe", "None")]),
    call("record", [("anything", "hello"), ("anything", "True")]),
    call("unknown_tool", [("x", "1")]),
    call("get_weather", [("city", "A")]) + call("unknown_tool") + call("ping"),
    call("ping"),
    "<tool_call><function=ping></tool_call>",
    "<tool_call>no function here</tool_call>after",
    call("get_weather", [("city", "Rome"), ("city", "Milan")]),
    "Checking." + call("ping") + " trailing text",
    call("get_weather", [("city", "Rome")]) + "\n" + call("ping") + "\nmore",
    "<tool_call><function=get_weather><parameter=city>Bei",
    "Text before <tool_call><function=search><parameter=query>x</parameter>",
    "mentions </tool_call> without opening",
    "emoji \U0001f600\U0001f44d\U0001f3fd and \u4e2d\u6587 " + call("search", [("query", "emoji \U0001f600 \u4e2d\u6587")]),
    call("get_weather", [("city", "multi\nline\tvalue")]),
    "partial marker at the end <tool_ca",
    call(" ping ", [(" city ", "x")]),
    call("shape", [("kind", "circle"), ("size", "3")]),
]

T, ET = "<think>", "</think>"
REASONING_TEXTS = [
    f"{T}Let me think.{ET}The answer is 42.",
    f"Thinking without the open tag.{ET}Answer.",
    f"{T}plan the call" + call("ping"),
    "reasoning that leads straight to a call" + call("ping"),
    "truncated reasoning that never ends",
    f"{ET}Empty reasoning, then answer.",
    "No reasoning markers at all.",
    f"{T}\u4e2d\u6587\u63a8\u7406 \U0001f600{ET}\u4e2d\u6587\u56de\u7b54",
    "ends with a partial </thi",
    f"{T}first{ET}answer {T}again{ET} more",
    f"{T}{T}nested{ET}x",
    f"{T}{ET}" + call("get_weather", [("city", "A")]),
    f"{T}mentions <tool_call> mid-sentence{ET}done",
]


def tool_case(tok, tools_json, text, chunks_by_kind):
    from sglang.srt.entrypoints.openai.protocol import Tool
    from sglang.srt.function_call.function_call_parser import FunctionCallParser

    tools = [Tool(**t) for t in tools_json]

    def run(fn):
        try:
            return fn(), None
        except Exception as error:  # noqa: BLE001 - serving_chat keeps the text
            return None, f"{type(error).__name__}: {error}"

    unary, err = run(lambda: FunctionCallParser(tools, "mimo", tokenizer=tok).parse_non_stream(text))
    case = {"text": text, "stream": {}}
    case["unary"] = [unary[0], calls_json(unary[1])] if unary else [text, []]
    if err:
        case["unary_error"] = err
    for kind, chunks in chunks_by_kind.items():
        parser = FunctionCallParser(tools, "mimo", tokenizer=tok)
        steps = []
        raised = None
        for c in chunks:
            got, raised = run(lambda: parser.parse_stream_chunk(c))
            if raised:
                break
            steps.append([got[0], calls_json(got[1])])
        if raised:
            case["stream"][kind] = {"chunks": chunks, "raised": raised}
            continue
        end = parser.parse_stream_end()
        case["stream"][kind] = {
            "chunks": chunks,
            "steps": steps,
            "end": [end[0], calls_json(end[1])],
            "unstreamed": unstreamed(parser.detector),
        }
    return case


def reasoning_case(tok, text, chunks_by_kind, force):
    from sglang.srt.parser.reasoning_parser import ReasoningParser

    def parser():
        return ReasoningParser("mimo", stream_reasoning=True, force_reasoning=force, tokenizer=tok)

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

    d = os.environ.get("IG_PARITY_MIMO_DIR")
    if not d:
        raise SystemExit("set IG_PARITY_MIMO_DIR to the MiMo checkpoint directory")
    tok = AutoTokenizer.from_pretrained(d, local_files_only=True, trust_remote_code=True)
    rng = random.Random(5)
    tools = TOOLS + EXTRA_TOOLS
    tool_cases = [tool_case(tok, tools, text, chunkings(text, tok, rng)) for text in TOOL_TEXTS]
    reasoning_cases = [
        reasoning_case(tok, text, chunkings(text, tok, rng), force)
        for text in REASONING_TEXTS
        for force in (True, False)
    ]
    common.write_fixture(
        "parsers_mimo.json",
        {
            "family": "mimo",
            "reference": f"SGLang {sglang.__version__}",
            "tokenizer_sha256": common.file_sha256(os.path.join(d, "tokenizer.json")),
            "tool_parser": "mimo",
            "reasoning_parser": "mimo",
            "tools": tools,
            "tool_cases": tool_cases,
            "reasoning_cases": reasoning_cases,
        },
        ascii=True,
    )


if __name__ == "__main__":
    main()
