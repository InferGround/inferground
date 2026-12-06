"""Tool-call and reasoning parser parity fixtures.

Each case is a model output; SGLang 0.5.22's FunctionCallParser and
ReasoningParser parse it whole (`unary`) and streamed in three chunkings:
one character at a time, one token at a time (the family's tokenizer), and
seeded random chunks. Tool cases also record `parse_stream_end` and what
`serving_chat._check_for_unstreamed_tool_args` would still send.

Output: fixtures/parsers_<family>.json
"""

import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

from sglang.srt.entrypoints.openai.protocol import Tool  # noqa: E402
from sglang.srt.function_call.function_call_parser import FunctionCallParser  # noqa: E402
from sglang.srt.parser.reasoning_parser import ReasoningParser  # noqa: E402

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the weather.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "days": {"type": "integer"},
                    "unit": {"type": "string", "enum": ["c", "f"]},
                    "detail": {"type": "boolean"},
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": "Search.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "top_k": {"type": "number"},
                    "filters": {"type": "object"},
                    "tags": {"type": "array", "items": {"type": "string"}},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "shape",
            "description": "A union whose branch decides the argument types.",
            "parameters": {
                "anyOf": [
                    {
                        "type": "object",
                        "properties": {"kind": {"const": "circle"}, "size": {"type": "number"}},
                    },
                    {
                        "type": "object",
                        "properties": {"kind": {"const": "label"}, "size": {"type": "string"}},
                    },
                ]
            },
        },
    },
    {"type": "function", "function": {"name": "ping", "parameters": {"type": "object", "properties": {}}}},
]


def glm_call(name, args):
    return "<tool_call>" + name + "".join(f"<arg_key>{k}</arg_key><arg_value>{v}</arg_value>" for k, v in args) + "</tool_call>"


GLM_TOOL_TEXTS = [
    "Just an answer, no tools. \u4f60\u597d\uff01",
    glm_call("get_weather", [("city", "\u5317\u4eac"), ("days", "3")]),
    "\u8ba9\u6211\u67e5\u4e00\u4e0b\u3002" + glm_call("get_weather", [("city", "Paris"), ("unit", "c"), ("detail", "true")]),
    glm_call("get_weather", [("city", "A")]) + glm_call("search", [("query", "rust async"), ("top_k", "5")]),
    glm_call("get_weather", [("city", "A")]) + "\n" + glm_call("get_weather", [("city", "B")]) + " done",
    glm_call("search", [("query", 'say "hi"\\n and \\\\ back'), ("filters", '{"lang": "zh", "n": [1, 2]}'), ("tags", '["a", "b"]')]),
    glm_call("search", [("top_k", "2.5"), ("query", "1234")]),
    glm_call("ping", []),
    "<tool_call>ping</tool_call>",
    glm_call("unknown_tool", [("x", "1")]),
    glm_call("shape", [("kind", "circle"), ("size", "3")]),
    glm_call("shape", [("kind", "label"), ("size", "3")]),
    glm_call("get_weather", [("city", "  spaced  "), ("days", "seven")]),
    "<tool_call>get_weather<arg_key>city</arg_key>\n<arg_value>\u4e0a\u6d77</arg_value></tool_call>",
    "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Rome",
    "Text before <tool_call>search<arg_key>query</arg_key><arg_value>x</arg_value>",
    "mentions </tool_call> without opening",
    glm_call("search", [("query", "emoji 😀👍🏽 and \u4e2d\u6587")]),
]


def dsml(tags, invokes, prefix="\n\n"):
    block, invoke, param = tags
    body = "\n".join(
        f'<\uff5cDSML\uff5c{invoke} name="{name}">\n'
        + "\n".join(f'<\uff5cDSML\uff5c{param} name="{k}" string="{s}">{v}</\uff5cDSML\uff5c{param}>' for k, s, v in args)
        + f"\n</\uff5cDSML\uff5c{invoke}>"
        for name, args in invokes
    )
    return f"{prefix}<\uff5cDSML\uff5c{block}>\n{body}\n</\uff5cDSML\uff5c{block}>"


def dsml_texts(tags):
    block, invoke, param = tags
    w = ("get_weather", [("city", "true", "\u5317\u4eac"), ("days", "false", "3")])
    s = ("search", [("query", "true", "  padded  "), ("filters", "false", '{"a": [1, 2.5]}')])
    return [
        "Plain answer without tools.",
        dsml(tags, [w]),
        "I'll check." + dsml(tags, [w]),
        dsml(tags, [w, s]),
        dsml(tags, [("unknown_tool", [("x", "true", "1")])]),
        f'\n\n<\uff5cDSML\uff5c{block}>\n<\uff5cDSML\uff5c{invoke} name="ping"/>\n</\uff5cDSML\uff5c{block}>',
        f'<\uff5cDSML\uff5c{block}>\n<\uff5cDSML\uff5c{invoke} name="search">\n{{"query": "json body", "top_k": 3}}\n</\uff5cDSML\uff5c{invoke}>\n</\uff5cDSML\uff5c{block}>',
        f'Bare invoke: <\uff5cDSML\uff5c{invoke} name="get_weather">\n<\uff5cDSML\uff5c{param} name="city" string="true">Oslo</\uff5cDSML\uff5c{param}>\n</\uff5cDSML\uff5c{invoke}>',
        dsml(tags, [w]) + "\nTrailing text.",
        f'<\uff5cDSML\uff5c{block}>\n<\uff5cDSML\uff5c{invoke} name="get_weather">\n<\uff5cDSML\uff5c{param} name="city">no string attr</\uff5cDSML\uff5c{param}>\n</\uff5cDSML\uff5c{invoke}>\n</\uff5cDSML\uff5c{block}>',
        f'<\uff5cDSML\uff5c{block}>\n<\uff5cDSML\uff5c{invoke} name="get_weather">\n<\uff5cDSML\uff5c{param} name="city" string="true">Ber',
        dsml(tags, [("search", [("tags", "false", '["x", "y"]'), ("top_k", "false", "not json")])]),
        "emoji 😀 and </\uff5cDSML\uff5c" + invoke + "> stray closer",
    ]


REASONING_TEXTS = {
    "glm": [
        "<think>Let me think.</think>The answer is 42.",
        "Thinking without the open tag.</think>Answer.",
        "<think>plan the call<tool_call>get_weather<arg_key>city</arg_key><arg_value>A</arg_value></tool_call>",
        "<think>truncated reasoning that never ends",
        "<think></think>Empty reasoning, then answer.",
        "No reasoning markers at all.",
        "<think>\u4e2d\u6587\u63a8\u7406 😀</think>\u4e2d\u6587\u56de\u7b54",
        "<think>ends with a partial </thi",
    ],
    "deepseek_v4": [
        "<think>Reason.</think>Answer.",
        "Reason first.</think>Then answer.",
        "Reason, then a call.\n\n<\uff5cDSML\uff5ctool_calls>\n<\uff5cDSML\uff5cinvoke name=\"x\"/>\n</\uff5cDSML\uff5ctool_calls>",
        "Mentions <\uff5cDSML\uff5ctool_calls> mid-line, still reasoning</think>answer",
        "truncated reasoning\n<\uff5cDSML\uff5ctool_ca",
        "No markers.",
        "</think>Empty reasoning.",
    ],
}
REASONING_TEXTS["deepseek_v41"] = [
    t.replace("<\uff5cDSML\uff5ctool_calls>", "<\uff5cDSML\uff5c calls>").replace("</\uff5cDSML\uff5ctool_calls>", "</\uff5cDSML\uff5c calls>").replace("<\uff5cDSML\uff5ctool_ca", "<\uff5cDSML\uff5c ca")
    for t in REASONING_TEXTS["deepseek_v4"]
]


def chunkings(text, tokenizer, rng):
    by_char = list(text)
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    cuts = sorted({end for _, end in enc["offset_mapping"] if 0 < end < len(text)})
    by_token, last = [], 0
    for cut in cuts + [len(text)]:
        if cut > last:
            by_token.append(text[last:cut])
            last = cut
    rand, pos = [], 0
    while pos < len(text):
        n = rng.randint(1, 12)
        rand.append(text[pos : pos + n])
        pos += n
    return {"char": by_char, "token": by_token, "random": rand}


def calls_json(calls):
    return [[c.tool_index, c.name, c.parameters] for c in calls]


def unstreamed(detector):
    """serving_chat._check_for_unstreamed_tool_args, as (index, remaining)."""
    prev = getattr(detector, "prev_tool_call_arr", None)
    streamed = getattr(detector, "streamed_args_for_tool", None)
    if not prev or not streamed:
        return None
    index = len(prev) - 1
    if index < 0 or index >= len(streamed):
        return None
    expected = prev[index].get("arguments", {})
    expected = expected if isinstance(expected, str) else json.dumps(expected, ensure_ascii=False)
    actual = streamed[index]
    remaining = expected[len(actual):] if expected.startswith(actual) else ""
    return [index, remaining] if remaining else None


def tool_case(parser_name, text, chunks_by_kind):
    tools = [Tool(**t) for t in TOOLS]
    unary = FunctionCallParser(tools, parser_name).parse_non_stream(text)
    case = {"text": text, "unary": [unary[0], calls_json(unary[1])], "stream": {}}
    for kind, chunks in chunks_by_kind.items():
        parser = FunctionCallParser(tools, parser_name)
        steps = [list(parser.parse_stream_chunk(c)) for c in chunks]
        end = parser.parse_stream_end()
        case["stream"][kind] = {
            "chunks": chunks,
            "steps": [[n, calls_json(c)] for n, c in steps],
            "end": [end[0], calls_json(end[1])],
            "unstreamed": unstreamed(parser.detector),
        }
    return case


def reasoning_case(parser_name, text, chunks_by_kind, force):
    unary = ReasoningParser(parser_name, stream_reasoning=True, force_reasoning=force).parse_non_stream(text)
    case = {"text": text, "force_reasoning": force, "unary": [unary[0] or "", unary[1] or ""], "stream": {}}
    for kind, chunks in chunks_by_kind.items():
        parser = ReasoningParser(parser_name, stream_reasoning=True, force_reasoning=force)
        steps = [[r or "", n or ""] for r, n in (parser.parse_stream_chunk(c) for c in chunks)]
        end = parser.parse_stream_end()
        case["stream"][kind] = {"chunks": chunks, "steps": steps, "end": [end[0] or "", end[1] or ""]}
    return case


def generate(family):
    tok = common.load_hf_tokenizer(family)
    rng = random.Random(7)
    tool_parser = common.TOOL_PARSERS[family]
    if family == "glm":
        texts = GLM_TOOL_TEXTS
    elif family == "deepseek_v4":
        texts = dsml_texts(("tool_calls", "invoke", "parameter"))
    else:
        texts = dsml_texts((" calls", " invoke", " parameter"))
    tool_cases = [tool_case(tool_parser, t, chunkings(t, tok, rng)) for t in texts]
    reasoning_parser = common.REASONING_PARSERS[family]
    reasoning_cases = [
        reasoning_case(reasoning_parser, t, chunkings(t, tok, rng), force)
        for t in REASONING_TEXTS[family]
        for force in (False, True)
    ]
    common.write_fixture(
        f"parsers_{family}.json",
        {
            "family": family,
            "sglang": common.sglang_version(),
            "tool_parser": tool_parser,
            "reasoning_parser": reasoning_parser,
            "tools": TOOLS,
            "tool_cases": tool_cases,
            "reasoning_cases": reasoning_cases,
        },
        compact=True,
    )


if __name__ == "__main__":
    for family in sys.argv[1:] or list(common.MODEL_DIRS):
        generate(family)
