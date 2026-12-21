"""Forced tool-call (JSON array) parser parity fixtures, against SGLang 0.5.23.

For tool_choice required or named on a tool parser without a model-native
forced format (MiMo), SGLang constrains the output to a JSON array of
`{"name", "parameters"}` objects and parses it apart from the model's parser:
- whole output: `OpenAIServingChat._process_tool_calls`, `is_required` branch
  (called here on a bare serving object with `--tool-call-parser mimo`);
- streaming: `JsonArrayParser.parse_streaming_increment` per chunk and its
  `finish` at the end (`_process_tool_call_stream` with `flush`), then
  `_check_for_unstreamed_tool_args`; chunked by character, by token (MiMo's
  tokenizer) and in seeded random pieces;
- `partial_json`: SGLang's `_partial_json_loads` on every prefix of a few
  texts, with and without partial strings, as the streaming parser calls it.

Run with the interpreter of the SGLang 0.5.23 environment:
    IG_PARITY_MIMO_DIR=/path/to/MiMo $SGLANG_VENV/bin/python -I gen_parsers_json_array.py
Output: fixtures/parsers_json_array.json
"""

import json
import os
import random
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import common  # noqa: E402
from gen_parsers import TOOLS, calls_json, chunkings, unstreamed  # noqa: E402

W = '{"name": "get_weather", "parameters": {"city": "\u5317\u4eac", "days": 3}}'
TEXTS = [
    "[" + W + "]",
    '[{"name":"search","parameters":{"query":"rust < async","top_k":5.5}},{"name":"ping","parameters":{}}]',
    '[\n  {\n    "name": "get_weather",\n    "parameters": {\n      "city": "A",\n      "unit": "c",\n      "detail": true\n    }\n  }\n]',
    "\n[" + W + "]",
    '[{"name": "search", "parameters": {"query": "say \\"hi\\" \\\\ \\u00e9 \\n \U0001f600 \u4e2d\u6587"}}]',
    '[{"name": "search", "parameters": {"filters": {"n": [1, 2.5e3, -0.5, 1.0], "ok": false, "x": null}, "tags": ["a", "b"]}}]',
    "[" + W + ', {"name": "nope", "parameters": {}}, {"name": "ping", "parameters": {}}]',
    '{"name": "ping", "parameters": {}}',
    '[{"name": "get_weather", "arguments": {"city": "A"}}]',
    '[{"name": "ping"}]',
    '[{"name": "get_weather", "parameters": {"city": "Ber',
    '[{"name": "get_weather", "param',
    "[" + W + "] done",
    "I cannot call tools here.",
    '[{"name": "ping", "parameters": null}]',
    "[" + W + ", " + W + ", " + W + "]",
    '[{"name": "get_weather", "parameters": {"city": "A"}, "arguments": {"city": "B"}}]',
    '[{"name": 3, "parameters": {}}]',
    '[{"name": "search", "parameters": {"top_k": 12345678901234567890}}]',
    "[]",
    '[{"parameters": {"city": "A"}, "name": "get_weather"}]',
    '[{"name": "get_weather", "parameters": {"city": "A"}},{"name": "get_weather", "parameters": {"city": "B"}}]',
    '[{"name": "shape", "parameters": {"kind": "circle", "size": 3}}] ',
    '["get_weather"]',
]

PARTIAL_TEXTS = [
    '{"name": "get_weather", "parameters": {"city": "Ber lin", "days": [1, 2.5e-3, true, null], "x": {"k": "\\u00e9\\"q"}}}, {"name": "ping"',
    ', {"name": "ping", "parameters": {"a": -1}}]',
    '{"a": "x\\\\", "b": [ ], "c": {}, "d": "\U0001f600"}  ',
]


def unary_case(server, tools, text, choice):
    finish = {"type": "stop", "matched": "<eos>"}
    result = server._process_tool_calls(text, tools, finish, choice)
    calls = None
    if result.tool_calls is not None:
        calls = [[c.index, c.function.name, c.function.arguments] for c in result.tool_calls]
    return {"calls": calls, "text": result.remaining_text, "finish": result.finish_reason["type"]}


def main():
    from transformers import AutoTokenizer
    from partial_json_parser.core.exceptions import MalformedJSON
    from partial_json_parser.core.options import Allow
    from sglang.srt.entrypoints.openai.protocol import Tool, ToolChoice
    from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat
    from sglang.srt.function_call.json_array_parser import JsonArrayParser
    from sglang.srt.function_call.utils import _partial_json_loads
    import sglang

    d = os.environ.get("IG_PARITY_MIMO_DIR")
    if not d:
        raise SystemExit("set IG_PARITY_MIMO_DIR to the MiMo checkpoint directory")
    tok = AutoTokenizer.from_pretrained(d, local_files_only=True, trust_remote_code=True)
    server = OpenAIServingChat.__new__(OpenAIServingChat)
    server.tool_call_parser = "mimo"
    server.tokenizer_manager = SimpleNamespace(tokenizer=tok)
    tools = [Tool(**t) for t in TOOLS]
    rng = random.Random(7)
    cases = []
    for text in TEXTS:
        case = {"text": text, "stream": {}}
        case["unary_required"] = unary_case(server, tools, text, "required")
        case["unary_named"] = unary_case(server, tools, text, ToolChoice(function={"name": "get_weather"}))
        for kind, chunks in chunkings(text, tok, rng).items():
            parser = JsonArrayParser()
            steps = []
            for c in chunks:
                r = parser.parse_streaming_increment(c, tools)
                steps.append([r.normal_text, calls_json(r.calls)])
            end = parser.finish(tools)
            case["stream"][kind] = {
                "chunks": chunks,
                "steps": steps,
                "end": [end.normal_text, calls_json(end.calls)],
                "unstreamed": unstreamed(parser),
            }
        cases.append(case)

    partial = []
    for text in PARTIAL_TEXTS:
        for end in range(1, len(text) + 1):
            for strings in (True, False):
                flags = Allow.ALL if strings else Allow.ALL & ~Allow.STR
                entry = {"text": text[:end], "strings": strings}
                try:
                    value, used = _partial_json_loads(text[:end], flags)
                    entry["value"], entry["end"] = value, used
                except (MalformedJSON, json.JSONDecodeError):
                    entry["error"] = "malformed"
                except Exception:  # noqa: BLE001 - the streaming parser returns nothing
                    entry["error"] = "other"
                partial.append(entry)

    common.write_fixture(
        "parsers_json_array.json",
        {
            "reference": f"SGLang {sglang.__version__}",
            "tools": TOOLS,
            "cases": cases,
            "partial_json": partial,
        },
        compact=True,
        ascii=True,
    )


if __name__ == "__main__":
    main()
