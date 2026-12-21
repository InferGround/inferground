"""MiMo forced tool-call constraint parity fixtures, against SGLang 0.5.23.

SGLang's MiMo detector has no structural tag and does not parse forced calls
natively, so for tool_choice required and named
`FunctionCallParser.get_structure_constraint` returns a `json_schema`
constraint: `get_json_schema_constraint` (`function_call/utils.py`), a JSON
array of `{"name", "parameters"}` objects. xgrammar compiles it (SGLang's
default grammar backend, `any_whitespace=True`).

The fixture records:
- `schema_cases`: the schema SGLang builds for a set of tools and a
  tool_choice, or the error it raises (conflicting `$defs`); the Rust side
  (`tests/tool_constraints.rs`) builds it with `tool_call_array_schema`;
- `cases`: forced outputs walked token by token, with xgrammar's mask over the
  comparable tokens at each step (as `gen_tool_constraints.py` does); the Rust
  side compiles the schema through llguidance after `xgrammar_semantics`, as
  the server does, and must give the same sets. The tokens whose text holds
  the `\\/` escape or a raw U+007F are left out of the comparison (llguidance's
  JSON strings refuse them, xgrammar's accept them).

Where the schema forces the next text (a fixed key, a one-value enum),
llguidance allows only the longest token that spells it, while xgrammar also
allows its shorter prefixes (`n`, `na`, `nam` before `name`); both lead to the
same text. `token_text` gives the text of every token in a recorded `allow`
set so the Rust side can tell that case apart. Right after the `-` of an
`integer`, llguidance also allows `0` (JSON `-0`), which xgrammar refuses;
`minus_tokens` (the walked tokens that end in `-`) and `zero_token` name those
tokens for the same purpose. The walks keep each string escape inside one
token: after a token that ends in a lone backslash, xgrammar also allows the
`\/` escape and a lone low surrogate (`\uDC00`..`\uDFFF`), which llguidance
refuses.

Run with the interpreter of the SGLang 0.5.23 environment:
    IG_PARITY_MIMO_DIR=/path/to/MiMo $SGLANG_VENV/bin/python -I gen_tool_constraints_mimo.py
Output: fixtures/tool_constraints_mimo.json
"""

import copy
import hashlib
import json
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "inferground-hf-tokenizer", "tests", "parity"))
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import common  # noqa: E402
from gen_parsers import TOOLS  # noqa: E402


def tool(name, parameters=None, absent=False):
    function = {"name": name}
    if not absent:
        function["parameters"] = parameters
    return {"type": "function", "function": function}


DEFS_A = {"type": "object", "properties": {"x": {"$ref": "#/$defs/Num"}}, "$defs": {"Num": {"type": "integer"}}}
DEFS_B = {"type": "object", "properties": {"y": {"$ref": "#/$defs/Num"}}, "$defs": {"Num": {"type": "integer"}, "Str": {"type": "string"}}}
DEFS_CONFLICT = {"type": "object", "properties": {"z": {"$ref": "#/$defs/Num"}}, "$defs": {"Num": {"type": "number"}}}
NO_PARAMETERS = [tool("noop", absent=True), tool("nul", None), tool("empty", {}), tool("obj", {"type": "object"})]
STRICT = copy.deepcopy(TOOLS)
STRICT[0]["function"]["strict"] = True

# (tools, tool_choice, parallel)
SCHEMA_CASES = [
    (TOOLS, "required", True),
    (TOOLS, "required", False),
    (TOOLS, "search", True),
    (TOOLS, "get_weather", False),
    (STRICT, "required", True),
    (STRICT, "get_weather", True),
    (NO_PARAMETERS, "required", True),
    (NO_PARAMETERS, "noop", True),
    (NO_PARAMETERS, "empty", False),
    ([tool("a", DEFS_A), tool("b", DEFS_B)], "required", True),
    ([tool("a", DEFS_A), tool("b", DEFS_B)], "a", True),
    ([tool("a", DEFS_A), tool("c", DEFS_CONFLICT)], "required", True),
    ([tool("a", DEFS_A), tool("c", DEFS_CONFLICT)], "a", True),
]

WEATHER = '{"name": "get_weather", "parameters": {"city": "\u5317\u4eac", "days": 3}}'
# (schema case index, forced output)
WALKS = [
    (0, "[" + WEATHER + "]"),
    (0, '[{"name":"search","parameters":{"query":"rust < async","top_k":5.5,"filters":{"lang":"zh","n":[1,2.5e3]},"tags":["a","b"]}}]'),
    (0, "[" + WEATHER + ', {"name": "ping", "parameters": {}}]'),
    (0, '[{"name": "shape", "parameters": {"kind": "circle", "size": 3}}]'),
    (0, '[\n  {\n    "name": "get_weather",\n    "parameters": {\n      "city": "A",\n      "unit": "c",\n      "detail": true\n    }\n  }\n]'),
    (1, "[" + WEATHER + "]"),
    (2, '[{"name": "search", "parameters": {"query": "say \\"hi\\" \u00e9 \U0001f600"}}, {"name": "search", "parameters": {}}]'),
    (3, '[{"name": "get_weather", "parameters": {"city": "Oslo"}}]'),
    (6, '[{"name": "noop", "parameters": {}}, {"name": "obj", "parameters": {"any": [1, {"k": null}]}}]'),
    (8, '[{"name": "empty", "parameters": {}}]'),
    (9, '[{"name": "b", "parameters": {"y": 7}}, {"name": "a", "parameters": {"x": -2}}]'),
]


def schema_for(tools_json, choice, parallel):
    """What serving_chat ends up with: `get_structure_constraint`, then its
    fallback recomputing `get_json_schema_constraint` outside the try."""
    from sglang.srt.entrypoints.openai.protocol import Tool, ToolChoice
    from sglang.srt.function_call.function_call_parser import FunctionCallParser
    from sglang.srt.function_call.utils import get_json_schema_constraint

    tools = [Tool(**t) for t in tools_json]
    tc = choice if choice == "required" else ToolChoice(function={"name": choice})
    constraint = FunctionCallParser(tools, "mimo").get_structure_constraint(tc, parallel_tool_calls=parallel, thinking_mode=False)
    if constraint is None:
        return None, get_error(lambda: get_json_schema_constraint(tools, tc, parallel_tool_calls=parallel))
    assert constraint[0] == "json_schema", constraint
    return constraint[1], None


def get_error(fn):
    try:
        fn()
    except Exception as error:  # noqa: BLE001 - serving_chat answers 400
        return f"{type(error).__name__}: {error}"
    raise AssertionError("expected an error")


def generate():
    import xgrammar as xgr
    from llguidance import LLTokenizer
    from transformers import AutoTokenizer
    import sglang

    d = os.environ.get("IG_PARITY_MIMO_DIR")
    if not d:
        raise SystemExit("set IG_PARITY_MIMO_DIR to the MiMo checkpoint directory")
    config = json.load(open(os.path.join(d, "config.json")))
    eos_config = config["eos_token_id"]
    n_vocab, eos = config["vocab_size"], eos_config if isinstance(eos_config, list) else [eos_config]
    hf = AutoTokenizer.from_pretrained(d, local_files_only=True, trust_remote_code=True)
    path = os.path.join(d, "tokenizer.json")
    lltok = LLTokenizer(open(path, encoding="utf-8").read(), n_vocab=n_vocab, eos_token=eos[0])
    excluded = []
    for t in range(n_vocab):
        if lltok.is_special_token(t):
            excluded.append(t)
            continue
        try:
            lltok.decode_bytes([t]).decode("utf-8")
        except UnicodeDecodeError:
            excluded.append(t)
    excluded_set = set(excluded)
    comparable = [t for t in range(n_vocab) if t not in excluded_set]
    json_escape = [t for t in comparable if "\x7f" in lltok.decode_str([t]) or "\\/" in lltok.decode_str([t])]
    json_escape_set = set(json_escape)
    comparable = [t for t in comparable if t not in json_escape_set]
    keep = [0] * ((n_vocab + 31) // 32)
    for t in comparable:
        keep[t // 32] |= 1 << (t % 32)
    info = xgr.TokenizerInfo.from_huggingface(hf, vocab_size=n_vocab, stop_token_ids=eos)
    compiler = xgr.GrammarCompiler(info)

    schema_cases = []
    for tools_json, choice, parallel in SCHEMA_CASES:
        schema, error = schema_for(tools_json, choice, parallel)
        spec = {
            "kind": "json_array",
            "tools": [[t["function"]["name"], t["function"].get("parameters")] for t in tools_json],
            "named": None if choice == "required" else choice,
            "parallel": parallel,
        }
        schema_cases.append({"spec": spec, "schema": schema, "error": error})

    out_cases = []
    token_text = {}
    for index, text in WALKS:
        case = schema_cases[index]
        compiled = compiler.compile_json_schema(json.dumps(case["schema"], ensure_ascii=False), any_whitespace=True)
        matcher = xgr.GrammarMatcher(compiled)
        bitmask = xgr.allocate_token_bitmask(1, n_vocab)
        ids = hf.encode(text, add_special_tokens=False)
        steps = []
        for t in ids:
            matcher.fill_next_token_bitmask(bitmask)
            words = [w & 0xFFFFFFFF for w in bitmask[0].tolist()]
            normalized = [w & k for w, k in zip(words, keep)]
            raw = b"".join(struct.pack("<I", w) for w in normalized)
            count = sum(bin(w).count("1") for w in normalized)
            entry = {"next": t, "count": count, "sha256": hashlib.sha256(raw).hexdigest()}
            if count <= 512:
                entry["allow"] = [k for k in comparable if (normalized[k // 32] >> (k % 32)) & 1]
                for k in entry["allow"]:
                    token_text[str(k)] = lltok.decode_str([k])
            entry["next_allowed"] = bool((words[t // 32] >> (t % 32)) & 1)
            steps.append(entry)
            assert matcher.accept_token(t), (case["spec"], text, t)
        matcher.fill_next_token_bitmask(bitmask)
        words = [w & 0xFFFFFFFF for w in bitmask[0].tolist()]
        out_cases.append({
            "spec": case["spec"],
            "text": text,
            "ids": ids,
            "steps": steps,
            "eos_allowed": bool((words[eos[0] // 32] >> (eos[0] % 32)) & 1),
        })
        print(index, len(ids), "tokens")
    common.write_fixture_to(
        os.path.join(HERE, "fixtures", "tool_constraints_mimo.json"),
        {
            "family": "mimo",
            "sglang": sglang.__version__,
            "reference": "xgrammar " + __import__("importlib.metadata").metadata.version("xgrammar"),
            "tokenizer_sha256": common.file_sha256(path),
            "n_vocab": n_vocab,
            "eos": eos,
            "excluded": excluded + json_escape,
            "excluded_tags": [],
            "value_marker_refusals": [],
            "schema_cases": schema_cases,
            "minus_tokens": sorted({t for c in out_cases for t in c["ids"] if lltok.decode_str([t]).endswith("-")}),
            "zero_token": hf.convert_tokens_to_ids("0"),
            "token_text": dict(sorted(token_text.items(), key=lambda kv: int(kv[0]))),
            "cases": out_cases,
        },
        ascii=True,
    )


if __name__ == "__main__":
    generate()
