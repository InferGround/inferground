"""Hy4 tool_choice constraint parity fixtures, against SGLang 74c6c8e.

SGLang's `FunctionCallParser.get_structure_constraint` with the `hunyuan`
detector (the parser `--tool-call-parser auto` resolves to on Hy4) builds a
structural tag (`HunyuanDetector.get_structural_tag`) for tool_choice required
and named, and for auto once a tool is strict; with the reasoning parser on,
it starts after the reasoning block (`thinking_mode=False` here, as
`serving_chat.py` passes it then). xgrammar compiles it. Each case walks a
Hy4 model output token by token and records xgrammar's mask over the
comparable tokens (every token but the special ones, which llguidance never
matches against text, and the ones that are not valid UTF-8 alone), as
`gen_tool_constraints.py` does for the other families.

The Rust side (`tests/tool_constraints.rs`) builds its grammar with
`hy4_tool_lark` and must give the same sets.

Run with the interpreter of the SGLang environment:
    IG_PARITY_HY4_DIR=/path/to/Hy4 $SGLANG_VENV/bin/python -I gen_tool_constraints_hy4.py
Output: fixtures/tool_constraints_hy4.json
"""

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

S = ":opensource"
TC, ETC = f"<tool_calls{S}>", f"</tool_calls{S}>"
C, EC = f"<tool_call{S}>", f"</tool_call{S}>"
K, EK = f"<arg_key{S}>", f"</arg_key{S}>"
V, EV = f"<arg_value{S}>", f"</arg_value{S}>"


def call(name, args=()):
    return C + name + "".join(f"{K}{k}{EK}{V}{v}{EV}" for k, v in args) + EC


def block(*calls):
    return TC + "".join(calls) + ETC


def tools_with(strict=()):
    out = json.loads(json.dumps(TOOLS))
    for t in out:
        if t["function"]["name"] in strict:
            t["function"]["strict"] = True
    return out


CASES = [
    ("required", True, (), block(call("get_weather", [("city", "\u5317\u4eac"), ("days", "3")]))),
    ("required", True, (), block(call("get_weather", [("city", "A"), ("unit", "c"), ("detail", "true")]), call("search", [("query", "rust < async"), ("top_k", "5")]))),
    ("required", False, (), block(call("search", [("top_k", "2"), ("query", "x"), ("top_k", "3")]))),
    ("named", True, (), block(call("search", [("filters", '{"a": [1, 2.5]}'), ("tags", '["a"]')]))),
    ("required", True, (), block(call("ping"))),
    ("required", True, (), block(call("ping", [("anything", "goes\nhere")]))),
    ("required", True, (), block(call("shape", [("kind", "circle"), ("size", "3")]))),
    ("auto", True, ("search",), "Let me check. " + block(call("get_weather", [("city", "Oslo")])) + " Done."),
    ("auto", True, ("search",), "Just an answer, no tools."),
    ("auto", True, ("search",), block(call("search", [("query", "a")])) + "then " + block(call("ping"))),
    ("auto", False, ("search",), "One call: " + block(call("ping"))),
]


def generate():
    import xgrammar as xgr
    from llguidance import LLTokenizer
    from transformers import AutoTokenizer
    from sglang.srt.entrypoints.openai.protocol import Tool, ToolChoice
    from sglang.srt.function_call.function_call_parser import FunctionCallParser
    import sglang

    d = os.environ.get("IG_PARITY_HY4_DIR")
    if not d:
        raise SystemExit("set IG_PARITY_HY4_DIR to the Hy4 checkpoint directory")
    config = json.load(open(os.path.join(d, "config.json")))
    n_vocab, eos = config["vocab_size"], [config["eos_token_id"]]
    hf = AutoTokenizer.from_pretrained(d, local_files_only=True)
    path = os.path.join(d, "tokenizer.json")
    lltok = LLTokenizer(open(path, encoding="utf-8").read(), n_vocab=n_vocab, eos_token=eos)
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
    keep = [0] * ((n_vocab + 31) // 32)
    for t in comparable:
        keep[t // 32] |= 1 << (t % 32)
    info = xgr.TokenizerInfo.from_huggingface(hf, vocab_size=n_vocab, stop_token_ids=eos)
    compiler = xgr.GrammarCompiler(info)
    out_cases = []
    for choice, parallel, strict, text in CASES:
        tools_json = tools_with(strict)
        tools = [Tool(**t) for t in tools_json]
        parser = FunctionCallParser(tools, "hunyuan", tokenizer=hf)
        tc = ToolChoice(function={"name": "search"}) if choice == "named" else choice
        constraint = parser.get_structure_constraint(tc, parallel_tool_calls=parallel, thinking_mode=False)
        assert constraint is not None and constraint[0] == "structural_tag", (choice, constraint)
        tag = constraint[1]
        spec = {
            "kind": "hy4",
            "tools": [[t["function"]["name"], t["function"].get("parameters")] for t in tools_json],
            "choice": {"named": "search"} if choice == "named" else choice,
            "parallel": parallel,
        }
        compiled = compiler.compile_structural_tag(tag.model_dump_json() if hasattr(tag, "model_dump_json") else tag)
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
            entry["next_allowed"] = bool((words[t // 32] >> (t % 32)) & 1)
            steps.append(entry)
            assert matcher.accept_token(t), (spec, text, t)
        matcher.fill_next_token_bitmask(bitmask)
        words = [w & 0xFFFFFFFF for w in bitmask[0].tolist()]
        out_cases.append({
            "spec": spec,
            "text": text,
            "ids": ids,
            "steps": steps,
            "eos_allowed": bool((words[eos[0] // 32] >> (eos[0] % 32)) & 1),
        })
    common.write_fixture_to(
        os.path.join(HERE, "fixtures", "tool_constraints_hy4.json"),
        {
            "family": "hy4",
            "sglang": f"{sglang.__version__} (74c6c8e)",
            "reference": "xgrammar " + __import__("importlib.metadata").metadata.version("xgrammar"),
            "tokenizer_sha256": common.file_sha256(path),
            "n_vocab": n_vocab,
            "eos": eos,
            "excluded": excluded,
            "excluded_tags": [],
            "value_marker_refusals": [],
            "cases": out_cases,
        },
        ascii=True,
    )


if __name__ == "__main__":
    generate()
