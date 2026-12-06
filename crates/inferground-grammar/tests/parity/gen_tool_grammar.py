"""GLM-4.7 / GLM-5.x whole-turn tool-call grammar parity fixtures: the GBNF
SGLang 0.5.22's `generate_glm_grammar` emits (`chat_template_version="glm47"`,
`accommodate_chat_template=True`) for several tool sets and options.

Output: fixtures/glm_tool_grammar.json
"""

import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "inferground-hf-tokenizer", "tests", "parity"))
import common  # noqa: E402
import gen_parsers  # noqa: E402

from sglang.srt.entrypoints.openai.protocol import Tool  # noqa: E402
from sglang.srt.function_call.glm4_moe_detector import GlmSpecialTokenConfig, generate_glm_grammar  # noqa: E402
from llguidance.gbnf_to_lark import any_to_lark  # noqa: E402

EXTRA = [
    {"type": "function", "function": {"name": "enum_tool", "parameters": {"type": "object", "properties": {
        "mode": {"enum": ["fast", "slow", 3, 2.5, True, None]},
        "one": {"enum": ["only"]},
        "multi": {"type": ["string", "null"]},
        "quote": {"type": "string", "description": "a \"quoted\" key"},
    }, "additionalProperties": False}}},
    {"type": "function", "function": {"name": "open_tool", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "additionalProperties": True}}},
    {"type": "function", "function": {"name": "no_params"}},
    {"type": "function", "function": {"name": "\u540d\u5b57", "parameters": {"type": "object", "properties": {"\u57ce\u5e02": {"type": "string"}}}}},
]


def generate():
    tools = gen_parsers.TOOLS + EXTRA
    cases = []
    for thinking in (True, False):
        for required in (False, True):
            for parallel in (True, False):
                for subset in ("all", "one", "none"):
                    chosen = tools if subset == "all" else tools[1:2] if subset == "one" else []
                    functions = [Tool(**t).function for t in chosen] or None
                    grammar = generate_glm_grammar(
                        enable_thinking=thinking,
                        functions=functions,
                        special_tokens=GlmSpecialTokenConfig(),
                        chat_template_version="glm47",
                        accommodate_chat_template=True,
                        allow_multiple_assistant_turns=False,
                        required=required,
                        parallel_tool_calls=parallel,
                    )
                    case = {
                        "thinking": thinking,
                        "required": required,
                        "parallel": parallel,
                        "functions": [[t["function"]["name"], t["function"].get("parameters")] for t in chosen],
                        "grammar_sha256": hashlib.sha256(grammar.encode()).hexdigest(),
                        "grammar_len": len(grammar.encode()),
                        "lark_sha256": hashlib.sha256(any_to_lark(grammar).encode()).hexdigest(),
                    }
                    # Two full texts locate a difference; the rest are digests.
                    if not cases or (not thinking and required and parallel and subset == "all"):
                        case["grammar"] = grammar
                        case["lark"] = any_to_lark(grammar)
                    cases.append(case)
    common.write_fixture_to(os.path.join(HERE, "fixtures", "glm_tool_grammar.json"), {"sglang": common.sglang_version(), "cases": cases})


if __name__ == "__main__":
    generate()
