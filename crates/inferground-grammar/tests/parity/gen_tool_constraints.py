"""tool_choice constraint parity fixtures, with SGLang 0.5.22's default
grammar backend (xgrammar 0.2.7) as the reference.

GLM without strict tools: the whole-turn GBNF SGLang builds
(`generate_glm_grammar`, glm47). DeepSeek-V4 / V4.1 without strict tools: the
structural tags SGLang builds for tool_choice required / named
(`FunctionCallParser.get_structure_constraint`, xgrammar's builtin
deepseek_v4 / deepseek_v4_1 tags). With a `strict` tool, the constraint
`serving_chat.py` builds for it (`sglang_tool_constraint` below): xgrammar's
builtin glm_4_7 / deepseek_v4 / deepseek_v4_1 tags with the strict tools'
parameter schemas, for tool_choice auto too, behind the reasoning parser
(SGLang strips the think tokens from the tag's excludes). Each case walks a model output
token by token and records xgrammar's mask over the comparable tokens: every
token except the ones the two engines treat differently by design (special
tokens, which llguidance never matches against text, and tokens whose bytes
are not valid UTF-8 on their own). Each step stores the popcount and sha256
of that normalized mask (ceil(vocab / 32) little-endian u32 words, excluded
bits cleared), the allowed list when it is short, and the last step whether
EOS is allowed.

The Rust side (`tests/tool_constraints.rs`) builds its llguidance grammars
with `glm47_assistant_lark` / `dsml_tool_lark` and must give the same sets.

Output: fixtures/tool_constraints_<family>.json
"""

import hashlib
import json
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "inferground-hf-tokenizer", "tests", "parity"))
import common  # noqa: E402
import gen_parsers  # noqa: E402

import xgrammar as xgr  # noqa: E402
from llguidance import LLTokenizer  # noqa: E402
from sglang.srt.entrypoints.openai.protocol import Tool, ToolChoice  # noqa: E402
from sglang.srt.function_call.function_call_parser import FunctionCallParser  # noqa: E402
from sglang.srt.function_call.utils import strip_structural_tag_excludes  # noqa: E402
from sglang.srt.function_call.glm4_moe_detector import GlmSpecialTokenConfig, generate_glm_grammar  # noqa: E402

MODEL = {"glm": (154880, [154820, 154827, 154829]), "deepseek_v4": (129280, [1]), "deepseek_v41": (129280, [1])}
DSML = "\uff5cDSML\uff5c"


def glm_cases():
    tools = gen_parsers.TOOLS
    out = [
        ("auto", False, "Let me check the weather.</think>\u597d\u7684\u3002<tool_call>get_weather<arg_key>city</arg_key><arg_value>\u5317\u4eac</arg_value><arg_key>days</arg_key><arg_value>3</arg_value></tool_call>"),
        ("auto", False, "Plain reasoning.</think>Just an answer without tools."),
        ("auto", False, "</think><tool_call>search<arg_key>query</arg_key><arg_value>rust < async</arg_value><arg_key>filters</arg_key><arg_value>{\"a\": [1, 2.5]}</arg_value></tool_call><tool_call>ping</tool_call>"),
        ("auto", False, "think <tool about it</think>text with < and </ inside<tool_call>shape<arg_key>kind</arg_key><arg_value>circle</arg_value></tool_call>"),
        ("required", False, "</think><tool_call>get_weather<arg_key>city</arg_key><arg_value>Oslo</arg_value></tool_call>"),
        ("named", False, "Need to search.</think><tool_call>search<arg_key>query</arg_key><arg_value>emoji \U0001F600</arg_value></tool_call>"),
        ("required", True, "</think><tool_call>ping</tool_call>"),
        ("auto", False, ["Let me check", ("spell", "</think>"), "<tool_call>get_weather<arg_key>city</arg_key><arg_value>\u5317\u4eac", ("spell", "</arg_value>"), "</tool_call>"]),
        ("required", False, ["Plan.", ("spell", "</think>"), "Calling.", ("spell", "<tool_call>"), "search", ("spell", "<arg_key>"), "query", ("spell", "</arg_key>"), ("spell", "<arg_value>"), "x", ("spell", "</arg_value>"), ("spell", "</tool_call>")]),
    ]
    cases = []
    for choice, single, text in out:
        functions = [t for t in tools if choice != "named" or t["function"]["name"] == "search"]
        grammar = generate_glm_grammar(
            enable_thinking=True,
            functions=[Tool(**t).function for t in functions],
            special_tokens=GlmSpecialTokenConfig(),
            chat_template_version="glm47",
            accommodate_chat_template=True,
            allow_multiple_assistant_turns=False,
            required=choice != "auto",
            parallel_tool_calls=not single,
        )
        spec = {
            "kind": "glm47",
            "thinking": True,
            "required": choice != "auto",
            "parallel": not single,
            "functions": [[t["function"]["name"], t["function"].get("parameters")] for t in functions],
        }
        cases.append((spec, ("ebnf", grammar), text))
    return cases


def dsml_cases(v41):
    block, inv, par = (" calls", " invoke", " parameter") if v41 else ("tool_calls", "invoke", "parameter")
    P = lambda k, s, v: f'<{DSML}{par} name="{k}" string="{s}">{v}</{DSML}{par}>'
    head, tail = f"\n\n<{DSML}{block}>\n", f"</{DSML}{block}>"
    call = lambda name, params: f'<{DSML}{inv} name="{name}">\n' + "".join(p + "\n" for p in params) + f"</{DSML}{inv}>\n"
    outputs = [
        ("required", True, head + call("get_weather", [P("city", "true", "\u5317\u4eac < \u4e0a\u6d77"), P("days", "false", "3")]) + tail),
        ("required", True, head + call("search", [P("filters", "false", '{"a": [1, 2.5, "x"]}')]) + call("get_weather", []) + tail),
        ("required", False, head + call("search", [P("query", "true", "  spaced  "), P("top_k", "false", "5")]) + tail),
        ("named", True, head + call("search", [P("tags", "false", '["a", "b"]')]) + tail),
        # The DSML marker (an added token, special: false) spelled in pieces.
        ("required", True, [("split_dsml", head + call("get_weather", [P("city", "true", "Oslo"), P("days", "false", "3")]) + tail)]),
    ]
    tools = [Tool(**t) for t in gen_parsers.TOOLS[:2]]
    parser = FunctionCallParser(tools, "deepseekv41" if v41 else "deepseekv4")
    cases = []
    for choice, parallel, text in outputs:
        tc = ToolChoice(function={"name": "search"}) if choice == "named" else "required"
        tag = parser.get_structure_constraint(tc, parallel_tool_calls=parallel, thinking_mode=False)[1]
        names = ["search"] if choice == "named" else [t.function.name for t in tools]
        spec = {"kind": "dsml", "dialect": "v41" if v41 else "v4", "tools": names, "named": choice == "named", "parallel": parallel}
        cases.append((spec, ("structural_tag", tag.model_dump_json()), text))
    return cases


def strict_tools(*strict_names):
    """gen_parsers.TOOLS with `strict` set on the named tools (False elsewhere)."""
    out = []
    for t in gen_parsers.TOOLS:
        t = json.loads(json.dumps(t))
        t["function"]["strict"] = t["function"]["name"] in strict_names
        out.append(t)
    return out


# A strict tool for the remaining schema forms: a pattern, a length range, a
# $ref to an enum, a nullable string and undeclared extra parameters.
LOOKUP = {
    "type": "function",
    "function": {
        "name": "lookup",
        "strict": True,
        "parameters": {
            "type": "object",
            "$defs": {"U": {"type": "string", "enum": ["c", "f"]}},
            "properties": {
                "code": {"type": "string", "pattern": "^[A-Z]{3}$"},
                "name": {"type": "string", "minLength": 2, "maxLength": 8},
                "unit": {"$ref": "#/$defs/U"},
                "note": {"type": ["string", "null"]},
            },
            "required": ["code"],
            "additionalProperties": True,
        },
    },
}


def sglang_tool_constraint(parser_name, tools, choice, parallel):
    """The tool-call constraint `OpenAIServingChat` builds for a request with a
    strict tool and a reasoning parser (serving_chat.py, 0.5.22): GLM leaves
    its whole-turn grammar, every family asks the parser with
    `thinking_mode=False` (the reasoning parser owns the think block) and the
    think tokens are stripped from the tag's excludes."""
    tools = [Tool(**t) for t in tools]
    assert any(t.function.strict for t in tools)
    tool_choice = ToolChoice(function={"name": choice[1]}) if isinstance(choice, tuple) else choice
    parser = FunctionCallParser(tools, parser_name)
    kind, tag = parser.get_structure_constraint(tool_choice, parallel_tool_calls=parallel, thinking_mode=False)
    assert kind == "structural_tag", kind
    strip_structural_tag_excludes(tag, ("<think>", "</think>"))
    return tag


def tag_spec(style, tools, choice, parallel):
    return {
        "kind": "tags",
        "style": style,
        "choice": {"named": choice[1]} if isinstance(choice, tuple) else choice,
        "parallel": parallel,
        "tools": [[t["function"]["name"], t["function"].get("parameters"), t["function"]["strict"]] for t in tools],
    }


def glm_strict_cases():
    K = lambda k, v: f"<arg_key>{k}</arg_key><arg_value>{v}</arg_value>"
    call = lambda name, *args: f"<tool_call>{name}" + "".join(K(k, v) for k, v in args) + "</tool_call>"
    every = strict_tools("get_weather", "search", "shape", "ping")
    mixed = strict_tools("get_weather")
    outputs = [
        (every, "required", True, call("get_weather", ("city", "\u5317\u4eac"), ("days", "3"), ("unit", "c")) + "\u597d\u7684\u3002" + call("search", ("query", "rust < async"), ("tags", '["a", "b"]'))),
        (every, ("named", "search"), True, call("search", ("query", "emoji \U0001F600"), ("top_k", "2.5"), ("filters", '{"k": [1, 2]}'))),
        (every, "auto", True, "I will look it up." + call("shape", ("kind", "circle"), ("size", "2")) + " Done." + call("ping")),
        (every, "auto", True, "No tools are needed for this."),
        (every, "auto", False, "Checking." + call("get_weather", ("city", "Oslo"), ("detail", "true"))),
        (mixed, "required", False, call("search", ("anything", "v"), ("other", '{"x": 1}'))),
        ([LOOKUP], "required", True, call("lookup", ("code", "ABC"), ("name", "Bob < Al"), ("unit", "f"), ("note", "null"), ("extra", "[1, 2]"))),
        # Markers spelled with text tokens (`</` `arg` `_value` `>`) instead of
        # their added tokens: xgrammar matches them as text.
        (every, ("named", "search"), True, ["<tool_call>search<arg_key>query</arg_key><arg_value>Berlin", ("spell", "</arg_value>"), "</tool_call>"]),
        (every, "auto", True, ["Let me check.", ("spell", "<tool_call>"), "get_weather<arg_key>city</arg_key><arg_value>Oslo", ("spell", "</arg_value>"), ("spell", "</tool_call>"), " Done."]),
        ([LOOKUP], "required", True, ["<tool_call>lookup<arg_key>code</arg_key><arg_value>ABC", ("spell", "</arg_value>"), "<arg_key>name</arg_key><arg_value>Bo", ("spell", "</arg_value>"), "</tool_call>"]),
        (every, ("named", "search"), True, ["<tool_call>search", ("spell", "<arg_key>"), "query", ("spell", "</arg_key>"), ("spell", "<arg_value>"), "rust", "</arg_value>", ("spell", "</tool_call>")]),
    ]
    return [
        (tag_spec("glm", tools, choice, parallel), ("structural_tag", sglang_tool_constraint("glm47", tools, choice, parallel).model_dump_json()), text)
        for tools, choice, parallel, text in outputs
    ]


def dsml_strict_cases(v41):
    block, inv, par = (" calls", " invoke", " parameter") if v41 else ("tool_calls", "invoke", "parameter")
    P = lambda k, s, v: f'<{DSML}{par} name="{k}" string="{s}">{v}</{DSML}{par}>'
    head, tail = f"\n\n<{DSML}{block}>\n", f"</{DSML}{block}>"
    call = lambda name, params: f'<{DSML}{inv} name="{name}">\n' + "".join(p + "\n" for p in params) + f"</{DSML}{inv}>\n"
    every = strict_tools("get_weather", "search", "shape", "ping")[:2]
    mixed = strict_tools("get_weather")[:2]
    weather = call("get_weather", [P("city", "true", "\u5317\u4eac < \u4e0a\u6d77"), P("days", "false", "3"), P("unit", "true", "c")])
    outputs = [
        (every, "required", True, head + weather + call("search", [P("query", "true", "rust async"), P("top_k", "false", "5"), P("tags", "false", '["a", "b"]')]) + tail),
        (mixed, "required", False, head + call("search", [P("filters", "false", '{"a": [1, 2.5, "x"]}')]) + tail),
        (every, ("named", "search"), True, head + call("search", [P("query", "true", "  spaced  "), P("filters", "false", '{"k": {"n": null}}')]) + tail),
        (every, "auto", True, "Let me check." + head + weather + tail + " Done."),
        (every, "auto", True, "Just an answer, no tools."),
        (mixed, "auto", False, "One call:" + head + call("get_weather", [P("city", "true", "Oslo"), P("detail", "false", "true")]) + tail),
        ([LOOKUP], "required", True, head + call("lookup", [P("code", "true", "ABC"), P("name", "true", "Bob < Al"), P("unit", "true", "f"), P("note", "false", "null"), P("extra", "false", "[1, 2]")]) + tail),
        # The DSML marker spelled in pieces: in values, patterned values, the
        # auto trigger and every tag.
        ([LOOKUP], "required", True, [("split_dsml", head + call("lookup", [P("code", "true", "ABC"), P("name", "true", "Bob"), P("extra", "false", "1")]) + tail)]),
        (every, "auto", True, [("split_dsml", "Let me check." + head + weather + tail + " Done.")]),
    ]
    style = "dsml_v41" if v41 else "dsml_v4"
    parser = "deepseekv41" if v41 else "deepseekv4"
    return [
        (tag_spec(style, tools, choice, parallel), ("structural_tag", sglang_tool_constraint(parser, tools, choice, parallel).model_dump_json()), text)
        for tools, choice, parallel, text in outputs
    ]


GLM_MARKERS = ["<think>", "</think>", "<tool_call>", "</tool_call>", "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>", "<|assistant|>"]


def value_marker_tokens(text, candidates):
    """Inside a GLM parameter value (`text` ends after `<arg_value>` and its
    text so far), the candidate tokens that would put another GLM marker into
    the value before its `</arg_value>`: the strict tags refuse them."""
    start = text.rfind("<arg_value>")
    if start < 0 or text.rfind("</arg_value>") > start:
        return []
    value = text[start + len("<arg_value>"):]
    out = []
    for t, piece in candidates:
        joined = value + piece
        cut = joined.find("</arg_value>")
        head = joined if cut < 0 else joined[:cut]
        if any(m in head for m in GLM_MARKERS if m != "</arg_value>"):
            out.append(t)
    return out


def dsml_tags(v41):
    return (" calls", " invoke", " parameter") if v41 else ("tool_calls", "invoke", "parameter")


def dsml_value_close_tokens(text, candidates, v41):
    """Inside a DSML parameter value, the candidate tokens that would put the
    invoke or block closing tag into it before the parameter's own close."""
    block, inv, par = dsml_tags(v41)
    start = text.rfind(f"<{DSML}{par} name=")
    if start < 0 or text.rfind(f"</{DSML}{par}>") > start:
        return []
    attr_end = text.find('">', start)
    if attr_end < 0:
        return []
    value = text[attr_end + 2:]
    forbidden = (f"</{DSML}{inv}>", f"</{DSML}{block}>")
    out = []
    for t, piece in candidates:
        joined = value + piece
        cut = joined.find(f"</{DSML}{par}>")
        head = joined if cut < 0 else joined[:cut]
        if any(f in head for f in forbidden):
            out.append(t)
    return out


def dsml_value_refusals(hf, compiler, v41):
    """Tokens the DSML grammars refuse inside a raw parameter value although
    xgrammar allows them: the end of an invoke or block closing tag (the
    tool-call parser drops the whole call when one sits in a value). No
    SGLang grammar refuses them; `allowed` says whether InferGround's grammar
    accepts the token."""
    enc = lambda t: hf.encode(t, add_special_tokens=False)
    block, inv, par = dsml_tags(v41)
    dialect = "v41" if v41 else "v4"
    head = enc(f"\n\n<{DSML}{block}>\n<{DSML}{inv} name=\"search\">\n<{DSML}{par} name=\"query\" string=\"true\">")
    cases = [
        ("invoke close in a value", enc(f"x</{DSML}{inv}"), enc(">")[0], False),
        ("block close in a value", enc(f"x</{DSML}{block}"), enc(">")[0], False),
        ("parameter open in a value", enc(f"x<{DSML}{par} name=\"b\" string=\"true\""), enc(">")[0], True),
        ("the value close itself", enc(f"x</{DSML}{par}"), enc(">")[0], True),
    ]
    tools = strict_tools("get_weather", "search")[:2]
    paths = [
        ({"kind": "dsml", "dialect": dialect, "tools": ["get_weather", "search"], "named": False, "parallel": True},
         sglang_tool_constraint_any("deepseekv41" if v41 else "deepseekv4", [Tool(**t) for t in gen_parsers.TOOLS[:2]], "required", True)),
        (tag_spec("dsml_v41" if v41 else "dsml_v4", tools, "required", True),
         sglang_tool_constraint("deepseekv41" if v41 else "deepseekv4", tools, "required", True)),
    ]
    out = []
    for spec, tag in paths:
        compiled = compiler.compile_structural_tag(tag.model_dump_json())
        for name, value, token, allowed in cases:
            m = xgr.GrammarMatcher(compiled)
            for t in head + value:
                assert m.accept_token(t), (name, t)
            out.append({
                "name": f"{spec['kind']}: {name}",
                "spec": spec,
                "prefix": head + value,
                "token": token,
                "allowed": allowed,
                "xgrammar_allows": m.accept_token(token),
            })
    return out


def sglang_tool_constraint_any(parser_name, tools, choice, parallel):
    """The structural tag SGLang builds without a strict tool (as dsml_cases)."""
    parser = FunctionCallParser(tools, parser_name)
    return parser.get_structure_constraint(choice, parallel_tool_calls=parallel, thinking_mode=False)[1]


def glm_value_refusals(hf, compiler):
    """Tokens the strict GLM tags refuse inside a parameter value although
    xgrammar's strict tag allows them, each checked against SGLang's
    whole-turn GLM grammar, whose values refuse them too."""
    enc = lambda t: hf.encode(t, add_special_tokens=False)
    tid = hf.convert_tokens_to_ids
    tools = strict_tools("get_weather", "search", "shape", "ping")
    head = [tid("<tool_call>")] + enc("search") + [tid("<arg_key>")] + enc("query") + [tid("</arg_key>"), tid("<arg_value>")]
    cases = [
        # The GLM-5.3 failure: a near miss, then `</tool_call>` as text.
        ("near miss then </tool_call> text", enc("Berlin</arg_valu>\n</tool_call"), enc(">")[0], False),
        ("<arg_key> text in a value", enc("a<arg_key"), enc(">")[0], False),
        # A near miss alone holds no marker: allowed, as in SGLang's grammar.
        ("near miss </arg_valu> alone", enc("Berlin</arg_valu"), enc(">")[0], True),
        ("the value close itself", enc("Berlin</arg_value"), enc(">")[0], True),
        # No dead end: after `</` the close's spelling still goes on.
        ("after </ the close spelling continues", enc("Berlin") + enc("</"), enc("arg")[0], True),
        ("after </arg the close spelling continues", enc("Berlin") + enc("</") + enc("arg"), enc("_value")[0], True),
    ]
    strict = compiler.compile_structural_tag(sglang_tool_constraint("glm47", tools, ("named", "search"), True).model_dump_json())
    whole = compiler.compile_grammar(generate_glm_grammar(
        enable_thinking=True,
        functions=[Tool(**t).function for t in tools if t["function"]["name"] == "search"],
        special_tokens=GlmSpecialTokenConfig(),
        chat_template_version="glm47",
        accommodate_chat_template=True,
        allow_multiple_assistant_turns=False,
        required=True,
        parallel_tool_calls=True,
    ))
    def allows(compiled, prefix, token):
        m = xgr.GrammarMatcher(compiled)
        for t in prefix:
            assert m.accept_token(t), (prefix, t)
        return m.accept_token(token)
    out = []
    for name, value, token, allowed in cases:
        prefix = head + value
        whole_turn = allows(whole, enc("ok") + [tid("</think>")] + prefix, token)
        assert whole_turn == allowed, (name, whole_turn)
        out.append({
            "name": name,
            "spec": tag_spec("glm", tools, ("named", "search"), True),
            "prefix": prefix,
            "token": token,
            "allowed": allowed,
            "xgrammar_strict_allows": allows(strict, prefix, token),
            "sglang_whole_turn_allows": whole_turn,
        })
    return out


def encode_pieces(hf, text):
    """Token ids of `text`, or of a list of pieces where `("spell", marker)`
    writes the marker with ordinary text tokens rather than its added token
    and `("split_dsml", text)` writes each DSML marker of `text` in pieces."""
    enc = lambda t: hf.encode(t, add_special_tokens=False)
    if isinstance(text, str):
        return enc(text)
    ids = []
    for piece in text:
        if isinstance(piece, str):
            ids += enc(piece)
        elif piece[0] == "spell":
            marker = piece[1]
            spelled = enc(marker[:-1]) + enc(marker[-1])
            assert len(spelled) > 1, marker
            ids += spelled
        else:
            # ("split_dsml", text): every DSML marker of `text` as three pieces.
            for i, part in enumerate(piece[1].split(DSML)):
                if i:
                    ids += enc(DSML[0]) + enc(DSML[1:-1]) + enc(DSML[-1])
                ids += enc(part) if part else []
    return ids


def generate(family):
    n_vocab, eos = MODEL[family]
    hf = common.load_hf_tokenizer(family)
    path = os.path.join(common.MODEL_DIRS[family], "tokenizer.json")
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
    keep_words = [0] * ((n_vocab + 31) // 32)
    for t in comparable:
        keep_words[t // 32] |= 1 << (t % 32)
    # Strict schemas compile their JSON values with llguidance's JSON compiler,
    # whose strings take neither the `\/` escape nor a raw U+007F, which
    # xgrammar's do; the tag cases also leave out the tokens holding them.
    json_escape = [t for t in comparable if "\x7f" in lltok.decode_str([t]) or "\\/" in lltok.decode_str([t])]
    # Comparable tokens whose text could complete a GLM marker (they hold its `>`).
    close_tokens = [(t, lltok.decode_str([t])) for t in comparable if ">" in lltok.decode_str([t])]
    keep_tag_words = list(keep_words)
    for t in json_escape:
        keep_tag_words[t // 32] &= ~(1 << (t % 32))
    comparable_tag = [t for t in comparable if t not in set(json_escape)]
    info = xgr.TokenizerInfo.from_huggingface(hf, vocab_size=n_vocab, stop_token_ids=eos)
    compiler = xgr.GrammarCompiler(info)
    if family == "glm":
        cases = glm_cases() + glm_strict_cases()
    else:
        cases = dsml_cases(family == "deepseek_v41") + dsml_strict_cases(family == "deepseek_v41")
    out_cases = []
    for spec, (kind, grammar), text in cases:
        keep = keep_tag_words if spec["kind"] == "tags" else keep_words
        allowed_pool = comparable_tag if spec["kind"] == "tags" else comparable
        glm_strict = spec["kind"] == "tags" and spec["style"] == "glm"
        dsml = spec["kind"] == "dsml" or (spec["kind"] == "tags" and spec["style"] != "glm")
        compiled = compiler.compile_grammar(grammar) if kind == "ebnf" else compiler.compile_structural_tag(grammar)
        matcher = xgr.GrammarMatcher(compiled)
        bitmask = xgr.allocate_token_bitmask(1, n_vocab)
        ids = encode_pieces(hf, text)
        text = text if isinstance(text, str) else "".join(p if isinstance(p, str) else p[1] for p in text)
        assert ids, text
        steps = []
        for i, t in enumerate(ids):
            matcher.fill_next_token_bitmask(bitmask)
            words = [w & 0xFFFFFFFF for w in bitmask[0].tolist()]
            normalized = [w & k for w, k in zip(words, keep)]
            if glm_strict:
                # Deliberate departure (tool_tags): GLM parameter text holds no
                # GLM marker, as in SGLang's whole-turn grammar.
                for k in value_marker_tokens(hf.decode(ids[:i], skip_special_tokens=False), close_tokens):
                    normalized[k // 32] &= ~(1 << (k % 32))
            if dsml:
                # The DSML values refuse the invoke and block closing tags
                # (deliberate); these walks never reach a token that would
                # complete one inside a value, so xgrammar's masks stand.
                hits = dsml_value_close_tokens(hf.decode(ids[:i], skip_special_tokens=False), close_tokens, family == "deepseek_v41")
                assert not [k for k in hits if (normalized[k // 32] >> (k % 32)) & 1], (spec, i)
            raw = b"".join(struct.pack("<I", w) for w in normalized)
            count = sum(bin(w).count("1") for w in normalized)
            entry = {"next": t, "count": count, "sha256": hashlib.sha256(raw).hexdigest()}
            if count <= 512:
                entry["allow"] = [k for k in allowed_pool if (normalized[k // 32] >> (k % 32)) & 1]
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
        os.path.join(HERE, "fixtures", f"tool_constraints_{family}.json"),
        {
            "family": family,
            "sglang": common.sglang_version(),
            "reference": "xgrammar 0.2.7",
            "tokenizer_sha256": common.file_sha256(path),
            "n_vocab": n_vocab,
            "eos": eos,
            "excluded": excluded,
            "excluded_tags": json_escape,
            "value_markers": "GLM strict cases: tokens that would put a GLM marker into a parameter value are cleared from xgrammar's mask (a deliberate departure from xgrammar's strict tag, following SGLang's whole-turn grammar)" if family == "glm" else "DSML values refuse the invoke and block closing tags (a deliberate departure from xgrammar, which allows them; the parser drops the call); no case walks through such a token (asserted), so xgrammar's masks stand",
            "value_marker_refusals": glm_value_refusals(hf, compiler) if family == "glm" else dsml_value_refusals(hf, compiler, family == "deepseek_v41"),
            "cases": out_cases,
        },
    )


if __name__ == "__main__":
    for family in sys.argv[1:] or list(MODEL):
        generate(family)
