"""CPU cost of llguidance masks on the real vocabularies, as SGLang 0.5.22's
llguidance backend computes them (llguidance 1.9.1, the core the Rust
GrammarHandle runs): grammar compile time, the per-step mask time of one row
along a realistic output, and the wall time of a batch fill with
`fill_next_token_bitmask_par` and with K-token draft chains
(`fill_next_token_bitmask_par_with_draft_tokens`) on a fixed thread count.

    nice -n 19 python -I bench_masks.py [--threads 8] [--rows 1,64,256] [--draft 3]
        [--glm-lark FILE] [--out FILE]

Without --glm-lark (or IG_BENCH_GLM_LARK) the GLM whole-turn row is skipped;
without --out the report is only printed.
"""

import argparse
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "inferground-hf-tokenizer", "tests", "parity"))
import common  # noqa: E402
import gen_parsers  # noqa: E402

import torch  # noqa: E402
from llguidance import LLExecutor, LLMatcher, LLTokenizer  # noqa: E402
from llguidance.torch import (  # noqa: E402
    allocate_token_bitmask,
    fill_next_token_bitmask_par,
    fill_next_token_bitmask_par_with_draft_tokens,
)

MODEL = {"glm": (154880, [154820, 154827, 154829]), "deepseek_v4": (129280, [1]), "deepseek_v41": (129280, [1])}
DSML = "\uff5cDSML\uff5c"
SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "age": {"type": "integer"},
        "tags": {"type": "array", "items": {"type": "string"}},
        "items": {"type": "array", "items": {"type": "object", "properties": {"id": {"type": "integer"}, "note": {"type": "string"}}, "required": ["id"]}},
    },
    "required": ["name", "age"],
}
JSON_OUT = json.dumps({
    "name": "Zhang San \u5f20\u4e09",
    "age": 30,
    "tags": ["alpha", "beta", "\u6d4b\u8bd5", "gamma"],
    "items": [{"id": i, "note": f"note number {i} with some words"} for i in range(8)],
}, ensure_ascii=False, indent=2)


# The DSML constraint as dsml_tool_lark writes it (same text).
lit = lambda s: json.dumps(s, ensure_ascii=False)
def resc(t): return "".join("\\" + c if c in "\\/|.()[]{}*+?^$" else c for c in t)
def dsml_lark(v41, tools, named, parallel):
    block, inv, par = (" calls", " invoke", " parameter") if v41 else ("tool_calls", "invoke", "parameter")
    po, pc = f'<{DSML}{par} name="', f"</{DSML}{par}>"
    L = ["%llguidance {\"no_forcing\": true}", "", f"start: {lit(chr(10)*2 + f'<{DSML}{block}>' + chr(10))} calls {lit(f'</{DSML}{block}>')}",
         "calls: tag" if named or not parallel else "calls: tag+", "tag: " + " | ".join(f"tag_{i}" for i in range(len(tools)))]
    for i, t in enumerate(tools):
        L.append(f"tag_{i}: {lit(f'<{DSML}{inv} name=' + chr(34) + t + chr(34) + '>' + chr(10))} xml_object {lit(f'</{DSML}{inv}>' + chr(10))}")
    L.append("xml_object: ws param (ws param)* ws | ws")
    if not v41:
        L.append(f'param: {lit(po)} VAR {lit(chr(34) + " string=" + chr(34))} ("true" | "false") {lit(chr(34) + ">")} value_closed')
    else:
        L.append(f'param: {lit(po)} VAR ({lit(chr(34) + " string=" + chr(34) + "true" + chr(34) + ">")} value_closed | {lit(chr(34) + " string=" + chr(34) + "false" + chr(34) + ">")} ws json_value ws {lit(pc)})')
        L.append('json_value: BASIC_NUMBER | "true" | "false" | "null" | basic_array | basic_object')
    L += [f"value_closed[lazy]: /(?s:.*){resc(pc)}/", "VAR: /[a-zA-Z_][a-zA-Z0-9_]*/",
          'ws: "" | WS', r"WS: /[ \n\r\t]+/",
          'basic_any: BASIC_NUMBER | BASIC_STRING | "true" | "false" | "null" | basic_array | basic_object',
          'basic_array: "[" ws basic_any (ws "," ws basic_any)* ws "]" | "[" ws "]"',
          'basic_object: "{" ws BASIC_STRING ws ":" ws basic_any (ws "," ws BASIC_STRING ws ":" ws basic_any)* ws "}" | "{" ws "}"',
          r'BASIC_STRING: /"([^\x00-\x1f"\\]|\\(["\\\/bfnrt]|u[A-Fa-f0-9]{4}))*"/', r"BASIC_NUMBER: /-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+\-]?[0-9]+)?/"]
    return "\n".join(L) + "\n"



def grammars(family, glm_lark):
    defaults = {"whitespace_flexible": True, "whitespace_pattern": None}
    out = [
        ("json_schema", LLMatcher.grammar_from_json_schema(json.dumps(SCHEMA), defaults=defaults), JSON_OUT),
        ("json_object", LLMatcher.grammar_from_json_schema('{"type": "object"}', defaults=defaults), JSON_OUT),
        ("regex", LLMatcher.grammar_from_regex(r"(\d{3}-\d{4}\n){1,40}"), "".join(f"{i:03d}-{i*7 % 10000:04d}\n" for i in range(100, 140))),
    ]
    if family == "glm":
        if not glm_lark:
            print("skip glm_tool_turn: no --glm-lark", flush=True)
            return out
        lark = open(glm_lark).read()
        if "no_forcing" not in lark:
            lark = lark.replace("%llguidance {}", '%llguidance {"no_forcing": true}', 1)
        text = ("Let me think about which tool fits. " * 12) + "</think>\u597d\u7684\u3002<tool_call>get_weather<arg_key>city</arg_key><arg_value>\u5317\u4eac</arg_value><arg_key>days</arg_key><arg_value>3</arg_value></tool_call>"
        out.append(("glm_tool_turn", LLMatcher.grammar_from_lark(lark), text))
    else:
        v41 = family == "deepseek_v41"
        block, inv, par = (" calls", " invoke", " parameter") if v41 else ("tool_calls", "invoke", "parameter")
        P = lambda k, s, v: f'<{DSML}{par} name="{k}" string="{s}">{v}</{DSML}{par}>'
        text = f"\n\n<{DSML}{block}>\n" + "".join(
            f'<{DSML}{inv} name="get_weather">\n{P("city", "true", "Beijing and nearby cities " * 3)}\n{P("days", "false", str(d))}\n</{DSML}{inv}>\n' for d in range(3)
        ) + f"</{DSML}{block}>"
        out.append(("dsml_required", LLMatcher.grammar_from_lark(dsml_lark(v41, ["get_weather", "search"], False, True)), text))
    return out


def pct(values, p):
    values = sorted(values)
    return values[min(len(values) - 1, int(p * len(values)))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--rows", default="1,64,256")
    ap.add_argument("--draft", type=int, default=3)
    ap.add_argument("--families", default="glm,deepseek_v4,deepseek_v41")
    # The GLM whole-turn grammar as glm47_assistant_lark writes it (dump it from
    # the Rust generator, or from the Python experiment that designed it).
    ap.add_argument("--glm-lark", default=os.environ.get("IG_BENCH_GLM_LARK"))
    # JSON report path; nothing is written unless one is given.
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    rows_list = [int(r) for r in args.rows.split(",")]
    executor = LLExecutor(num_threads=args.threads)
    report = {"threads": args.threads, "draft": args.draft, "results": []}
    for family in args.families.split(","):
        n_vocab, eos = MODEL[family]
        hf = common.load_hf_tokenizer(family)
        tok_json = open(os.path.join(common.MODEL_DIRS[family], "tokenizer.json"), encoding="utf-8").read()
        t0 = time.perf_counter()
        lltok = LLTokenizer(tok_json, n_vocab=n_vocab, eos_token=eos)
        tok_s = time.perf_counter() - t0
        for name, grammar, text in grammars(family, args.glm_lark):
            ids = hf.encode(text, add_special_tokens=False)
            t0 = time.perf_counter()
            m = LLMatcher(lltok, grammar, log_level=0)
            compile_s = time.perf_counter() - t0
            t0 = time.perf_counter()
            m.compute_bitmask()
            first_mask_s = time.perf_counter() - t0
            m = LLMatcher(lltok, grammar, log_level=0)
            steps = []
            snapshots = []
            for t in ids:
                if len(snapshots) < 64:
                    snapshots.append(m.deep_copy())
                t0 = time.perf_counter()
                m.compute_bitmask()
                steps.append(time.perf_counter() - t0)
                m.consume_token(t)
            assert not m.is_error(), (family, name, m.get_error())
            # Rows spread over positions of the output; every timed fill is of a
            # new state (the rows advance one token between fills), so no mask
            # comes from llguidance's per-state cache.
            steps_timed = 8
            span = len(ids) - steps_timed - args.draft
            positions = [span * k // 64 for k in range(64)]
            batch = {}
            for rows in rows_list:
                matchers, starts = [], []
                for r in range(rows):
                    pos = positions[r % len(positions)]
                    mm = LLMatcher(lltok, grammar, log_level=0)
                    mm.consume_tokens(ids[:pos])
                    matchers.append(mm)
                    starts.append(pos)
                bm = allocate_token_bitmask(rows, n_vocab)
                bmd = allocate_token_bitmask(rows * (args.draft + 1), n_vocab)
                plain, drafted = [], []
                for s_i in range(steps_timed):
                    t0 = time.perf_counter()
                    fill_next_token_bitmask_par(executor, [(mm, i) for i, mm in enumerate(matchers)], bm)
                    plain.append(time.perf_counter() - t0)
                    drafts = [ids[p + s_i + 1 : p + s_i + 1 + args.draft] for p in starts]
                    for mm, p in zip(matchers, starts):
                        mm.consume_token(ids[p + s_i])
                    t0 = time.perf_counter()
                    fill_next_token_bitmask_par_with_draft_tokens(
                        executor, [(mm, i * (args.draft + 1), d) for i, (mm, d) in enumerate(zip(matchers, drafts))], bmd
                    )
                    drafted.append(time.perf_counter() - t0)
                batch[rows] = {
                    "plain_ms": statistics.mean(plain) * 1e3,
                    "plain_max_ms": max(plain) * 1e3,
                    "draft_ms": statistics.mean(drafted) * 1e3,
                    "draft_max_ms": max(drafted) * 1e3,
                }
            r = {
                "family": family, "grammar": name, "tokens": len(ids),
                "tokenizer_load_ms": tok_s * 1e3, "compile_ms": compile_s * 1e3, "first_mask_ms": first_mask_s * 1e3,
                "step_ms": {"mean": statistics.mean(steps) * 1e3, "p50": pct(steps, 0.5) * 1e3, "p99": pct(steps, 0.99) * 1e3, "max": max(steps) * 1e3},
                "batch": batch,
            }
            report["results"].append(r)
            b = " ".join(f"N={k}: {v['plain_ms']:.1f}({v['plain_max_ms']:.1f})/{v['draft_ms']:.1f}({v['draft_max_ms']:.1f})ms" for k, v in batch.items())
            print(f"{family:13s} {name:14s} tok={len(ids):4d} compile={compile_s*1e3:7.1f}ms first={first_mask_s*1e3:6.1f}ms "
                  f"step mean={r['step_ms']['mean']:.3f} p50={r['step_ms']['p50']:.3f} p99={r['step_ms']['p99']:.3f} max={r['step_ms']['max']:.2f} | "
                  f"batch mean(max) plain/draft{args.draft}: {b}", flush=True)
    report["args"] = {"rows": rows_list, "families": args.families.split(",")}
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=1)
        print("wrote", args.out)


if __name__ == "__main__":
    main()
