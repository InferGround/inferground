#!/usr/bin/env python3
"""Extend jit/deepgemm-instances.json with every DeepGEMM instance the vendored heuristics can
pick for a token count of 1..--max-m at the call sites the list already holds.

The call sites whose kernels take the token count at run time (M = 0 in the template:
sm100_fp8_fp4_gemm_1d1d, sm100_fp8_gemm_1d1d; and the mega gate and mega mHC kernels, whose
token count picks the gate threads / split counts) choose a block configuration per token
count, so variable-length prompts meet configurations beyond the ones a run happened to
compile. For each such site in the list, dg-enumerate/enumerate.cpp (built against the
vendored DeepGEMM host headers, CPU only) runs the vendor's own selection for every M and
returns the distinct configurations; each is written into the source of a collected instance
of the same site (only the configuration values change, every other byte is the collected
instance's), with that instance's flags.

Checks (any failure exits non-zero and writes nothing):
  - every collected instance of a site is among that site's enumerated configurations
    (the driver reproduces the runtime's selection);
  - --sample collected instances, rebuilt from another instance of their site with their own
    configuration, equal the collected source byte for byte.

Usage: jit-enumerate.py --list jit/deepgemm-instances.json --enumerate BIN --out FILE
       [--max-m 65536] [--deterministic both|off|on] [--sample 20]
"""
import argparse
import json
import random
import re
import subprocess
import sys
from collections import defaultdict

TAG_1D1D = ("sm100_fp8_fp4_gemm_1d1d", "sm100_fp8_gemm_1d1d")
TAG_BF16 = "sm100_bf16_gemm"
TAG_MOE = "sm100_fp8_fp4_mega_moe"
TAG_GATE = "sm100_bf16_mega_gate"
TAG_MHC = "sm100_mega_mhc"
# Template positions the driver returns, in its output order.
CONFIG_1D1D = (8, 9, 10, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22)
BOOL_1D1D = {20}  # cluster_n > 1 is a bool; swap_ab is an int in the vendor Layout
CONFIG_BF16 = (5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19)
BOOL_BF16 = {16}
CONFIG_GATE = (2, 3, 4, 5)
# MegaMoE: the per-rank token capacity is compiled in (one instance set per capacity); the step's
# token count only picks BLOCK_M (the heuristic's tile, or its skewed variant), and these
# template values follow BLOCK_M.
MOE_BLOCK_M = 6
MOE_DERIVED = (6, 9, 10, 11, 12, 15)
MOE_BLOCK_M_SET = ("16", "32", "64", "128", "192", "240")
CONFIG_MHC = (1,)
GATE_NUM_SMS = 148


def split_params(source):
    """(prefix, pieces, suffix) of the `_impl<...>` template argument list; a piece keeps its
    surrounding whitespace, so joining them back gives the source unchanged."""
    start = source.index("_impl<") + len("_impl<")
    depth, i, pieces, last = 0, start, [], start
    while True:
        c = source[i]
        if c == "<":
            depth += 1
        elif c == ">":
            if depth == 0:
                pieces.append(source[last:i])
                return source[:start], pieces, source[i:]
            depth -= 1
        elif c == "," and depth == 0:
            pieces.append(source[last:i])
            last = i + 1
        i += 1


def join(prefix, pieces, suffix):
    return prefix + ",".join(pieces) + suffix


def replace(piece, value):
    lead = piece[:len(piece) - len(piece.lstrip())]
    trail = piece[len(piece.rstrip()):]
    return lead + value + trail


def dtype(s):
    if "e4m3" in s:
        return "fp8"
    if "e2m1" in s:
        return "fp4"
    if "bfloat16" in s:
        return "bf16"
    if s == "float":
        return "fp32"
    raise ValueError(f"unknown dtype {s}")


def major(s):
    return s.rsplit("::", 1)[-1]


def site_of(rec):
    """(kind, site key, driver arguments, configuration positions) or None."""
    tag = rec["tag"]
    if tag not in TAG_1D1D and tag not in (TAG_BF16, TAG_GATE, TAG_MHC):
        return None
    p = [x.strip() for x in split_params(rec["source"])[1]]
    if tag in TAG_1D1D:
        if p[5] != "0":
            return None
        cfg = CONFIG_1D1D
        args = [p[24].split("::")[-1], p[6], p[7], p[11], dtype(p[26]), dtype(p[27]), dtype(p[28]),
                major(p[0]), major(p[1]), "1" if p[25] == "true" else "0", p[21]]
        kind = "1d1d"
    elif tag == TAG_BF16:
        if p[2] != "0":  # M compiled in (the "mn" variants, at the bucket sizes serving uses)
            return None
        cfg = CONFIG_BF16
        args = [p[3], p[4], dtype(p[23]), major(p[0]), major(p[1]), "1" if p[22] == "true" else "0", p[17]]
        kind = "bf16"
    elif tag == TAG_GATE:
        if p[7] != "false":  # the routed expert count differs from the aligned one: not derivable
            return None
        cfg = CONFIG_GATE
        args = [p[0], p[1], str(GATE_NUM_SMS)]
        kind = "gate"
    elif tag == TAG_MHC:
        cfg = CONFIG_MHC
        args = [p[0], p[2]]
        kind = "mhc"
    else:
        return None
    key = (tag, rec["flags"], tuple(v if i not in cfg else None for i, v in enumerate(p)))
    return kind, key, args, cfg


def config_values(kind, fields, cfg):
    out = []
    for pos, f in zip(cfg, fields):
        boolean = (kind == "1d1d" and pos in BOOL_1D1D) or (kind == "bf16" and pos in BOOL_BF16)
        out.append(("true" if f == "1" else "false") if boolean else f)
    return tuple(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--list", required=True)
    ap.add_argument("--enumerate", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-m", type=int, default=65536)
    ap.add_argument("--deterministic", choices=("both", "off", "on"), default="both")
    ap.add_argument("--sample", type=int, default=20)
    a = ap.parse_args()
    data = json.load(open(a.list))
    instances = data["instances"]
    sites = {}
    members = defaultdict(list)
    for idx, rec in enumerate(instances):
        s = site_of(rec)
        if s is None:
            continue
        kind, key, args, cfg = s
        sites.setdefault(key, (kind, args, cfg, idx))
        members[key].append(idx)
    modes = {"both": ("0", "1"), "off": ("0",), "on": ("1",)}[a.deterministic]
    lines, ids = [], {}
    for n, (key, (kind, args, cfg, _)) in enumerate(sites.items()):
        for det in modes:
            sid = f"s{n}d{det}"
            ids[sid] = (key, det)
            lines.append(" ".join([kind, sid] + args + [det, "1", str(a.max_m)]))
    run = subprocess.run([a.enumerate], input="\n".join(lines) + "\n", capture_output=True, text=True,
                         env={"CUDA_VISIBLE_DEVICES": ""})
    if run.returncode != 0:
        sys.exit(f"enumerate failed: {run.stderr[-2000:]}")
    configs = defaultdict(set)
    by_mode = defaultdict(lambda: defaultdict(set))
    for line in run.stdout.splitlines():
        sid, *fields = line.split()
        key, det = ids[sid]
        kind, _, cfg, _ = sites[key]
        vals = config_values(kind, fields, cfg)
        configs[key].add(vals)
        by_mode[det][key].add(vals)
    # Check 1: every collected instance of a site is enumerated (in either mode: the collected
    # runs include deterministic-backend checks).
    missing, collected_det_only = [], 0
    for key, idxs in members.items():
        kind, _, cfg, _ = sites[key]
        for idx in idxs:
            p = [x.strip() for x in split_params(instances[idx]["source"])[1]]
            vals = tuple(p[i] for i in cfg)
            if vals not in configs[key]:
                missing.append(f"{instances[idx]['tag']} {vals}")
            elif "0" in by_mode and vals not in by_mode["0"][key]:
                collected_det_only += 1
    if missing:
        from collections import Counter
        sys.exit(f"{len(missing)} collected instances are not enumerated: {dict(Counter(m.split()[0] for m in missing))}, first: {missing[:5]}")

    def render(template_idx, cfg, vals):
        prefix, pieces, suffix = split_params(instances[template_idx]["source"])
        pieces = list(pieces)
        for pos, v in zip(cfg, vals):
            pieces[pos] = replace(pieces[pos], v)
        return join(prefix, pieces, suffix)

    # Check 2: collected instances rebuilt from a sibling of their site, byte for byte.
    rng = random.Random("jit-enumerate")
    candidates = [(key, idx) for key, idxs in members.items() if len(idxs) > 1 for idx in idxs]
    sample = rng.sample(candidates, min(a.sample, len(candidates)))
    for key, idx in sample:
        kind, _, cfg, _ = sites[key]
        sibling = next(i for i in members[key] if i != idx)
        p = [x.strip() for x in split_params(instances[idx]["source"])[1]]
        if render(sibling, cfg, tuple(p[i] for i in cfg)) != instances[idx]["source"]:
            sys.exit(f"rebuilt source of a collected {instances[idx]['tag']} instance differs")
    have = {(r["tag"], r["flags"], r["source"]) for r in instances}
    added = []
    # MegaMoE: every capacity in the list gets every BLOCK_M, with the BLOCK_M-dependent values
    # the list holds for that BLOCK_M (they must agree wherever the list has them).
    moe_groups, derived = defaultdict(list), {}
    for idx, rec in enumerate(instances):
        if rec["tag"] != TAG_MOE:
            continue
        p = [x.strip() for x in split_params(rec["source"])[1]]
        vals = tuple(p[i] for i in MOE_DERIVED)
        for scope in ((p[3], p[5]), None):
            got = derived.setdefault((scope, p[MOE_BLOCK_M]), vals)
            if got != vals:
                sys.exit(f"MegaMoE values for BLOCK_M {p[MOE_BLOCK_M]} differ within {scope}: {got} vs {vals}")
        moe_groups[(rec["flags"], tuple(v if i not in MOE_DERIVED else None for i, v in enumerate(p)))].append(idx)
    moe_added = 0
    for (flags, key), idxs in moe_groups.items():
        template = idxs[0]
        for bm in MOE_BLOCK_M_SET:
            vals = derived.get(((key[3], key[5]), bm)) or derived.get((None, bm))
            if vals is None:
                continue
            src = render(template, MOE_DERIVED, vals)
            rec = (TAG_MOE, flags, src)
            if rec not in have:
                have.add(rec)
                added.append(dict(tag=TAG_MOE, flags=flags, source=src))
                moe_added += 1
    for key, vals_set in configs.items():
        kind, _, cfg, template = sites[key]
        for vals in sorted(vals_set):
            src = render(template, cfg, vals)
            rec = (instances[template]["tag"], instances[template]["flags"], src)
            if rec not in have:
                have.add(rec)
                added.append(dict(tag=rec[0], flags=rec[1], source=src))
    out = dict(data, instances=instances + added)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    per_tag = defaultdict(int)
    for r in added:
        per_tag[r["tag"]] += 1
    det_only = sum(len(by_mode["1"][k] - by_mode["0"][k]) for k in by_mode["1"]) if "1" in by_mode and "0" in by_mode else None
    print(json.dumps(dict(sites=len(sites), collected=len(instances), added=len(added), total=len(out["instances"]),
                          added_by_tag=per_tag, deterministic_only=det_only, collected_deterministic_only=collected_det_only, sampled_byte_exact=len(sample),
                          collected_covered=sum(len(v) for v in members.values()),
                          moe_capacities=len(moe_groups), moe_added=moe_added), indent=1))


if __name__ == "__main__":
    main()
