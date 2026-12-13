"""Criteria of Hy4's static-scheduler single-GPU job: the sparse MLA decode launched as the release
does (balanced parts of at most one row per SM, the persistent scheduler) against one launch per call
on the statically scheduled module (hy4-serve/tools/build-fmha.py --static-sparse), written before any
GPU data. Pure Python (no torch): the arms write row hashes, not tensors.
Second version, fixed before its job: the first version's negative control showed no difference on the
three shapes, so this one adds the short shape (every row a short KV, the lengths of the upstream report)
and the launch log of every arm (the kernel each launch selected, so the scheduler each arm ran is
observed, not assumed).

ARMS (r10e_arms.py --step arm, one process each, the same inputs):
  base    the release's SDK and module; every call in launch_parts(rows, SM) parts
  static  the staged static SDK (the patched module, static_sparse_scheduler true); one launch per call
  neg     the negative control: the release's SDK, one launch per call (a launch with more rows than
          SMs takes the persistent scheduler's second tile per CTA, the race the split avoids); it must
          show the race, or the bitwise comparison is not shown able to catch it
Every launch passes sm_count = min(SM, rows of the launch) (the release's batch-invariant default) and
no PDL; the release's 384 MiB workspace and zeroed counter. SM = 148 (B200).

CASES: shapes x rows x REPS repeats, every repeat timed and hashed.
  shapes  prefill (row i attends KV length i + 1: short-KV rows, the ones the race hits), extend (every
          row a full top-k of 2048 from a KV of 6145 or more), verify (groups of 4 consecutive positions
          after a random KV length of 1024 to 32768), short (every row a short KV, cycling SHORT_KV: the
          lengths FlashInfer's report of the race fails on); a case of R rows takes the shape's first R rows
  rows    1 to 148, 149, 192, 296, 1024, 1502, 2240, 4096 (1502 and 2240 prompt steps per rank, 192 a
          full verify step)
  timing  per repeat: CUDA events around the call's launches, queued behind a sleep kernel so the GPU
          sees them back to back; a repeat whose host enqueue outlasted the sleep is marked host_bound
          and not used. Medians over the repeats that are not host_bound, at least MIN_VALID of REPS.
          The static arm also times, at every timed row count and in the same repeats (alternating which
          goes first), the release's split launches on its own module: at most SM rows per launch the
          patched module takes the persistent scheduler as the release does, so this pair in one process
          measures the saving without the drift between processes; its outputs are hashed too
  hashes  per row two 64-bit sums of the output's 64-bit words times fixed odd multipliers (the record
          keeps repeat 0's hashes and every later repeat's rows that differ from repeat 0)
LAUNCH LOG (r10e_arms.py --step kernels, one more process per arm with FLASHINFER_LOG_LEVEL=debug, no
timing): one call per shape at KERNEL_ROWS with the arm's launches; the module's own debug lines give each
launch's kernel name and grid -> r10e-<arm>-kernels.json. The scheduler is the kernel name's token before
KeepsAb/SwapsAb: base and neg Persistent on every launch; static Persistent at rows up to SM and Static
over SM.

VERDICT, the first that holds:
  NO_RESULT     a record missing or malformed, an arm not complete, inputs differing between arms, a
                launch not as the arm's rule, SDKs not as declared, a MOCK judged as real or a real record
                as a rehearsal; a launch log missing, with another number of launches than the arm's rule
                or a scheduler other than the arm's
  NO_RESULT     the baseline is not reproducible (a base repeat differs from repeat 0, or a NaN row)
  STOP_BITWISE  a static row differs from the base row of the same case, a static repeat differs from
                repeat 0, a static row is NaN, or the static arm's split launches give another row than its
                single launch (the item's stop line: any row not bitwise)
  NO_RESULT     the negative control shows no difference from the base (rows over SM, any shape)
  NO_RESULT     a timed base or static case (single or split) with fewer than MIN_VALID usable repeats
  STOP_SPEED    the step saving at DECISION_ROWS is under MIN_STEP_SAVE_MS in any DECISION_SHAPES shape:
                (split median - single median, the static arm's pair) per call x ATTN_LAYERS (78 layers,
                each one call on the step's rows)
  PASS
Reported beside the verdict: the saving per call and per step at every timed row count and shape (the
verify shape at 192 rows is the full verify step), the same from the base arm's medians (across processes),
the negative control's counts (per shape) and medians, the kernel names, and whether
a row's output depends on the case's row count (rows of the same shape in cases of different R).
A rehearsal prefixes MOCK_. Output: OUT/r10e-verdict.json and one line HY4_R10E <verdict> ...
Exit: 0 PASS, 1 STOP_*, 3 NO_RESULT (the same for MOCK_*).
Usage: r10e_gate.py OUT [--rehearsal] | --selftest
English-only code (gate: scripts/check-code-english.sh).
"""
import json
import re
import statistics
import sys
import tempfile
from pathlib import Path

SCHEMA = "hy4-r10e-arm/2"
KERNELS_SCHEMA = "hy4-r10e-kernels/1"
ARMS = ("base", "static", "neg")
SHAPES = ("prefill", "extend", "verify", "short")
SHORT_KV = (1, 63, 64, 65, 129, 130)
SM = 148
ROWS = tuple(range(1, SM + 1)) + (149, 192, 296, 1024, 1502, 2240, 4096)
TIMING_ROWS = (1, 64, 128, 148, 149, 192, 296, 1024, 1502, 2240, 4096)
KERNEL_ROWS = (148, 149, 2240, 4096)
SCHEDULER = re.compile(r"Kv\d+(Persistent|Static)(?:2Cta)?(?:Keeps|Swaps)AbForGen$")
REPS = 21
MIN_VALID = 15
ATTN_LAYERS = 78
DECISION_ROWS = 2240
DECISION_SHAPES = ("prefill", "extend")
MIN_STEP_SAVE_MS = 1.0
VERIFY_ROWS = 192
STATIC_PATCH = "static-sparse-scheduler"
HASH_HEX = 32  # two 64-bit hashes per row, 16 hex digits each


def launch_parts(rows, limit):
    """packed.rs launch_parts: balanced (first row, rows) parts of at most `limit` rows."""
    parts = -(-rows // max(1, min(limit, max(rows, 1))))
    return [[rows * p // parts, rows * (p + 1) // parts - rows * p // parts] for p in range(parts)]


def expected_parts(arm, rows, sm):
    return launch_parts(rows, sm) if arm == "base" else [[0, rows]]


def row_hashes(text, rows):
    """The case's repeat-0 hashes: a list of `rows` strings of HASH_HEX hex digits, or None."""
    if not isinstance(text, str) or len(text) != rows * HASH_HEX:
        return None
    if any(c not in "0123456789abcdef" for c in text):
        return None
    return [text[i * HASH_HEX:(i + 1) * HASH_HEX] for i in range(rows)]


def rep_rows(case, rows):
    """{rep: {row: hash}} of the repeats that differ from repeat 0, or None if malformed."""
    out = {}
    for d in case.get("diffs", []):
        if not (isinstance(d, list) and len(d) == 3 and isinstance(d[0], int) and isinstance(d[1], int)
                and 1 <= d[0] < REPS and 0 <= d[1] < rows and row_hashes(d[2], 1)):
            return None
        out.setdefault(d[0], {})[d[1]] = d[2]
    return out


def scheduler(name):
    """The tile scheduler token of a FlashInfer FMHA kernel name, or None."""
    m = SCHEDULER.search(name) if isinstance(name, str) else None
    return m.group(1) if m else None


def expected_scheduler(arm, rows):
    return "Static" if arm == "static" and rows > SM else "Persistent"


def median(values):
    return statistics.median(values) if values else None


def load(out, rehearsal):
    """(records by arm, problems)."""
    recs, problems = {}, []
    for arm in ARMS:
        path = Path(out) / f"r10e-{arm}.json"
        if not path.is_file():
            problems.append(f"{arm}: no record {path.name}")
            continue
        try:
            rec = json.loads(path.read_text())
        except (OSError, ValueError) as e:
            problems.append(f"{arm}: unreadable record ({e})")
            continue
        if rec.get("schema") != SCHEMA or rec.get("arm") != arm:
            problems.append(f"{arm}: schema {rec.get('schema')} arm {rec.get('arm')}")
            continue
        if not rec.get("complete") or rec.get("errors"):
            problems.append(f"{arm}: not complete ({(rec.get('errors') or ['no error recorded'])[:2]})")
        recs[arm] = rec
        path = Path(out) / f"r10e-{arm}-kernels.json"
        try:
            kern = json.loads(path.read_text())
        except (OSError, ValueError) as e:
            problems.append(f"{arm}: no launch log record {path.name} ({type(e).__name__})")
            continue
        if kern.get("schema") != KERNELS_SCHEMA or kern.get("arm") != arm:
            problems.append(f"{arm}: launch log schema {kern.get('schema')} arm {kern.get('arm')}")
        elif not kern.get("complete") or kern.get("errors") or not isinstance(kern.get("launches"), dict):
            problems.append(f"{arm}: launch log not complete ({(kern.get('errors') or ['no launches parsed'])[:2]})")
        rec["kernels"] = kern
    return recs, problems


def structure(recs, rehearsal):
    """Problems with the records' shape, inputs, launches and SDKs (any one makes NO_RESULT)."""
    problems = [f"{arm}: a {'MOCK' if rec.get('mock') else 'real'} record judged as "
                f"{'a rehearsal' if rehearsal else 'real'}" for arm, rec in recs.items() if bool(rec.get("mock")) != rehearsal]
    sms = {arm: rec.get("sm") for arm, rec in recs.items()}
    if not rehearsal and any(sm != SM for sm in sms.values()):
        problems.append(f"SM counts {sms}, expected {SM}")
    sm = SM
    inputs = {arm: json.dumps(rec.get("inputs_sha256"), sort_keys=True) for arm, rec in recs.items()}
    if len(set(inputs.values())) != 1 or not recs.get("base", {}).get("inputs_sha256"):
        problems.append("the arms' inputs differ (or are not recorded)")
    sdk = {arm: rec.get("sdk") or {} for arm, rec in recs.items()}
    if sdk.get("base", {}).get("static_sparse_scheduler") is not False or sdk.get("base", {}).get("patches"):
        problems.append("base: the SDK must be the release's (static_sparse_scheduler false, no patches)")
    if sdk.get("static", {}).get("static_sparse_scheduler") is not True \
            or sdk.get("static", {}).get("patches") != [STATIC_PATCH]:
        problems.append(f"static: the SDK must be the staged static one (flag true, patches [{STATIC_PATCH}])")
    if sdk.get("neg", {}).get("manifest_sha256") != sdk.get("base", {}).get("manifest_sha256") \
            or sdk.get("neg", {}).get("libfmha_sha256") != sdk.get("base", {}).get("libfmha_sha256"):
        problems.append("neg: the SDK must be the base arm's")
    if sdk.get("static", {}).get("device_digest") != sdk.get("base", {}).get("device_digest") \
            or not sdk.get("base", {}).get("device_digest"):
        problems.append("the two modules' device digests differ (the patch must be host code only)")
    for arm, rec in recs.items():
        cases = rec.get("cases") or {}
        for shape in SHAPES:
            for rows in ROWS:
                c = (cases.get(shape) or {}).get(str(rows))
                where = f"{arm} {shape} {rows}"
                if not isinstance(c, dict):
                    problems.append(f"{where}: no case")
                    continue
                parts = expected_parts(arm, rows, sm)
                if c.get("parts") != parts or c.get("sm_counts") != [min(sm, n) for _, n in parts]:
                    problems.append(f"{where}: launches {c.get('parts')} sm {c.get('sm_counts')}, rule {parts}")
                if row_hashes(c.get("rep0"), rows) is None or rep_rows(c, rows) is None:
                    problems.append(f"{where}: hashes malformed")
                us, hb, nan = c.get("us"), c.get("host_bound"), c.get("nan_rows")
                if not (isinstance(us, list) and len(us) == REPS and all(isinstance(v, (int, float)) and v > 0 for v in us)
                        and isinstance(hb, list) and len(hb) == REPS and isinstance(nan, list) and len(nan) == REPS):
                    problems.append(f"{where}: timings, host_bound or nan_rows not {REPS} values")
                if arm == "static" and rows in TIMING_ROWS:
                    us, hb = c.get("us_split"), c.get("host_bound_split")
                    if not (isinstance(us, list) and len(us) == REPS and all(isinstance(v, (int, float)) and v > 0 for v in us)
                            and isinstance(hb, list) and len(hb) == REPS and isinstance(c.get("split_diff_rows"), int)):
                        problems.append(f"{where}: split timings, host_bound_split or split_diff_rows missing")
    problems += launch_log(recs, rehearsal)
    return problems[:40]


def launch_log(recs, rehearsal):
    """Problems with the launch logs: the number of launches and the scheduler per the arm's rule."""
    problems = []
    for arm, rec in recs.items():
        kern = rec.get("kernels") or {}
        if bool(kern.get("mock")) != rehearsal or kern.get("sdk") != rec.get("sdk"):
            problems.append(f"{arm}: the launch log's SDK or mock flag is not the arm's")
        launches = kern.get("launches") or {}
        for shape in SHAPES:
            for rows in KERNEL_ROWS:
                got = launches.get(f"{shape} {rows}")
                want = len(expected_parts(arm, rows, SM))
                where = f"{arm} {shape} {rows}"
                if not isinstance(got, list) or len(got) != want:
                    problems.append(f"{where}: {len(got) if isinstance(got, list) else 'no'} launches logged, rule {want}")
                    continue
                scheds = [scheduler(x.get("final_kernel") or x.get("kernel")) if isinstance(x, dict) else None for x in got]
                if any(s != expected_scheduler(arm, rows) for s in scheds):
                    problems.append(f"{where}: schedulers {sorted(set(map(str, scheds)))}, rule {expected_scheduler(arm, rows)}")
    return problems


def kernel_names(recs):
    """{arm: {name: [cases]}} of the logged final kernels (reported, not judged beyond the scheduler)."""
    names = {}
    for arm, rec in recs.items():
        for case, got in ((rec.get("kernels") or {}).get("launches") or {}).items():
            for x in got if isinstance(got, list) else []:
                name = x.get("final_kernel") or x.get("kernel") if isinstance(x, dict) else None
                cases = names.setdefault(arm, {}).setdefault(str(name), [])
                if case not in cases:
                    cases.append(case)
    return names


def bitwise(recs):
    """Counts of the bitwise checks; each list holds (shape, rows, rep, row) examples."""
    res = {"base_unstable": [], "base_nan": [], "static_unstable": [], "static_vs_base": [], "static_nan": [],
           "static_split_vs_single": [], "neg_vs_base": 0, "neg_unstable": 0, "neg_examples": [], "vary_with_rows": {},
           "neg_by_shape": {s: 0 for s in SHAPES}}
    for shape in SHAPES:
        for rows in ROWS:
            case = {arm: recs[arm]["cases"][shape][str(rows)] for arm in ARMS}
            h = {arm: row_hashes(case[arm]["rep0"], rows) for arm in ARMS}
            reps = {arm: rep_rows(case[arm], rows) for arm in ARMS}
            for arm in ("base", "static"):
                for rep, changed in reps[arm].items():
                    for row in changed:
                        res[f"{arm}_unstable"].append((shape, rows, rep, row))
                if any(case[arm]["nan_rows"]):
                    res[f"{arm}_nan"].append((shape, rows, case[arm]["nan_rows"]))
            res["static_vs_base"] += [(shape, rows, 0, r) for r in range(rows) if h["static"][r] != h["base"][r]]
            if case["static"].get("split_diff_rows"):
                res["static_split_vs_single"].append((shape, rows, case["static"]["split_diff_rows"]))
            if rows > SM:
                first = {r for r in range(rows) if h["neg"][r] != h["base"][r]}
                for rep in range(REPS):
                    changed = reps["neg"].get(rep, {})
                    bad = (first - set(changed)) | {r for r, v in changed.items() if v != h["base"][r]}
                    res["neg_vs_base"] += len(bad)
                    res["neg_by_shape"][shape] += len(bad)
                    res["neg_examples"] += [(shape, rows, rep, r) for r in sorted(bad)[:2]][:max(0, 6 - len(res["neg_examples"]))]
                res["neg_unstable"] += sum(len(v) for v in reps["neg"].values())
    # Whether a row's output depends on the case's row count (rows of one shape in cases of different R).
    for arm in ("base", "static"):
        varying = 0
        for shape in SHAPES:
            seen = {}
            for rows in ROWS:
                for r, v in enumerate(row_hashes(recs[arm]["cases"][shape][str(rows)]["rep0"], rows)):
                    if seen.setdefault(r, v) != v:
                        varying += 1
        res["vary_with_rows"][arm] = varying
    return res


def timing(recs):
    """Per shape and timed row count: medians (us) per arm, the saving per call and per step."""
    table, problems = {}, []
    for shape in SHAPES:
        for rows in TIMING_ROWS:
            row = {}
            for arm, key, hkey, name in (("base", "us", "host_bound", "base"), ("static", "us", "host_bound", "static"),
                                         ("static", "us_split", "host_bound_split", "static_split"),
                                         ("neg", "us", "host_bound", "neg")):
                c = recs[arm]["cases"][shape][str(rows)]
                valid = [u for u, hb in zip(c[key], c[hkey]) if not hb]
                if len(valid) < MIN_VALID and arm != "neg":
                    problems.append(f"{name} {shape} {rows}: {len(valid)} usable repeats of {REPS}")
                row[name] = median(valid)
                row[f"{name}_valid"] = len(valid)
            if row["static_split"] is not None and row["static"] is not None:
                row["save_us"] = row["static_split"] - row["static"]
                row["save_step_ms"] = row["save_us"] * ATTN_LAYERS / 1000.0
            if row["base"] is not None and row["static"] is not None:
                row["save_us_cross"] = row["base"] - row["static"]
            table.setdefault(shape, {})[str(rows)] = row
    return table, problems


def judge_records(recs, load_problems, rehearsal):
    v = {"schema": "hy4-r10e-verdict/2", "rehearsal": rehearsal, "problems": list(load_problems)}
    if not load_problems:
        v["problems"] += structure(recs, rehearsal)
    if v["problems"]:
        v["verdict"] = "NO_RESULT"
        return v
    b = bitwise(recs)
    t, tprob = timing(recs)
    v["bitwise"] = {k: (len(x) if isinstance(x, list) else x) for k, x in b.items() if k != "neg_examples"}
    v["kernels"] = kernel_names(recs)
    v["examples"] = {k: x[:6] for k, x in b.items() if isinstance(x, list) and x}
    v["timing"] = t
    dec = {s: (t[s][str(DECISION_ROWS)].get("save_step_ms")) for s in DECISION_SHAPES}
    v["decision_step_save_ms"] = dec
    v["verify_step_save_ms"] = t["verify"][str(VERIFY_ROWS)].get("save_step_ms")
    v["static_slower"] = [f"{s} {r}: {x['save_us']:.2f} us" for s in SHAPES for r, x in t[s].items()
                          if x.get("save_us") is not None and x["save_us"] < 0]
    if b["base_unstable"] or b["base_nan"]:
        v["verdict"] = "NO_RESULT"
        v["problems"].append(f"the baseline is not reproducible: {len(b['base_unstable'])} repeat rows differ, "
                             f"{len(b['base_nan'])} cases with NaN rows")
    elif b["static_unstable"] or b["static_vs_base"] or b["static_nan"] or b["static_split_vs_single"]:
        v["verdict"] = "STOP_BITWISE"
    elif b["neg_vs_base"] == 0 and b["neg_unstable"] == 0:
        v["verdict"] = "NO_RESULT"
        v["problems"].append("the negative control showed no difference from the base on any shape (its launches over "
                             "SM rows logged the persistent scheduler): the race was not reproduced")
    elif tprob:
        v["verdict"] = "NO_RESULT"
        v["problems"] += tprob[:10]
    elif any(x is None or x < MIN_STEP_SAVE_MS for x in dec.values()):
        v["verdict"] = "STOP_SPEED"
    else:
        v["verdict"] = "PASS"
    return v


def judge(out, rehearsal):
    recs, problems = load(out, rehearsal)
    v = judge_records(recs, problems, rehearsal)
    if rehearsal:
        v["verdict"] = "MOCK_" + v["verdict"]
    (Path(out) / "r10e-verdict.json").write_text(json.dumps(v, indent=1) + "\n")
    dec = v.get("decision_step_save_ms") or {}
    b = v.get("bitwise") or {}
    print("HY4_R10E", v["verdict"],
          "step_save_ms@%d=%s" % (DECISION_ROWS, {k: (round(x, 3) if x is not None else None) for k, x in dec.items()}),
          "verify_ms@%d=%s" % (VERIFY_ROWS, None if v.get("verify_step_save_ms") is None else round(v["verify_step_save_ms"], 3)),
          "static_vs_base=%s neg_vs_base=%s neg_unstable=%s" % (b.get("static_vs_base"), b.get("neg_vs_base"), b.get("neg_unstable")),
          "; ".join(v["problems"][:3]))
    return v


def exit_code(verdict):
    plain = verdict.replace("MOCK_", "")
    return 0 if plain == "PASS" else 3 if plain == "NO_RESULT" else 1


# ---------------------------------------------------------------------------------------------
# selftest: synthetic records through every branch

KERNEL_NAME = "fmhaSm100fKernel_QkvE4m3OBfloat16HQk576HV512PagedKvDenseStaticTokenSparseP1VarSeqQ64Kv128%sKeepsAbForGen"


def synthetic(mock=False, edit=None):
    def hx(seed, row):
        return format((seed * 1000003 + row * 7919) % (1 << 64), "016x") * 2

    recs = {}
    for arm in ARMS:
        cases = {}
        for shape in SHAPES:
            cases[shape] = {}
            for rows in ROWS:
                parts = expected_parts(arm, rows, SM)
                base_us = sum(8.0 + 0.2 * n for _, n in launch_parts(rows, SM))
                us = 8.0 + 0.2 * rows if arm == "static" else sum(8.0 + 0.2 * n for _, n in parts)
                diffs = []
                if arm == "neg" and rows > SM and shape == "prefill":
                    diffs = [[3, 0, hx(99, 0)]]
                cases[shape][str(rows)] = {
                    "parts": parts, "sm_counts": [min(SM, n) for _, n in parts],
                    "rep0": "".join(hx(len(shape), r) for r in range(rows)), "diffs": diffs,
                    "us": [us + 0.01 * (i % 3) for i in range(REPS)], "host_bound": [False] * REPS,
                    "nan_rows": [0] * REPS}
                if arm == "static" and rows in TIMING_ROWS:
                    cases[shape][str(rows)].update({"us_split": [base_us + 0.01 * (i % 3) for i in range(REPS)],
                                                    "host_bound_split": [False] * REPS, "split_diff_rows": 0})
        sdk = {"static_sparse_scheduler": arm == "static", "patches": [STATIC_PATCH] if arm == "static" else [],
               "manifest_sha256": "s" if arm == "static" else "m", "libfmha_sha256": "S" if arm == "static" else "L",
               "device_digest": "d"}
        launches = {f"{shape} {rows}": [{"final_kernel": KERNEL_NAME % expected_scheduler(arm, rows), "grid_x": n}
                                         for _, n in expected_parts(arm, rows, SM)]
                    for shape in SHAPES for rows in KERNEL_ROWS}
        kernels = {"schema": KERNELS_SCHEMA, "arm": arm, "mock": mock, "sdk": dict(sdk), "complete": True, "errors": [],
                   "launches": launches}
        recs[arm] = {"schema": SCHEMA, "arm": arm, "mock": mock, "sm": SM, "complete": True, "errors": [],
                     "inputs_sha256": {"prefill": "i"}, "sdk": sdk, "cases": cases, "kernels": kernels}
    if edit:
        edit(recs)
    return recs


def selftest():
    ok = True

    def check(cond, what):
        nonlocal ok
        print(("ok   " if cond else "FAIL ") + what)
        ok = ok and bool(cond)

    def verdict(edit=None, mock=False, rehearsal=False, drop=None):
        recs = synthetic(mock, edit)
        problems = []
        if drop:
            recs.pop(drop)
            problems.append(f"{drop}: no record")
        return judge_records(recs, problems, rehearsal)

    def case(recs, arm, shape, rows):
        return recs[arm]["cases"][shape][str(rows)]

    check(launch_parts(149, 148) == [[0, 74], [74, 75]] and launch_parts(2240, 148)[-1][0] + launch_parts(2240, 148)[-1][1] == 2240
          and len(launch_parts(2240, 148)) == 16 and launch_parts(1, 148) == [[0, 1]], "launch_parts as packed.rs")
    v = verdict()
    check(v["verdict"] == "PASS" and v["decision_step_save_ms"]["prefill"] > MIN_STEP_SAVE_MS, f"clean records PASS ({v['verdict']})")
    check(v["bitwise"]["neg_vs_base"] > 0 and v["bitwise"]["static_vs_base"] == 0, "the negative control's difference is counted")
    check(verdict(mock=True, rehearsal=False)["verdict"] == "NO_RESULT", "a MOCK record judged as real is NO_RESULT")
    check(verdict(drop="neg")["verdict"] == "NO_RESULT", "a missing arm is NO_RESULT")

    def static_row(recs):
        c = case(recs, "static", "extend", 192)
        c["rep0"] = c["rep0"][:HASH_HEX * 5] + "f" * HASH_HEX + c["rep0"][HASH_HEX * 6:]
    check(verdict(static_row)["verdict"] == "STOP_BITWISE", "one static row differing from the base is STOP_BITWISE")

    def static_rep(recs):
        case(recs, "static", "verify", 7)["diffs"] = [[20, 6, "e" * HASH_HEX]]
    check(verdict(static_rep)["verdict"] == "STOP_BITWISE", "a static repeat differing from repeat 0 is STOP_BITWISE")

    def static_nan(recs):
        case(recs, "static", "prefill", 2240)["nan_rows"][4] = 1
    check(verdict(static_nan)["verdict"] == "STOP_BITWISE", "a NaN static row is STOP_BITWISE")

    def base_rep(recs):
        case(recs, "base", "prefill", 1502)["diffs"] = [[2, 9, "e" * HASH_HEX]]
    v = verdict(base_rep)
    check(v["verdict"] == "NO_RESULT" and "baseline" in v["problems"][-1], "an unreproducible baseline is NO_RESULT")

    def neg_clean(recs):
        for shape in SHAPES:
            for rows in ROWS:
                case(recs, "neg", shape, rows)["diffs"] = []
    v = verdict(neg_clean)
    check(v["verdict"] == "NO_RESULT" and "negative control" in v["problems"][-1], "a negative control without the race is NO_RESULT")

    def neg_rep0(recs):
        neg_clean(recs)
        c = case(recs, "neg", "extend", 4096)
        c["rep0"] = "a" * HASH_HEX + c["rep0"][HASH_HEX:]
    v = verdict(neg_rep0)
    check(v["verdict"] == "PASS" and v["bitwise"]["neg_vs_base"] == REPS, "a negative-control row wrong in every repeat counts REPS times")

    def split_diff(recs):
        case(recs, "static", "verify", 149)["split_diff_rows"] = 3
    check(verdict(split_diff)["verdict"] == "STOP_BITWISE", "split launches differing from the single launch are STOP_BITWISE")

    def slow(recs):
        for shape in SHAPES:
            for rows in ROWS:
                c = case(recs, "static", shape, rows)
                c["us"] = list(case(recs, "base", shape, rows)["us"])
                if "us_split" in c:
                    c["us_split"] = list(c["us"])
    check(verdict(slow)["verdict"] == "STOP_SPEED", "no saving is STOP_SPEED")

    def cross_only(recs):
        for shape in SHAPES:
            for rows in TIMING_ROWS:
                c = case(recs, "static", shape, rows)
                c["us_split"] = list(c["us"])
    v = verdict(cross_only)
    check(v["verdict"] == "STOP_SPEED" and v["timing"]["extend"][str(DECISION_ROWS)]["save_us_cross"] > 0,
          "the decision reads the in-process pair, not the base arm's medians")

    def slow_extend(recs):
        c = case(recs, "static", "extend", DECISION_ROWS)
        c["us"] = [u - 1.0 for u in c["us_split"]]
    v = verdict(slow_extend)
    check(v["verdict"] == "STOP_SPEED" and v["decision_step_save_ms"]["extend"] < MIN_STEP_SAVE_MS,
          "a saving under the line in one decision shape is STOP_SPEED")

    def host_bound(recs):
        case(recs, "base", "prefill", 1024)["host_bound"] = [True] * (REPS - MIN_VALID + 1) + [False] * (MIN_VALID - 1)
    v = verdict(host_bound)
    check(v["verdict"] == "NO_RESULT" and "usable repeats" in v["problems"][-1], "too few usable repeats is NO_RESULT")

    def split_bound(recs):
        case(recs, "static", "extend", 2240)["host_bound_split"] = [True] * (REPS - MIN_VALID + 1) + [False] * (MIN_VALID - 1)
    check(verdict(split_bound)["verdict"] == "NO_RESULT", "too few usable split repeats is NO_RESULT")

    def neg_bound(recs):
        case(recs, "neg", "extend", 2240)["host_bound"] = [True] * REPS
    check(verdict(neg_bound)["verdict"] == "PASS", "the negative control's timings do not decide")

    def no_split(recs):
        del case(recs, "static", "prefill", 1502)["us_split"]
    check(verdict(no_split)["verdict"] == "NO_RESULT", "a static timed case without split timings is NO_RESULT")

    def host_bound_ok(recs):
        case(recs, "base", "prefill", 1024)["host_bound"] = [True] * (REPS - MIN_VALID) + [False] * MIN_VALID
    check(verdict(host_bound_ok)["verdict"] == "PASS", "MIN_VALID usable repeats are enough")

    def wrong_launch(recs):
        case(recs, "static", "extend", 2240)["parts"] = launch_parts(2240, SM)
    check(verdict(wrong_launch)["verdict"] == "NO_RESULT", "a launch not as the arm's rule is NO_RESULT")

    def wrong_sm(recs):
        case(recs, "base", "extend", 149)["sm_counts"] = [148, 148]
    check(verdict(wrong_sm)["verdict"] == "NO_RESULT", "an sm_count not min(SM, rows) is NO_RESULT")

    def inputs(recs):
        recs["static"]["inputs_sha256"] = {"prefill": "j"}
    check(verdict(inputs)["verdict"] == "NO_RESULT", "differing inputs are NO_RESULT")

    def sdk_unpatched(recs):
        recs["static"]["sdk"]["patches"] = []
    check(verdict(sdk_unpatched)["verdict"] == "NO_RESULT", "a static SDK over an unpatched module is NO_RESULT")

    def sdk_neg(recs):
        recs["neg"]["sdk"] = dict(recs["static"]["sdk"])
    check(verdict(sdk_neg)["verdict"] == "NO_RESULT", "a negative control not on the base SDK is NO_RESULT")

    def digest(recs):
        recs["static"]["sdk"]["device_digest"] = "x"
    check(verdict(digest)["verdict"] == "NO_RESULT", "a static module with other device code is NO_RESULT")

    def missing_case(recs):
        del recs["base"]["cases"]["verify"]["296"]
    check(verdict(missing_case)["verdict"] == "NO_RESULT", "a missing case is NO_RESULT")

    check(scheduler(KERNEL_NAME % "Persistent") == "Persistent" and scheduler(KERNEL_NAME % "Static") == "Static"
          and scheduler((KERNEL_NAME % "Static").replace("KeepsAb", "2CtaKeepsAb")) == "Static"
          and scheduler("fmhaSm100fKernel_x") is None, "the scheduler token of a kernel name (not StaticTokenSparse)")

    def neg_short_only(recs):
        neg_clean(recs)
        case(recs, "neg", "short", 2240)["diffs"] = [[5, 7, "c" * HASH_HEX]]
    v = verdict(neg_short_only)
    check(v["verdict"] == "PASS" and v["bitwise"]["neg_by_shape"]["short"] == 1 and v["bitwise"]["neg_by_shape"]["prefill"] == 0,
          "a negative-control difference on the short shape alone counts, per shape")

    def static_short(recs):
        c = case(recs, "static", "short", 4096)
        c["rep0"] = c["rep0"][:HASH_HEX * 9] + "f" * HASH_HEX + c["rep0"][HASH_HEX * 10:]
    check(verdict(static_short)["verdict"] == "STOP_BITWISE", "a static row of the short shape differing is STOP_BITWISE")

    def log_static_persistent(recs):
        for x in recs["static"]["kernels"]["launches"]["extend 2240"]:
            x["final_kernel"] = KERNEL_NAME % "Persistent"
    v = verdict(log_static_persistent)
    check(v["verdict"] == "NO_RESULT" and any("schedulers" in p for p in v["problems"]), "a static launch over SM logging the persistent scheduler is NO_RESULT")

    def log_neg_static(recs):
        recs["neg"]["kernels"]["launches"]["short 4096"][0]["final_kernel"] = KERNEL_NAME % "Static"
    check(verdict(log_neg_static)["verdict"] == "NO_RESULT", "a negative-control launch logging the static scheduler is NO_RESULT")

    def log_count(recs):
        recs["base"]["kernels"]["launches"]["prefill 2240"].pop()
    check(verdict(log_count)["verdict"] == "NO_RESULT", "another number of logged launches than the rule is NO_RESULT")

    def log_sdk(recs):
        recs["static"]["kernels"]["sdk"] = dict(recs["base"]["sdk"])
    check(verdict(log_sdk)["verdict"] == "NO_RESULT", "a launch log from another SDK than its arm's is NO_RESULT")

    v = verdict()
    check(set(v["kernels"]["static"]) == {KERNEL_NAME % "Persistent", KERNEL_NAME % "Static"}
          and set(v["kernels"]["neg"]) == {KERNEL_NAME % "Persistent"}, "the logged kernel names are reported per arm")

    with tempfile.TemporaryDirectory() as tmp:
        recs = synthetic()
        recs["neg"]["complete"] = False
        for arm, rec in recs.items():
            (Path(tmp) / f"r10e-{arm}.json").write_text(json.dumps(rec))
            (Path(tmp) / f"r10e-{arm}-kernels.json").write_text(json.dumps(rec["kernels"]))
        (Path(tmp) / "r10e-static.json").write_text(json.dumps({**recs["static"], "arm": "base"}))
        _, problems = load(tmp, False)
        check(len(problems) == 2 and problems[0].startswith("static: schema") and problems[1].startswith("neg: not complete"),
              f"load() refuses a record of another arm and an incomplete arm ({problems})")
        (Path(tmp) / "r10e-base-kernels.json").unlink()
        (Path(tmp) / "r10e-neg-kernels.json").write_text(json.dumps({**recs["neg"]["kernels"], "launches": None}))
        _, problems = load(tmp, False)
        check(any(p.startswith("base: no launch log") for p in problems) and any(p.startswith("neg: launch log not complete") for p in problems),
              f"load() refuses a missing or unparsed launch log ({problems})")
        recs = synthetic()
        for arm, rec in recs.items():
            (Path(tmp) / f"r10e-{arm}.json").write_text(json.dumps({k: x for k, x in rec.items() if k != "kernels"}))
            (Path(tmp) / f"r10e-{arm}-kernels.json").write_text(json.dumps(rec["kernels"]))
        loaded, problems = load(tmp, False)
        check(not problems and judge_records(loaded, problems, False)["verdict"] == "PASS", "clean files through load() PASS")
    check(exit_code("PASS") == 0 and exit_code("MOCK_STOP_SPEED") == 1 and exit_code("MOCK_NO_RESULT") == 3, "exit codes")
    print(f"HY4_R10E_SELFTEST {'OK' if ok else 'FAIL'}")
    return 0 if ok else 1


def main():
    args = sys.argv[1:]
    if args == ["--selftest"]:
        return selftest()
    if not args or len(args) > 2 or (len(args) == 2 and args[1] != "--rehearsal"):
        print(__doc__.split("\n\n")[0], file=sys.stderr)
        return 2
    v = judge(args[0], len(args) == 2)
    return exit_code(v["verdict"])


if __name__ == "__main__":
    sys.exit(main())
