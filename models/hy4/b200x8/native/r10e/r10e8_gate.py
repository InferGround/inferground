"""Criteria of Hy4's 8-GPU bitwise job for the opt-in switches (scripts/hy4/r10e8.sh), fixed before any data.

Two profiles. The decode profile (the default) is below. The ihc profile (R10E8_PROFILE=ihc: the iHC on hpc-ops'
kernels, [scheduler] ihc_hpc) has three arms, O, N0 and NI (the candidate with ihc_hpc = true); its switch changes
the numbers, so NI is not held to N0's bits: within NI the repeats (C1) and the batch composition (C2) must be
exact, NI must differ from N0 in at least one compared output (C4: an NI equal to N0 everywhere means the switch
did not take effect, NO_RESULT), and O against N0 stays exact (C3: the switch's code off changes nothing). Its R6
also wants HY4_IHC_HPC with on=1 exactly on NI. The per-prompt C4 differences are reported, never a FAIL.

One lease, one shape (2240: the release's chunk rows; 4096: [scheduler] chunk_rows = 4096), five arms, each its own
server start of the release form, in this order:
  O    the release binary (v2026.12.7), as released;
  N0   the candidate binary with every switch off (as served: no switch key);
  NR   the candidate with [scheduler] static_sparse_decode = true (every row of a sparse decode in one launch on the
       patched module's static scheduler);
  NG   the candidate with [scheduler] share_qkv_gate_quant = true (the output gate's projection on q_a's
       quantization);
  NRG  the candidate with both.
The 4096 lease adds chunk_rows = 4096 to every arm's configuration. Each arm runs the same requests (r10e8_lease.py
workload): 21 rounds of eight main prompts, prompt j pinned to rank j, each prompt's whole prefill one forward of
SHAPE rows on its rank and nothing else on that rank in it; then on rank 0 the target T alone (3 times) and in one
forward with the filler F behind the blocker B (6 attempts). Greedy, 16 tokens, top-20 logprobs.

Record requirements (an arm that misses one is incomplete; any incomplete arm without a difference is NO_RESULT):
  R1  record.json present with its schema, the arm and the shape; no record problems (actor logs complete, every
      request tied to its life by its logprobs).
  R2  every planned request: HTTP 200, tied, retired, MAX_TOKENS token ids, float32 logprobs and top-20 lists
      (B: one token), no item without logprobs.
  R3  every main request: the step of its first token is an extend step ("e") of exactly SHAPE rows whose only
      items are its own (its prompt computed in one forward, alone on its rank, nothing cached); 21 x 8 of them.
  R4  every T alone: its first token's step "e", exactly len(T) rows, only its items; 3 of them.
  R5  at least 3 of the 6 mixed attempts valid: T's and F's first tokens in the same "e" step of exactly SHAPE rows
      whose items are theirs only (an invalid attempt is listed, not compared).
  R6  the switch lines of every rank's worker log: on each candidate arm HY4_STATIC_SPARSE_DECODE and
      HY4_SHARE_QKV_GATE_QUANT with on=1 exactly for the arm's switches; none on O (the release has neither).

Comparisons (requests that meet their requirements only; a request's output = its token ids, float32 logprobs and
top-20 ids with float32 logprobs, compared exactly):
  C1 repeat  within each arm, the 21 rounds of each main prompt are identical (a race shows as a round that differs);
  C2 batch   within each arm, T alone (each time) and T in each valid mixed forward are identical;
  C3 cross   every arm's main prompts and T against N0's: O (the switches' code off changes nothing), NR, NG, NRG.
Verdict: FAIL when any comparison differs; else NO_RESULT when an arm is incomplete; else PASS. Under rehearsal
(MOCK) the verdicts are MOCK_PASS / MOCK_FAIL / MOCK_NO_RESULT.
English-only code (gate: scripts/check-code-english.sh).
"""
import copy
import json
import sys
import tempfile
from pathlib import Path

SCHEMA = "hy4-r10e8-record/1"
VERDICT_SCHEMA = "hy4-r10e8-verdict/1"
ARMS = ("O", "N0", "NR", "NG", "NRG")
REFERENCE = "N0"
SWITCHES = {"O": None, "N0": (), "NR": ("static_sparse_decode",), "NG": ("share_qkv_gate_quant",),
            "NRG": ("static_sparse_decode", "share_qkv_gate_quant")}
LINE = {"static_sparse_decode": "HY4_STATIC_SPARSE_DECODE", "share_qkv_gate_quant": "HY4_SHARE_QKV_GATE_QUANT"}
# exact: the arms compared with N0 bit for bit (C3); changes: the arms that must differ from N0 somewhere (C4).
PROFILES = {
    "decode": {"arms": ARMS, "switches": SWITCHES, "lines": LINE, "exact": ("O", "NR", "NG", "NRG"), "changes": ()},
    "ihc": {"arms": ("O", "N0", "NI"), "switches": {"O": None, "N0": (), "NI": ("ihc_hpc",)},
            "lines": {**LINE, "ihc_hpc": "HY4_IHC_HPC"}, "exact": ("O",), "changes": ("NI",)},
}
SHAPES = (2240, 4096)
RANKS = 8
ROUNDS = 21
MAX_TOKENS = 16
TOP = 20
BI_ALONE = 3
BI_MIXED = 6
BI_MIN_VALID = 3


def half(shape):
    return {"T": shape // 2 - 16, "F": shape // 2 + 16}


def output(rq):
    return (rq.get("ids"), rq.get("logprobs"), rq.get("top"))


def first_diff(a, b):
    """The first position where two outputs differ: (position, what)."""
    for n, (x, y) in enumerate(zip(a[0] or [], b[0] or [])):
        if x != y:
            return n, "token id"
    for n, (x, y) in enumerate(zip(a[1] or [], b[1] or [])):
        if x != y:
            return n, "logprob"
    for n, (x, y) in enumerate(zip(a[2] or [], b[2] or [])):
        if x != y:
            return n, "top-20"
    return min(len(a[0] or []), len(b[0] or [])), "length"


def request_ok(rq, shape):
    """R2-R4 for one request: (ok, problem)."""
    want = 1 if rq["kind"] == "bi-block" else MAX_TOKENS
    if rq.get("status") != 200 or rq.get("http_error"):
        return False, f"HTTP {rq.get('status')}: {str(rq.get('http_error'))[:80]}"
    if not rq.get("tied"):
        return False, "not tied to a life"
    if not rq.get("retired"):
        return False, "never retired"
    if len(rq.get("ids") or []) != want or len(rq.get("logprobs") or []) != want or len(rq.get("top") or []) != want:
        return False, f"{len(rq.get('ids') or [])} tokens, {want} wanted"
    if any(len(t) != TOP for t in rq["top"]):
        return False, "a top list without 20 entries"
    if rq.get("odd_items"):
        return False, f"{len(rq['odd_items'])} items without logprobs"
    step = rq.get("first_step") or {}
    if rq["kind"] == "main" or rq["kind"] == "bi-alone":
        rows = shape if rq["kind"] == "main" else half(shape)["T"]
        if step.get("mode") != "e" or step.get("rows") != rows or step.get("keys") != [rq.get("key")]:
            return False, (f"first token's step {step.get('mode')} of {step.get('rows')} rows with keys "
                           f"{step.get('keys')}: an extend step of {rows} rows with its key alone wanted")
    return True, None


def check_arm(rec, arm, shape, profile="decode"):
    """R1-R6 for one arm -> (problems, the comparable requests by kind, the mixed attempts' validity)."""
    problems = []
    if rec is None:
        return [f"{arm}: record.json missing or unreadable"], {}, []
    if rec.get("schema") != SCHEMA or rec.get("arm") != arm or rec.get("shape") != shape:
        problems.append(f"{arm}: record schema {rec.get('schema')} arm {rec.get('arm')} shape {rec.get('shape')}")
    problems += [f"{arm}: {p}" for p in rec.get("problems") or []]
    reqs = rec.get("requests") or []
    good = {"main": [], "bi-alone": [], "bi-mixed": []}
    count = {"main": 0, "bi-alone": 0, "bi-block": 0, "bi-mixed": 0}
    by_attempt = {}
    for rq in reqs:
        count[rq["kind"]] = count.get(rq["kind"], 0) + 1
        ok, why = request_ok(rq, shape)
        if not ok:
            problems.append(f"{arm}: {rq['kind']} round {rq['round']} rank {rq['rank']} {rq['prompt']}: {why}")
        elif rq["kind"] in ("main", "bi-alone"):
            good[rq["kind"]].append(rq)
        if rq["kind"] in ("bi-mixed", "bi-block"):
            by_attempt.setdefault(rq["round"], {})[rq["prompt"]] = (rq, ok)
    for kind, n in (("main", ROUNDS * RANKS), ("bi-alone", BI_ALONE), ("bi-block", BI_MIXED), ("bi-mixed", 2 * BI_MIXED)):
        if count.get(kind, 0) != n:
            problems.append(f"{arm}: {count.get(kind, 0)} {kind} requests, {n} planned")
    attempts = []
    for rnd in sorted(by_attempt):
        a = by_attempt[rnd]
        t, f = a.get("T"), a.get("F")
        valid, why = False, "T or F missing"
        if t and f and t[1] and f[1]:
            ts, fs = t[0].get("first_step") or {}, f[0].get("first_step") or {}
            keys = sorted([t[0].get("key"), f[0].get("key")])
            if t[0].get("first_epoch") != f[0].get("first_epoch"):
                why = f"T's first token in epoch {t[0].get('first_epoch')}, F's in {f[0].get('first_epoch')}"
            elif ts.get("mode") != "e" or ts.get("rows") != shape or ts.get("keys") != keys:
                why = f"their step {ts.get('mode')} of {ts.get('rows')} rows with keys {ts.get('keys')}"
            else:
                valid, why = True, None
                good["bi-mixed"].append(t[0])
        elif t and f:
            why = "T or F failed its request requirements"
        attempts.append({"round": rnd, "valid": valid, "why": why})
    if sum(1 for x in attempts if x["valid"]) < BI_MIN_VALID:
        problems.append(f"{arm}: {sum(1 for x in attempts if x['valid'])} valid mixed attempts, {BI_MIN_VALID} needed")
    sw = rec.get("switches") or {}
    want = PROFILES[profile]["switches"][arm]
    for r in range(RANKS):
        seen = sw.get(str(r)) or {}
        if want is None:
            if seen:
                problems.append(f"{arm}: rank {r} logs switch lines {sorted(seen)} (the release has none)")
            continue
        for key, line in PROFILES[profile]["lines"].items():
            exp = "1" if key in want else "0"
            if seen.get(line) != exp:
                problems.append(f"{arm}: rank {r} {line} on={seen.get(line)}, {exp} wanted")
    return problems, good, attempts


def compare(good, profile="decode", changed=None):
    """C1-C3 over the arms' comparable requests -> the differences; C4 (the profile's changing arms against N0)
    into `changed`: per arm the outputs compared, how many differ and where each first differs."""
    diffs = []
    changed = {} if changed is None else changed
    ref = {}
    for arm, g in good.items():
        per_prompt = {}
        for rq in g.get("main", []):
            per_prompt.setdefault(rq["prompt"], []).append(rq)
        for prompt, rqs in sorted(per_prompt.items()):
            rqs.sort(key=lambda x: x["round"])
            for rq in rqs[1:]:
                if output(rq) != output(rqs[0]):
                    pos, what = first_diff(output(rq), output(rqs[0]))
                    diffs.append({"check": "C1 repeat", "arm": arm, "prompt": prompt, "round": rq["round"],
                                  "against_round": rqs[0]["round"], "position": pos, "what": what})
        ts = sorted(g.get("bi-alone", []), key=lambda x: x["round"]) + \
            sorted(g.get("bi-mixed", []), key=lambda x: x["round"])
        for rq in ts[1:]:
            if output(rq) != output(ts[0]):
                pos, what = first_diff(output(rq), output(ts[0]))
                diffs.append({"check": "C2 batch", "arm": arm, "prompt": "T", "kind": rq["kind"], "round": rq["round"],
                              "position": pos, "what": what})
        ref[arm] = {p: rqs[0] for p, rqs in per_prompt.items()}
        if ts:
            ref[arm]["T"] = ts[0]
    base = ref.get(REFERENCE)
    for arm, outs in ref.items():
        if arm == REFERENCE or base is None:
            continue
        if arm in PROFILES[profile]["changes"]:
            rows = []
            for prompt, rq in sorted(outs.items()):
                other = base.get(prompt)
                if other is None:
                    continue
                same = output(rq) == output(other)
                pos, what = (None, None) if same else first_diff(output(rq), output(other))
                ids = sum(1 for x, y in zip(rq.get("ids") or [], other.get("ids") or []) if x == y)
                rows.append({"prompt": prompt, "same": same, "position": pos, "what": what, "ids_equal": ids})
            changed[arm] = {"compared": len(rows), "differ": sum(1 for r in rows if not r["same"]), "outputs": rows}
            continue
        for prompt, rq in sorted(outs.items()):
            other = base.get(prompt)
            if other is not None and output(rq) != output(other):
                pos, what = first_diff(output(rq), output(other))
                diffs.append({"check": "C3 cross", "arm": arm, "against": REFERENCE, "prompt": prompt,
                              "position": pos, "what": what})
    return diffs


def judge_records(recs, shape, rehearsal, profile="decode"):
    problems, good, attempts, changed = [], {}, {}, {}
    if shape not in SHAPES:
        problems.append(f"shape {shape} is not one of {SHAPES}")
    for arm in PROFILES[profile]["arms"]:
        p, g, att = check_arm(recs.get(arm), arm, shape, profile)
        problems += p
        good[arm], attempts[arm] = g, att
    diffs = compare(good, profile, changed)
    for arm in PROFILES[profile]["changes"]:
        c = changed.get(arm)
        if c is None or c["compared"] == 0:
            problems.append(f"{arm}: no output compared with {REFERENCE} (C4)")
        elif c["differ"] == 0:
            problems.append(f"{arm}: equal to {REFERENCE} in all {c['compared']} compared outputs: the switch changed "
                            f"nothing (C4)")
    complete = not problems
    verdict = "FAIL" if diffs else ("PASS" if complete else "NO_RESULT")
    if rehearsal:
        verdict = "MOCK_" + verdict
    return {"schema": VERDICT_SCHEMA, "profile": profile, "shape": shape, "verdict": verdict, "complete": complete,
            "problems": problems, "differences": diffs, "changed": changed, "mixed_attempts": attempts,
            "compared": {arm: {k: len(v) for k, v in g.items()} for arm, g in good.items()}}


def judge(out, shape, rehearsal, profile="decode"):
    recs = {}
    for arm in PROFILES[profile]["arms"]:
        try:
            recs[arm] = json.loads((Path(out) / arm / "record.json").read_text())
        except (OSError, ValueError):
            recs[arm] = None
    v = judge_records(recs, shape, rehearsal, profile)
    (Path(out) / "r10e8-verdict.json").write_text(json.dumps(v, indent=1, sort_keys=True) + "\n")
    print(f"R10E8_VERDICT {v['verdict']} profile={profile} shape={shape} differences={len(v['differences'])} "
          f"problems={len(v['problems'])} {v['differences'][:2]} {v['problems'][:3]}")
    return v


def exit_code(verdict):
    return {"PASS": 0, "FAIL": 1}.get(verdict.replace("MOCK_", ""), 3)


# ---- selftest ------------------------------------------------------------------------------------------------------
def synthetic(shape=2240, profile="decode"):
    """Records of the profile's arms that meet every requirement and agree (a changing arm: its logprobs from
    position 2 on differ from the others', the same in every round and batch)."""
    def out_of(prompt, n=MAX_TOKENS, salt=0):
        seed = sum(map(ord, prompt))
        ids = [(seed * 31 + i) % 1000 for i in range(n)]
        lps = [f"{(seed + i + (salt if i >= 2 else 0)) & 0xffffffff:08x}" for i in range(n)]
        top = [[[(seed + i + k) % 1000, f"{(seed * 7 + i + k) & 0xffffffff:08x}"] for k in range(TOP)] for i in range(n)]
        return ids, lps, top

    recs = {}
    prof = PROFILES[profile]
    for arm in prof["arms"]:
        reqs, key, epoch = [], 0, 10
        g = 0
        salt = 0x1000 if arm in prof["changes"] else 0

        def req(kind, rnd, rank, prompt, n, rows, keys_fn):
            nonlocal key, epoch
            key += 1
            epoch += 1
            ids, lps, top = out_of(prompt, n, salt)
            return {"kind": kind, "round": rnd, "rank": rank, "group": g, "prompt": prompt, "prompt_tokens": rows,
                    "max_tokens": n, "status": 200, "http_error": None, "tied": True, "key": key, "ids": ids,
                    "logprobs": lps, "top": top, "odd_items": [], "retired": True, "first_epoch": epoch,
                    "first_step": {"mode": "e", "rows": rows, "keys": keys_fn(key), "failed": None}}
        for rnd in range(1, ROUNDS + 1):
            for r in range(RANKS):
                g += 1
                reqs.append(req("main", rnd, r, f"P{r}", MAX_TOKENS, shape, lambda k: [k]))
        for rnd in range(1, BI_ALONE + 1):
            g += 1
            reqs.append(req("bi-alone", rnd, 0, "T", MAX_TOKENS, half(shape)["T"], lambda k: [k]))
        for rnd in range(1, BI_MIXED + 1):
            g += 1
            reqs.append(req("bi-block", rnd, 0, "B", 1, shape, lambda k: [k]))
            t = req("bi-mixed", rnd, 0, "T", MAX_TOKENS, shape, lambda k: [k, k + 1])
            f = req("bi-mixed", rnd, 0, "F", MAX_TOKENS, shape, lambda k: [k - 1, k])
            f["first_epoch"] = t["first_epoch"]
            f["first_step"] = t["first_step"]
            reqs += [t, f]
        want, lines = prof["switches"][arm], prof["lines"]
        sw = {str(r): ({} if want is None else {lines[k]: ("1" if k in want else "0") for k in lines}) for r in range(RANKS)}
        recs[arm] = {"schema": SCHEMA, "arm": arm, "shape": shape, "requests": reqs, "problems": [], "switches": sw}
    return recs


def selftest():
    results = []

    def check(ok, name):
        results.append((bool(ok), name))
        print(f"{'ok  ' if ok else 'FAIL'} {name}")

    def run(edit=None, shape=2240, rehearsal=False, profile="decode"):
        recs = synthetic(shape, profile)
        if edit:
            edit(recs)
        return judge_records(recs, shape, rehearsal, profile)

    def find(recs, arm, kind, rnd, prompt):
        return next(x for x in recs[arm]["requests"] if x["kind"] == kind and x["round"] == rnd and x["prompt"] == prompt)

    v = run()
    check(v["verdict"] == "PASS" and not v["differences"] and not v["problems"], "agreeing complete arms PASS")
    check(run(shape=4096)["verdict"] == "PASS", "the 4096 shape PASS")
    check(run(rehearsal=True)["verdict"] == "MOCK_PASS", "rehearsal verdicts carry MOCK_")
    check(v["compared"]["NR"] == {"main": 168, "bi-alone": 3, "bi-mixed": 6}, "every request compared")

    def repeat(recs):
        find(recs, "NR", "main", 9, "P5")["logprobs"][3] = "deadbeef"
    v = run(repeat)
    check(v["verdict"] == "FAIL" and any(d["check"] == "C1 repeat" and d["arm"] == "NR" and d["round"] == 9
                                         and d["position"] == 3 for d in v["differences"]), "a round that differs FAILs C1")

    def first_round(recs):
        for rq in recs["NR"]["requests"]:
            if rq["kind"] == "main" and rq["prompt"] == "P2" and rq["round"] > 1:
                rq["ids"] = list(rq["ids"])
                rq["ids"][0] += 1
    v = run(first_round)
    check(v["verdict"] == "FAIL" and any(d["check"] == "C3 cross" for d in v["differences"]) is False
          and any(d["check"] == "C1 repeat" for d in v["differences"]), "rounds 2.. differing from round 1: C1")

    def cross(recs):
        for rq in recs["NG"]["requests"]:
            if rq["prompt"] == "P7":
                rq["top"] = copy.deepcopy(rq["top"])
                rq["top"][15][19][1] = "00000000"
    v = run(cross)
    check(v["verdict"] == "FAIL" and [(d["check"], d["arm"], d["what"]) for d in v["differences"]]
          == [("C3 cross", "NG", "top-20")], "an arm that differs from N0 everywhere FAILs C3 only")

    def cross_o(recs):
        for rq in recs["O"]["requests"]:
            if rq["prompt"] == "T":
                rq["logprobs"] = list(rq["logprobs"])
                rq["logprobs"][0] = "11111111"
    v = run(cross_o)
    check(v["verdict"] == "FAIL" and any(d["check"] == "C3 cross" and d["arm"] == "O" and d["prompt"] == "T"
                                         for d in v["differences"]), "the release against N0 is compared")

    def batch(recs):
        find(recs, "NRG", "bi-mixed", 4, "T")["ids"] = [0] * MAX_TOKENS
    v = run(batch)
    check(v["verdict"] == "FAIL" and any(d["check"] == "C2 batch" and d["arm"] == "NRG" for d in v["differences"]),
          "T in one forward with F differing from T alone FAILs C2")

    def rows(recs):
        find(recs, "NR", "main", 3, "P1")["first_step"] = {"mode": "e", "rows": 1120, "keys": [1], "failed": None}
    v = run(rows)
    check(v["verdict"] == "NO_RESULT" and any("main round 3 rank 1" in p for p in v["problems"]),
          "a main prompt not in one forward of SHAPE rows is NO_RESULT")

    def rows_and_diff(recs):
        rq = find(recs, "NR", "main", 3, "P1")
        rq["first_step"] = {"mode": "e", "rows": 1120, "keys": [rq["key"]], "failed": None}
        rq["ids"] = [1] * MAX_TOKENS
    v = run(rows_and_diff)
    check(v["verdict"] == "NO_RESULT" and not v["differences"], "a request that misses its rows is not compared")

    def shared(recs):
        rq = find(recs, "N0", "main", 5, "P4")
        rq["first_step"] = dict(rq["first_step"], keys=[rq["key"], 999])
    check(run(shared)["verdict"] == "NO_RESULT", "a main prompt sharing its step on its rank is NO_RESULT")

    def decode_step(recs):
        rq = find(recs, "NG", "bi-alone", 2, "T")
        rq["first_step"] = dict(rq["first_step"], mode="d")
    check(run(decode_step)["verdict"] == "NO_RESULT", "T alone not in an extend step is NO_RESULT")

    def mixed_split(recs):
        for rnd in (1, 2, 3, 4):
            f = find(recs, "NR", "bi-mixed", rnd, "F")
            f["first_epoch"] += 1
    v = run(mixed_split)
    check(v["verdict"] == "NO_RESULT" and any("2 valid mixed attempts" in p for p in v["problems"])
          and sum(1 for a in v["mixed_attempts"]["NR"] if a["valid"]) == 2, "fewer than 3 valid mixed attempts: NO_RESULT")

    def mixed_three(recs):
        for rnd in (1, 2, 3):
            find(recs, "NR", "bi-mixed", rnd, "F")["first_epoch"] += 1
        find(recs, "NR", "bi-mixed", 1, "T")["ids"] = [5] * MAX_TOKENS
    v = run(mixed_three)
    check(v["verdict"] == "PASS" and v["compared"]["NR"]["bi-mixed"] == 3, "an invalid attempt is listed, not compared")

    def no_line(recs):
        del recs["NRG"]["switches"]["6"]["HY4_STATIC_SPARSE_DECODE"]
    check(run(no_line)["verdict"] == "NO_RESULT", "a candidate rank without its switch line is NO_RESULT")

    def wrong_on(recs):
        recs["NR"]["switches"]["0"]["HY4_STATIC_SPARSE_DECODE"] = "0"
    check(run(wrong_on)["verdict"] == "NO_RESULT", "a switch line that says off on its arm is NO_RESULT")

    def release_line(recs):
        recs["O"]["switches"]["2"] = {"HY4_SHARE_QKV_GATE_QUANT": "0"}
    check(run(release_line)["verdict"] == "NO_RESULT", "the release arm with a switch line is NO_RESULT")

    def missing(recs):
        recs["NG"] = None
    check(run(missing)["verdict"] == "NO_RESULT", "a missing arm is NO_RESULT")

    def http(recs):
        rq = find(recs, "O", "main", 21, "P0")
        rq["status"], rq["http_error"] = 503, "busy"
    check(run(http)["verdict"] == "NO_RESULT", "a failed request is NO_RESULT")

    def short(recs):
        rq = find(recs, "N0", "main", 2, "P3")
        rq["ids"] = rq["ids"][:-1]
    check(run(short)["verdict"] == "NO_RESULT", "a request short of its tokens is NO_RESULT")

    def dropped(recs):
        recs["NR"]["requests"] = [x for x in recs["NR"]["requests"] if not (x["kind"] == "main" and x["round"] == 21)]
    check(run(dropped)["verdict"] == "NO_RESULT", "fewer rounds than planned is NO_RESULT")

    def record_problem(recs):
        recs["NG"]["problems"] = ["rank 3: 1 lives after the last tied request"]
    check(run(record_problem)["verdict"] == "NO_RESULT", "a record problem is NO_RESULT")

    def wrong_shape(recs):
        recs["O"]["shape"] = 4096
    check(run(wrong_shape)["verdict"] == "NO_RESULT", "a record of another shape is NO_RESULT")

    def diff_and_incomplete(recs):
        recs["NG"] = None
        find(recs, "NR", "main", 2, "P6")["logprobs"][0] = "abcdabcd"
    check(run(diff_and_incomplete)["verdict"] == "FAIL", "a difference FAILs even with an incomplete arm")

    with tempfile.TemporaryDirectory() as d:
        recs = synthetic()
        for arm, rec in recs.items():
            (Path(d) / arm).mkdir()
            (Path(d) / arm / "record.json").write_text(json.dumps(rec))
        v = judge(d, 2240, False)
        check(v["verdict"] == "PASS" and (Path(d) / "r10e8-verdict.json").exists(), "files through judge() PASS")
        (Path(d) / "NRG" / "record.json").write_text("{")
        check(judge(d, 2240, False)["verdict"] == "NO_RESULT", "an unreadable record is NO_RESULT")
    check(exit_code("PASS") == 0 and exit_code("MOCK_FAIL") == 1 and exit_code("NO_RESULT") == 3, "exit codes")

    # ---- the ihc profile ----
    v = run(profile="ihc")
    check(v["verdict"] == "PASS" and v["changed"]["NI"]["compared"] == 9 and v["changed"]["NI"]["differ"] == 9
          and not v["differences"] and set(v["compared"]) == {"O", "N0", "NI"}, "ihc: NI differing from N0 PASS")
    check(run(shape=4096, profile="ihc", rehearsal=True)["verdict"] == "MOCK_PASS", "ihc: 4096 rehearsal MOCK_PASS")

    def ni_same(recs):
        for rq in recs["NI"]["requests"]:
            rq["logprobs"] = next(x for x in recs["N0"]["requests"] if x["kind"] == rq["kind"]
                                  and x["round"] == rq["round"] and x["prompt"] == rq["prompt"])["logprobs"]
    v = run(ni_same, profile="ihc")
    check(v["verdict"] == "NO_RESULT" and any("changed nothing" in p for p in v["problems"]),
          "ihc: NI equal to N0 everywhere is NO_RESULT")

    def ni_partly(recs):
        for rq in recs["NI"]["requests"]:
            if rq["prompt"] != "P4":
                rq["logprobs"] = next(x for x in recs["N0"]["requests"] if x["kind"] == rq["kind"]
                                      and x["round"] == rq["round"] and x["prompt"] == rq["prompt"])["logprobs"]
    v = run(ni_partly, profile="ihc")
    check(v["verdict"] == "PASS" and v["changed"]["NI"]["differ"] == 1, "ihc: NI differing in one output PASS")

    def ni_repeat(recs):
        find(recs, "NI", "main", 12, "P1")["logprobs"][5] = "deadbeef"
    v = run(ni_repeat, profile="ihc")
    check(v["verdict"] == "FAIL" and [d["check"] for d in v["differences"]] == ["C1 repeat"], "ihc: an NI repeat FAILs C1")

    def ni_batch(recs):
        find(recs, "NI", "bi-mixed", 2, "T")["logprobs"][7] = "deadbeef"
    v = run(ni_batch, profile="ihc")
    check(v["verdict"] == "FAIL" and [d["check"] for d in v["differences"]] == ["C2 batch"], "ihc: an NI batch FAILs C2")

    def o_off(recs):
        find(recs, "O", "main", 1, "P6")["ids"] = [3] * MAX_TOKENS
    v = run(o_off, profile="ihc")
    check(v["verdict"] == "FAIL" and any(d["check"] == "C3 cross" and d["arm"] == "O" for d in v["differences"]),
          "ihc: the release against N0 stays exact (C3)")

    def ni_line(recs):
        recs["NI"]["switches"]["3"]["HY4_IHC_HPC"] = "0"
    check(run(ni_line, profile="ihc")["verdict"] == "NO_RESULT", "ihc: NI's HY4_IHC_HPC saying off is NO_RESULT")

    def n0_line(recs):
        del recs["N0"]["switches"]["5"]["HY4_IHC_HPC"]
    check(run(n0_line, profile="ihc")["verdict"] == "NO_RESULT", "ihc: N0 without its HY4_IHC_HPC line is NO_RESULT")

    def ni_missing(recs):
        recs["NI"] = None
    check(run(ni_missing, profile="ihc")["verdict"] == "NO_RESULT", "ihc: a missing NI is NO_RESULT")
    with tempfile.TemporaryDirectory() as d:
        for arm, rec in synthetic(2240, "ihc").items():
            (Path(d) / arm).mkdir()
            (Path(d) / arm / "record.json").write_text(json.dumps(rec))
        v = judge(d, 2240, False, "ihc")
        check(v["verdict"] == "PASS" and json.loads((Path(d) / "r10e8-verdict.json").read_text())["profile"] == "ihc",
              "ihc: files through judge() PASS")
    bad = [n for ok, n in results if not ok]
    print(f"R10E8_GATE_SELFTEST {'PASS' if not bad else 'FAIL'} {len(results) - len(bad)}/{len(results)} {bad}")
    return 0 if not bad else 1


def main():
    if sys.argv[1:] == ["--selftest"]:
        return selftest()
    rest = sys.argv[3:]
    profile = rest[rest.index("--profile") + 1] if "--profile" in rest[:-1] else "decode"
    if len(sys.argv) < 3 or profile not in PROFILES:
        print("usage: r10e8_gate.py OUT SHAPE [--rehearsal] [--profile decode|ihc] | --selftest", file=sys.stderr)
        return 2
    v = judge(sys.argv[1], int(sys.argv[2]), "--rehearsal" in rest, profile)
    return exit_code(v["verdict"])


if __name__ == "__main__":
    sys.exit(main())
