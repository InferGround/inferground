"""Criteria of Hy4's single-GPU decode GEMM measurement (scripts/hy4/dense5.sh), fixed before any data.

Question: do the verify step's weight-streaming GEMMs, timed without a trace, read their weights slower than the same
B200 reads a decode GEMM's weights elsewhere (DeepSeek-V4-Pro's decode GEMMs, cold L2, one CUDA graph: 4.6 to 4.9
TB/s)? The earlier figures (dense FP8 6.35 ms a full verify step, 3.1 TB/s; the BF16 GEMMs 7.14 ms) came from an nsys
trace, which overstates short kernels. Only the configurations the release serves are timed (DeepGEMM 0.2.2's own
heuristic, the release's AOT cache); this job decides whether a second job (other configurations) is worth running.

Cases (dense5_bench.py), each at M in {6, 48, 192} (one, eight and 32 decoding requests of 1 + 5 rows):
  dense FP8 (fp8_fp4_gemm_nt, UE8M0 scales packed, PDL on as the engine sets it), with their counts in a full verify
  step: qkv_a 2624x6144 (78), query_b 16384x2048 (78), attn_gate 16384x6144 (78), attn_out 6144x16384 (78),
  index_query 4096x2048 (21), dense_gate and dense_up 18432x6144 (1 each), dense_down 6144x18432 (1);
  reported only: each dense FP8 case's q_ variant (the engine's quantize-then-GEMM entry from a BF16 activation;
  quant_us = its time - the GEMM's), and the draft model's FP8 shapes (DRAFT: draft_wide 6144x12288 and draft_square
  6144x6144, the shared correction's gate / up and down), timed in a step of their own (OUT/draft/dense5.json, its own
  refused-compile log: the manifest does not list them, so a miss there is reported, never judged);
  kv_b BF16, the absorbed bmm (einsum "bhr,hdr->bhd" on the engine's layouts, deterministic): kvb_query (64 heads,
  d 512, r 192; 78) and kvb_value (64 heads, d 256, r 512; 78);
  shared expert BF16 (bf16_gemm_nt, BF16 out, deterministic): shared_gate_up 4096x6144 (77), shared_down 6144x2048 (77).
Timing (per case), no trace: a burst of R launches, each on the next of R copies of the weights (R x weight bytes >=
2 GiB, so every launch reads its weights from HBM), between two CUDA events behind a spin kernel that keeps the stream
busy while the host enqueues the burst (the host's launch overhead is outside the interval; a sample whose enqueue
outlasts the spin counts in host_late); the time of a call is the interval / R; WARMUP bursts, then REPS samples, the
cases interleaved in a shuffled order each round; the case's time is the median. This is how a CUDA graph replays the
same launches, without depending on capture. Reported, never judged: one launch behind a spin kernel (spin_us), the
same burst captured in a CUDA graph and replayed (graph_us), the samples' spread.
Bytes: read = weights + weight scales + activations + activation scales (what the kernel must read once); written =
the output. Bandwidth = read bytes / time.
Validity (a miss makes the job NO_RESULT):
  V1 every counted case present at every M, with a positive time, REPS samples, no host_late sample, no error;
  V2 bitwise: at M 6 and 48 the output equals the first M rows of the M 192 output (the rows do not depend on M), and
     the graph's output equals the eager call's (the last copy), no NaN;
  V3 no compile was refused (the AOT cache served every configuration).
Judgement (full verify step, M = 192):
  dense:  t_dense = sum(count * time); saving_dense = sum(count * max(0, time - read / 4.9 TB/s));
          DENSE_STOP when saving_dense < 1.5 ms, else DENSE_NEXT (the second job: other configurations).
  kv_b:   rate_ref = the shared experts' read bytes / time (the two shapes, counts as weights);
          saving_kvb = sum over the two paths of count * max(0, time - read / rate_ref);
          KVB_STOP when saving_kvb < 1.0 ms, else KVB_NEXT.
Reported, never judged: per case the read bandwidth at each M; t_dense and t_bf16 (kv_b + shared) against the trace's
6.35 and 7.14 ms; saving_kvb against 4.9 TB/s; the per-step sums at M 6 and 48; quant_dense (per q_ case and M: time,
quant_us, rows_equal_full; quant_ms_one_per_call = sum of count * quant_us at M 192, one quantization a call); draft
(per case and M: time, read bandwidth, error).
Under rehearsal (MOCK) the verdict words carry the MOCK_ prefix.

Before the job (the driver refuses to start otherwise): every case's shape is in the AOT cache's manifest (fp8:
shapes.gemm_nk "n:k"; bf16, BF16 out: shapes.bf16o_gemm_nk "n:k"; einsum: shapes.bhr_hdr_bhd "d:r:heads"); the cache
holds every M from 1 to the build's row limit at 148 SMs, so a listed shape is served at M 6, 48 and 192.

Usage: dense5_gate.py --selftest
       dense5_gate.py judge OUT [--rehearsal]          OUT/dense5.json -> OUT/verdict.json
       dense5_gate.py coverage MANIFEST                 the AOT manifest covers every case
Exit: 0 judged (coverage: covered), 3 NO_RESULT, 1 coverage: a shape is missing, 2 usage.
English-only code (gate: scripts/check-code-english.sh).
"""
import json
import sys
import tempfile
from pathlib import Path

MS = (6, 48, 192)
FULL_M = 192
REF_TBPS = 4.9
DENSE_SAVE_MIN_MS = 1.5
KVB_SAVE_MIN_MS = 1.0
TRACE_DENSE_MS = 6.35
TRACE_BF16_MS = 7.14
SCHEMA = "hy4-dense5/1"
# name: (kind, n, k, count in a full verify step); kv_b: (kind, heads, d, r, count)
CASES = {
    "qkv_a": ("fp8", 2624, 6144, 78),
    "query_b": ("fp8", 16384, 2048, 78),
    "attn_gate": ("fp8", 16384, 6144, 78),
    "attn_out": ("fp8", 6144, 16384, 78),
    "index_query": ("fp8", 4096, 2048, 21),
    "dense_gate": ("fp8", 18432, 6144, 1),
    "dense_up": ("fp8", 18432, 6144, 1),
    "dense_down": ("fp8", 6144, 18432, 1),
    "kvb_query": ("einsum", 64, 512, 192, 78),
    "kvb_value": ("einsum", 64, 256, 512, 78),
    "shared_gate_up": ("bf16", 4096, 6144, 77),
    "shared_down": ("bf16", 6144, 2048, 77),
}
DRAFT = {
    "draft_wide": ("fp8", 6144, 12288, 0),
    "draft_square": ("fp8", 6144, 6144, 0),
}
SPECS = {**CASES, **DRAFT}
DENSE = [n for n, c in CASES.items() if c[0] == "fp8"]
KVB = ["kvb_query", "kvb_value"]
SHARED = ["shared_gate_up", "shared_down"]


def count_of(name):
    return SPECS[name][-1]


def bytes_of(name, m):
    """(read, written) bytes of one call at M = m."""
    c = SPECS[name]
    if c[0] == "fp8":
        n, k = c[1], c[2]
        return n * k + n * (k // 512) * 4 + m * k + m * (k // 512) * 4, m * n * 2
    if c[0] == "bf16":
        n, k = c[1], c[2]
        return n * k * 2 + m * k * 2, m * n * 2
    h, d, r = c[1], c[2], c[3]
    return h * d * r * 2 + m * h * r * 2, m * h * d * 2


def manifest_key(name):
    """(the manifest's shape list, the entry) of a case."""
    c = CASES[name]
    if c[0] == "fp8":
        return "gemm_nk", f"{c[1]}:{c[2]}"
    if c[0] == "bf16":
        return "bf16o_gemm_nk", f"{c[1]}:{c[2]}"
    return "bhr_hdr_bhd", f"{c[2]}:{c[3]}:{c[1]}"


def coverage(manifest):
    """The cases whose shape the AOT manifest does not list."""
    shapes = manifest.get("shapes") or {}
    return [f"{n} ({manifest_key(n)[0]} {manifest_key(n)[1]})" for n in CASES
            if manifest_key(n)[1] not in (shapes.get(manifest_key(n)[0]) or [])]


def judge(out, rehearsal=False):
    out = Path(out)
    pre = "MOCK_" if rehearsal else ""
    problems = []
    try:
        rec = json.loads((out / "dense5.json").read_text())
    except (OSError, ValueError) as e:
        rec, problems = {}, [f"dense5.json: {e}"]
    if rec and rec.get("schema") != SCHEMA:
        problems.append(f"schema {rec.get('schema')}")
    cases = rec.get("cases") or {}
    reps = rec.get("reps")
    for name in CASES:
        for m in MS:
            c = (cases.get(name) or {}).get(str(m))
            if not c:
                problems.append(f"V1 {name} M={m} missing")
                continue
            if c.get("error"):
                problems.append(f"V1 {name} M={m}: {str(c['error'])[:200]}")
                continue
            if not (isinstance(c.get("us"), (int, float)) and c["us"] > 0) or c.get("samples") != reps:
                problems.append(f"V1 {name} M={m}: time {c.get('us')} samples {c.get('samples')} (reps {reps})")
            if c.get("host_late"):
                problems.append(f"V1 {name} M={m}: {c['host_late']} samples whose enqueue outlasted the spin")
            if c.get("nan"):
                problems.append(f"V2 {name} M={m}: NaN in the output")
            if m != FULL_M and c.get("rows_equal_full") is not True:
                problems.append(f"V2 {name} M={m}: rows differ from the first rows at M={FULL_M}")
            if m == FULL_M and c.get("graph_equals_eager") is not True:
                problems.append(f"V2 {name} M={m}: the graph's output is not the eager call's")
    if rec.get("compile_refused"):
        problems.append(f"V3 compile refused: {str(rec['compile_refused'])[:200]}")
    res = {"schema": "hy4-dense5-verdict/1", "rehearsal": rehearsal, "problems": problems,
           "criteria": {"ref_tbps": REF_TBPS, "dense_save_min_ms": DENSE_SAVE_MIN_MS, "kvb_save_min_ms": KVB_SAVE_MIN_MS}}
    if problems:
        res["verdict"] = pre + "NO_RESULT"
        (out / "verdict.json").write_text(json.dumps(res, indent=1, sort_keys=True))
        print(f"DENSE5_VERDICT {res['verdict']} problems={problems[:4]}")
        return res

    def per_m(name, m):
        c = cases[name][str(m)]
        rd, wr = bytes_of(name, m)
        return {"us": c["us"], "read_bytes": rd, "written_bytes": wr, "read_tbps": round(rd / (c["us"] * 1e-6) / 1e12, 3),
                "spin_us": c.get("spin_us"), "spread": c.get("spread")}
    table = {n: {str(m): per_m(n, m) for m in MS} for n in CASES
             if all("us" in ((cases.get(n) or {}).get(str(m)) or {}) for m in MS)}

    def step(names, m):
        names = [n for n in names if n in table]
        t = sum(count_of(n) * table[n][str(m)]["us"] for n in names) / 1e3
        rd = sum(count_of(n) * table[n][str(m)]["read_bytes"] for n in names)
        return {"ms": round(t, 3), "read_gb": round(rd / 1e9, 3), "read_tbps": round(rd / (t * 1e-3) / 1e12, 3) if t else None}
    sums = {f"M{m}": {"dense": step(DENSE, m), "kv_b": step(KVB, m), "shared": step(SHARED, m)} for m in MS}
    full = str(FULL_M)
    save_dense = sum(count_of(n) * max(0.0, table[n][full]["us"] - table[n][full]["read_bytes"] / (REF_TBPS * 1e12) * 1e6)
                     for n in DENSE if n in table) / 1e3
    rate_ref = sum(count_of(n) * table[n][full]["read_bytes"] for n in SHARED) / \
        (sum(count_of(n) * table[n][full]["us"] for n in SHARED) * 1e-6)
    save_kvb = sum(count_of(n) * max(0.0, table[n][full]["us"] - table[n][full]["read_bytes"] / rate_ref * 1e6)
                   for n in KVB) / 1e3
    save_kvb_ref = sum(count_of(n) * max(0.0, table[n][full]["us"] - table[n][full]["read_bytes"] / (REF_TBPS * 1e12) * 1e6)
                       for n in KVB) / 1e3
    dense_v = "DENSE_STOP" if save_dense < DENSE_SAVE_MIN_MS else "DENSE_NEXT"
    kvb_v = "KVB_STOP" if save_kvb < KVB_SAVE_MIN_MS else "KVB_NEXT"
    t_bf16 = sums[f"M{FULL_M}"]["kv_b"]["ms"] + sums[f"M{FULL_M}"]["shared"]["ms"]
    res.update(verdict=f"{pre}{dense_v} {pre}{kvb_v}", dense=pre + dense_v, kv_b=pre + kvb_v, cases=table, sums=sums,
               full_step={"saving_dense_ms": round(save_dense, 3), "rate_ref_tbps": round(rate_ref / 1e12, 3),
                          "saving_kvb_ms": round(save_kvb, 3), "saving_kvb_at_ref_ms": round(save_kvb_ref, 3),
                          "t_dense_ms": sums[f"M{FULL_M}"]["dense"]["ms"], "t_bf16_ms": round(t_bf16, 3),
                          "trace_dense_ms": TRACE_DENSE_MS, "trace_bf16_ms": TRACE_BF16_MS,
                          "trace_over_untraced_dense": round(TRACE_DENSE_MS / sums[f"M{FULL_M}"]["dense"]["ms"], 3),
                          "trace_over_untraced_bf16": round(TRACE_BF16_MS / t_bf16, 3)})
    qd = {}
    for n in DENSE:
        for m in MS:
            q = (cases.get("q_" + n) or {}).get(str(m)) or {}
            g = (cases.get(n) or {}).get(str(m)) or {}
            row = {k: q.get(k) for k in ("us", "host_late", "rows_equal_full", "spread", "error") if k in q}
            if isinstance(q.get("us"), (int, float)) and isinstance(g.get("us"), (int, float)):
                row["quant_us"] = round(q["us"] - g["us"], 3)
            qd.setdefault("q_" + n, {})[str(m)] = row
    res["quant_dense"] = qd
    quant_full = [count_of(n) * qd["q_" + n][full]["quant_us"] for n in DENSE if "quant_us" in qd["q_" + n][full]]
    res["full_step"]["quant_ms_one_per_call"] = round(sum(quant_full) / 1e3, 3) if len(quant_full) == len(DENSE) else None
    res["draft"] = draft_report(out / "draft")
    (out / "verdict.json").write_text(json.dumps(res, indent=1, sort_keys=True))
    fs = res["full_step"]
    print(f"DENSE5_VERDICT {res['verdict']} saving_dense={fs['saving_dense_ms']}ms (t_dense {fs['t_dense_ms']} ms, "
          f"{sums[f'M{FULL_M}']['dense']['read_tbps']} TB/s) saving_kvb={fs['saving_kvb_ms']}ms (ref "
          f"{fs['rate_ref_tbps']} TB/s) t_bf16={fs['t_bf16_ms']}ms")
    return res


def draft_report(d):
    """The draft step's record, reported only: per case and M the time, the read bandwidth or the error."""
    try:
        rec = json.loads((d / "dense5.json").read_text())
    except (OSError, ValueError) as e:
        return {"missing": str(e)[:200]}
    rep = {"compile_refused": rec.get("compile_refused") or []}
    for n in DRAFT:
        for m in MS:
            c = ((rec.get("cases") or {}).get(n) or {}).get(str(m)) or {"error": "missing"}
            row = {"error": c["error"]} if c.get("error") else {"us": c.get("us"), "host_late": c.get("host_late")}
            if isinstance(c.get("us"), (int, float)) and c["us"] > 0:
                row["read_tbps"] = round(bytes_of(n, m)[0] / (c["us"] * 1e-6) / 1e12, 3)
            rep.setdefault(n, {})[str(m)] = row
    return rep


# ---- selftest ------------------------------------------------------------------------------------------------------
def _synthetic(root, tbps, *, bug=None, draft=None):
    """tbps: {name: read TB/s at every M}."""
    root = Path(root)
    root.mkdir(parents=True)
    cases = {}
    for name in CASES:
        cases[name] = {}
        for m in MS:
            rd, _ = bytes_of(name, m)
            us = rd / (tbps.get(name, 4.0) * 1e12) * 1e6
            c = {"us": us, "samples": 15, "rows_equal_full": True if m != FULL_M else None,
                 "graph_equals_eager": True if m == FULL_M else None, "nan": False, "spin_us": us * 1.1, "spread": 0.01}
            if bug == "unequal" and name == "attn_gate" and m == 48:
                c["rows_equal_full"] = False
            if bug == "graph" and name == "kvb_query" and m == FULL_M:
                c["graph_equals_eager"] = False
            if bug == "late" and name == "query_b" and m == 6:
                c["host_late"] = 1
            if bug == "missing" and name == "index_query" and m == 6:
                continue
            if bug == "error" and name == "shared_down" and m == 192:
                c = {"error": "RuntimeError: x"}
            cases[name][str(m)] = c
    for name in DENSE:
        cases["q_" + name] = {str(m): {"us": cases[name][str(m)]["us"] + 2.0, "samples": 15, "host_late": 0,
                                       "rows_equal_full": True} for m in MS if "us" in (cases[name].get(str(m)) or {})}
    rec = {"schema": SCHEMA, "reps": 15, "cases": cases, "compile_refused": ["nvcc x"] if bug == "refused" else []}
    (root / "dense5.json").write_text(json.dumps(rec))
    if draft:
        (root / "draft").mkdir()
        dc = {n: {str(m): ({"error": "RuntimeError: refused"} if draft == "refused" else
                           {"us": bytes_of(n, m)[0] / 4e12 * 1e6, "samples": 15, "host_late": 0}) for m in MS} for n in DRAFT}
        (root / "draft" / "dense5.json").write_text(json.dumps(
            {"schema": SCHEMA, "set": "draft", "reps": 15, "cases": dc,
             "compile_refused": ["nvcc y"] if draft == "refused" else []}))
    return root


def selftest():
    fails = 0

    def expect(name, got, want):
        nonlocal fails
        ok = got == want
        fails += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {name}: {got} (wanted {want})")

    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        # every dense GEMM at 4.85 TB/s: the saving is tiny; kv_b at the shared experts' rate: none
        fast = {**{n: 4.85 for n in DENSE}, "kvb_query": 1.5, "kvb_value": 1.5, "shared_gate_up": 1.5, "shared_down": 1.5}
        r = judge(_synthetic(t / "fast", fast))
        expect("fast", (r["dense"], r["kv_b"]), ("DENSE_STOP", "KVB_STOP"))
        # dense at 3.1 TB/s (the trace's figure): about 19.6 GB at M 192, t 6.4 ms, at 4.9 TB/s 4.1 ms: saving > 1.5
        slow = {**{n: 3.1 for n in DENSE}, "kvb_query": 0.77, "kvb_value": 0.77, "shared_gate_up": 1.5, "shared_down": 1.5}
        r = judge(_synthetic(t / "slow", slow))
        expect("slow", (r["dense"], r["kv_b"]), ("DENSE_NEXT", "KVB_NEXT"))
        fs = r["full_step"]
        expect("slow saving", round(fs["saving_dense_ms"], 2), round(fs["t_dense_ms"] * (1 - 3.1 / 4.9), 2))
        expect("slow kv_b saving", r["full_step"]["saving_kvb_ms"] > 1.0, True)
        expect("trace ratio", round(r["full_step"]["trace_over_untraced_dense"], 2), round(6.35 / r["full_step"]["t_dense_ms"], 2))
        r = judge(_synthetic(t / "mock", fast), rehearsal=True)
        expect("rehearsal", r["verdict"], "MOCK_DENSE_STOP MOCK_KVB_STOP")
        for bug in ("unequal", "graph", "missing", "error", "refused", "late"):
            r = judge(_synthetic(t / f"bug-{bug}", fast, bug=bug))
            expect(f"bug {bug}", r["verdict"], "NO_RESULT")
        # the release cache's shape lists (manifest of the release's kernels, hy4/deepgemm)
        release = {"shapes": {
            "bf16o_gemm_nk": ["160:6144", "4096:2048", "2624:6144", "16384:2048", "16384:6144", "6144:16384", "18432:6144",
                              "6144:18432", "4096:6144", "6144:2048"],
            "bhr_hdr_bhd": ["512:192:64", "256:512:64"],
            "gemm_nk": ["2624:6144", "16384:2048", "6144:16384", "4096:2048", "4096:6144", "6144:2048", "18432:6144",
                        "6144:18432", "16384:6144"]}}
        expect("coverage release", coverage(release), [])
        short = json.loads(json.dumps(release))
        short["shapes"]["gemm_nk"].remove("4096:2048")
        short["shapes"]["bhr_hdr_bhd"].remove("256:512:64")
        expect("coverage missing", coverage(short), ["index_query (gemm_nk 4096:2048)", "kvb_value (bhr_hdr_bhd 256:512:64)"])
        expect("coverage empty", len(coverage({})), len(CASES))
        # reported only: the quantize-then-GEMM overhead and the draft step (present, absent, refused)
        r = judge(_synthetic(t / "draft-ok", fast, draft="ok"))
        expect("quant 2 us a call", r["full_step"]["quant_ms_one_per_call"], round(sum(count_of(n) for n in DENSE) * 2.0 / 1e3, 3))
        expect("draft ok", round(r["draft"]["draft_wide"]["192"]["read_tbps"], 2), 4.0)
        expect("draft ok verdict", r["verdict"], "DENSE_STOP KVB_STOP")
        r = judge(_synthetic(t / "draft-refused", fast, draft="refused"))
        expect("draft refused verdict", (r["verdict"], r["draft"]["compile_refused"]), ("DENSE_STOP KVB_STOP", ["nvcc y"]))
        expect("draft absent", "missing" in judge(_synthetic(t / "draft-none", fast))["draft"], True)
        expect("bytes fp8", bytes_of("qkv_a", 192), (2624 * 6144 + 2624 * 12 * 4 + 192 * 6144 + 192 * 12 * 4, 192 * 2624 * 2))
        expect("bytes einsum", bytes_of("kvb_value", 6), (64 * 256 * 512 * 2 + 6 * 64 * 512 * 2, 6 * 64 * 256 * 2))
    print(f"SELFTEST {'OK' if not fails else 'FAIL'} fails={fails}")
    return 0 if not fails else 1


def main(argv):
    if argv[:1] == ["--selftest"]:
        return selftest()
    rehearsal = "--rehearsal" in argv
    argv = [a for a in argv if a != "--rehearsal"]
    if len(argv) == 2 and argv[0] == "coverage":
        try:
            missing = coverage(json.loads(Path(argv[1]).read_text()))
        except (OSError, ValueError) as e:
            missing = [f"manifest: {e}"]
        print(f"DENSE5_COVERAGE {'OK' if not missing else 'MISSING ' + ', '.join(missing)}")
        return 1 if missing else 0
    if len(argv) == 2 and argv[0] == "judge":
        v = judge(argv[1], rehearsal)["verdict"]
        return 3 if v.endswith("NO_RESULT") else 0
    print(__doc__.split("Usage:")[1].split("Exit")[0], file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
