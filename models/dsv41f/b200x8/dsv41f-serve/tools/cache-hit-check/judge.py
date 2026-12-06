#!/usr/bin/env python3
"""Judge the V4.1F cache-hit GPU check (engine closed loop with forced producer cuts and snapshot replay).

A prefix hit at H must be the same computation as a chunked prefill cut at H.
The DSV41F bench (ig-cli-v41f generation-sequence-probe) runs every
configuration as one cycle of a single process, selected per cycle by two
lists of equal length (element 0 is the warmup, the baseline):

  DS41F_OSS_SPLIT_AT=0,128,1152,4224,7936,7936,7936        (0: no extra cut)
  DS41F_OSS_SNAPSHOT_REPLAY=0,0,0,0,0,1,noring
    1       request B copies A's [0, H) KV pages and the producer-layer ring
            snapshot, then prefills only [H, L)
    noring  the same with the ring zeroed (negative control)

Each rank writes raw/rank{0..7}/run/probe.json (the bench format: warmup and
cycles[c].requests[i] with index and generated_token_ids). The experiment adds
per cycle: oss_split_at (only on cycles that cut), oss_dispatch_split_seen
(producer dispatches actually cut at H), oss_replay {split_at, mode,
pages_copied, ring_rows_copied, a_index, b_index} (replay cycles only), and
requests[i].oss_role "A"/"B". The run's result.json carries binary_sha256.

Gates:
  (1) every split cycle equals the warmup, history by history, paired by
      (rank, index), and the cut is evidenced (oss_split_at == H and
      oss_dispatch_split_seen > 0); together the split cycles cover SPLITS;
  (2) in the replay cycle every (A, B) pair is identical, ring copied;
  (3) negative control: in the noring cycle the ring was not copied and at
      most NORING_MAX_EQUAL_FRACTION of the pairs are identical. If (3) does
      not separate, the gate has no power and the verdict is FAIL.

Usage:
  judge.py --run DIR --split-at LIST --replay LIST \\
           --binary-sha256 HEX --snapshot-sha256 HEX --run-snapshot-sha256 HEX --out RESULT.json
  judge.py --selftest          (CPU: stub runs in the bench format, every verdict path)
LIST is the value given to the engine (e.g. "0,128,1152,4224,7936,7936,7936").
--run-snapshot-sha256 is the snapshot the payload actually ran (recorded at launch).
Exit status: 0 PASS, 1 FAIL, 2 the inputs do not match the expected binary/snapshot or lists.
"""
import argparse
import json
from pathlib import Path
import sys
import tempfile

RANKS = 8
SPLITS = (128, 1152, 4224, 7936)
# A negative control discriminates when its divergent pairs are significantly
# more frequent than in the pooled replay cycles (one-sided Fisher exact test).
# A zeroed or stale ring only perturbs the 134-row window after H, so most
# greedy histories still agree; a fixed "at most 10% identical" bar assumed
# the opposite and was replaced (measured: 6/8 and 7/8 identical with 8
# pairs per cycle).
CONTROL_MAX_P = 1e-3
CONTROL_MODES = ("noring", "stale")
MAX_DIFFS = 8


def probes(run):
    out = []
    for rank in range(RANKS):
        path = Path(run) / "raw" / f"rank{rank}" / "run" / "probe.json"
        if not path.is_file():
            raise FileNotFoundError(f"{path} missing")
        out.append(json.loads(path.read_text()))
    return out


def cycle_list(probe):
    """Cycle 0 is the warmup (the baseline), then the measured cycles."""
    return [probe["warmup"]] + list(probe.get("cycles", []))


def first_difference(a, b):
    for pos, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return pos, x, y
    if len(a) != len(b):
        return min(len(a), len(b)), None, None
    return None


def parse_lists(split_at, replay):
    splits = [int(v) for v in split_at.split(",")]
    modes = replay.split(",")
    if len(splits) != len(modes):
        raise ValueError("the split and replay lists differ in length")
    for h, m in zip(splits, modes):
        if m not in ("0", "1", "full") + CONTROL_MODES:
            raise ValueError(f"replay mode {m!r}")
        if m != "0" and h == 0:
            raise ValueError("a replay cycle needs a split point")
        if h and (h % 128 or h > 7936):
            raise ValueError(f"split point {h}")
    if splits[0] != 0 or modes[0] != "0":
        raise ValueError("cycle 0 (the warmup) must be the baseline")
    return list(zip(splits, modes))


def check_markers(rank, c, cycle, h, mode, problems):
    marks = cycle.get("oss_split_at")
    seen = cycle.get("oss_dispatch_split_seen", 0)
    replay = cycle.get("oss_replay")
    where = f"rank {rank} cycle {c}"
    if h == 0:
        if marks or seen or replay:
            problems.append(f"{where}: the baseline carries experiment markers")
        return
    if marks != h:
        problems.append(f"{where}: oss_split_at {marks!r}, expected {h}")
    if not seen or seen <= 0:
        problems.append(f"{where}: no producer dispatch was cut at {h} (oss_dispatch_split_seen {seen!r})")
    if mode == "0" and replay:
        problems.append(f"{where}: a split-only cycle carries oss_replay")
    if mode != "0":
        if not replay or replay.get("mode") != mode:
            problems.append(f"{where}: oss_replay {replay!r}, expected mode {mode!r}")
        elif replay.get("split_at") != h:
            problems.append(f"{where}: oss_replay split_at {replay.get('split_at')!r}, expected {h}")


def judge_split(all_probes, c, h):
    diffs, equal, total, missing = [], 0, 0, []
    for rank, probe in enumerate(all_probes):
        cycles = cycle_list(probe)
        base = {r["index"]: r["generated_token_ids"] for r in cycles[0]["requests"]}
        # A is an ordinary request of the batch prefilled with the cut at H, so
        # it is a split run too; B carries A's prompt and has no baseline twin.
        other = {r["index"]: r["generated_token_ids"] for r in cycles[c]["requests"] if r.get("oss_role") != "B"}
        for index in sorted(other):
            if index not in base:
                missing.append(dict(rank=rank, index=index))
                continue
            total += 1
            d = first_difference(base[index], other[index])
            if d is None:
                equal += 1
            elif len(diffs) < MAX_DIFFS:
                diffs.append(dict(rank=rank, index=index, position=d[0], base=d[1], split=d[2]))
    return dict(cycle=c, split_at=h, histories=total, equal=equal, missing=missing[:MAX_DIFFS],
                first_differences=diffs, passed=total > 0 and equal == total and not missing)


def judge_replay(all_probes, c, mode, problems):
    """Every (A, B) pair of one cycle on every rank: oss_replay.pairs when the
    bench ran several pairs (DS41F_OSS_REPLAY_PAIRS), else the top-level one."""
    pairs, equal, diffs = 0, 0, []
    for rank, probe in enumerate(all_probes):
        cycle = cycle_list(probe)[c]
        info = cycle.get("oss_replay") or {}
        by_index = {r["index"]: r for r in cycle["requests"]}
        for pair in info.get("pairs") or [info]:
            a, b = by_index.get(pair.get("a_index")), by_index.get(pair.get("b_index"))
            if a is None or b is None or a.get("oss_role") != "A" or b.get("oss_role") != "B":
                problems.append(f"rank {rank} cycle {c}: a_index/b_index do not name the A and B requests")
                continue
            pairs += 1
            d = first_difference(a["generated_token_ids"], b["generated_token_ids"])
            if d is None:
                equal += 1
            elif len(diffs) < MAX_DIFFS:
                diffs.append(dict(rank=rank, a_index=pair.get("a_index"), position=d[0], a=d[1], b=d[2]))
        if not info.get("pages_copied"):
            problems.append(f"rank {rank} cycle {c}: no KV page copied")
        if mode == "1" and not info.get("ring_rows_copied"):
            problems.append(f"rank {rank} cycle {c}: replay copied no ring rows")
        if mode in CONTROL_MODES and info.get("ring_rows_copied"):
            problems.append(f"rank {rank} cycle {c}: the negative control copied ring rows")
    return dict(cycle=c, pairs=pairs, equal=equal, first_differences=diffs)


def fisher_greater(d_control, n_control, d_replay, n_replay):
    """One-sided Fisher exact p: the control diverges more often than the replay."""
    from math import comb
    total, k = n_control + n_replay, d_control + d_replay
    denom = comb(total, k)
    return sum(comb(n_control, x) * comb(n_replay, k - x) for x in range(d_control, min(k, n_control) + 1)) / denom


def judge(run, split_at, replay, binary_sha256, snapshot_sha256, run_snapshot_sha256, statistical=False):
    keys = dict(binary_sha256=binary_sha256, snapshot_sha256=snapshot_sha256)
    result_path = Path(run) / "result.json"
    got_sha = json.loads(result_path.read_text()).get("binary_sha256") if result_path.is_file() else None
    mismatch = {}
    if got_sha != binary_sha256:
        mismatch["binary_sha256"] = got_sha
    if run_snapshot_sha256 != snapshot_sha256:
        mismatch["snapshot_sha256"] = run_snapshot_sha256
    try:
        plan = parse_lists(split_at, replay)
    except ValueError as error:
        mismatch["lists"] = str(error)
        plan = []
    all_probes = probes(run) if not mismatch else []
    for rank, probe in enumerate(all_probes):
        if len(cycle_list(probe)) != len(plan):
            mismatch[f"rank{rank}_cycles"] = f"{len(cycle_list(probe))} cycles, the lists name {len(plan)}"
    if mismatch:
        return dict(verdict="INPUT_MISMATCH", keys=keys, mismatch=mismatch), 2
    problems = []
    for rank, probe in enumerate(all_probes):
        for c, ((h, mode), cycle) in enumerate(zip(plan, cycle_list(probe))):
            check_markers(rank, c, cycle, h, mode, problems)
    # Every cut cycle is also a split run for all its requests but B (A and
    # B are judged again by the replay gate).
    split = [judge_split(all_probes, c, h) for c, (h, mode) in enumerate(plan) if h]
    covered = sorted({s["split_at"] for s in split})
    replay_cycles = [c for c, (_, m) in enumerate(plan) if m == "1"]
    noring_cycles = [c for c, (_, m) in enumerate(plan) if m in CONTROL_MODES]
    full_cycles = [c for c, (_, m) in enumerate(plan) if m == "full"]
    result = dict(keys=keys, plan=[dict(cycle=c, split_at=h, replay=m) for c, (h, m) in enumerate(plan)],
                  split=split, split_points_covered=covered, problems=problems)
    if statistical:
        # Non-deterministic backend: chunking changes the split-K reduction
        # order, so only the agreement is reported (no bitwise gate).
        for s in split:
            s["equal_fraction"] = round(s["equal"] / s["histories"], 4) if s["histories"] else None
        result["replay_report"] = [judge_replay(all_probes, c, plan[c][1], []) for c in replay_cycles + noring_cycles + full_cycles]
        result["verdict"] = "STATISTICAL_REPORT"
        return result, 0
    ok = set(SPLITS) <= set(covered) and all(s["passed"] for s in split)
    split_only = not replay_cycles and not noring_cycles and not full_cycles
    if split_only:
        result["replay"] = result["noring"] = "not run (split-only lists)"
    elif not replay_cycles or not noring_cycles:
        result["plan_error"] = "the lists need at least one replay and one control (noring/stale) cycle"
        ok = False
    else:
        replays = []
        for c in replay_cycles:
            rp = judge_replay(all_probes, c, "1", problems)
            rp["split_at"] = plan[c][0]
            rp["passed"] = rp["pairs"] >= RANKS and rp["equal"] == rp["pairs"]
            replays.append(rp)
        pooled_pairs = sum(r["pairs"] for r in replays)
        pooled_divergent = pooled_pairs - sum(r["equal"] for r in replays)
        norings = []
        for c in noring_cycles:
            nr = judge_replay(all_probes, c, plan[c][1], problems)
            nr.update(split_at=plan[c][0], mode=plan[c][1])
            nr["equal_fraction"] = round(nr["equal"] / nr["pairs"], 4) if nr["pairs"] else None
            divergent = nr["pairs"] - nr["equal"]
            nr["fisher_p"] = fisher_greater(divergent, nr["pairs"], pooled_divergent, pooled_pairs) if nr["pairs"] else 1.0
            nr["discriminates"] = nr["pairs"] >= RANKS and nr["fisher_p"] < CONTROL_MAX_P
            nr["verdict"] = "FAIL_AS_EXPECTED" if nr["discriminates"] else "NO_DISCRIMINATION"
            norings.append(nr)
        # The replay gate's own power: with every one of n pairs identical, the
        # per-pair divergence rate of a broken restore is below 3/n (95%).
        result["replay_divergence_upper_95"] = round(3 / pooled_pairs, 4) if pooled_pairs else None
        # Diagnostic cycles (more state copied than the snapshot): reported, not gated.
        result["full"] = [dict(judge_replay(all_probes, c, "full", []), split_at=plan[c][0]) for c in full_cycles]
        result.update(replay=replays, noring=norings)
        # At least one control must separate; a control without power is reported.
        ok &= all(r["passed"] for r in replays) and any(n["discriminates"] for n in norings)
    ok &= not problems
    kind = "SPLIT" if split_only else "CACHE_HIT"
    result["verdict"] = f"PASS_{kind}_EQUIVALENCE" if ok else f"FAIL_{kind}_EQUIVALENCE"
    return result, 0 if ok else 1


# ---- self-test (CPU): stub runs in the bench format ----

OFFICIAL_SPLITS = "0,128,1152,4224,7936,7936,7936"
OFFICIAL_REPLAY = "0,0,0,0,0,1,noring"


def stub_run(root, name, *, splits=OFFICIAL_SPLITS, replay=OFFICIAL_REPLAY, perturb=(), drop=(),
             override=None, sha="b" * 64, tokens=64, pairs=1):
    """One stub run. Every cycle has requests 0 and 1 (the same prompts in
    every cycle, hence the same histories); replay cycles add A (2) and B (3)
    with B = A. perturb: (rank, cycle, index, position) changes one token.
    drop: (rank, cycle, key) removes a marker. override: (rank, cycle, key,
    value) sets one."""
    plan = parse_lists(splits, replay)
    run = Path(root) / name
    for rank in range(RANKS):
        cycles = []
        for c, (h, mode) in enumerate(plan):
            reqs = []
            for i in range(2 + 2 * pairs):
                # Pair j: A at 2 + 2j, B at 3 + 2j with A's prompt (same seed).
                # Outside replay cycles both are ordinary requests with their
                # own prompts, as in the bench (B's prompt is A's only there).
                seed = i if i < 2 else 100 + (i - 2) // 2
                if mode == "0" and i >= 2 and i % 2 == 1:
                    seed = 1000 + i
                ids = [(rank * 7919 + seed * 104729 + t * 31) % 129280 for t in range(tokens)]
                r = dict(index=i, generated_token_ids=ids, submitted_ns=0, token_ready_ns=list(range(tokens)))
                if i >= 2 and mode != "0":
                    r["oss_role"] = "A" if i % 2 == 0 else "B"
                reqs.append(r)
            cycle = dict(requests=reqs)
            if h:
                cycle.update(oss_split_at=h, oss_dispatch_split_seen=1)
            if mode != "0":
                cycle["oss_replay"] = dict(split_at=h, mode=mode, pages_copied=h // 128 * 12,
                                           ring_rows_copied=2680 if mode == "1" else 0, a_index=2, b_index=3)
                if pairs > 1:
                    cycle["oss_replay"]["pairs"] = [dict(a_index=2 + 2 * j, b_index=3 + 2 * j) for j in range(pairs)]
            cycles.append(cycle)
        for (pr, pc, pi, pos) in perturb:
            if pr == rank:
                ids = cycles[pc]["requests"][pi]["generated_token_ids"]
                ids[pos] = (ids[pos] + 1) % 129280
        for (dr, dc, key) in drop:
            if dr == rank:
                cycles[dc].pop(key, None)
        if override and override[0] == rank:
            cycles[override[1]][override[2]] = override[3]
        probe = dict(rank=rank, warmup=cycles[0], cycles=[dict(cycle=i, **c) for i, c in enumerate(cycles[1:])])
        path = run / "raw" / f"rank{rank}" / "run"
        path.mkdir(parents=True)
        (path / "probe.json").write_text(json.dumps(probe))
    (run / "result.json").write_text(json.dumps(dict(binary_sha256=sha)))
    return str(run)


def selftest():
    sha, snap = "b" * 64, "s" * 64
    noring_diverges = tuple((r, 6, 3, 5) for r in range(RANKS))
    cases = []
    with tempfile.TemporaryDirectory() as tmp:
        def check(name, run, want, code_want, extra=None, splits=OFFICIAL_SPLITS, replay=OFFICIAL_REPLAY, snap_run=snap):
            result, code = judge(run, splits, replay, sha, snap, snap_run)
            ok = result["verdict"] == want and code == code_want and (extra is None or extra(result))
            cases.append(dict(case=name, verdict=result["verdict"], code=code, ok=ok))

        check("all equal, noring diverges", stub_run(tmp, "pass", perturb=noring_diverges),
              "PASS_CACHE_HIT_EQUIVALENCE", 0,
              lambda r: r["noring"][0]["verdict"] == "FAIL_AS_EXPECTED" and r["split_points_covered"] == list(SPLITS))
        check("split 4224 differs at rank 5 position 40",
              stub_run(tmp, "split", perturb=noring_diverges + ((5, 3, 1, 40),)), "FAIL_CACHE_HIT_EQUIVALENCE", 1,
              lambda r: [s for s in r["split"] if s["split_at"] == 4224][0]["first_differences"][0]["position"] == 40
              and [s for s in r["split"] if s["split_at"] == 4224][0]["first_differences"][0]["rank"] == 5
              and [s for s in r["split"] if s["split_at"] == 128][0]["passed"])
        check("replay B differs from A", stub_run(tmp, "replay", perturb=noring_diverges + ((2, 5, 3, 9),)),
              "FAIL_CACHE_HIT_EQUIVALENCE", 1, lambda r: r["replay"][0]["equal"] == RANKS - 1)
        check("negative control identical (no power)", stub_run(tmp, "nopower"), "FAIL_CACHE_HIT_EQUIVALENCE", 1,
              lambda r: r["noring"][0]["verdict"] == "NO_DISCRIMINATION")
        check("cut not evidenced (dispatch_split_seen 0)",
              stub_run(tmp, "unseen", perturb=noring_diverges, override=(4, 2, "oss_dispatch_split_seen", 0)),
              "FAIL_CACHE_HIT_EQUIVALENCE", 1, lambda r: any("no producer dispatch" in p for p in r["problems"]))
        check("split cycle without oss_split_at",
              stub_run(tmp, "unmarked", perturb=noring_diverges, drop=((1, 4, "oss_split_at"),)),
              "FAIL_CACHE_HIT_EQUIVALENCE", 1, lambda r: any("oss_split_at None" in p for p in r["problems"]))
        check("replay copied no ring",
              stub_run(tmp, "noring-copy", perturb=noring_diverges,
                       override=(0, 5, "oss_replay", dict(split_at=7936, mode="1", pages_copied=744, ring_rows_copied=0,
                                                          a_index=2, b_index=3))),
              "FAIL_CACHE_HIT_EQUIVALENCE", 1, lambda r: any("no ring rows" in p for p in r["problems"]))
        check("split points missing 1152", stub_run(tmp, "cover", splits="0,128,4224,7936,7936,7936",
                                                    replay="0,0,0,0,1,noring",
                                                    perturb=tuple((r, 5, 3, 5) for r in range(RANKS))),
              "FAIL_CACHE_HIT_EQUIVALENCE", 1, lambda r: r["split_points_covered"] == [128, 4224, 7936],
              splits="0,128,4224,7936,7936,7936", replay="0,0,0,0,1,noring")
        check("split-only lists with extra points", stub_run(tmp, "splitonly", splits="0,128,1024,1152,4096,4224,7936",
                                                            replay="0,0,0,0,0,0,0"),
              "PASS_SPLIT_EQUIVALENCE", 0, splits="0,128,1024,1152,4096,4224,7936", replay="0,0,0,0,0,0,0")
        check("split-only with a mismatch", stub_run(tmp, "splitonly-bad", splits="0,128,1024,1152,4096,4224,7936",
                                                     replay="0,0,0,0,0,0,0", perturb=((3, 6, 0, 7),)),
              "FAIL_SPLIT_EQUIVALENCE", 1, splits="0,128,1024,1152,4096,4224,7936", replay="0,0,0,0,0,0,0")
        dsv41f_splits, dsv41f_replay = "0,128,1152,4224,7936,7936,128,4224", "0,1,1,1,1,noring,noring,full"
        check("DSV41F list: four replays, two controls, one diagnostic",
              stub_run(tmp, "multi", splits=dsv41f_splits, replay=dsv41f_replay,
                       perturb=tuple((r, c, 3, 5) for r in range(RANKS) for c in (5, 6))),
              "PASS_CACHE_HIT_EQUIVALENCE", 0,
              lambda r: len(r["replay"]) == 4 and len(r["noring"]) == 2 and len(r["full"]) == 1,
              splits=dsv41f_splits, replay=dsv41f_replay)
        # 32 pairs per rank: a control with ~19% divergent pairs (49 of 256) is
        # identical 81% of the time yet clearly separated from 256/256 replays.
        some = tuple((r, 6, 3 + 2 * j, 5) for r in range(RANKS) for j in range(32) if (r * 32 + j) % 5 == 0)
        check("32 pairs, control 80% identical still separates", stub_run(tmp, "pairs32", pairs=32, perturb=some),
              "PASS_CACHE_HIT_EQUIVALENCE", 0,
              lambda r: r["replay"][0]["pairs"] == 256 and 0.75 < r["noring"][0]["equal_fraction"] < 0.85
              and r["noring"][0]["fisher_p"] < 1e-6)
        few = tuple((r, 6, 3, 5) for r in range(2))
        check("8 pairs, 2 divergent (job 083508-1533 shape): no power", stub_run(tmp, "pairs1-weak", perturb=few),
              "FAIL_CACHE_HIT_EQUIVALENCE", 1, lambda r: r["noring"][0]["verdict"] == "NO_DISCRIMINATION")
        check("A requests are split runs (A differs from the baseline at 4224)",
              stub_run(tmp, "a-split", perturb=noring_diverges + ((6, 3, 2, 11),),
                       splits="0,128,1152,4224,7936,7936,7936,4224", replay="0,0,0,1,0,1,noring,0"),
              "FAIL_CACHE_HIT_EQUIVALENCE", 1,
              lambda r: any(s["split_at"] == 4224 and not s["passed"] for s in r["split"]),
              splits="0,128,1152,4224,7936,7936,7936,4224", replay="0,0,0,1,0,1,noring,0")
        check("binary sha mismatch", stub_run(tmp, "sha", sha="c" * 64), "INPUT_MISMATCH", 2)
        check("snapshot sha mismatch", stub_run(tmp, "snap"), "INPUT_MISMATCH", 2, snap_run="t" * 64)
        check("lists longer than the run", stub_run(tmp, "len"), "INPUT_MISMATCH", 2,
              splits=OFFICIAL_SPLITS + ",128", replay=OFFICIAL_REPLAY + ",0")
    for c in cases:
        print(("ok   " if c["ok"] else "FAIL ") + f"{c['case']}: {c['verdict']} (exit {c['code']})")
    print("JUDGE_SELFTEST_" + ("OK" if all(c["ok"] for c in cases) else "FAIL"))
    return 0 if all(c["ok"] for c in cases) else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path)
    ap.add_argument("--split-at", default=OFFICIAL_SPLITS)
    ap.add_argument("--replay", default=OFFICIAL_REPLAY)
    ap.add_argument("--binary-sha256")
    ap.add_argument("--snapshot-sha256")
    ap.add_argument("--run-snapshot-sha256")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--statistical", action="store_true",
                    help="non-deterministic backend: report agreement, no bitwise gate")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if not (args.run and args.binary_sha256 and args.snapshot_sha256 and args.run_snapshot_sha256 and args.out):
        ap.error("--run, --binary-sha256, --snapshot-sha256, --run-snapshot-sha256 and --out are required")
    result, code = judge(args.run, args.split_at, args.replay, args.binary_sha256, args.snapshot_sha256,
                         args.run_snapshot_sha256, args.statistical)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print("RESULT " + json.dumps(dict(verdict=result["verdict"])))
    return code


if __name__ == "__main__":
    sys.exit(main())
