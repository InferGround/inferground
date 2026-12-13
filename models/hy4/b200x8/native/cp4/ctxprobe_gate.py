#!/usr/bin/env python3
"""ctxprobe_gate.py -- the criteria for ctxprobe.py's results, fixed before any data.

Readings are nvidia-smi's, in MiB. A rank's context size is its own process's used memory on its own GPU with every
context created (S1); ctx is the median over the 8 ranks of that phase. The GPU 0 drop is GPU 0's free memory at S1
minus at S2 (only the threads ran in between).

Each phase must first run clean, or the verdict is NO_RESULT: no compute process on any GPU before it starts (S0);
every rank made its own GPU current and created its context (all return codes 0, the current device its rank); every
thread returned with return codes 0; every process exited 0.

  phase 1 shows the contexts when: the threads of ranks 1-7 read 0 as the saved device; at S2 the compute processes on
          GPU 0 are exactly rank 0's and the 7 peers'; and the GPU 0 drop is within [0.8, 1.2] x 7 x ctx.
  phase 2 shows none when:         at S2 the only compute process on GPU 0 is rank 0's, and the GPU 0 drop is at most
          0.2 x ctx.

CONFIRMED (exit 0) when phase 1 shows the contexts and phase 2 shows none. Any other clean outcome is NOT_CONFIRMED
(exit 1), and a phase that did not run clean is NO_RESULT (exit 3); neither confirms the inference.

Usage: ctxprobe_gate.py judge RESULTS.json [--out VERDICT.json] | selftest
English-only code (gate: scripts/check-code-english.sh).
"""
import json
import statistics
import sys

RANKS = 8
LOW, HIGH, NONE = 0.8, 1.2, 0.2


def gpu0_pids(snap):
    return sorted(a["pid"] for a in snap.get("apps", []) if a.get("gpu") == 0)


def clean(phase):
    """The problems that keep a phase from counting, and its ranks' pids (or None)."""
    problems = list(phase.get("problems", []))
    snaps = phase.get("snapshots", {})
    for k in ("S0", "S1", "S2", "S3"):
        s = snaps.get(k)
        if not s or len(s.get("gpus", {})) != RANKS or s.get("rc") != [0, 0]:
            problems.append(f"snapshot {k} missing or incomplete")
    if snaps.get("S0", {}).get("apps"):
        problems.append(f"compute processes before the start: {snaps['S0']['apps']}")
    pids = {}
    for r in range(RANKS):
        info = phase.get("ranks", {}).get(str(r), {})
        ready, done = info.get("ready", {}), info.get("done", {})
        if info.get("exit") != 0:
            problems.append(f"rank {r} exit {info.get('exit')}")
        if "error" in ready or "error" in done:
            problems.append(f"rank {r} error: {ready.get('error') or done.get('error')}")
        if any(ready.get(k) != 0 for k in ("main_set_rc", "main_free_rc", "main_get_rc")) \
                or ready.get("main_device") != r:
            problems.append(f"rank {r} did not make GPU {r} current: {ready}")
        t = done.get("thread", {})
        rcs = [t.get(k) for k in ("get_rc", "restore_rc", "after_get_rc")]
        if phase.get("phase") == 2:
            rcs.append(t.get("pre_set_rc"))
        if not done.get("thread_returned") or any(rc != 0 for rc in rcs) or "error" in t:
            problems.append(f"rank {r} thread: {t}")
        if isinstance(ready.get("pid"), int):
            pids[r] = ready["pid"]
    if len(pids) != RANKS:
        problems.append("not every rank's pid is known")
    return problems, (pids if len(pids) == RANKS else None)


def measure(phase, pids):
    snaps = phase["snapshots"]
    own = {}
    for r, pid in pids.items():
        own[r] = next((a["used"] for a in snaps["S1"]["apps"] if a.get("gpu") == r and a["pid"] == pid), None)
    sizes = [v for v in own.values() if isinstance(v, int)]
    ctx = statistics.median(sizes) if len(sizes) == RANKS else None
    drop0 = snaps["S1"]["gpus"]["0"]["free"] - snaps["S2"]["gpus"]["0"]["free"]
    peers = {pids[r] for r in range(1, RANKS)}
    on0 = gpu0_pids(snaps["S2"])
    peer_used = {r: next((a["used"] for a in snaps["S2"]["apps"] if a.get("gpu") == 0 and a["pid"] == pids[r]), None)
                 for r in range(1, RANKS)}
    drops = {g: snaps["S1"]["gpus"][g]["free"] - snaps["S2"]["gpus"][g]["free"] for g in snaps["S1"]["gpus"]}
    released = snaps["S3"]["gpus"]["0"]["free"] - snaps["S0"]["gpus"]["0"]["free"]
    saved = {r: phase["ranks"][str(r)]["done"]["thread"].get("saved") for r in range(RANKS)}
    return {"ctx_mib": ctx, "own_ctx_mib": own, "gpu0_drop_mib": drop0, "gpu0_pids_s2": on0,
            "peers_on_gpu0": sorted(peers & set(on0)), "peer_used_on_gpu0_mib": peer_used, "s1_s2_drop_mib": drops,
            "gpu0_s3_minus_s0_mib": released, "thread_saved": saved, "rank0_pid": pids[0], "peers": sorted(peers)}


def judge(results):
    v = {"schema": "hy4-ctxprobe-verdict/1", "phases": {}, "problems": []}
    m = {}
    for p in ("1", "2"):
        phase = results.get("phases", {}).get(p)
        if phase is None:
            v["problems"].append(f"phase {p} missing")
            continue
        problems, pids = clean(phase)
        if problems:
            v["problems"] += [f"phase {p}: {x}" for x in problems]
            continue
        m[p] = measure(phase, pids)
        if m[p]["ctx_mib"] is None:
            v["problems"].append(f"phase {p}: a rank's own context is not in the S1 process list")
        v["phases"][p] = m[p]
    if v["problems"]:
        v["verdict"] = "NO_RESULT"
        return v, 3
    one, two = m["1"], m["2"]
    want = 7 * one["ctx_mib"]
    one["shows"] = (all(one["thread_saved"][r] == 0 for r in range(1, RANKS))
                    and one["gpu0_pids_s2"] == sorted(one["peers"] + [one["rank0_pid"]])
                    and LOW * want <= one["gpu0_drop_mib"] <= HIGH * want)
    one["expected_drop_mib"] = [LOW * want, HIGH * want]
    two["shows_none"] = (two["gpu0_pids_s2"] == [two["rank0_pid"]] and two["gpu0_drop_mib"] <= NONE * two["ctx_mib"])
    two["allowed_drop_mib"] = NONE * two["ctx_mib"]
    ok = one["shows"] and two["shows_none"]
    v["verdict"] = "CONFIRMED" if ok else "NOT_CONFIRMED"
    return v, (0 if ok else 1)


def summary(v):
    one, two = v["phases"].get("1", {}), v["phases"].get("2", {})
    return (f"CTXPROBE_VERDICT {v['verdict']} ctx_mib={one.get('ctx_mib')} "
            f"p1: peers_on_gpu0={len(one.get('peers_on_gpu0', []))} gpu0_drop_mib={one.get('gpu0_drop_mib')} "
            f"want={one.get('expected_drop_mib')} shows={one.get('shows')} "
            f"p2: gpu0_pids={len(two.get('gpu0_pids_s2', []))} gpu0_drop_mib={two.get('gpu0_drop_mib')} "
            f"shows_none={two.get('shows_none')} problems={len(v['problems'])}")


# --- selftest -------------------------------------------------------------------------------------------------------

def fake(ctx=500, phase1_peers=7, phase2_peers=0, drop_scale=1.0, busy=False, broken=False, saved=0):
    def phase(n, peers):
        base = 10 + 100 * n
        pids = {r: base + r for r in range(RANKS)}
        total = 180000

        def snap(apps):
            used = {g: sum(a["used"] for a in apps if a["gpu"] == g) for g in range(RANKS)}
            return {"rc": [0, 0], "apps": apps,
                    "gpus": {str(g): {"total": total, "used": used[g], "free": total - used[g]} for g in range(RANKS)}}
        own = [{"gpu": r, "pid": pids[r], "used": ctx} for r in range(RANKS)]
        foreign = [{"gpu": 0, "pid": pids[r], "used": int(ctx * drop_scale)} for r in range(1, 1 + peers)]
        s0 = snap([{"gpu": 3, "pid": 9, "used": 10}] if busy and n == 1 else [])
        ranks = {}
        for r in range(RANKS):
            t = {"get_rc": 0, "saved": 0 if n == 1 else r, "restore_rc": 0, "after_get_rc": 0, "after": 0}
            if n == 1 and r > 0:
                t["saved"] = saved
            if n == 2:
                t["pre_set_rc"] = 0
            ranks[str(r)] = {"exit": 1 if broken and r == 5 else 0,
                             "ready": {"pid": pids[r], "main_set_rc": 0, "main_free_rc": 0, "main_get_rc": 0,
                                       "main_device": r},
                             "done": {"thread": t, "thread_returned": True}}
        return {"phase": n, "problems": [], "ranks": ranks,
                "snapshots": {"S0": s0, "S1": snap(own), "S2": snap(own + foreign), "S3": snap([])}}
    return {"phases": {"1": phase(1, phase1_peers), "2": phase(2, phase2_peers)}}


def selftest():
    cases = [
        ("confirmed", fake(), "CONFIRMED", 0),
        ("no foreign contexts", fake(phase1_peers=0), "NOT_CONFIRMED", 1),
        ("the fix still leaves them", fake(phase2_peers=7), "NOT_CONFIRMED", 1),
        ("one peer short", fake(phase1_peers=6), "NOT_CONFIRMED", 1),
        ("foreign contexts twice the size", fake(drop_scale=2.0), "NOT_CONFIRMED", 1),
        ("saved device not 0", fake(saved=3), "NOT_CONFIRMED", 1),
        ("busy before the start", fake(busy=True), "NO_RESULT", 3),
        ("a rank failed", fake(broken=True), "NO_RESULT", 3),
    ]
    bad = 0
    for name, res, want, code in cases:
        v, rc = judge(res)
        ok = v["verdict"] == want and rc == code
        bad += not ok
        print(f"{'ok ' if ok else 'BAD'} {name}: {v['verdict']} {rc}")
    print("SELFTEST_OK" if not bad else f"SELFTEST_FAILED {bad}")
    return 1 if bad else 0


def main(argv):
    if argv[:1] == ["selftest"]:
        return selftest()
    if len(argv) >= 2 and argv[0] == "judge":
        with open(argv[1]) as f:
            results = json.load(f)
        v, rc = judge(results)
        if "--out" in argv:
            with open(argv[argv.index("--out") + 1], "w") as f:
                json.dump(v, f, indent=1, sort_keys=True, default=str)
        print(json.dumps(v, indent=1, sort_keys=True, default=str))
        print(summary(v))
        return rc
    print("usage: ctxprobe_gate.py judge RESULTS.json [--out VERDICT.json] | selftest", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
