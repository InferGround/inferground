"""Hy4 kernel boundary gap probe (one GPU, no trace): the GPU's gap g at each boundary of a chain of small kernels on
one stream, enqueued eagerly with the host far ahead (a) and replayed from a CUDA graph (b).

Why: capturing the verify step in a CUDA graph (item 3) can recover at most the untraced in-step GPU idle less what
a graph keeps at every kernel boundary: bound = idle - boundaries x g per verify step. With the counters' idle and
the traced boundary counts of release 440081a95 (BOUND_STEPS), the bound crosses 0.5% of C256 at g = 1.88 us. No
existing record holds an untraced g; this job measures it.

Arms (existing torch kernels only; nothing is compiled):
  spin  torch.cuda._sleep (one block) at about 2 and 7 us: g = c - cycles / f, f the SM clock the GPU spins at,
        calibrated before every sample by a CAL_CYCLES spin timed with events
  add   in-place add_ of a scalar on a contiguous fp32 tensor, sizes ADD_NUMEL (grids of hundreds to tens of
        thousands of blocks over the 148 SMs): for a size S whose double 2S is in the sweep, g(S) = 2 c(S) - c(2S),
        the fixed cost of a boundary on the line through the two sizes. It holds the idle between kernels and the
        grid's ramp and tail, so it is at least the idle the counters count: a judgement on it errs toward closing.
        The judged sizes are the two whose c - g is nearest 2 and 7 us
Chain: N kernels between two events on one stream after a LEAD_CYCLES spin (the host enqueues while it runs);
c = chain time / N, in us.
Modes: (a) eager: the chain enqueued call by call (reported: whether the host had queued the whole chain before the
           GPU reached it);
       (b) graph: the chain captured once after a warm-up, one replay a sample.
Samples: REPS a mode for every arm and size after WARMUP; (a) and (b) alternate (ab, ba, ...).

Criteria (registered before the job, not changed after it), on mode (b): g* = the largest median g over the spin
arm's two sizes and the add arm's two judged sizes
  GAP_PENDING  1.68 <= g* <= 2.08 us   no conclusion: reported to the coordinator
  GAP_CLOSE    g* > 2.08 us            the bound is below 0.5% of C256: item 3 closes
  GAP_BOUND    g* < 1.68 us            the bound at g* is reported
Validity (any failure: NO_RESULT; rerun with the criteria unchanged):
  V1 no trace: none of TRACE_VARS set, no profiler injection library mapped in the process and no nsys or ncu among
     its ancestors (libcupti alone is not a trace: torch maps it on import and records nothing unless asked)
  V2 every mode (b) cell a judged g uses has REPS samples and a spread (max / min - 1) below 5%
  V3 the calibrated SM clock is at least 1,900 MHz in every sample (nvidia-smi's clocks are recorded too)
Report only: mode (a)'s g and host lead, every size's c and g, the bound at g* and at every judged cell's g.

MOCK (--mock): the same code with the GPU calls replaced by a simulated stream clock (seeded): torch.cuda's sleep,
events, streams and graphs, the tensors on the CPU (each add_ touches one element; the clock models the size).
GAP1_MOCK_BUG: close (add g 2.5 us), pending (spin g 1.9 us), spread (one judged cell 8% apart), clock (1,800 MHz),
trace (a profiler variable set), walk (the graph mode replays with a wrong argument: cpuwalk must fail), name
(selftest scans this file with a planted undefined name: it must fail).
CPU walk (cpuwalk, before the lease): the job's interpreter runs measure() and judge() end to end with the simulated
clock at a reduced N and REPS.

Usage: gap1.py run --out OUT [--mock]
       gap1.py judge --out OUT
       gap1.py cpuwalk --out DIR
       gap1.py selftest
"""
import argparse
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path

SCHEMA = "hy4-gap1/1"
N, REPS, WARMUP = 2000, 15, 3
LEAD_CYCLES = 60_000_000
CAL_CYCLES = 40_000_000
SPIN_US = (2.0, 7.0)
ADD_NUMEL = tuple(1 << k for k in range(18, 26))   # 256 Ki .. 32 Mi fp32 elements (1 .. 128 MiB)
ADD_TARGET_US = (2.0, 7.0)
LINE_US, PENDING_US = 1.88, 0.20
MIN_CLOCK_HZ = 1.9e9
MAX_SPREAD = 0.05
TRACE_VARS = ("CUDA_INJECTION64_PATH", "NVTX_INJECTION64_PATH", "NSYS_PROFILING_SESSION_ID", "NSYS_LAUNCH_ID",
              "CUPTI_ACTIVITY_ENABLE")
PROFILER_LIBS = ("libToolsInjection", "nsight-systems", "nsight-compute", "libInterceptorInjection")
PROFILER_PARENTS = ("nsys", "ncu", "nsys-launcher")
# Verify steps of one C256 window (release 440081a95): (steps, untraced in-step idle ms, boundaries with a gap).
BOUND_STEPS = {"full verify": (167, 3.8, 1849), "partial verify": (411, 4.6, 1849), "single request": (414, 5.4, 2628)}
WINDOW_MS = 143.5e3
BUG = os.environ.get("GAP1_MOCK_BUG", "")


def bound(g_us):
    """(recoverable ms a window, % of C256 throughput) at boundary gap g."""
    r = sum(n * max(0.0, idle - gaps * g_us / 1e3) for n, idle, gaps in BOUND_STEPS.values())
    return r, 100.0 * r / (WINDOW_MS - r)


# ---------------------------------------------------------------- the GPU seam (replaced by the simulator in MOCK)
def device():
    import torch
    return torch.device("cuda")


def add_launch(x):
    x.add_(1.0)


def spin_kernel(cycles):
    import torch
    return lambda: torch.cuda._sleep(cycles)


def add_kernel(numel):
    import torch
    x = torch.zeros(numel, dtype=torch.float32, device=device())
    return lambda: add_launch(x)


def timed(enqueue):
    """GPU ms between two events around enqueue() after a LEAD_CYCLES spin, and the host's enqueue ms."""
    import torch
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda._sleep(LEAD_CYCLES)
    e0.record()
    t0 = time.perf_counter()
    enqueue()
    e1.record()
    enq = (time.perf_counter() - t0) * 1e3
    e1.synchronize()
    return e0.elapsed_time(e1), enq


def clock_hz():
    import torch
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda._sleep(1_000_000)
    e0.record()
    torch.cuda._sleep(CAL_CYCLES)
    e1.record()
    e1.synchronize()
    return CAL_CYCLES / (e0.elapsed_time(e1) / 1e3)


def capture(kernel):
    import torch
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            kernel()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(N):
            kernel()
    torch.cuda.synchronize()
    return graph


def sample(kernel, graph, mode, f_hz):
    """(c us, host ahead) of one chain in mode a or b."""
    if mode == "a":
        def enqueue():
            for _ in range(N):
                kernel()
    else:
        def enqueue():
            if BUG == "walk":   # MOCK: a call with a wrong argument, which only a run of this code shows
                graph.replay(N)
            graph.replay()
    gpu_ms, enq_ms = timed(enqueue)
    return gpu_ms * 1e3 / N, enq_ms < LEAD_CYCLES / f_hz * 1e3


def measure():
    """Every cell's samples: {cell: {"a"|"b": {"c": [...], "f": [...], "ahead": [...]}}}, plus the clock record."""
    f0 = clock_hz()
    cells = {}
    for us in SPIN_US:
        cyc = int(us * 1e-6 * f0)
        cells[f"spin{us:g}"] = {"arm": "spin", "cycles": cyc, "kernel": spin_kernel(cyc)}
    for numel in ADD_NUMEL:
        cells[f"add{numel}"] = {"arm": "add", "numel": numel, "kernel": add_kernel(numel)}
    for cell in cells.values():
        cell["graph"] = capture(cell["kernel"])
        cell["samples"] = {m: {"c": [], "f": [], "ahead": []} for m in "ab"}
    for i in range(WARMUP + REPS):
        for name, cell in cells.items():
            for mode in ("ab" if i % 2 == 0 else "ba"):
                f = clock_hz() if cell["arm"] == "spin" else 0.0
                c, ahead = sample(cell["kernel"], cell["graph"], mode, f or f0)
                if i >= WARMUP:
                    s = cell["samples"][mode]
                    s["c"].append(c)
                    s["f"].append(f)
                    s["ahead"].append(ahead)
    f1 = clock_hz()
    rec = {"schema": SCHEMA, "n": N, "reps": REPS, "clock_hz": {"start": f0, "end": f1}, "cells": {}}
    for name, cell in cells.items():
        keep = {k: cell[k] for k in ("arm", "cycles", "numel") if k in cell}
        keep["samples"] = cell["samples"]
        rec["cells"][name] = keep
    return rec


# ---------------------------------------------------------------- judgement
def spread(xs):
    return max(xs) / min(xs) - 1 if xs and min(xs) > 0 else float("inf")


def gaps(rec, mode):
    """{cell: (median g, median c - g, cells used)} for every spin cell and every add size with its double."""
    out = {}
    cells = rec["cells"]
    for name, cell in cells.items():
        s = cell["samples"][mode]
        if cell["arm"] == "spin":
            g = [c - cell["cycles"] / f * 1e6 for c, f in zip(s["c"], s["f"]) if f > 0]
            if g:
                out[name] = (statistics.median(g), statistics.median(s["c"]) - statistics.median(g), [name])
        else:
            twin = f"add{cell['numel'] * 2}"
            if twin in cells:
                t = cells[twin]["samples"][mode]
                g = [2 * c1 - c2 for c1, c2 in zip(s["c"], t["c"])]
                if g:
                    out[name] = (statistics.median(g), statistics.median(s["c"]) - statistics.median(g), [name, twin])
    return out


def judge_record(rec, env_trace=()):
    reasons, table = [], []
    if env_trace:
        reasons.append(f"V1 trace: {', '.join(env_trace)}")
    gb = gaps(rec, "b")
    judged = [k for k in gb if rec["cells"][k]["arm"] == "spin"]
    adds = [k for k in gb if rec["cells"][k]["arm"] == "add"]
    for target in ADD_TARGET_US:
        if adds:
            judged.append(min(adds, key=lambda k: abs(gb[k][1] - target)))
    judged = list(dict.fromkeys(judged))
    if len(judged) < 4 and len([k for k in judged if k.startswith("spin")]) < 2:
        reasons.append("V2 judged cells missing")
    for k in judged:
        for used in gb[k][2]:
            c = rec["cells"][used]["samples"]["b"]["c"]
            if len(c) < rec["reps"]:
                reasons.append(f"V2 {used}: {len(c)} of {rec['reps']} samples")
            elif spread(c) >= MAX_SPREAD:
                reasons.append(f"V2 {used}: spread {spread(c):.3f}")
    fs = [f for cell in rec["cells"].values() for f in cell["samples"]["b"]["f"] + cell["samples"]["a"]["f"] if f > 0]
    fs += [rec["clock_hz"]["start"], rec["clock_hz"]["end"]]
    if min(fs) < MIN_CLOCK_HZ:
        reasons.append(f"V3 calibrated SM clock {min(fs) / 1e6:.0f} MHz < {MIN_CLOCK_HZ / 1e6:.0f}")
    ga = gaps(rec, "a")
    for k in sorted(gb, key=lambda k: (rec["cells"][k]["arm"], rec["cells"][k].get("numel", 0), k)):
        a, b = rec["cells"][k]["samples"]["a"], rec["cells"][k]["samples"]["b"]
        table.append({"cell": k, "judged": k in judged, "g_graph_us": round(gb[k][0], 3),
                      "kernel_us": round(gb[k][1], 3), "g_eager_us": round(ga[k][0], 3) if k in ga else None,
                      "eager_host_ahead": f"{sum(a['ahead'])}/{len(a['ahead'])}",
                      "graph_host_ahead": f"{sum(b['ahead'])}/{len(b['ahead'])}",
                      "spread_graph": round(max(spread(rec["cells"][u]["samples"]["b"]["c"]) for u in gb[k][2]), 4),
                      "bound_pct_at_g": round(bound(gb[k][0])[1], 3)})
    g_star = max((gb[k][0] for k in judged), default=None)
    clock = {"calibrated_min_mhz": round(min(fs) / 1e6, 1), "calibrated_start_mhz": round(rec["clock_hz"]["start"] / 1e6, 1),
             "calibrated_end_mhz": round(rec["clock_hz"]["end"] / 1e6, 1)}
    if reasons or g_star is None:
        return "NO_RESULT", reasons, table, g_star, clock
    if abs(g_star - LINE_US) <= PENDING_US + 1e-9:
        verdict = "GAP_PENDING"
    elif g_star > LINE_US:
        verdict = "GAP_CLOSE"
    else:
        verdict = "GAP_BOUND"
    r, pct = bound(g_star)
    return verdict, [f"g* {g_star:.3f} us (bound {r / 1e3:.2f} s a window, {pct:+.2f}% C256)"], table, g_star, clock


def trace_env():
    hits = [v for v in TRACE_VARS if os.environ.get(v)]
    try:
        maps = Path("/proc/self/maps").read_text()
        hits += [f"mapped {lib}" for lib in PROFILER_LIBS if lib in maps]
    except OSError:
        pass
    pid = os.getppid()
    while pid > 1:
        try:
            comm = Path(f"/proc/{pid}/comm").read_text().strip()
            stat = Path(f"/proc/{pid}/stat").read_text()
        except OSError:
            break
        if comm in PROFILER_PARENTS:
            hits.append(f"ancestor {comm} ({pid})")
        pid = int(stat.rsplit(")", 1)[1].split()[1])
    return hits


# ---------------------------------------------------------------- the simulated GPU (MOCK and the CPU walk)
class Sim:
    """A stream clock: each kernel advances it by its modeled time and gap; events read it."""

    def __init__(self, bug, seed=SCHEMA):
        self.rng = random.Random(seed)
        self.t = 0.0
        self.capturing = None
        self.f = 1.8e9 if bug == "clock" else 1.95e9
        self.g_spin = 1.9 if bug == "pending" else 1.05
        self.g_add = 2.5 if bug == "close" else 1.25
        self.bug = bug
        self.noisy = None
        self.slow = 1.0

    def run(self, us):
        self.t += us * (1 + self.rng.uniform(-0.002, 0.002))

    def spin(self, cycles):
        if self.capturing is not None:
            self.capturing.append(("spin", cycles))
            return
        self.run(cycles / self.f * 1e6 + self.g_spin)

    def add(self, numel):
        if self.capturing is not None:
            self.capturing.append(("add", numel))
            return
        self.run((0.4 + numel * 8 / 9.0e6 + self.g_add) * (self.slow if numel == self.noisy else 1.0))


def install_sim(bug, n=None, reps=None):
    import torch
    sim = Sim(bug)
    sim.noisy = 1 << 21   # a size the judgement uses (its c - g is nearest 2 us in the simulated sweep)

    class Event:
        def __init__(self, enable_timing=False):
            self.t = None

        def record(self):
            self.t = sim.t

        def synchronize(self):
            pass

        def elapsed_time(self, other):
            return (other.t - self.t) / 1e3

    class Stream:
        def wait_stream(self, other):
            pass

    class Graph:
        def __init__(self):
            self.ops = []

        def replay(self):
            # spread: every other replay of the noisy cell runs 8% slow (a whole sample, not single kernels)
            sim.slow = 1.08 if sim.bug == "spread" and sim.rng.random() < 0.5 else 1.0
            for kind, arg in self.ops:
                sim.spin(arg) if kind == "spin" else sim.add(arg)
            sim.slow = 1.0

    class graph_ctx:
        def __init__(self, g):
            self.g = g

        def __enter__(self):
            sim.capturing = self.g.ops

        def __exit__(self, *exc):
            sim.capturing = None

    class stream_ctx:
        def __init__(self, s):
            pass

        def __enter__(self):
            pass

        def __exit__(self, *exc):
            pass

    def launch(x):
        x[:1].add_(1.0)
        sim.add(x.numel())

    for name, value in {"_sleep": sim.spin, "Event": Event, "Stream": Stream, "CUDAGraph": Graph, "graph": graph_ctx,
                        "stream": stream_ctx, "current_stream": lambda: Stream(), "synchronize": lambda *_: None}.items():
        setattr(torch.cuda, name, value)
    globals().update(device=lambda: torch.device("cpu"), add_launch=launch)
    if n:
        globals().update(N=n, REPS=reps, WARMUP=1)
    if bug == "trace":
        os.environ["CUDA_INJECTION64_PATH"] = "/mock/libToolsInjection64.so"
    return sim


# ---------------------------------------------------------------- actions
def run(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.mock:
        install_sim(BUG)
    else:
        import torch
        torch.cuda.set_device(0)
    rec = measure()
    rec["mock"] = bool(a.mock)
    rec["trace_env"] = trace_env()
    if not a.mock:
        import torch
        rec["env"] = {"device": torch.cuda.get_device_name(0), "torch": torch.__version__}
    (out / "gap1.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(f"GAP1_RECORD {out / 'gap1.json'} cells={len(rec['cells'])}", flush=True)
    return 0


def judge(a):
    out = Path(a.out)
    p = out / "gap1.json"
    if not p.is_file():
        v = {"verdict": "NO_RESULT", "reasons": ["no record"], "table": [], "g_star_us": None, "clock": {}}
    else:
        rec = json.loads(p.read_text())
        verdict, reasons, table, g_star, clock = judge_record(rec, rec.get("trace_env", []))
        v = {"verdict": ("MOCK_" if rec.get("mock") else "") + verdict, "reasons": reasons, "table": table,
             "g_star_us": g_star, "clock": clock, "line_us": LINE_US, "pending_us": [LINE_US - PENDING_US, LINE_US + PENDING_US]}
    (out / "verdict.json").write_text(json.dumps(v, indent=1) + "\n")
    print("GAP1_VERDICT", v["verdict"], "; ".join(v["reasons"][:4]), flush=True)
    return 0


def cpuwalk(a):
    """measure() and judge_record() end to end on the CPU with the simulated clock, the job's interpreter."""
    install_sim(BUG if BUG == "walk" else "", n=40, reps=3)
    rec = measure()
    verdict, reasons, table, g_star, clock = judge_record(rec)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "cpuwalk.json").write_text(json.dumps({"verdict": verdict, "reasons": reasons, "table": table}, indent=1))
    print(f"GAP1_CPUWALK_OK cells={len(rec['cells'])} verdict={verdict} g*={g_star}", flush=True)
    return 0


MODULE_DUNDERS = {"__file__", "__name__", "__doc__", "__spec__", "__loader__", "__package__", "__builtins__"}


def undefined_names(source, filename):
    """Names a function or class body reads that no scope defines (not this module, not Python's builtins)."""
    import builtins
    import symtable
    top = symtable.symtable(source, filename, "exec")
    known = {s.get_name() for s in top.get_symbols() if s.is_assigned() or s.is_imported() or s.is_namespace()}
    known |= set(dir(builtins)) | MODULE_DUNDERS
    bad, todo = [], list(top.get_children())
    while todo:
        t = todo.pop()
        todo += t.get_children()
        bad += [f"{t.get_name()} (line {t.get_lineno()}): {s.get_name()}" for s in t.get_symbols()
                if s.is_referenced() and s.is_global() and not s.is_declared_global() and s.get_name() not in known]
    return sorted(bad)


def selftest():
    def rec(g_spin=1.0, g_add=1.2, f=1.95e9, jitter=0.0):
        cells = {}
        for us in SPIN_US:
            cyc = int(us * 1e-6 * f)
            c = cyc / f * 1e6 + g_spin
            cells[f"spin{us:g}"] = {"arm": "spin", "cycles": cyc, "samples": {
                m: {"c": [c * (1 + jitter * (i % 2)) for i in range(REPS)], "f": [f] * REPS, "ahead": [True] * REPS}
                for m in "ab"}}
        for numel in ADD_NUMEL:
            c = 0.4 + numel * 8 / 9.0e6 + g_add
            cells[f"add{numel}"] = {"arm": "add", "numel": numel, "samples": {
                m: {"c": [c] * REPS, "f": [0.0] * REPS, "ahead": [True] * REPS} for m in "ab"}}
        return {"schema": SCHEMA, "n": N, "reps": REPS, "clock_hz": {"start": f, "end": f}, "cells": cells}
    r, pct = bound(0.0)
    assert abs(r - 4760.8) < 0.1 and abs(pct - 3.43) < 0.01, (r, pct)
    assert abs(bound(LINE_US)[1] - 0.5) < 0.02, bound(LINE_US)
    v = judge_record(rec())
    assert v[0] == "GAP_BOUND" and abs(v[3] - 1.6) < 1e-6, v[:4]   # add g = 1.2 + 0.4 (the line's intercept)
    assert judge_record(rec(g_add=2.0))[0] == "GAP_CLOSE"
    assert judge_record(rec(g_spin=1.9))[0] == "GAP_PENDING"
    assert judge_record(rec(g_add=1.35))[0] == "GAP_PENDING"   # 1.75 us: inside 1.68..2.08
    assert judge_record(rec(f=1.85e9))[0] == "NO_RESULT"
    assert judge_record(rec(jitter=0.06))[0] == "NO_RESULT"
    assert judge_record(rec(), ["CUDA_INJECTION64_PATH"])[0] == "NO_RESULT"
    planted = "import os\ndef f():\n    return os, len, g\ndef g():\n    return vp()\n"
    assert undefined_names(planted, "planted") == ["g (line 4): vp"], undefined_names(planted, "planted")
    own = Path(__file__).read_text()
    if BUG == "name":   # MOCK: this file with a function that reads a name nothing defines
        own += "\n\ndef _planted():\n    return undefined_alias\n"
    missing = undefined_names(own, __file__)
    assert not missing, f"undefined names: {missing}"
    print("GAP1_SELFTEST_OK")
    return 0


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="action", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--mock", action="store_true")
    j = sub.add_parser("judge")
    j.add_argument("--out", required=True)
    w = sub.add_parser("cpuwalk")
    w.add_argument("--out", required=True)
    sub.add_parser("selftest")
    a = ap.parse_args(argv)
    return {"run": run, "judge": judge, "cpuwalk": cpuwalk}.get(a.action, lambda _: selftest())(a)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
