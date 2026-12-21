"""CPU/GPU watchdog with the exact field definitions of scripts/test-guard.sh.

Fields (a result without client_cpu_pct, system_cpu_pct and gpu_util_pct is an ERROR):
  client_cpu_pct      average of the per-sample SUM of ps-style %cpu over the client pids
  client_cpu_max_pct  average of the per-sample MAX single-process %cpu
  system_cpu_pct      average system-wide busy percent from /proc/stat deltas
  gpu_util_pct        average of the busiest GPU's utilization.gpu
  vram_used_mib       max over samples of the busiest GPU's memory.used
  guard               ok | TEST_BOUND | HOST_BOUND | STALL | HOST_BOUND_UNKNOWN

Per-process %cpu: test-guard.sh reads ``ps -o %cpu`` (lifetime cputime /
elapsed). For the long-lived lane processes it was written for that equals the
steady-state rate; this guard also watches short-lived load-generator workers,
whose lifetime ratio is dominated by interpreter start-up, so it uses the
per-interval delta of cputime (a process is measured from its second sample
on). For a steady-state process both definitions give the same number.
STALL: the sampler sleeps ``interval`` between samples; when it wakes ``stall_s`` or more later
than that, the process was not scheduled for that long (a host freeze, the process stopped, CPU or
memory starvation, or one call holding the interpreter), so every client in it stalled too. The
lateness is measured on the sleep alone, never on nvidia-smi's own run time. ``stall_max_s`` and
``stall_events`` report it. A caller that observes a progress stall itself (no new token) calls
``mark_stall`` (scripts/test-guard.sh --stall).
Honesty rule: with no sample the numbers are None and guard=HOST_BOUND_UNKNOWN.
The client pid set is this process plus all of its descendants (the load
generator's worker processes), re-resolved at every sample.
"""

from __future__ import annotations

import os
import subprocess
import threading
import time

_HZ = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100


def _uptime() -> float:
    with open("/proc/uptime") as fh:
        return float(fh.read().split()[0])


def proc_cpu_pct(pid: int) -> float | None:
    """ps -o %cpu semantics: 100 * (utime + stime) / (now - start)."""
    try:
        with open(f"/proc/{pid}/stat") as fh:
            stat = fh.read()
    except OSError:
        return None
    rest = stat[stat.rfind(")") + 2:].split()
    utime, stime, start = int(rest[11]), int(rest[12]), int(rest[19])
    elapsed = _uptime() - start / _HZ
    if elapsed <= 0:
        return 0.0
    return 100.0 * (utime + stime) / _HZ / elapsed


def proc_cputime(pid: int) -> tuple[float, float] | None:
    """(cpu seconds, process start in seconds since boot)."""
    try:
        with open(f"/proc/{pid}/stat") as fh:
            stat = fh.read()
    except OSError:
        return None
    rest = stat[stat.rfind(")") + 2:].split()
    return (int(rest[11]) + int(rest[12])) / _HZ, int(rest[19]) / _HZ


def descendants(pid: int) -> list[int]:
    out, stack = [], [pid]
    while stack:
        p = stack.pop()
        try:
            tasks = os.listdir(f"/proc/{p}/task")
        except OSError:
            continue
        for t in tasks:
            try:
                with open(f"/proc/{p}/task/{t}/children") as fh:
                    kids = [int(x) for x in fh.read().split()]
            except OSError:
                kids = []
            for k in kids:
                out.append(k)
                stack.append(k)
    return out


def _stat_snapshot() -> tuple[int, int]:
    with open("/proc/stat") as fh:
        f = fh.readline().split()
    vals = [int(x) for x in f[1:8]]
    total = sum(vals)
    idle = vals[3]
    return total, idle


def gpu_sample() -> list[tuple[int, int, int]] | None:
    """[(index, util_pct, mem_used_mib)] or None when nvidia-smi is unavailable."""
    from testkit.core import nvidia_smi

    if not nvidia_smi():
        return None
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    rows = []
    for line in out.strip().splitlines():
        try:
            i, u, m = (int(float(x.strip())) for x in line.split(","))
        except ValueError:
            continue
        rows.append((i, u, m))
    return rows or None


class Guard:
    def __init__(self, *, interval: float = 2.0, threshold: float = 95.0, wall_budget: float = 0.0,
                 gpu: str = "auto", extra_pids: list[int] | None = None, exclude=None, stall_s: float = 10.0):
        """``gpu``: 'auto' samples nvidia-smi; 'none' declares a GPU-less target (fake server)."""
        self.interval = interval
        self.threshold = threshold
        self.wall_budget = wall_budget
        self.gpu_mode = gpu
        self.extra_pids = extra_pids or []
        # Callable returning pids that are not client processes (a managed server
        # is a child of testkit but is the system under test).
        self.exclude = exclude or (lambda: set())
        self.samples: list[dict] = []
        self.stall_s = stall_s
        self.stall = False
        self.stall_max_s = 0.0
        self.stall_events: list[dict] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._t0 = 0.0
        self._elapsed = 0.0

    def mark_stall(self, reason: str) -> None:
        """A stall the caller observed itself (scripts/test-guard.sh --stall)."""
        self.stall = True
        self.stall_events.append({"t": time.time(), "reason": reason})

    def _late(self, late_s: float) -> None:
        self.stall_max_s = max(self.stall_max_s, late_s)
        if late_s >= self.stall_s:
            self.stall = True
            self.stall_events.append({"t": time.time(), "late_s": round(late_s, 1)})

    def start(self) -> "Guard":
        self._t0 = time.monotonic()
        self._thread = threading.Thread(target=self._loop, name="testkit-guard", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> dict:
        if time.monotonic() - self._t0 < 0.5:
            time.sleep(0.5)  # a /proc/stat delta needs a non-zero interval
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=self.interval * 3 + 30)
        self._elapsed = time.monotonic() - self._t0
        return self.summary()

    def _loop(self) -> None:
        me = os.getpid()
        pt, pi = _stat_snapshot()
        prev: dict[tuple[int, float], tuple[float, float]] = {}
        while True:
            w0 = time.monotonic()
            stopping = self._stop.wait(self.interval)
            # Late only once the whole interval has passed (a stop that ends the wait early is not),
            # so a pause just before the stop still counts.
            self._late(time.monotonic() - w0 - self.interval)
            # Always take one final sample at stop so a short suite is still measured.
            skip = set(self.exclude())
            pids = [p for p in [me] + descendants(me) + list(self.extra_pids) if p not in skip]
            now = time.monotonic()
            cur: dict[tuple[int, float], tuple[float, float]] = {}
            vals = []
            for p in pids:
                ct = proc_cputime(p)
                if ct is None:
                    continue
                key = (p, ct[1])
                cur[key] = (ct[0], now)
                if key in prev:  # a process is measured from its second sample on (startup excluded)
                    dc, dw = ct[0] - prev[key][0], now - prev[key][1]
                    if dw > 0:
                        vals.append(100.0 * dc / dw)
            prev = cur
            t, i = _stat_snapshot()
            dt, di = t - pt, i - pi
            pt, pi = t, i
            sys_pct = 100.0 * (dt - di) / dt if dt > 0 else None
            gpus = gpu_sample() if self.gpu_mode == "auto" else None
            self.samples.append({
                "t": time.time(),
                "client_sum": sum(vals), "client_max": max(vals) if vals else 0.0,
                "sys": sys_pct,
                "gpu_util": max(g[1] for g in gpus) if gpus else None,
                "vram_max": max(g[2] for g in gpus) if gpus else None,
                "vram_per_gpu": [g[2] for g in gpus] if gpus else None,
            })
            if stopping:
                return

    def summary(self) -> dict:
        s = self.samples
        n = len(s)
        out = {"client_cpu_pct": None, "client_cpu_max_pct": None, "system_cpu_pct": None,
               "gpu_util_pct": None, "vram_used_mib": None, "samples": n,
               "elapsed_s": round(self._elapsed or (time.monotonic() - self._t0), 1),
               "gpu_source": "nvidia-smi" if self.gpu_mode == "auto" else "declared-none",
               "stall_s": self.stall_s, "stall_max_s": round(self.stall_max_s, 1),
               "stall_events": list(self.stall_events)}
        if n == 0:
            out["guard"] = "HOST_BOUND_UNKNOWN"
            return out
        out["client_cpu_pct"] = int(sum(x["client_sum"] for x in s) / n)
        out["client_cpu_max_pct"] = int(sum(x["client_max"] for x in s) / n)
        sysv = [x["sys"] for x in s if x["sys"] is not None]
        out["system_cpu_pct"] = int(sum(sysv) / len(sysv)) if sysv else None
        gv = [x["gpu_util"] for x in s if x["gpu_util"] is not None]
        vv = [x["vram_max"] for x in s if x["vram_max"] is not None]
        out["gpu_util_pct"] = int(sum(gv) / len(gv)) if gv else None
        out["vram_used_mib"] = max(vv) if vv else None
        gpu_ok = bool(gv) or self.gpu_mode == "none"
        if out["client_cpu_max_pct"] >= self.threshold:
            out["guard"] = "HOST_BOUND"
        elif self.wall_budget > 0 and out["elapsed_s"] > self.wall_budget:
            out["guard"] = "TEST_BOUND"
        elif self.stall:
            out["guard"] = "STALL"
        elif not gpu_ok or out["system_cpu_pct"] is None:
            out["guard"] = "HOST_BOUND_UNKNOWN"
        else:
            out["guard"] = "ok"
        return out

    def vram_series(self) -> list[tuple[float, float]]:
        return [(x["t"], float(sum(x["vram_per_gpu"]))) for x in self.samples if x["vram_per_gpu"]]
