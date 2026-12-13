#!/usr/bin/env python3
"""ctxprobe.py -- does a fresh thread's "save and restore the current device" put a CUDA context on GPU 0?

The question comes from pooled prefill's startup fallback: the exchange communicator is retired (ncclCommFinalize and
ncclCommDestroy) on a thread spawned for the bound. NCCL's blocking group end saves the current device with
cudaGetDevice and restores it with cudaSetDevice. On a thread that never set a device the saved device is 0, and since
CUDA 12 cudaSetDevice initializes that device's primary context. If so, every rank but rank 0 leaves a context on GPU 0.

Two phases, each with 8 fresh processes (one a GPU, all eight visible, CUDA_MODULE_LOADING=EAGER as the workers run):
  every process makes its own GPU current and creates its context (cudaSetDevice(rank), cudaFree(0)), then on a new
  thread:
    phase 1 (the path in question): cudaGetDevice(&saved), cudaSetDevice(saved);
    phase 2 (the candidate fix):    cudaSetDevice(rank) first, then the same two calls.
The driver reads nvidia-smi (every GPU's memory and the compute processes) before the processes start (S0), with every
context created (S1), after every thread returned (S2) and after the processes left (S3). Nothing else touches a GPU:
no NCCL, no engine, no allocation beyond the contexts. The criteria are ctxprobe_gate.py (written before any data).

Usage: ctxprobe.py driver --out RESULTS.json --cudart LIBCUDART [--smi CMD] [--settle S] [--timeout S]
       ctxprobe.py rank ... (started by the driver)
English-only code (gate: scripts/check-code-english.sh).
"""
import argparse
import ctypes
import json
import os
import shlex
import subprocess
import sys
import threading
import time

RANKS = 8


def wait_for(path, timeout, poll=0.05):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if os.path.exists(path):
            return True
        time.sleep(poll)
    return False


def write_json(path, value):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(value, f, indent=1, sort_keys=True)
    os.replace(tmp, path)


# --- rank -----------------------------------------------------------------------------------------------------------

def load_cudart(path):
    lib = ctypes.CDLL(path)
    lib.cudaSetDevice.argtypes = [ctypes.c_int]
    lib.cudaSetDevice.restype = ctypes.c_int
    lib.cudaGetDevice.argtypes = [ctypes.POINTER(ctypes.c_int)]
    lib.cudaGetDevice.restype = ctypes.c_int
    lib.cudaFree.argtypes = [ctypes.c_void_p]
    lib.cudaFree.restype = ctypes.c_int
    lib.cudaRuntimeGetVersion.argtypes = [ctypes.POINTER(ctypes.c_int)]
    lib.cudaRuntimeGetVersion.restype = ctypes.c_int
    return lib


def current(lib):
    d = ctypes.c_int(-1)
    rc = lib.cudaGetDevice(ctypes.byref(d))
    return rc, d.value


def run_rank(a):
    out = {"rank": a.rank, "phase": a.phase, "pid": os.getpid()}
    try:
        lib = load_cudart(a.cudart)
        v = ctypes.c_int(0)
        out["runtime_version_rc"] = lib.cudaRuntimeGetVersion(ctypes.byref(v))
        out["runtime_version"] = v.value
        out["main_set_rc"] = lib.cudaSetDevice(a.rank)
        out["main_free_rc"] = lib.cudaFree(None)
        out["main_get_rc"], out["main_device"] = current(lib)
    except Exception as e:  # reported, judged as a failed rank
        out["error"] = f"{type(e).__name__}: {e}"
        write_json(os.path.join(a.dir, f"ready-{a.rank}.json"), out)
        return 1
    write_json(os.path.join(a.dir, f"ready-{a.rank}.json"), out)
    if not wait_for(os.path.join(a.dir, "go"), a.timeout):
        out["error"] = "no go from the driver"
        write_json(os.path.join(a.dir, f"done-{a.rank}.json"), out)
        return 1

    thread = {}

    def body():
        try:
            if a.phase == 2:
                thread["pre_set_rc"] = lib.cudaSetDevice(a.rank)
            thread["get_rc"], thread["saved"] = current(lib)
            thread["restore_rc"] = lib.cudaSetDevice(thread["saved"])
            thread["after_get_rc"], thread["after"] = current(lib)
        except Exception as e:
            thread["error"] = f"{type(e).__name__}: {e}"

    t = threading.Thread(target=body, name=f"ctxprobe-{a.rank}")
    t.start()
    t.join(a.timeout)
    out["thread"] = thread
    out["thread_returned"] = not t.is_alive()
    out["main_after_get_rc"], out["main_after_device"] = current(lib)
    write_json(os.path.join(a.dir, f"done-{a.rank}.json"), out)
    if not wait_for(os.path.join(a.dir, "exit"), a.timeout):
        return 1
    return 0


# --- driver ---------------------------------------------------------------------------------------------------------

def smi(cmd):
    """Every GPU's memory (MiB) and every compute process, by GPU index."""
    base = shlex.split(cmd)
    g = subprocess.run(base + ["--query-gpu=index,uuid,memory.total,memory.used,memory.free",
                               "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=60)
    p = subprocess.run(base + ["--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, timeout=60)
    snap = {"at": time.time(), "gpus": {}, "apps": [], "rc": [g.returncode, p.returncode],
            "stderr": (g.stderr + p.stderr)[-2000:]}
    by_uuid = {}
    for line in g.stdout.splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) != 5:
            continue
        idx = int(f[0])
        by_uuid[f[1]] = idx
        snap["gpus"][str(idx)] = {"uuid": f[1], "total": int(f[2]), "used": int(f[3]), "free": int(f[4])}
    for line in p.stdout.splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) != 3 or not f[1].isdigit():
            continue
        used = int(f[2]) if f[2].isdigit() else None
        snap["apps"].append({"gpu": by_uuid.get(f[0]), "pid": int(f[1]), "used": used})
    return snap


def run_phase(a, phase, root):
    d = os.path.join(root, f"phase{phase}")
    os.makedirs(d)
    res = {"phase": phase, "snapshots": {}, "ranks": {}, "problems": []}
    time.sleep(a.settle)
    res["snapshots"]["S0"] = smi(a.smi)
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = env.get("CTXPROBE_VISIBLE", "0,1,2,3,4,5,6,7")
    env["CUDA_MODULE_LOADING"] = "EAGER"
    procs = []
    for r in range(RANKS):
        log = open(os.path.join(d, f"rank{r}.log"), "w")
        cmd = [sys.executable, "-I", "-B", os.path.abspath(__file__), "rank", "--cudart", a.cudart, "--rank", str(r),
               "--phase", str(phase), "--dir", d, "--timeout", str(a.timeout)]
        procs.append((subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env), log))
    ready = all(wait_for(os.path.join(d, f"ready-{r}.json"), a.timeout) for r in range(RANKS))
    if not ready:
        res["problems"].append("not every rank wrote its ready file")
    time.sleep(a.settle)
    res["snapshots"]["S1"] = smi(a.smi)
    open(os.path.join(d, "go"), "w").close()
    done = all(wait_for(os.path.join(d, f"done-{r}.json"), a.timeout) for r in range(RANKS))
    if not done:
        res["problems"].append("not every rank wrote its done file")
    time.sleep(a.settle)
    res["snapshots"]["S2"] = smi(a.smi)
    open(os.path.join(d, "exit"), "w").close()
    for r, (p, log) in enumerate(procs):
        try:
            rc = p.wait(a.timeout)
        except subprocess.TimeoutExpired:
            p.kill()
            rc = p.wait()
            res["problems"].append(f"rank {r} did not exit, killed")
        log.close()
        res["ranks"][str(r)] = {"exit": rc}
        for name in ("ready", "done"):
            path = os.path.join(d, f"{name}-{r}.json")
            if os.path.exists(path):
                with open(path) as f:
                    res["ranks"][str(r)][name] = json.load(f)
    time.sleep(a.settle)
    res["snapshots"]["S3"] = smi(a.smi)
    return res


def run_driver(a):
    root = os.path.splitext(a.out)[0] + ".d"
    os.makedirs(root)
    results = {"schema": "hy4-ctxprobe/1", "cudart": a.cudart, "settle_s": a.settle, "phases": {}}
    for phase in (1, 2):
        results["phases"][str(phase)] = run_phase(a, phase, root)
        s = results["phases"][str(phase)]["snapshots"]
        g0 = [s[k]["gpus"].get("0", {}).get("free") for k in ("S0", "S1", "S2", "S3")]
        apps0 = sorted(x["pid"] for x in s["S2"]["apps"] if x["gpu"] == 0)
        print(f"CTXPROBE_PHASE {phase} gpu0_free_mib S0..S3={g0} gpu0_pids_S2={apps0}", flush=True)
    write_json(a.out, results)
    print(f"CTXPROBE_DONE {a.out}", flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("driver")
    d.add_argument("--out", required=True)
    d.add_argument("--cudart", required=True)
    d.add_argument("--smi", default="nvidia-smi")
    d.add_argument("--settle", type=float, default=3.0)
    d.add_argument("--timeout", type=float, default=120.0)
    r = sub.add_parser("rank")
    r.add_argument("--cudart", required=True)
    r.add_argument("--rank", type=int, required=True)
    r.add_argument("--phase", type=int, required=True)
    r.add_argument("--dir", required=True)
    r.add_argument("--timeout", type=float, default=120.0)
    a = ap.parse_args()
    return run_driver(a) if a.cmd == "driver" else run_rank(a)


if __name__ == "__main__":
    sys.exit(main())
