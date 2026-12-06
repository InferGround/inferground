#!/usr/bin/env python3
"""Check `[scheduler] persistent_jit` the way a user meets it: prepare a fresh --cache-dir, then
start serve twice on it with the same variable-length workload. What the first start compiles
lands in <cache-dir>/dsv41f/serve-jit and is loaded by the second before it is ready, so the
second start must compile nothing once ready.

    persistent-jit-check.py --launcher CMD [--launcher-arg ARG ...] --weights DIR --out DIR

CMD runs the inferground binary (the real binary, or a wrapper script that execs it);
every start gets INFERGROUND_WRAPPER_UNSET=DG_JIT_CACHE_DIR,EP_JIT_CACHE_DIR, so serve picks its
own JIT roots as a user's start does (the variables are also removed from this process's
environment for a launcher that is the binary itself). OUT must not exist. Writes OUT/result.json
and prints one SUMMARY line. Python standard library only.
"""
import argparse
import http.client
import json
import os
import random
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

UNSET = ("DG_JIT_CACHE_DIR", "EP_JIT_CACHE_DIR")


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def request(port, method, path, body=None, timeout=600):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request(method, path, json.dumps(body) if body is not None else None, {"Content-Type": "application/json"})
        resp = conn.getresponse()
        return resp.status, resp.read()
    finally:
        conn.close()


def entries(cache_dir):
    """Committed entry names under the persistent DeepGEMM and DeepEP roots."""
    out = set()
    for sub in ("dg-jit", "ep-jit"):
        root = cache_dir / "dsv41f" / "serve-jit" / sub / "cache"
        if root.is_dir():
            out.update(p.name for p in root.iterdir() if (p / ".committed").exists())
    return out


def workload(seed, n, max_len):
    """Seeded prompts of token ids with spread lengths: the prefill row counts vary as with
    ShareGPT prompts, so DeepGEMM meets block configurations beyond the official shapes."""
    rng = random.Random(seed)
    items = []
    for _ in range(n):
        length = min(max_len, max(16, int(rng.lognormvariate(6.5, 1.1))))
        items.append(dict(prompt=[rng.randrange(1000, 100000) for _ in range(length)], max_tokens=rng.choice([16, 32, 64])))
    return items


def run_launch(cmd, env, weights, cache_dir, out, tag, items, concurrency, ready_timeout):
    port = free_port()
    log_path = out / f"{tag}.log"
    with log_path.open("w") as log:
        proc = subprocess.Popen(cmd + ["serve", "--model-path", str(weights), "--cache-dir", str(cache_dir),
                                       "--host", "127.0.0.1", "--port", str(port)],
                                env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    rec = dict(tag=tag, port=port)
    t0 = time.time()
    try:
        while time.time() - t0 < ready_timeout and proc.poll() is None:
            try:
                if request(port, "GET", "/health", timeout=2)[0] == 200:
                    break
            except OSError:
                pass
            time.sleep(1)
        else:
            rec.update(error=f"not ready (exit {proc.poll()})")
            return rec
        rec["ready_s"] = round(time.time() - t0, 1)
        at_ready = entries(cache_dir)
        rec["entries_at_ready"] = len(at_ready)
        model = json.loads(request(port, "GET", "/v1/models")[1])["data"][0]["id"]
        lock, statuses = threading.Lock(), {}

        def one(item):
            body = dict(model=model, prompt=item["prompt"], max_tokens=item["max_tokens"], temperature=0, ignore_eos=True)
            try:
                status = request(port, "POST", "/v1/completions", body)[0]
            except OSError as e:
                status = f"error {type(e).__name__}"
            with lock:
                statuses[status] = statuses.get(status, 0) + 1

        t1 = time.time()
        with ThreadPoolExecutor(concurrency) as pool:
            list(pool.map(one, items))
        rec["workload_s"] = round(time.time() - t1, 1)
        rec["statuses"] = {str(k): v for k, v in statuses.items()}
        after = entries(cache_dir)
        rec["compiled_after_ready"] = sorted(after - at_ready)
    finally:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=30)
        rec["exit"] = proc.returncode
    text = log_path.read_text(errors="replace")
    counted = re.findall(r"inferground: jit_compiles_at_serve (\d+)", text)
    rec["jit_compiles_at_serve"] = int(counted[-1]) if counted else 0
    rec["preload"] = re.findall(r"DS41F-DG-JIT-PRELOAD (.*)", text)[:1]
    rec["fallback_warning"] = "persistent_jit:" in text and "not writable" in text
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--launcher", required=True)
    ap.add_argument("--launcher-arg", action="append", default=[])
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--requests", type=int, default=256)
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--max-prompt", type=int, default=8000)
    ap.add_argument("--ready-timeout-s", type=int, default=1800)
    ap.add_argument("--prepare-timeout-s", type=int, default=3600)
    a = ap.parse_args()
    if a.out.exists():
        sys.exit(f"{a.out} exists")
    a.out.mkdir(parents=True)
    cache_dir = a.out / "cache"
    cmd = [a.launcher] + a.launcher_arg
    env = {k: v for k, v in os.environ.items() if k not in UNSET}
    env["INFERGROUND_WRAPPER_UNSET"] = ",".join(UNSET)
    result = dict(cache_dir=str(cache_dir))
    t0 = time.time()
    with (a.out / "prepare.log").open("w") as log:
        try:
            rc = subprocess.run(cmd + ["prepare", "--model-path", a.weights, "--cache-dir", str(cache_dir)], env=env,
                                stdout=log, stderr=subprocess.STDOUT, timeout=a.prepare_timeout_s).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    prepared = sorted(cache_dir.glob("artifacts/*/*/*/deepgemm-jit/cache"))
    result["prepare"] = dict(rc=rc, seconds=round(time.time() - t0, 1),
                             instances=len(list(prepared[0].iterdir())) if prepared else 0)
    items = workload("persistent-jit-check", a.requests, a.max_prompt)
    launches = []
    if rc == 0:
        for tag in ("launch-1", "launch-2"):
            launches.append(run_launch(cmd, env, a.weights, cache_dir, a.out, tag, items, a.concurrency, a.ready_timeout_s))
            if "error" in launches[-1]:
                break
    result["launches"] = launches
    first = launches[0] if launches else {}
    second = launches[1] if len(launches) > 1 else {}
    ok_launch = lambda r: "error" not in r and r.get("exit") == 0 and set(r.get("statuses", {})) == {"200"} \
        and not r.get("fallback_warning")
    result["verdict"] = "PASS" if (rc == 0 and len(launches) == 2 and all(map(ok_launch, launches))
                                   and second.get("compiled_after_ready") == []) else "FAIL"
    (a.out / "result.json").write_text(json.dumps(result, indent=1) + "\n")
    summary = dict(verdict=result["verdict"], prepare=result["prepare"],
                   **{r["tag"]: dict(ready_s=r.get("ready_s"), entries_at_ready=r.get("entries_at_ready"),
                                     after_ready=len(r.get("compiled_after_ready", [])),
                                     counted=r.get("jit_compiles_at_serve"), exit=r.get("exit"),
                                     statuses=r.get("statuses"), error=r.get("error")) for r in launches})
    print("SUMMARY " + json.dumps(summary))
    return 0 if result["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
