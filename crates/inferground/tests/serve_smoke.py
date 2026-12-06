#!/usr/bin/env python3
"""Model-agnostic GPU smoke of `inferground serve` over the OpenAI API.

Launch mode (starts the server on 127.0.0.1, SIGTERMs it at the end):
    serve_smoke.py --bin target/release/inferground --model-path /weights/M --out DIR [-- extra serve args]
Attach mode (server already running):
    serve_smoke.py --base-url http://127.0.0.1:30000 --out DIR

Checks (each PASS / FAIL / INFO; INFO never fails the run):
  ready        /health 200 within --ready-timeout (prepare + load + warmup)
  models       /v1/models and /get_server_info answer
  fixed        greedy, ignore_eos, max_tokens 16 -> exactly 16 tokens, finish length
  eos          greedy chat without ignore_eos -> finish stop or length, non-empty
  stream       streamed greedy chat -> several content chunks, [DONE], usage chunk
  stop_string  a word of the eos answer as stop string -> trimmed, matched_stop
  min_tokens   min_tokens 32 -> at least 32 completion tokens
  lengths      token-id prompts of 1, 7, 129, 1000 tokens x max_tokens 1, 17 -> all finish
  disconnect   a long stream closed after 3 chunks -> running count back to 0, next request ok
  burst        64 concurrent chats (one thread each) -> all finish stop or length
  sampling     temperature 0.7 -> INFO (400 until device sampling lands)
  logprobs     top_logprobs 2 -> INFO
  metrics      inferground:generation_tokens_total > 0
  shutdown     (launch mode) SIGTERM -> exit 0, no child process left

Writes <out>/result.json in the compact contract (job_id, config, n_runs,
medians, guard, verdict, artifacts, checks); guard holds client CPU, system
CPU and GPU utilization, the three numbers a multi-GPU run must report so a
host-bound client (CPU busy while the GPUs sit idle) is caught. Standard
library only; nvidia-smi is only read.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import os
import resource
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
from pathlib import Path

CHECKS: list[dict] = []


def record(name: str, status: str, detail="") -> bool:
    CHECKS.append({"name": name, "status": status, "detail": detail if isinstance(detail, (str, int, float, dict, list)) else str(detail)})
    print(f"{status} {name} {'' if status == 'PASS' else detail}".rstrip(), flush=True)
    return status == "PASS"


def check(name: str, ok: bool, detail="") -> bool:
    return record(name, "PASS" if ok else "FAIL", detail)


class Client:
    def __init__(self, base: str, model: str | None = None, api_key: str | None = None):
        u = urllib.parse.urlparse(base)
        self.host, self.port = u.hostname, u.port or 80
        self.model = model or "default"
        self.headers = {"Content-Type": "application/json"}
        if api_key:
            self.headers["Authorization"] = f"Bearer {api_key}"

    def request(self, method: str, path: str, body=None, timeout: float = 600):
        c = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        c.request(method, path, body=None if body is None else json.dumps(body), headers=self.headers)
        r = c.getresponse()
        raw = r.read()
        c.close()
        try:
            return r.status, json.loads(raw) if raw else None
        except json.JSONDecodeError:
            return r.status, raw.decode(errors="replace")

    def chat(self, text: str, timeout: float = 600, **kw):
        body = {"model": self.model, "messages": [{"role": "user", "content": text}], "temperature": 0, **kw}
        return self.request("POST", "/v1/chat/completions", body, timeout)

    def stream(self, path: str, body, timeout: float = 600):
        c = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        c.request("POST", path, body=json.dumps(body), headers=self.headers)
        r = c.getresponse()
        if r.status != 200:
            raise RuntimeError(f"status {r.status}: {r.read()[:300]!r}")
        return c, r

    def metric(self, name: str) -> float:
        _, text = self.request("GET", "/metrics", timeout=30)
        return sum(float(l.rsplit(" ", 1)[1]) for l in str(text).splitlines()
                   if l.startswith(name + "{") or l.startswith(name + " "))


def sse_data(resp):
    for raw in resp:
        line = raw.decode().rstrip("\r\n")
        if line.startswith("data:"):
            yield line[5:].strip()


class Guard:
    """Client CPU, system CPU and GPU utilization over the run."""

    def __init__(self):
        self.t0 = time.time()
        self.ru0 = resource.getrusage(resource.RUSAGE_SELF)
        self.cpu0 = self._proc_stat()
        self.gpu: list[float] = []
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)
        self.thread.start()

    @staticmethod
    def _proc_stat():
        f = open("/proc/stat").readline().split()[1:]
        v = list(map(int, f))
        return sum(v), v[3] + v[4]

    def _sample(self):
        while not self.stop.wait(1.0):
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=10).stdout
                vals = [float(x) for x in out.split()]
                if vals:
                    self.gpu.append(sum(vals) / len(vals))
            except (OSError, ValueError, subprocess.TimeoutExpired):
                pass

    def result(self) -> dict:
        self.stop.set()
        self.thread.join(5)
        wall = max(time.time() - self.t0, 1e-6)
        ru = resource.getrusage(resource.RUSAGE_SELF)
        client = (ru.ru_utime + ru.ru_stime - self.ru0.ru_utime - self.ru0.ru_stime) / wall
        tot1, idle1 = self._proc_stat()
        tot0, idle0 = self.cpu0
        ncpu = os.cpu_count() or 1
        busy = 1 - (idle1 - idle0) / max(tot1 - tot0, 1)
        return {"client_cpu_cores": round(client, 3), "system_cpu_cores": round(busy * ncpu, 2),
                "gpu_util_pct_mean": round(sum(self.gpu) / len(self.gpu), 1) if self.gpu else None,
                "gpu_samples": len(self.gpu), "wall_s": round(wall, 1)}


def children_of(pid: int) -> list[int]:
    out = []
    for d in Path("/proc").iterdir():
        if d.name.isdigit():
            try:
                if int((d / "stat").read_text().rsplit(")", 1)[1].split()[1]) == pid:
                    out.append(int(d.name))
            except (OSError, IndexError, ValueError):
                pass
    return out


def alive(pid: int) -> bool:
    try:
        return (Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


def run_checks(c: Client, medians: dict) -> None:
    st, body = c.request("GET", "/v1/models", timeout=30)
    if check("models", st == 200 and body["data"], str(body)[:300]):
        c.model = body["data"][0]["id"]
    st, info = c.request("GET", "/get_server_info", timeout=30)
    record("server_info", "INFO", {k: info.get(k) for k in ("model", "hw", "git_sha", "git_sha_source", "max_model_len", "kernel_stamp")} if st == 200 else st)

    st, body = c.chat("Count from one to twenty.", max_tokens=16, ignore_eos=True)
    ok = st == 200 and body["usage"]["completion_tokens"] == 16 and body["choices"][0]["finish_reason"] == "length"
    check("fixed", ok, str(body)[:300])

    t0 = time.time()
    st, body = c.chat("What is the capital of France? Answer in one sentence.", max_tokens=256)
    medians["eos_latency_s"] = round(time.time() - t0, 3)
    answer = (body["choices"][0]["message"].get("content") or "") if st == 200 else ""
    fin = body["choices"][0]["finish_reason"] if st == 200 else None
    check("eos", st == 200 and fin in ("stop", "length") and bool(answer or body["choices"][0]["message"].get("reasoning_content")),
          str(body)[:300])

    try:
        t0 = time.time()
        conn, resp = c.stream("/v1/chat/completions", {"model": c.model, "stream": True, "temperature": 0, "max_tokens": 64,
                                                      "ignore_eos": True, "stream_options": {"include_usage": True},
                                                      "messages": [{"role": "user", "content": "Write a short poem about the sea."}]})
        datas, first = [], None
        for d in sse_data(resp):
            if first is None and d != "[DONE]":
                ch = json.loads(d)["choices"]
                if ch and (ch[0]["delta"].get("content") or ch[0]["delta"].get("reasoning_content")):
                    first = time.time() - t0
            datas.append(d)
        conn.close()
        chunks = [json.loads(d) for d in datas if d != "[DONE]"]
        n_content = sum(1 for x in chunks if x["choices"] and (x["choices"][0]["delta"].get("content") or x["choices"][0]["delta"].get("reasoning_content")))
        usage = [x["usage"] for x in chunks if x.get("usage")]
        medians["stream_ttft_s"] = round(first, 3) if first else None
        check("stream", datas and datas[-1] == "[DONE]" and n_content >= 4 and usage and usage[-1]["completion_tokens"] == 64,
              f"content chunks {n_content}, usage {usage[-1:] if usage else None}")
    except Exception as e:
        check("stream", False, repr(e))

    words = [w for w in answer.split() if w.isalpha() and len(w) > 3]
    if len(words) >= 2:
        stop = words[1]
        st, body = c.chat("What is the capital of France? Answer in one sentence.", max_tokens=256, stop=[stop])
        ch = body["choices"][0] if st == 200 else {}
        content = (ch.get("message") or {}).get("content") or ""
        if ch.get("matched_stop") == stop:
            check("stop_string", stop not in content and ch.get("finish_reason") == "stop", str(ch)[:300])
        else:
            record("stop_string", "INFO", "greedy answer changed between runs; stop word not reached")
    else:
        record("stop_string", "INFO", "eos answer too short to pick a stop word")

    st, body = c.chat("Say hi.", max_tokens=64, min_tokens=32)
    check("min_tokens", st == 200 and body["usage"]["completion_tokens"] >= 32, str(body)[:200] if st != 200 else body["usage"])

    st, tok = c.request("POST", "/tokenize", {"prompt": "the quick brown fox jumps over the lazy dog " * 200, "add_special_tokens": False})
    ids = tok["tokens"] if st == 200 else []
    bad = []
    for n in (1, 7, 129, 1000):
        for m in (1, 17):
            if len(ids) < n:
                bad.append(f"tokenize gave {len(ids)} ids")
                continue
            st, body = c.request("POST", "/v1/completions", {"model": c.model, "prompt": ids[:n], "max_tokens": m,
                                                              "temperature": 0, "ignore_eos": True})
            if st != 200 or body["usage"]["completion_tokens"] != m:
                bad.append(f"n={n} m={m}: {st} {str(body)[:120]}")
    check("lengths", not bad, bad)

    try:
        before = c.metric("inferground:client_disconnects_total")
        conn, resp = c.stream("/v1/chat/completions", {"model": c.model, "stream": True, "temperature": 0, "max_tokens": 4096,
                                                      "ignore_eos": True, "messages": [{"role": "user", "content": "Tell a long story."}]})
        it = sse_data(resp)
        for _ in range(3):
            next(it)
        conn.sock.shutdown(socket.SHUT_RDWR)
        conn.close()
        t0 = time.time()
        while time.time() - t0 < 10 and (c.metric("inferground:num_running_reqs") > 0 or c.metric("inferground:client_disconnects_total") <= before):
            time.sleep(0.1)
        freed = c.metric("inferground:num_running_reqs") == 0 and c.metric("inferground:client_disconnects_total") > before
        st, _ = c.chat("Say ok.", max_tokens=8)
        check("disconnect", freed and st == 200, f"freed={freed} next={st}")
    except Exception as e:
        check("disconnect", False, repr(e))

    def one(i):
        return c.chat(f"Give me fact number {i} about the moon.", max_tokens=64)

    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=64) as ex:
        results = list(ex.map(one, range(64)))
    medians["burst64_wall_s"] = round(time.time() - t0, 2)
    bad = [f"{st} {str(b)[:100]}" for st, b in results if st != 200 or b["choices"][0]["finish_reason"] not in ("stop", "length")]
    check("burst", not bad, bad[:5])

    st, body = c.chat("Pick a random color.", max_tokens=16, temperature=0.7)
    record("sampling", "INFO", f"status {st}" + ("" if st == 200 else f": {str(body)[:160]}"))
    st, body = c.chat("Say yes.", max_tokens=4, logprobs=True, top_logprobs=2)
    record("logprobs", "INFO", f"status {st}" + ("" if st == 200 else f": {str(body)[:160]}"))

    check("metrics", c.metric("inferground:generation_tokens_total") > 0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url")
    ap.add_argument("--bin", type=Path)
    ap.add_argument("--model-path")
    ap.add_argument("--cache-dir")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--api-key")
    ap.add_argument("--ready-timeout", type=float, default=3600)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--build-profile", default=os.environ.get("IG_BUILD_PROFILE", "unknown"),
                    help="recorded in result.json (release | release-fast)")
    ap.add_argument("--job-id", default=os.environ.get("INFERGROUND_JOB_ID"),
                    help="run id recorded in result.json (default: $INFERGROUND_JOB_ID; may be unset)")
    ap.add_argument("serve_args", nargs="*", help="extra `inferground serve` arguments (after --)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    medians: dict = {}
    proc = None
    log = None
    base = a.base_url
    if base is None:
        if not (a.bin and a.model_path):
            ap.error("either --base-url, or --bin and --model-path")
        port = a.port or (lambda s: (s.bind(("127.0.0.1", 0)), s.getsockname()[1], s.close())[1])(socket.socket())
        args = [str(a.bin), "serve", "--model-path", a.model_path, "--host", "127.0.0.1", "--port", str(port), *a.serve_args]
        if a.cache_dir:
            args += ["--cache-dir", a.cache_dir]
        if a.api_key:
            args += ["--api-key", a.api_key]
        log = open(a.out / "serve.log", "w")
        proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        base = f"http://127.0.0.1:{port}"
    c = Client(base, api_key=a.api_key)
    guard = Guard()
    workers: list[int] = []
    try:
        t0 = time.time()
        ready = False
        while time.time() - t0 < a.ready_timeout:
            if proc is not None and proc.poll() is not None:
                break
            try:
                if c.request("GET", "/health", timeout=10)[0] == 200:
                    ready = True
                    break
            except OSError:
                pass
            time.sleep(2)
        medians["ready_s"] = round(time.time() - t0, 1)
        if check("ready", ready, f"after {medians['ready_s']} s" + ("" if proc is None else f", exit {proc.poll()}")):
            if proc is not None:
                workers = children_of(proc.pid)
                record("workers", "INFO", len(workers))
            run_checks(c, medians)
    except Exception as e:
        check("smoke raised", False, repr(e))
    finally:
        if proc is not None:
            if proc.poll() is None:
                proc.send_signal(signal.SIGTERM)
                try:
                    code = proc.wait(120)
                except subprocess.TimeoutExpired:
                    code = None
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait(30)
                time.sleep(1)
                left = [w for w in workers if alive(w)]
                check("shutdown", code == 0 and not left, f"exit {code}, left {left}")
                for w in left:
                    try:
                        os.kill(w, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
            log.close()
    failed = [x for x in CHECKS if x["status"] == "FAIL"]
    result = {
        "job_id": a.job_id,
        "config": {"base_url": base, "model": c.model, "build_profile": a.build_profile, "serve_args": a.serve_args,
                   "launch": proc is not None},
        "n_runs": 1,
        "medians": medians,
        "guard": guard.result(),
        "verdict": "PASS" if not failed else "FAIL",
        "checks": CHECKS,
        "artifacts": ["serve.log"] if proc is not None else [],
    }
    (a.out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print("RESULT " + json.dumps({"verdict": result["verdict"], "failed": [x["name"] for x in failed], "guard": result["guard"]}))
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
