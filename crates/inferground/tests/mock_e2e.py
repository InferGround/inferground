#!/usr/bin/env python3
"""CPU end-to-end check of `inferground serve` with the mock backend.

Build first:  ./build.sh --model mock --hw b200x8 --profile dev
Run:          CUDA_VISIBLE_DEVICES= nice -n 19 python3 crates/inferground/tests/mock_e2e.py

Starts the server on 127.0.0.1 only (free ports), exercises the protocol
surface and the lifecycle checks (workers exit with the frontend, SIGTERM
lets in-flight requests finish, a dead backend ends them with an error and
a non-zero exit) in their CPU form,
and kills every process it started. Standard library only. Exit status 0
means every check passed; each check prints PASS or FAIL.

Instance A (defaults): models, server info, worker process names, chat (plain, streaming per token,
stop strings, reasoning split, tool calls), completions (token-id prompt,
logprobs, echo), Anthropic messages (plain, streaming events, count_tokens),
tokenize/detokenize, metrics, error codes, abort, client disconnect, then
SIGKILL of one worker -> the server exits with status 1.
Instance B (--api-key, one running + one queued slot, slow tokens): auth,
a 600-connection burst answered only with 200 / 503, overload 503, SIGTERM
drains the in-flight request and exits 0.
Instance C: SIGKILL of the frontend -> all workers exit within 10 s.
Instance D (8 DP ranks): a 256-request burst of cold prompts spreads evenly
over the ranks (max - min <= 1) and the router's in-flight count returns to 0.
Instance E (slow tokens): a SIGTERM sent straight to a worker is ignored
(the server keeps answering); SIGTERM to the whole process group (Ctrl-C in
a terminal, a service manager stopping the unit) drains the in-flight
request and exits 0 instead of reporting a lost worker.
Instance F (the backend serves 1000 tokens of the profile's 32768): /v1/models, /tokenize,
/get_model_info and serve --print-config all report 1000, the start-up log says it was
lowered, and a prompt past 1000 tokens is refused with 400.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FIXTURE = ROOT / "crates/inferground-backend/fixtures/mock-weights"
RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append((name, ok, detail))
    print(f"{'PASS' if ok else 'FAIL'} {name}{'' if ok else ' :: ' + detail}", flush=True)
    return ok


def attempts(name: str, n: int, run) -> bool:
    """Timing-sensitive check: `run()` returns (ok, detail); retried up to `n`
    times, so a loaded shared runner does not fail it while a real defect
    (buffered streaming, connection resets) still fails every attempt."""
    for i in range(n):
        ok, detail = run()
        if ok or i == n - 1:
            return check(name, ok, detail + (f" (attempt {i + 1}/{n})" if i else ""))
        print(f"RETRY {name} :: {detail}", flush=True)
        time.sleep(1)
    return False


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def children(pid: int) -> list[int]:
    out = []
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            fields = (d / "stat").read_text().rsplit(")", 1)[1].split()
            if int(fields[1]) == pid:
                out.append(int(d.name))
        except (OSError, IndexError, ValueError):
            pass
    return out


def alive(pid: int) -> bool:
    try:
        state = (Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()[0]
        return state != "Z"
    except OSError:
        return False


class Server:
    def __init__(self, binary: Path, cache: Path, extra: list[str], config: str | None = None,
                 env: dict[str, str] | None = None):
        self.sse_comments = 0
        self.port = free_port()
        args = [str(binary), "serve", "--model-path", str(FIXTURE), "--cache-dir", str(cache),
                "--host", "127.0.0.1", "--port", str(self.port), "--shutdown-timeout", "10s", *extra]
        if config is not None:
            cfg = cache / f"cfg-{self.port}.toml"
            cfg.write_text(config)
            args += ["--config", str(cfg)]
        self.args = args
        self.env = dict(os.environ, CUDA_VISIBLE_DEVICES="", **(env or {}))
        env = self.env
        self.log = open(cache / f"server-{self.port}.log", "w")
        self.proc = subprocess.Popen(["nice", "-n", "19", *args], env=env, stdout=self.log, stderr=subprocess.STDOUT,
                                     start_new_session=True)
        self.workers: list[int] = []

    def wait_ready(self, timeout: float = 60) -> bool:
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.proc.poll() is not None:
                return False
            try:
                if self.get("/health")[0] == 200:
                    # nice execs inferground, so proc.pid is the frontend itself.
                    self.workers = children(self.proc.pid)
                    return True
            except OSError:
                pass
            time.sleep(0.2)
        return False

    def conn(self, timeout: float = 30) -> http.client.HTTPConnection:
        return http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)

    def request(self, method: str, path: str, body=None, headers=None, timeout: float = 30):
        c = self.conn(timeout)
        h = {"Content-Type": "application/json", **(headers or {})}
        data = body if isinstance(body, (bytes, str)) or body is None else json.dumps(body)
        c.request(method, path, body=data, headers=h)
        r = c.getresponse()
        raw = r.read()
        c.close()
        try:
            return r.status, json.loads(raw) if raw else None
        except json.JSONDecodeError:
            return r.status, raw.decode(errors="replace")

    def get(self, path: str, headers=None):
        return self.request("GET", path, headers=headers)

    def post(self, path: str, body, headers=None):
        return self.request("POST", path, body, headers)

    def stream(self, path: str, body, headers=None):
        """Yield (arrival time, event name, data string) for each SSE event."""
        c = self.conn(60)
        c.request("POST", path, body=json.dumps(body), headers={"Content-Type": "application/json", **(headers or {})})
        r = c.getresponse()
        if r.status != 200:
            raise RuntimeError(f"stream status {r.status}: {r.read()[:200]!r}")
        event = None
        data: list[str] = []
        for raw in r:
            line = raw.decode().rstrip("\r\n")
            if line.startswith(":"):
                # SSE comments (keep-alives); counted: SGLang sends none and
                # line-by-line JSON clients (bench_serving) fail on them.
                self.sse_comments += 1
                continue
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                data.append(line[5:].lstrip())
            elif line == "" and data:
                yield time.time(), event, "\n".join(data)
                event, data = None, []
        c.close()

    def metric(self, name: str) -> float:
        _, text = self.get("/metrics")
        total = 0.0
        for line in str(text).splitlines():
            if line.startswith(name + "{") or line.startswith(name + " "):
                total += float(line.rsplit(" ", 1)[1])
        return total

    def stop(self) -> None:
        if self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            self.proc.wait(10)
        for w in self.workers:
            try:
                os.kill(w, signal.SIGKILL)
            except ProcessLookupError:
                pass
        self.log.close()


def check_process_names(s: Server) -> None:
    """Workers carry the model's name as argv[0] (ps, nvidia-smi) and as comm (top, pgrep);
    the front end keeps its own name."""
    def comm(pid: int) -> str:
        return (Path("/proc") / str(pid) / "comm").read_text().strip()

    def argv(pid: int) -> list[str]:
        return (Path("/proc") / str(pid) / "cmdline").read_bytes().rstrip(b"\0").decode().split("\0")

    seen = [(comm(p), argv(p)[:2]) for p in s.workers]
    check("worker process names", bool(seen) and all(c == "mock-worker" and a == ["mock-worker", "worker"] for c, a in seen),
          f"workers {seen}")
    check("front end process name", comm(s.proc.pid) == "inferground", comm(s.proc.pid))


def chat(text: str, **kw) -> dict:
    return {"model": "mock", "messages": [{"role": "user", "content": text}], "temperature": 0, **kw}


def instance_a(s: Server) -> None:
    st, body = s.get("/v1/models")
    check("models", st == 200 and body["data"][0]["id"] == "mock", str(body))
    st, body = s.get("/get_server_info")
    check("server_info", st == 200 and body.get("model") == "mock" and "capabilities" in body, str(body)[:300])
    check_process_names(s)
    check("health_generate", s.get("/health_generate")[0] == 200)

    st, body = s.post("/v1/chat/completions", chat("hello world"))
    ok = st == 200 and body["choices"][0]["message"]["content"] == "hello world" and body["choices"][0]["finish_reason"] == "stop"
    check("chat non-stream echo", ok, str(body)[:300])
    if st == 200:
        u = body["usage"]
        check("chat usage", u["prompt_tokens"] > 0 and u["completion_tokens"] == 11 and
              u["total_tokens"] == u["prompt_tokens"] + 11 and "cached_tokens" in u["prompt_tokens_details"], str(u))

    def stream_once():
        t0 = time.time()
        ev = list(s.stream("/v1/chat/completions", chat("abcdefghij", stream=True, ignore_eos=True, max_tokens=60,
                                                        stream_options={"include_usage": True})))
        return t0, ev

    t0, events = stream_once()
    datas = [d for _, _, d in events]
    chunks = [json.loads(d) for d in datas if d != "[DONE]"]
    content = [c for c in chunks if c["choices"] and c["choices"][0]["delta"].get("content")]
    check("stream ends with [DONE]", datas[-1] == "[DONE]", datas[-1])
    check("stream is per token", len(content) >= 30, f"{len(content)} content chunks for 60 tokens")
    def first_chunk_early(t0, events):
        first = next(t for t, _, d in events if d != "[DONE]" and json.loads(d)["choices"] and json.loads(d)["choices"][0]["delta"].get("content"))
        return first - t0 < (events[-1][0] - t0) / 2, f"first {first - t0:.3f}s total {events[-1][0] - t0:.3f}s"

    if content:
        timed = [(t0, events)]
        attempts("stream first chunk arrives early", 3,
                 lambda: first_chunk_early(*(timed.pop() if timed else stream_once())))
    fin = [c["choices"][0]["finish_reason"] for c in chunks if c["choices"] and c["choices"][0]["finish_reason"]]
    check("stream finish length", fin == ["length"], str(fin))
    usage = [c["usage"] for c in chunks if c.get("usage")]
    check("stream include_usage", usage and usage[-1]["completion_tokens"] == 60, str(usage))
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])
    check("stream text", text == ("abcdefghij" * 6), text)
    check("stream has no SSE comment lines (no keep-alive, as SGLang)", s.sse_comments == 0, str(s.sse_comments))

    st, body = s.post("/v1/chat/completions", chat("abcSTOPdef", stop=["STOP"]))
    ok = st == 200 and body["choices"][0]["message"]["content"] == "abc" and body["choices"][0].get("matched_stop") == "STOP"
    check("stop string", ok, str(body)[:300])
    events = list(s.stream("/v1/chat/completions", chat("abcSTOPdef", stop=["STOP"], stream=True)))
    text = "".join(json.loads(d)["choices"][0]["delta"].get("content", "") for _, _, d in events if d != "[DONE]" and json.loads(d)["choices"])
    check("stop string streamed (held back)", text == "abc", text)

    st, body = s.post("/v1/chat/completions", chat("<think>plan</think>answer", chat_template_kwargs={"enable_thinking": True}))
    m = body["choices"][0]["message"] if st == 200 else {}
    check("reasoning split", m.get("reasoning_content") == "plan" and m.get("content") == "answer", str(body)[:300])
    # The top-level reasoning_effort sets the thinking switch (SGLang
    # normalize_reasoning_inputs): "none" turns the split off.
    st, body = s.post("/v1/chat/completions", chat("<think>plan</think>answer", reasoning_effort="none"))
    m = body["choices"][0]["message"] if st == 200 else {}
    check("reasoning_effort none: no split", not m.get("reasoning_content") and m.get("content") == "<think>plan</think>answer",
          str(body)[:300])

    tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]
    call = '<tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}</tool_call>'
    st, body = s.post("/v1/chat/completions", chat(call, tools=tools))
    ch = body["choices"][0] if st == 200 else {}
    tc = (ch.get("message") or {}).get("tool_calls") or []
    check("tool call", ch.get("finish_reason") == "tool_calls" and tc and tc[0]["function"]["name"] == "get_weather"
          and json.loads(tc[0]["function"]["arguments"]) == {"city": "Paris"}, str(body)[:400])
    events = list(s.stream("/v1/chat/completions", chat(call, tools=tools, stream=True)))
    deltas = [json.loads(d)["choices"][0]["delta"] for _, _, d in events if d != "[DONE]" and json.loads(d)["choices"]]
    names = [t["function"].get("name") for d in deltas for t in d.get("tool_calls", [])]
    check("tool call streamed", "get_weather" in names, str(deltas)[:400])

    ids = [ord(c) + 4 for c in "xyz"]
    st, body = s.post("/v1/completions", {"model": "mock", "prompt": ids, "max_tokens": 3, "temperature": 0, "logprobs": 2})
    ch = body["choices"][0] if st == 200 else {}
    lp = ch.get("logprobs") or {}
    check("completions token-id prompt", ch.get("text") == "xyz", str(body)[:300])
    check("completions logprobs", len(lp.get("tokens", [])) == 3 and all(len(t) == 2 for t in lp.get("top_logprobs", [])), str(lp))
    st, body = s.post("/v1/completions", {"model": "mock", "prompt": "ab", "max_tokens": 2, "echo": True, "temperature": 0})
    # The prompt gets a BOS (skipped on decode), so the echo is "ab" + "a".
    check("completions echo", st == 200 and body["choices"][0]["text"] == "aba", str(body)[:300])

    # temperature 0: the fixture's generation_config defaults to 1.0 (sampled echo).
    st, body = s.post("/v1/messages", {"model": "mock", "max_tokens": 64, "temperature": 0,
                                       "messages": [{"role": "user", "content": "hi there"}]})
    ok = st == 200 and body["type"] == "message" and body["content"][0] == {"type": "text", "text": "hi there"} and body["stop_reason"] == "end_turn"
    check("messages non-stream", ok, str(body)[:300])
    events = list(s.stream("/v1/messages", {"model": "mock", "max_tokens": 64, "stream": True, "temperature": 0,
                                             "messages": [{"role": "user", "content": "hi there"}]}))
    names = [e for _, e, _ in events]
    streamed = "".join(json.loads(d)["delta"].get("text", "") for _, e, d in events if e == "content_block_delta")
    check("messages stream text", streamed == "hi there", streamed)
    check("messages stream events", names[0] == "message_start" and names[-1] == "message_stop" and
          "content_block_delta" in names and "message_delta" in names, str(names))
    st, body = s.post("/v1/messages/count_tokens", {"model": "mock", "messages": [{"role": "user", "content": "hi"}]})
    check("messages count_tokens", st == 200 and body["input_tokens"] > 0, str(body))

    st, body = s.post("/tokenize", {"prompt": "hello", "add_special_tokens": False})
    st2, body2 = s.post("/detokenize", {"tokens": body["tokens"] if st == 200 else []})
    check("tokenize/detokenize", st == 200 and body["count"] == 5 and st2 == 200 and body2["text"] == "hello", f"{body} {body2}")

    for name, path, req, want in [
        ("400 bad json", "/v1/chat/completions", b"{not json", 400),
        ("400 max_tokens too large", "/v1/chat/completions", chat("x", max_tokens=10**6), 400),
        ("400 n > 1", "/v1/chat/completions", chat("x", n=2), 400),
        ("400 structured output unavailable", "/v1/chat/completions", chat("x", response_format={"type": "json_object"}), 400),
        ("404 unknown model", "/v1/chat/completions", {**chat("x"), "model": "nope"}, 404),
        ("400 top_logprobs too large", "/v1/chat/completions", chat("x", logprobs=True, top_logprobs=99), 400),
        # 800k token ids (2.4 MB, past axum's default 2 MiB body limit): the
        # length check answers, as SGLang does, not the body limit.
        ("400 prompt past max_model_len in a large body", "/v1/completions",
         {"model": "mock", "prompt": [10] * 800_000, "max_tokens": 1}, 400),
    ]:
        st, body = s.post(path, req)
        check(name, st == want and isinstance(body, dict) and "error" in body, f"{st} {str(body)[:200]}")

    # A body past the limit (16 B x max_model_len + 16 MiB) is refused with 413
    # and an OpenAI error body; the server may also close the socket early.
    try:
        st, body = s.request("POST", "/v1/chat/completions", b'{"model": "mock", "messages": [{"role": "user", "content": "'
                             + b"a" * (48 << 20) + b'"}]}', timeout=120)
        ok, detail = st == 413 and isinstance(body, dict) and body.get("error", {}).get("code") == 413, f"{st} {str(body)[:200]}"
    except OSError as e:  # broken pipe / reset while the body was still being sent
        ok, detail = True, f"closed: {type(e).__name__}"
    check("413 oversized body with an error body", ok, detail)
    check("health after an oversized body", s.get("/health")[0] == 200)

    check("metrics", s.metric("inferground:generation_tokens_total") > 0)

    # Abort through the API.
    gen = s.stream("/v1/chat/completions", chat("aaaa", stream=True, ignore_eos=True, max_tokens=20000))
    first = json.loads(next(gen)[2])
    st, body = s.post("/abort_request", {"rid": first["id"]})
    fin = None
    for _, _, d in gen:
        if d != "[DONE]":
            c = json.loads(d)
            if c["choices"] and c["choices"][0]["finish_reason"]:
                fin = c["choices"][0]["finish_reason"]
    check("abort_request", st == 200 and body["aborted"] == 1 and fin == "abort", f"{body} finish={fin}")

    # Client disconnect cancels the request.
    before = s.metric("inferground:client_disconnects_total")
    c = s.conn()
    c.request("POST", "/v1/chat/completions", body=json.dumps(chat("bbbb", stream=True, ignore_eos=True, max_tokens=20000)),
              headers={"Content-Type": "application/json"})
    r = c.getresponse()
    r.read1(64)
    c.sock.shutdown(socket.SHUT_RDWR)
    c.close()
    t0 = time.time()
    while time.time() - t0 < 5 and (s.metric("inferground:num_running_reqs") > 0 or s.metric("inferground:client_disconnects_total") <= before):
        time.sleep(0.05)
    check("disconnect cancels", s.metric("inferground:client_disconnects_total") > before and s.metric("inferground:num_running_reqs") == 0,
          f"disconnects {s.metric('inferground:client_disconnects_total')} running {s.metric('inferground:num_running_reqs')}")

    # Worker failure: in-flight request ends with an error, process exits 1.
    gen = s.stream("/v1/chat/completions", chat("cccc", stream=True, ignore_eos=True, max_tokens=20000))
    next(gen)
    workers = [w for w in s.workers if alive(w)]
    if not check("two mock workers running", len(workers) == 2, str(s.workers)):
        return
    os.kill(workers[0], signal.SIGKILL)
    fin = None
    try:
        for _, _, d in gen:
            if d != "[DONE]":
                c = json.loads(d)
                if c["choices"] and c["choices"][0]["finish_reason"]:
                    fin = c["choices"][0]["finish_reason"]
    except (OSError, http.client.HTTPException):
        pass
    check("worker death ends in-flight request with error", fin == "error", str(fin))
    try:
        code = s.proc.wait(15)
    except subprocess.TimeoutExpired:
        code = None
    check("worker death -> exit status 1", code == 1, str(code))
    time.sleep(0.5)
    check("no worker left after exit", not any(alive(w) for w in s.workers), str([w for w in s.workers if alive(w)]))


def instance_b(s: Server) -> None:
    key = {"Authorization": "Bearer sekret"}
    st, _ = s.get("/v1/models")
    check("401 without api key", st == 401, str(st))
    check("api key accepted", s.get("/v1/models", key)[0] == 200)
    check("x-api-key accepted", s.get("/v1/models", {"x-api-key": "sekret"})[0] == 200)
    check("health exempt from api key", s.get("/health")[0] == 200)

    # A burst far beyond capacity (and beyond std's 128 listen backlog) must
    # get an HTTP answer for every request, 200 or 503, never a reset.
    n_burst = 600

    def burst():
        barrier = threading.Barrier(n_burst)
        outcomes: list[str] = []
        lock = threading.Lock()

        def burst_one():
            try:
                barrier.wait(30)
                st, _ = s.request("POST", "/v1/chat/completions", chat("x", max_tokens=1), key, timeout=60)
                out = str(st)
            except Exception as e:  # connection reset, timeout, ...
                out = type(e).__name__
            with lock:
                outcomes.append(out)

        threads = [threading.Thread(target=burst_one, daemon=True) for _ in range(n_burst)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(90)
        tally = {k: outcomes.count(k) for k in sorted(set(outcomes))}
        return len(outcomes) == n_burst and set(tally) <= {"200", "503"} and tally.get("503", 0) > 0, str(tally)

    attempts("overload burst answers every request with 200 or 503", 2, burst)

    # One running slot and one queue slot: the third request is rejected.
    # Start the holders one at a time: a request counts as queued until the
    # scheduler's next step admits it, so two back-to-back submits can
    # reject the second one.
    holder_errors: list[str] = []

    def hold():
        try:
            for _ in s.stream("/v1/chat/completions", chat("dddd", stream=True, ignore_eos=True, max_tokens=20000), key):
                pass
        except Exception as e:  # reported below
            holder_errors.append(repr(e))

    def wait_load(running: int, queued: int, timeout: float = 15) -> bool:
        t0 = time.time()
        while time.time() - t0 < timeout:
            if s.metric("inferground:num_running_reqs") == running and s.metric("inferground:num_queue_reqs") == queued:
                return True
            time.sleep(0.02)
        return False

    threading.Thread(target=hold, daemon=True).start()
    ok1 = wait_load(1, 0)
    threading.Thread(target=hold, daemon=True).start()
    ok2 = wait_load(1, 1)
    check("one running + one queued", ok1 and ok2 and not holder_errors, f"{ok1} {ok2} {holder_errors}")
    st, body = s.request("POST", "/v1/chat/completions", chat("x", max_tokens=1), key, timeout=5)
    check("503 when the queue is full", st == 503, f"{st} {body}")
    s.post("/abort_request", {"abort_all": True}, key)
    check("abort_all empties the backend", wait_load(0, 0), "load did not drop to zero")

    # SIGTERM drains: the in-flight request completes, exit 0.
    result = {}

    def run():
        result["r"] = s.post("/v1/chat/completions", chat("eeee", ignore_eos=True, max_tokens=30), key)

    t = threading.Thread(target=run)
    t.start()
    time.sleep(0.2)
    os.kill(s.proc.pid, signal.SIGTERM)
    t.join(30)
    st, body = result.get("r", (None, None))
    check("SIGTERM drains in-flight request", st == 200 and body["choices"][0]["finish_reason"] == "length"
          and body["usage"]["completion_tokens"] == 30, f"{st} {str(body)[:200]}")
    try:
        code = s.proc.wait(20)
    except subprocess.TimeoutExpired:
        code = None
    check("SIGTERM -> exit status 0", code == 0, str(code))
    time.sleep(0.5)
    check("no worker left after SIGTERM", not any(alive(w) for w in s.workers), str(s.workers))


def instance_c(s: Server) -> None:
    workers = [w for w in s.workers if alive(w)]
    os.kill(s.proc.pid, signal.SIGKILL)
    s.proc.wait(10)
    t0 = time.time()
    while time.time() - t0 < 10 and any(alive(w) for w in workers):
        time.sleep(0.1)
    check("frontend SIGKILL -> workers exit within 10 s", workers and not any(alive(w) for w in workers),
          f"{[w for w in workers if alive(w)]} after {time.time() - t0:.1f}s")


def instance_e(s: Server) -> None:
    workers = [w for w in s.workers if alive(w)]
    if not check("E: two mock workers running", len(workers) == 2, str(s.workers)):
        return
    # Workers ignore stop signals; only the frontend decides when they end.
    os.kill(workers[0], signal.SIGTERM)
    time.sleep(0.5)
    check("direct SIGTERM leaves the worker running", alive(workers[0]), str(workers[0]))
    st, body = s.post("/v1/chat/completions", chat("ff", max_tokens=2))
    check("server answers after a worker got SIGTERM", st == 200, f"{st} {str(body)[:200]}")

    # SIGTERM to the process group reaches the frontend and the workers at once.
    result = {}

    def run():
        result["r"] = s.post("/v1/chat/completions", chat("gggg", ignore_eos=True, max_tokens=30))

    t = threading.Thread(target=run)
    t.start()
    time.sleep(0.2)
    os.killpg(s.proc.pid, signal.SIGTERM)
    t.join(30)
    st, body = result.get("r", (None, None))
    check("group SIGTERM drains in-flight request", st == 200 and body["choices"][0]["finish_reason"] == "length"
          and body["usage"]["completion_tokens"] == 30, f"{st} {str(body)[:200]}")
    try:
        code = s.proc.wait(20)
    except subprocess.TimeoutExpired:
        code = None
    check("group SIGTERM -> exit status 0", code == 0, str(code))
    s.log.flush()
    log = Path(s.log.name).read_text(errors="replace")
    check("group SIGTERM is not reported as a worker failure", "worker rank" not in log,
          next((l for l in log.splitlines() if "worker rank" in l), ""))
    time.sleep(0.5)
    check("no worker left after group SIGTERM", not any(alive(w) for w in s.workers), str(s.workers))


SERVED_LEN = 1000


def instance_f(s: Server) -> None:
    st, body = s.get("/v1/models")
    check("served length: /v1/models", st == 200 and body["data"][0]["max_model_len"] == SERVED_LEN, str(body)[:300])
    st, body = s.post("/tokenize", {"prompt": "hello", "add_special_tokens": False})
    check("served length: /tokenize", st == 200 and body["max_model_len"] == SERVED_LEN, str(body)[:300])
    st, body = s.get("/get_model_info")
    check("served length: /get_model_info", st == 200 and body["max_model_len"] == SERVED_LEN, str(body)[:300])
    st, body = s.post("/v1/completions", {"model": "mock", "prompt": [10] * (SERVED_LEN + 1), "max_tokens": 1})
    check("served length: longer prompt refused", st == 400, str(body)[:300])
    out = subprocess.run(["nice", "-n", "19", *s.args, "--print-config"], env=s.env, capture_output=True,
                         text=True, timeout=60)
    cfg = json.loads(out.stdout) if out.returncode == 0 else {}
    check("served length: --print-config", cfg.get("max_model_len") == SERVED_LEN and
          cfg.get("max_model_len_limit") == 32768, (out.stdout + out.stderr)[:300])
    s.log.flush()
    log = Path(s.log.name).read_text()
    check("served length: start-up line", f"max_model_len lowered from 32768 to {SERVED_LEN}" in log, log[-300:])


def per_rank(s: Server, name: str) -> dict[int, float]:
    """Samples `name{...rank="r"...} v` of /metrics, by rank."""
    _, text = s.get("/metrics")
    out: dict[int, float] = {}
    for line in str(text).splitlines():
        if line.startswith(name + "{") and 'rank="' in line:
            r = int(line.split('rank="', 1)[1].split('"', 1)[0])
            out[r] = out.get(r, 0.0) + float(line.rsplit(" ", 1)[1])
    return out


def instance_d(s: Server) -> None:
    # DP routing: a burst of cold prompts (no shared prefix) over 8 ranks is
    # spread evenly (the router counts a request when it picks the rank, not
    # when the backend's load snapshot catches up), and every unit comes back.
    n = 256
    # The counters are cumulative and the start-up warmup already submitted a
    # request: judge the burst by the difference.
    sub0 = per_rank(s, "inferground:mock_rank_submitted_total")
    barrier = threading.Barrier(n)
    statuses: list = []
    lock = threading.Lock()

    def one(i: int) -> None:
        # Token-id prompts with a distinct first token (4..259 of the mock's
        # 260): no chat template, so no shared prefix to route by affinity.
        prompt = [4 + i, 10 + i % 7, 20 + i % 11, 30]
        try:
            barrier.wait(30)
            st, _ = s.post("/v1/completions", {"model": "mock", "prompt": prompt, "max_tokens": 40,
                                                "ignore_eos": True, "temperature": 0})
        except Exception as e:  # reported below
            st = type(e).__name__
        with lock:
            statuses.append(st)

    threads = [threading.Thread(target=one, args=(i,), daemon=True) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(120)
    check("DP burst: every request 200", len(statuses) == n and set(statuses) == {200}, str(sorted(set(map(str, statuses)))))
    total = per_rank(s, "inferground:mock_rank_submitted_total")
    sub = {r: total[r] - sub0.get(r, 0.0) for r in total}
    spread = (max(sub.values()) - min(sub.values())) if len(sub) == 8 else None
    check("DP burst spread over 8 ranks (max - min <= 1)", spread is not None and spread <= 1 and sum(sub.values()) == n,
          f"burst {sub} (before {sub0})")
    t0 = time.time()
    while time.time() - t0 < 10 and sum(per_rank(s, "inferground:router_in_flight").values()) > 0:
        time.sleep(0.05)
    inflight = per_rank(s, "inferground:router_in_flight")
    check("DP router in-flight back to 0", len(inflight) == 8 and sum(inflight.values()) == 0, str(inflight))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", type=Path, default=ROOT / "target/debug/inferground")
    ap.add_argument("--keep", action="store_true", help="keep the temporary directory (logs)")
    args = ap.parse_args()
    if not args.bin.exists():
        print(f"{args.bin} not found; run ./build.sh --model mock --hw b200x8 --profile dev", file=sys.stderr)
        return 2
    tmp = Path(tempfile.mkdtemp(prefix="ig-mock-e2e-"))
    servers: list[Server] = []
    try:
        for name, extra, cfg, fn, env in [
            ("A", [], None, instance_a, None),
            ("B", ["--api-key", "sekret", "--max-queued-requests", "1"],
             "[scheduler]\nmax_running = 1\ntoken_latency_ms = 20\n", instance_b, None),
            ("C", [], None, instance_c, None),
            ("D", ["--max-queued-requests", "1024"],
             "[scheduler]\ndp_ranks = 8\nmax_running = 512\ntoken_latency_ms = 20\n", instance_d, None),
            ("E", [], "[scheduler]\ntoken_latency_ms = 20\n", instance_e, None),
            ("F", [], None, instance_f, {"IG_MOCK_SERVED_MAX_MODEL_LEN": str(SERVED_LEN)}),
        ]:
            s = Server(args.bin, tmp, extra, cfg, env)
            servers.append(s)
            if not check(f"instance {name} ready", s.wait_ready(), f"see {s.log.name}"):
                continue
            try:
                fn(s)
            except Exception as e:  # report and continue with the next instance
                check(f"instance {name} raised", False, repr(e))
    finally:
        for s in servers:
            s.stop()
    failed = [r for r in RESULTS if not r[1]]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed; logs in {tmp}")
    if not args.keep and not failed:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
