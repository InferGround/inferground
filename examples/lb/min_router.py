#!/usr/bin/env python3
"""A minimal load-aware router in front of several InferGround servers.

It shows how a scheduler reads InferGround's /metrics: every 200 ms it scrapes
each server, sums the waiting requests over the data-parallel ranks and takes
the fullest rank's KV use. A request goes to the server with the fewest waiting
requests (plus those this router sent since the last scrape) among the servers
whose KV use is under --kv-limit. With --prefix-affinity, requests whose
prompts start alike prefer the same server, so its prefix cache is reused,
unless that server is loaded well above the others.

The names read are the vLLM ones the servers expose by default
(--metrics-compat vllm), with the inferground: names as a fallback.

Standard library only. Responses, streamed ones included, are passed through
as they arrive.

Usage:
  min_router.py --backend http://host-a:30000 --backend http://host-b:30000 [--port 8000]
                [--policy least-waiting|round-robin] [--prefix-affinity] [--kv-limit 0.9]
  min_router.py --self-test
"""

import argparse
import hashlib
import http.client
import itertools
import json
import sys
import threading
import time
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

WAITING = ("vllm:num_requests_waiting", "inferground:num_requests_waiting")
RUNNING = ("vllm:num_requests_running", "inferground:num_requests_running")
KV_USE = ("vllm:kv_cache_usage_perc", "inferground:kv_cache_usage_perc")
HOP_BY_HOP = {"connection", "keep-alive", "transfer-encoding", "te", "trailer", "upgrade", "proxy-connection"}


def parse_metrics(text):
    """Waiting (sum over ranks), running (sum) and KV use (max) from a /metrics text.

    Each figure comes from the first name of its tuple found in the text.
    """
    samples = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        name = line.split("{", 1)[0].split(" ", 1)[0]
        try:
            value = float(line.rsplit(" ", 1)[1])
        except (IndexError, ValueError):
            continue
        samples.setdefault(name, []).append(value)

    def pick(names, combine):
        for n in names:
            if n in samples:
                return combine(samples[n])
        return None

    return {"waiting": pick(WAITING, sum), "running": pick(RUNNING, sum), "kv_use": pick(KV_USE, max)}


class Backend:
    def __init__(self, url):
        self.url = url.rstrip("/")
        u = urllib.parse.urlsplit(self.url)
        self.host, self.port = u.hostname, u.port or 80
        self.waiting = 0.0
        self.running = 0.0
        self.kv_use = 0.0
        self.up = False
        self.sent_since_scrape = 0

    def score(self):
        return self.waiting + self.sent_since_scrape


class Router:
    def __init__(self, urls, policy="least-waiting", prefix_affinity=False, kv_limit=0.9, prefix_chars=2048, slack=4):
        self.backends = [Backend(u) for u in urls]
        self.policy = policy
        self.prefix_affinity = prefix_affinity
        self.kv_limit = kv_limit
        self.prefix_chars = prefix_chars
        self.slack = slack
        self.lock = threading.Lock()
        self.rr = itertools.cycle(range(len(self.backends)))

    def update(self, backend, figures):
        with self.lock:
            backend.up = figures is not None
            if figures:
                backend.waiting = figures["waiting"] or 0.0
                backend.running = figures["running"] or 0.0
                backend.kv_use = figures["kv_use"] or 0.0
            backend.sent_since_scrape = 0

    def scrape_once(self, timeout=2.0):
        for b in self.backends:
            try:
                with urllib.request.urlopen(b.url + "/metrics", timeout=timeout) as r:
                    self.update(b, parse_metrics(r.read().decode("utf-8", "replace")))
            except OSError:
                self.update(b, None)

    def scrape_forever(self, interval):
        while True:
            self.scrape_once()
            time.sleep(interval)

    def choose(self, body):
        """The backend for a request body (bytes)."""
        with self.lock:
            if self.policy == "round-robin":
                b = self.backends[next(self.rr)]
            else:
                live = [b for b in self.backends if b.up] or self.backends
                room = [b for b in live if b.kv_use < self.kv_limit] or live
                b = min(room, key=lambda x: (x.score(), x.running))
                if self.prefix_affinity:
                    key = prompt_prefix(body, self.prefix_chars)
                    if key:
                        # Rendezvous hashing: the same prefix picks the same server
                        # while the set of servers stays the same.
                        best = max(live, key=lambda x: hashlib.sha256((x.url + "\0" + key).encode()).digest())
                        if best in room and best.score() <= b.score() + self.slack:
                            b = best
            b.sent_since_scrape += 1
            return b

    def state(self):
        with self.lock:
            return [
                {"url": b.url, "up": b.up, "waiting": b.waiting, "running": b.running, "kv_use": b.kv_use,
                 "sent_since_scrape": b.sent_since_scrape}
                for b in self.backends
            ]


def prompt_prefix(body, n):
    """The first n characters of the prompt of an OpenAI or Anthropic request body."""
    try:
        req = json.loads(body or b"{}")
    except ValueError:
        return ""
    if not isinstance(req, dict):
        return ""
    parts = []
    if isinstance(req.get("system"), str):
        parts.append(req["system"])
    for m in req.get("messages") or []:
        content = m.get("content") if isinstance(m, dict) else None
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            parts.extend(p.get("text", "") for p in content if isinstance(p, dict))
        if sum(len(p) for p in parts) >= n:
            break
    if isinstance(req.get("prompt"), str):
        parts.append(req["prompt"])
    return "\n".join(parts)[:n]


class Server(ThreadingHTTPServer):
    # Clients open many connections at once; the default backlog of 5 resets them.
    request_queue_size = 1024
    daemon_threads = True


def make_handler(router):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        def do_GET(self):
            if self.path == "/router/state":
                body = json.dumps(router.state()).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.forward(b"")

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            self.forward(self.rfile.read(length))

        def forward(self, body):
            b = router.choose(body)
            headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP_BY_HOP and k.lower() != "host"}
            conn = http.client.HTTPConnection(b.host, b.port, timeout=3600)
            try:
                conn.request(self.command, self.path, body=body or None, headers=headers)
                resp = conn.getresponse()
            except OSError as e:
                conn.close()
                self.send_error(502, f"backend {b.url}: {e}")
                return
            self.send_response(resp.status)
            for k, v in resp.getheaders():
                if k.lower() not in HOP_BY_HOP and k.lower() != "content-length":
                    self.send_header(k, v)
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            try:
                while True:
                    chunk = resp.read1(65536)
                    if not chunk:
                        break
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
            except OSError:
                pass  # the client went away; closing the backend connection cancels the request
            finally:
                conn.close()

    return Handler


def self_test():
    text = "\n".join([
        "# TYPE vllm:num_requests_waiting gauge",
        'vllm:num_requests_waiting{model_name="m",engine="0"} 2',
        'vllm:num_requests_waiting{model_name="m",engine="1"} 3',
        'vllm:num_requests_running{model_name="m",engine="0"} 7',
        'vllm:kv_cache_usage_perc{model_name="m",engine="0"} 0.25',
        'vllm:kv_cache_usage_perc{model_name="m",engine="1"} 0.5',
        'inferground:num_requests_waiting{model_name="m",engine="0"} 99',
    ])
    assert parse_metrics(text) == {"waiting": 5.0, "running": 7.0, "kv_use": 0.5}, parse_metrics(text)
    fallback = 'inferground:num_requests_waiting{model_name="m",engine="0"} 4\n'
    assert parse_metrics(fallback) == {"waiting": 4.0, "running": None, "kv_use": None}

    r = Router(["http://a:1", "http://b:2"])
    a, b = r.backends
    r.update(a, {"waiting": 5, "running": 1, "kv_use": 0.1})
    r.update(b, {"waiting": 1, "running": 9, "kv_use": 0.95})
    assert r.choose(b"{}") is a, "a server over the KV limit is avoided"
    r.update(a, {"waiting": 5, "running": 1, "kv_use": 0.1})
    r.update(b, {"waiting": 1, "running": 9, "kv_use": 0.2})
    assert r.choose(b"{}") is b
    # Requests sent since the last scrape count as waiting: b takes the next
    # three, then the two alternate.
    picks = [r.choose(b"{}") for _ in range(5)]
    assert picks[:3] == [b, b, b] and {picks[3], picks[4]} == {a, b}, [x.url for x in picks]

    p = Router(["http://a:1", "http://b:2", "http://c:3"], prefix_affinity=True)
    for x in p.backends:
        p.update(x, {"waiting": 0, "running": 0, "kv_use": 0.0})
    body = json.dumps({"messages": [{"role": "user", "content": "the same long system prompt"}]}).encode()
    first = p.choose(body)
    assert all(p.choose(body) is first for _ in range(3)), "the same prefix sticks while load allows"
    p.update(first, {"waiting": 50, "running": 0, "kv_use": 0.0})
    assert p.choose(body) is not first, "a loaded preferred server is left"
    assert prompt_prefix(b'{"prompt": "abc"}', 2) == "ab" and prompt_prefix(b"[1]", 5) == ""

    # End to end: two fake servers, one streaming, behind the router.
    def fake(name, waiting):
        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):
                pass

            def do_GET(self):
                body = f'vllm:num_requests_waiting{{engine="0"}} {waiting}\n'.encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                for i in range(3):
                    self.wfile.write(f"data: {name}{i}\n\n".encode())
                    self.wfile.flush()
                self.close_connection = True

        s = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=s.serve_forever, daemon=True).start()
        return s

    busy, idle = fake("busy", 9), fake("idle", 0)
    router = Router([f"http://127.0.0.1:{s.server_address[1]}" for s in (busy, idle)])
    router.scrape_once()
    front = Server(("127.0.0.1", 0), make_handler(router))
    threading.Thread(target=front.serve_forever, daemon=True).start()
    conn = http.client.HTTPConnection("127.0.0.1", front.server_address[1], timeout=10)
    conn.request("POST", "/v1/chat/completions", body=b"{}", headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    assert resp.status == 200 and resp.read() == b"data: idle0\n\ndata: idle1\n\ndata: idle2\n\n"
    conn.request("GET", "/router/state")
    state = json.loads(conn.getresponse().read())
    assert [s["waiting"] for s in state] == [9.0, 0.0] and all(s["up"] for s in state), state
    for s in (busy, idle, front):
        s.shutdown()
    print("MIN_ROUTER_SELF_TEST_OK")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--backend", action="append", default=[], help="an InferGround server URL (repeat)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--policy", choices=["least-waiting", "round-robin"], default="least-waiting")
    ap.add_argument("--prefix-affinity", action="store_true", help="send prompts that start alike to the same server")
    ap.add_argument("--kv-limit", type=float, default=0.9, help="skip servers whose fullest rank uses this share of KV")
    ap.add_argument("--poll-ms", type=int, default=200)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return 0
    if not args.backend:
        ap.error("give at least one --backend")
    router = Router(args.backend, args.policy, args.prefix_affinity, args.kv_limit)
    router.scrape_once()
    threading.Thread(target=router.scrape_forever, args=(args.poll_ms / 1000,), daemon=True).start()
    server = Server((args.host, args.port), make_handler(router))
    print(f"min_router: {args.policy} over {len(args.backend)} servers on http://{args.host}:{args.port}", flush=True)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
