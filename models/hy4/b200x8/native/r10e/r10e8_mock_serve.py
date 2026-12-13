"""CPU stand-in for `inferground serve` (model hy4, release form) for MOCK=1 of scripts/hy4/r10e8.sh: the same command line
(serve --model-path W --host H --port P --cache-dir D [--config F], or --print-config), the same files the job reads
(TMPDIR/inferground-hy4-<id>/control/actor-<r>.jsonl and .stderr) and the routes it uses (GET /health, /v1/models;
POST /v1/completions with token-id prompts, routed_dp_rank, logprobs, ignore_eos, max_tokens).

Scheduling, as the hy4 backend's (hy4-engine serve_scheduler.rs, capacity_service.rs): eight ranks step together; at a
step start each rank admits what arrived ("admitted" event), then puts its prompts' rows first (prefill first), each
prompt rank at most min(chunk_rows, (step_rows - other ranks x 192) / prompt ranks) rows, and decodes the rest (up to
three tokens a request a step, a stand-in for the speculative verify); one "step" event a rank with its rows, mode
("e" with prompt rows, else "d") and items [key, token, done, [logprob, [[id, logprob] x 20]]] for requests that asked
for logprobs ([key, token, done] otherwise); "retired" after a request's last token. A step lasts 30 ms plus 50 us a
row of the busiest rank. Tokens and logprobs are a function of the prompt and the position only, the same in every
batch, so every arm agrees unless a fault says otherwise. The front's warmup (8 tokens, no logprobs) runs before
/health turns 200. The candidate (--kind candidate) logs HY4_STATIC_SPARSE_DECODE / HY4_SHARE_QKV_GATE_QUANT /
HY4_IHC_HPC a rank with its configuration's switches; the release (--kind release) refuses those keys, as the release
binary would. With ihc_hpc on, the candidate's logprobs from position 2 on are a little lower (another reduction
order: the same in every round and batch).

Faults (R10E8_MOCK_BUG): static-race (candidate, static on: rank 3's prompt in every fifth admission gets one logprob
off: a repeat difference), cross (candidate, share on: prompt P7's top-20 off: a cross difference), release-diff
(release: T's first logprob off), batch (a prompt that shares its forward with another gets a logprob off), split
(rank 2's prompts take two forwards: rows off), no-line (candidate rank 6 logs no switch line), never-ready,
ihc-same (ihc_hpc on changes nothing), ihc-race (ihc_hpc on: rank 1's prompt in every seventh admission gets one
logprob off), ihc-batch (ihc_hpc on: a prompt that shares its forward gets a logprob off).
English-only code (gate: scripts/check-code-english.sh).
"""
import argparse
import hashlib
import json
import os
import secrets
import signal
import struct
import sys
import threading
import time
import tomllib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

RANKS = 8
BUG = os.environ.get("R10E8_MOCK_BUG", "")
CANDIDATE_KEYS = ("static_sparse_decode", "share_qkv_gate_quant", "ihc_hpc")


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def token_at(prompt_sha, pos):
    h = hashlib.sha256(f"{prompt_sha}:{pos}".encode()).digest()
    tok = int.from_bytes(h[:4], "little") % 120000
    lp = f32(-(int.from_bytes(h[4:8], "little") % 100000) / 25000.0)
    top = [[(tok + k * 7919) % 120000, f32(lp - k * 0.03125)] for k in range(20)]
    return tok, lp, top


class Req:
    def __init__(self, body, rank):
        self.ids = body["prompt"]
        self.max_tokens = int(body.get("max_tokens", 16))
        self.logprobs = body.get("logprobs") is not None
        self.rank = rank
        self.sha = hashlib.sha256(json.dumps(self.ids).encode()).hexdigest()
        self.done_rows = 0
        self.out = []
        self.key = None
        self.finished = threading.Event()
        self.shared = False


class Engine:
    def __init__(self, control, cfg, kind):
        self.cfg, self.kind = cfg, kind
        self.chunk = int(cfg.get("chunk_rows", 2240))
        self.step_rows = int(cfg.get("step_rows", 17920))
        self.lock = threading.Lock()
        self.waiting = {r: [] for r in range(RANKS)}
        self.active = {r: [] for r in range(RANKS)}
        self.free_keys = {r: list(range(1000)) for r in range(RANKS)}
        self.admissions = {r: 0 for r in range(RANKS)}
        self.files = [open(control / f"actor-{r}.jsonl", "a", buffering=1) for r in range(RANKS)]
        self.epoch = 0
        self.stop = False
        for r in range(RANKS):
            self.emit(r, {"event": "ready", "rank": r})

    def emit(self, r, e):
        self.files[r].write(json.dumps(e, separators=(",", ":")) + "\n")

    def submit(self, req):
        with self.lock:
            self.waiting[req.rank].append(req)

    def loop(self):
        while not self.stop:
            with self.lock:
                rows_max = self.step()
            time.sleep(0.03 + rows_max * 50e-6)

    def step(self):
        self.epoch += 1
        plans, prompt_ranks = {}, 0
        for r in range(RANKS):
            if self.waiting[r]:
                keys = []
                for q in self.waiting[r]:
                    q.key = self.free_keys[r].pop(0)
                    keys.append(q.key)
                    self.admissions[r] += 1
                    q.admission = self.admissions[r]
                    self.active[r].append(q)
                self.waiting[r] = []
                self.emit(r, {"event": "admitted", "keys": keys})
            if any(q.done_rows < len(q.ids) for q in self.active[r]):
                prompt_ranks += 1
        budget = self.chunk
        if prompt_ranks:
            budget = min(self.chunk, (self.step_rows - (RANKS - prompt_ranks) * 192) // prompt_ranks)
        rows_max = 0
        for r in range(RANKS):
            left, rows, items, prefilled = budget, 0, [], []
            if BUG == "split" and r == 2:
                left = min(left, 1000)
            for q in self.active[r]:
                if q.done_rows < len(q.ids) and left > 0:
                    n = min(left, len(q.ids) - q.done_rows)
                    q.done_rows += n
                    rows += n
                    left -= n
                    prefilled.append(q)
            for q in prefilled:
                q.shared = len(prefilled) > 1
            mode = "e" if prefilled else "d"
            retired = []
            for q in self.active[r]:
                if q.done_rows < len(q.ids):
                    continue
                emit = 1 if q in prefilled else 3
                if q not in prefilled:
                    rows += 1 + min(3, q.max_tokens - len(q.out))
                for _ in range(min(emit, q.max_tokens - len(q.out))):
                    pos = len(q.out)
                    tok, lp, top = token_at(q.sha, pos)
                    if self.fault(q, pos):
                        lp = f32(lp - 0.001)
                    if self.cfg.get("ihc_hpc") and BUG != "ihc-same" and pos >= 2:
                        lp = f32(lp - 0.0005)
                    if BUG == "cross" and self.cfg.get("share_qkv_gate_quant") and q.ids[:3] == self.p7:
                        top = [list(t) for t in top]
                        top[3][1] = f32(top[3][1] - 0.001)
                    q.out.append((tok, lp, top))
                    done = len(q.out) == q.max_tokens
                    items.append([q.key, tok, done, [lp, top]] if q.logprobs else [q.key, tok, done])
                if len(q.out) == q.max_tokens:
                    retired.append(q)
            self.emit(r, {"event": "step", "epoch": self.epoch, "mode": mode, "collective": "extend", "rows": rows,
                          "decodes": 0, "lookups": 0, "tokens": len(items), "items": items, "t": [0, 0, 0, 0],
                          "gpu_ms": 0.0, "gpu_gap_ms": None})
            rows_max = max(rows_max, rows)
            if retired:
                for q in retired:
                    self.active[r].remove(q)
                    self.free_keys[r].append(q.key)
                    q.finished.set()
                self.emit(r, {"event": "retired", "keys": [q.key for q in retired]})
        return rows_max

    p7 = None

    def fault(self, q, pos):
        if BUG == "static-race" and self.kind == "candidate" and self.cfg.get("static_sparse_decode") \
                and q.rank == 3 and q.admission % 5 == 0 and pos == 2:
            return True
        if BUG == "batch" and q.shared and pos == 4:
            return True
        if BUG == "release-diff" and self.kind == "release" and q.ids[:3] == self.t3 and pos == 0:
            return True
        if BUG == "ihc-race" and self.cfg.get("ihc_hpc") and q.rank == 1 and q.admission % 7 == 0 and pos == 6:
            return True
        if BUG == "ihc-batch" and self.cfg.get("ihc_hpc") and q.shared and pos == 5:
            return True
        return False

    t3 = None


def make_handler(engine, state):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, obj):
            raw = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if not state["ready"]:
                return self.send(503, {"error": {"message": "warming up"}})
            if self.path in ("/health", "/v1/models"):
                return self.send(200, {"data": [{"id": "hy4"}]} if self.path == "/v1/models" else {})
            return self.send(404, {"error": {"message": "not found"}})

        def do_POST(self):
            if self.path != "/v1/completions":
                return self.send(404, {"error": {"message": "not found"}})
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            rank = body.get("routed_dp_rank")
            if not isinstance(body.get("prompt"), list):
                return self.send(400, {"error": {"message": "`prompt` is required"}})
            if rank is not None and not (isinstance(rank, int) and 0 <= rank < RANKS):
                return self.send(400, {"error": {"message": "routed_dp_rank out of range"}})
            q = Req(body, 0 if rank is None else rank)
            engine.submit(q)
            q.finished.wait(300)
            lp = {"tokens": [f"<{t}>" for t, _, _ in q.out], "token_logprobs": [x for _, x, _ in q.out],
                  "top_logprobs": [{f"<{i}>": v for i, v in top} for _, _, top in q.out]}
            return self.send(200, {"id": "cmpl-" + secrets.token_hex(8), "object": "text_completion",
                                   "choices": [{"index": 0, "text": "".join(lp["tokens"]), "finish_reason": "length",
                                                "logprobs": lp if q.logprobs else None}],
                                   "usage": {"prompt_tokens": len(q.ids), "completion_tokens": len(q.out)}})
    return H


def read_config(path):
    sched = {}
    if path:
        sched = tomllib.loads(Path(path).read_text()).get("scheduler", {})
    return sched


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kind", choices=["release", "candidate"], required=True)
    p.add_argument("cmd", choices=["serve"])
    p.add_argument("--model-path")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=30000)
    p.add_argument("--cache-dir")
    p.add_argument("--config")
    p.add_argument("--print-config", action="store_true")
    a = p.parse_args()
    cfg = read_config(a.config)
    if a.kind == "release" and any(k in cfg for k in CANDIDATE_KEYS):
        print(f"inferground: error: unknown [scheduler] key {next(k for k in CANDIDATE_KEYS if k in cfg)}", file=sys.stderr)
        return 2
    sched = {"chunk_rows": int(cfg.get("chunk_rows", 2240)), "step_rows": int(cfg.get("step_rows", 17920)),
             "batch_invariant": True, "prefix_cache": False, "speculative": "dfly"}
    if a.kind == "candidate":
        sched.update({k: bool(cfg.get(k, False)) for k in CANDIDATE_KEYS})
    if a.print_config:
        print(json.dumps({"model": "hy4", "hw": "b200x8", "scheduler": sched}, indent=2))
        return 0
    run = Path(os.environ.get("TMPDIR", "/tmp")) / f"inferground-hy4-{secrets.token_hex(16)}"
    control = run / "control"
    control.mkdir(parents=True)
    for r in range(RANKS):
        with open(control / f"actor-{r}.stderr", "a") as f:
            if a.kind == "candidate" and not (BUG == "no-line" and r == 6):
                f.write(f"HY4_SHARE_QKV_GATE_QUANT rank={r} on={int(sched['share_qkv_gate_quant'])}\n")
                f.write(f"HY4_STATIC_SPARSE_DECODE rank={r} on={int(sched['static_sparse_decode'])}\n")
                f.write(f"HY4_IHC_HPC rank={r} on={int(sched['ihc_hpc'])}\n")
    engine = Engine(control, sched, a.kind)
    corpus = os.environ.get("R10E8_MOCK_CORPUS")
    if corpus:
        c = json.loads(Path(corpus).read_text())
        engine.p7, engine.t3 = c[7][:3], c[8][:3]
    state = {"ready": False}
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(engine, state))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    threading.Thread(target=engine.loop, daemon=True).start()
    print(f"inferground: launching hy4 on b200x8 (mock {a.kind})", file=sys.stderr, flush=True)

    def stop(*_):
        engine.stop = True
        srv.shutdown()
        sys.exit(0)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    time.sleep(2)
    if BUG == "never-ready":
        while True:
            time.sleep(1)
    warm = Req({"prompt": [1, 2, 3, 4, 5, 6], "max_tokens": 8}, 1)
    engine.submit(warm)
    warm.finished.wait(60)
    state["ready"] = True
    print(f"inferground: serving hy4 on http://{a.host}:{a.port}", file=sys.stderr, flush=True)
    while True:
        time.sleep(1)


if __name__ == "__main__":
    sys.exit(main())
