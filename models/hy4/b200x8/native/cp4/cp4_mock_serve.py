"""CPU stand-in for `inferground serve` (model hy4, release form) for MOCK=1 of scripts/hy4/cp4.sh: the same command line
(serve --model-path W --host H --port P --cache-dir D [--config F], or --print-config), the same files the job reads
(TMPDIR/inferground-hy4-<id>/control/actor-<r>.jsonl and .stderr) and the routes it uses (GET /health; POST
/v1/completions with token-id prompts, routed_dp_rank, logprobs, ignore_eos, max_tokens).

Scheduling as r10e8_mock_serve.py's (prefill first, a prompt rank at most chunk_rows rows a step, decodes three tokens
a step), plus pooled prefill when the candidate's configuration turns it on: a step whose prompts with rows left are
on at most two ranks, all at most 16,384 tokens, with more rows left than one rank's chunk, is pooled: the prompts take
up to 8 x chunk_rows rows together, and every rank's step event has a "pooled" record (foreign and received rows, the
planner's estimates and, with HY4_DEBUG_POOLED_EXCHANGE_TIMING=1, exchange_ms on every rank that moved rows: 30 ms plus
the rank against a model term of 20 ms). Tokens and logprobs are a function of the prompt and the position only, so
every arm agrees unless a fault says otherwise. The candidate logs HY4_POOLED_PREFILL (and, on, HY4_POOLED_PREFILL_EXCHANGE)
a rank; the release (--kind release) has neither line and refuses the pooled_prefill key.

Faults (CP4_MOCK_BUG): pool-race (pooled on: prompt A's second admission gets one logprob off: a repeat difference),
pool-cross (pooled on: prompt X's top-20 off: a cross difference), busy-batch (pooled on: a decoder's first token from
a pooled step gets a logprob off), busy-apart (pooled on: a long prompt waits while any request decodes, so no decoder
shares a pooled step), release-diff (release: P3's first logprob off), no-pool (pooled on, no step pools), no-timing
(the timing knob reports nothing), no-line (candidate rank 6 logs no HY4_POOLED_PREFILL), slow-exchange (exchange_ms
ten times the model's), never-ready.

The exchange communicator (pooled on), as the candidate measured it: without HY4_DEBUG_POOLED_EXCHANGE_COMM the
binary's own max_ctas=4; with it, the knob's fields (`default`: none). With max_ctas = c the communicator takes
234,962,940 + 96,468,992 x c B a rank, without it NCCL's default 3,305,193,468 B (split_share alone saves nothing); the
line names the configuration. A communicator above the room the startup bound leaves (1,016,722,424 B) makes every
rank fall back: it logs HY4_POOLED_PREFILL with on=0 fell_back=1 and HY4_POOLED_PREFILL_FALLBACK with the bytes short,
and the server serves with no step pooled. Faults of the communicator sweep (scripts/hy4/cp4s.sh): comm-ignored (the
knob is not read and the line names no configuration, as a binary built before it), comm-nofit (every configuration
takes the default's bytes), comm-over (every configuration 15% more bytes), fallback-refused (no fallback: the bound's
NOT_RESIDENT refusal and the server exits before it is ready, as a binary built before the fallback), fallback-diff (a
start that fell back gets prompt X's first logprob off: a cross difference). A start that falls back logs each rank's
HY4_POOLED_PREFILL_RETIRE (the agreement after the retire: free memory before the retire, before and after the barrier,
what came back, the largest shortfall); every rank has room before the barrier unless retire-uneven (the even ranks read
before their peers let go and are short before the barrier, not after it); retire-short (rank 3 still short after the
barrier: every rank refuses with NOT_RESIDENT and the server exits before it is ready), retire-timeout (rank 0's
barrier times out, the others end as it failed; no refusal line, the server exits before it is ready).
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
BUG = os.environ.get("CP4_MOCK_BUG", "")
TIMING = os.environ.get("HY4_DEBUG_POOLED_EXCHANGE_TIMING") == "1"
MAX_POOLED = 16_384
DECODE_TOKENS = 128
DEFAULT_POOL = 917_120
CUT = 16_384 + 640
COMM = os.environ.get("HY4_DEBUG_POOLED_EXCHANGE_COMM")
DEFAULT_COMM_BYTES = 3_305_193_468
COMM_FIXED_BYTES, COMM_CHANNEL_BYTES = 234_962_940, 96_468_992
ROOM = 1_016_722_424
FREE_WITHOUT_COMM = 56_272_633_852
BOUND_ON = 55_255_911_428


def communicator(r):
    """(bytes, configuration label or None) of rank r's exchange communicator."""
    if BUG == "comm-ignored":
        return DEFAULT_COMM_BYTES + r, None
    knob = "max_ctas=4" if COMM is None else COMM.strip()
    fields = [] if knob == "default" else [item.split("=", 1) for item in knob.split(",")]
    ctas = dict((k.strip(), int(v)) for k, v in fields).get("max_ctas")
    size = DEFAULT_COMM_BYTES if ctas is None else COMM_FIXED_BYTES + COMM_CHANNEL_BYTES * min(ctas, 32)
    if BUG == "comm-nofit":
        size = DEFAULT_COMM_BYTES
    if BUG == "comm-over":
        size = size * 115 // 100
    return size + r, ("default" if knob == "default" else ",".join(f"{k.strip()}={int(v)}" for k, v in fields))


def retire_readings(r, comm_bytes):
    """(free before the barrier, free after it) of rank r after its retire: most of the communicator back, unevenly by
    rank, all of it short of the whole by a few hundred MB (as the release machine measured)."""
    before = FREE_WITHOUT_COMM - comm_bytes
    first = before + (1_000_000_000 if BUG == "retire-uneven" and r % 2 == 0 else comm_bytes - 300_000_000 - r * 1_000_000)
    after = before + comm_bytes - 250_000_000 - r * 2_097_152
    if BUG == "retire-short" and r == 3:
        after = BOUND_ON - 7_000
    return first, after


def retire_line(r, comm_bytes, readings, most):
    before = FREE_WITHOUT_COMM - comm_bytes
    first, after = readings
    if BUG == "retire-timeout":
        outcome, cause = ("timeout", "retired_timeout") if r == 0 else ("refuse", "rank0_failed")
        after_s = ret = glob = "none"
    else:
        outcome, cause = ("refuse", "short") if most > 0 else ("continue", "fits")
        after_s, ret, glob = str(after), str(after - before), str(most)
    return (f"HY4_POOLED_PREFILL_RETIRE rank={r} outcome={outcome} cause={cause} free_before_retire={before} "
            f"free_before_barrier={first} free_after_barrier={after_s} returned={ret} global_short={glob} "
            f"cache_upper_bound={BOUND_ON}")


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
        self.head = tuple(self.ids[:4])
        self.done_rows = 0
        self.out = []
        self.key = None
        self.finished = threading.Event()
        self.pooled_with = False
        self.pooled_at = None


class Engine:
    def __init__(self, control, cfg, kind, heads):
        self.cfg, self.kind, self.heads = cfg, kind, heads
        self.chunk = int(cfg.get("chunk_rows", 2240))
        self.pooled = bool(cfg.get("pooled_prefill")) and BUG != "no-pool"
        self.lock = threading.Lock()
        self.waiting = {r: [] for r in range(RANKS)}
        self.active = {r: [] for r in range(RANKS)}
        self.free_keys = {r: list(range(1000)) for r in range(RANKS)}
        self.admitted = {}
        self.files = [open(control / f"actor-{r}.jsonl", "a", buffering=1) for r in range(RANKS)]
        self.epoch = 0
        self.stop = False

    def emit(self, r, e):
        self.files[r].write(json.dumps(e, separators=(",", ":")) + "\n")

    def submit(self, req):
        with self.lock:
            self.waiting[req.rank].append(req)

    def loop(self):
        while not self.stop:
            with self.lock:
                self.step()
            time.sleep(0.03)

    def step(self):
        self.epoch += 1
        for r in range(RANKS):
            if self.waiting[r]:
                keys = []
                for q in self.waiting[r]:
                    q.key = self.free_keys[r].pop(0)
                    keys.append(q.key)
                    self.admitted[q.head] = self.admitted.get(q.head, 0) + 1
                    q.admission = self.admitted[q.head]
                    self.active[r].append(q)
                self.waiting[r] = []
                self.emit(r, {"event": "admitted", "keys": keys})
        held = set()
        if BUG == "busy-apart" and self.cfg.get("pooled_prefill") and any(
                q.done_rows >= len(q.ids) and len(q.out) < q.max_tokens for r in range(RANKS) for q in self.active[r]):
            held = {id(q) for r in range(RANKS) for q in self.active[r] if len(q.ids) > self.chunk}
        prompts = [q for r in range(RANKS) for q in self.active[r] if q.done_rows < len(q.ids) and id(q) not in held]
        owners = {q.rank for q in prompts}
        rest = sum(len(q.ids) - q.done_rows for q in prompts)
        pooled = self.pooled and prompts and len(owners) <= 2 and rest > self.chunk \
            and all(len(q.ids) <= MAX_POOLED for q in prompts)
        own = {r: 0 for r in range(RANKS)}
        prefilled = set()
        record = None
        if pooled:
            left = RANKS * self.chunk
            moved = {r: 0 for r in range(RANKS)}
            for q in prompts:
                n = min(left, len(q.ids) - q.done_rows)
                q.done_rows += n
                left -= n
                prefilled.add(id(q))
                share = n // RANKS
                for r in range(RANKS):
                    moved[r] += share if r != q.rank else 0
                own[q.rank] += n - share * (RANKS - 1)
            record = moved
        else:
            for r in range(RANKS):
                left = self.chunk
                for q in self.active[r]:
                    if q.done_rows < len(q.ids) and left > 0 and id(q) not in held:
                        n = min(left, len(q.ids) - q.done_rows)
                        q.done_rows += n
                        own[r] += n
                        left -= n
                        prefilled.add(id(q))
        for r in range(RANKS):
            items, retired, rows = [], [], own[r]
            for q in self.active[r]:
                if q.done_rows < len(q.ids):
                    continue
                first = id(q) in prefilled
                if not first:
                    rows += 1 + min(3, q.max_tokens - len(q.out))
                    if pooled and not q.pooled_with:
                        q.pooled_with, q.pooled_at = True, len(q.out)
                for _ in range(min(1 if first else 3, q.max_tokens - len(q.out))):
                    pos = len(q.out)
                    tok, lp, top = token_at(q.sha, pos)
                    if self.fault(q, pos):
                        lp = f32(lp - 0.001)
                    if BUG == "pool-cross" and self.cfg.get("pooled_prefill") and q.head == self.heads.get("X"):
                        top = [list(t) for t in top]
                        top[3][1] = f32(top[3][1] - 0.001)
                    q.out.append((tok, lp, top))
                    done = len(q.out) == q.max_tokens
                    items.append([q.key, tok, done, [lp, top]] if q.logprobs else [q.key, tok, done])
                if len(q.out) == q.max_tokens:
                    retired.append(q)
            event = {"event": "step", "epoch": self.epoch, "mode": "e" if own[r] else "d", "collective": "extend",
                     "rows": rows, "decodes": 0, "lookups": 0, "tokens": len(items), "items": items, "t": [0, 0, 0, 0],
                     "gpu_ms": 40.0, "gpu_gap_ms": None}
            if record is not None:
                p = {"foreign": record[r], "received": 0, "prompt_rows": RANKS * self.chunk, "local_rows": self.chunk,
                     "model_ms": [60.0, 50.0, 20.0], "moved": 0, "deferred": 0, "shed": 0}
                if TIMING and BUG != "no-timing":
                    p["exchange_ms"] = (300.0 if BUG == "slow-exchange" else 30.0) + r
                    p["exchange_layers"] = 78
                event["pooled"] = p
            self.emit(r, event)
            if retired:
                for q in retired:
                    self.active[r].remove(q)
                    self.free_keys[r].append(q.key)
                    q.finished.set()
                self.emit(r, {"event": "retired", "keys": [q.key for q in retired]})

    def fault(self, q, pos):
        on = bool(self.cfg.get("pooled_prefill"))
        if BUG == "pool-race" and on and q.head == self.heads.get("A") and q.admission == 2 and pos == 3:
            return True
        if BUG == "busy-batch" and on and q.pooled_with and q.max_tokens == DECODE_TOKENS and pos == q.pooled_at:
            return True
        if BUG == "release-diff" and self.kind == "release" and q.head == self.heads.get("P3") and pos == 0:
            return True
        if BUG == "fallback-diff" and self.cfg.get("fell_back") and q.head == self.heads.get("X") and pos == 0:
            return True
        return False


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
            if self.path == "/health":
                return self.send(200, {})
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
    cfg = tomllib.loads(Path(a.config).read_text()).get("scheduler", {}) if a.config else {}
    if a.kind == "release" and "pooled_prefill" in cfg:
        print("inferground: error: unknown [scheduler] key pooled_prefill", file=sys.stderr)
        return 2
    on = bool(cfg.get("pooled_prefill", False))
    resident = DEFAULT_POOL - (CUT if on else 0)
    sched = {"chunk_rows": int(cfg.get("chunk_rows", 2240)), "step_rows": 17920, "batch_invariant": True,
             "prefix_cache": False, "speculative": "dfly", "resident_tokens": resident}
    derived = {"chunk_rows": sched["chunk_rows"], "resident_tokens": resident, "context_limit": resident - 10,
               "served_length": resident - 10}
    if a.kind == "candidate":
        sched["pooled_prefill"] = on
        derived.update({"scratch_tokens": 16_384 if on else 0, "exchange_tokens": 640 if on else 0})
    if a.print_config:
        # As the real binary: the profile's length on top, the length the launch serves under "derived".
        print(json.dumps({"model": "hy4", "hw": "b200x8", "max_model_len": DEFAULT_POOL - 10, "scheduler": sched,
                          "derived": derived}, indent=2))
        return 0
    run = Path(os.environ.get("TMPDIR", "/tmp")) / f"inferground-hy4-{secrets.token_hex(16)}"
    control = run / "control"
    control.mkdir(parents=True)
    comm = [communicator(r) for r in range(RANKS)] if on and a.kind == "candidate" else []
    short = [max(0, size - ROOM) for size, _ in comm]
    refused = any(short) and BUG == "fallback-refused"
    back = any(short) and not refused
    retire = [retire_readings(r, comm[r][0]) for r in range(RANKS)] if back else []
    most = max((BOUND_ON - after for _, after in retire if after < BOUND_ON), default=0)
    ended = back and (most > 0 or BUG == "retire-timeout")
    for r in range(RANKS):
        with open(control / f"actor-{r}.stderr", "a") as f:
            if a.kind == "candidate" and on:
                size, label = comm[r]
                f.write(f"HY4_POOLED_PREFILL_EXCHANGE rank={r} buffer_bytes=25100000 communicator_bytes={size} "
                        f"timing={int(TIMING)}" + (f" comm_config={label}" if label else "") + "\n")
            if back:
                f.write(retire_line(r, comm[r][0], retire[r], most) + "\n")
            if ended:
                if most > 0:
                    f.write(f"inferground: error: NOT_RESIDENT: free={retire[r][1]}, cache_upper_bound={BOUND_ON} "
                            f"(pooled prefill fell back, and with the exchange retired on every rank, rank(s) 3 are "
                            f"still short by up to {most} B: every rank refuses the start)\n")
                continue
            if back:
                ranks = ",".join(str(k) for k, v in enumerate(short) if v)
                f.write(f"HY4_POOLED_PREFILL_FALLBACK rank={r} reason=startup_bound short_bytes={short[r]} "
                        f"short_max={max(short)} short_ranks={ranks} free={FREE_WITHOUT_COMM - comm[r][0]} "
                        f"cache_upper_bound={BOUND_ON} free_without_exchange={retire[r][1]}\n")
            if a.kind == "candidate" and not (BUG == "no-line" and r == 6):
                f.write(f"HY4_POOLED_PREFILL rank={r} on={int(on and not back)} scratch_tokens={16_384 if on else 0} "
                        f"fell_back={int(back)}\n")
            if refused:
                f.write(f"Error: NOT_RESIDENT: free={FREE_WITHOUT_COMM - comm[r][0]}, cache_upper_bound={BOUND_ON}\n")
    if refused or ended:
        print("inferground: error: a worker failed to start", file=sys.stderr, flush=True)
        return 1
    heads = {}
    corpus = os.environ.get("CP4_MOCK_PROMPTS")
    if corpus:
        heads = {k: tuple(v[:4]) for k, v in json.loads(Path(corpus).read_text())["prompts"].items()}
    engine = Engine(control, dict(sched, pooled_prefill=False, fell_back=True) if back else sched, a.kind, heads)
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
