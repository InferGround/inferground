#!/usr/bin/env python3
"""cpx_bench.py -- one-layer exchange of a context-parallel prefill for Hy4, measured on 8 ranks without the engine.

Context-parallel prefill would lend a prompt's rows to ranks with spare rows and keep the request's KV on the rank that
owns it. Per layer that costs two exchanges inside each group of ranks that share one prompt:
  prefix  the owner broadcasts the prompt's earlier KV to the helpers (FP8 latent, 576 B a token; on the 21 full
          layers also the indexer key, 132 B a token), into a scratch buffer they do not keep;
  chunk   all members all-gather this step's rows of the prompt (the same bytes a row), so the owner can store them
          and every member can read the rows before its own.
Every byte is written into place by the collectives (no repacking), and every group runs at the same time.

Shapes come from Hy4's C256 corpus (512 prompts of exactly 8,192 tokens, 2,240 rows a rank a step):
  A2 A4 A8  groups of 2 / 4 / 8 sharing one 2,240-row chunk that has a 6,720-token prefix (the fourth chunk);
  W4 W8     groups of 4 / 8 taking a whole prompt in one step (2,048 / 1,024 rows a member, no prefix);
  H2        groups of 2 taking 2,240 rows each, with a 3,712-token prefix (the second half of a prompt).
Each shape is run as a full layer (latent + indexer key) and as a shared layer (latent only), in five modes:
  chunk_alone  the chunk all-gather by itself;           prefix_alone  the prefix broadcast by itself;
  gemm_alone   a chain of BF16 GEMMs of about TARGET_MS (a stand-in for one layer's compute on 2,240 rows);
  prefix_gemm  the prefix broadcast on one stream and the GEMM chain on another, from one start: until both are done
               (the judge subtracts gemm_alone: what the broadcast adds to a layer that overlaps it);
  chunk_gemm   the chunk all-gather and the GEMM chain the same way: until the all-gather is done (its time while
               the GEMM competes for the SMs).
Before the timed modes each shape's received bytes are checked against the senders' patterns once.

Timing: each iteration starts after a barrier and a device synchronize, CUDA events on the streams, ms per rank; every
rank's samples are gathered to rank 0, which writes the results file. The judge is cpx_gate.py (fixed before any data).

Usage: cpx_bench.py --out FILE [--mock] [--iters N] [--warmup N]
  --mock  CPU rehearsal: gloo on CPU tensors, wall clock instead of events, small sizes; touches no GPU.
Env: CPX1_MOCK_BUG (mock only): corrupt (one rank's chunk bytes are wrong) or crash (rank 3 exits with an error).
English-only code (gate: scripts/check-code-english.sh).
"""
import argparse
import json
import os
import socket
import random
import sys
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

WORLD = 8
LATENT_B = 576          # FP8 latent (512) + FP8 rope (64), one token, one layer
INDEX_B = 132           # FP8 indexer key (128) + its scale (4), one token, one full layer
TARGET_MS = 1.5         # the GEMM chain's length (about a layer's compute on 2,240 prompt rows)
GEMM_M, GEMM_N, GEMM_K = 2240, 7168, 7168
CASES = [               # name, group size, rows a member, prefix tokens
    ("A2", 2, 1120, 6720),
    ("A4", 4, 560, 6720),
    ("A8", 8, 280, 6720),
    ("W4", 4, 2048, 0),
    ("W8", 8, 1024, 0),
    ("H2", 2, 2240, 3712),
]
KINDS = ("full", "shared")
MODES = ("chunk_alone", "prefix_alone", "gemm_alone", "prefix_gemm", "chunk_gemm")
MOCK_SCALE = 64         # mock: rows and prefix divided by this


def pick_port():
    """A free TCP port in 21000-27999 (outside the ephemeral range), probed by binding it."""
    for _ in range(64):
        port = random.randint(21000, 27999)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise RuntimeError("no free port in 21000-27999")


def row_bytes(kind):
    return LATENT_B + (INDEX_B if kind == "full" else 0)


def pattern(rank, salt, n, device):
    """The bytes rank `rank` sends: a deterministic function of (rank, salt, index)."""
    idx = torch.arange(n, dtype=torch.int64, device=device)
    return ((idx * 131 + rank * 17 + salt * 7) % 251).to(torch.uint8)


def all_gather(out, inp, group):
    fn = getattr(dist, "all_gather_single", None)
    if fn is not None:
        return fn(out, inp, group=group)
    return dist.all_gather_into_tensor(out, inp, group=group)


class Clock:
    """CUDA events on a stream (GPU) or the wall clock (mock)."""

    def __init__(self, mock):
        self.mock = mock

    def mark(self, stream=None):
        if self.mock:
            return time.perf_counter()
        e = torch.cuda.Event(enable_timing=True)
        e.record(stream)
        return e

    def ms(self, a, b):
        if self.mock:
            return (b - a) * 1e3
        return a.elapsed_time(b)

    def sync(self):
        if not self.mock:
            torch.cuda.synchronize()


def worker(rank, args, port, spool):
    mock = args.mock
    bug = os.environ.get("CPX1_MOCK_BUG", "") if mock else ""
    torch.set_num_threads(1)   # eight processes on one host; the work is on the GPUs (mock: tiny CPU tensors)
    if mock:
        device = torch.device("cpu")
        dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=WORLD)
    else:
        torch.cuda.set_device(rank)
        device = torch.device("cuda", rank)
        dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=WORLD,
                                device_id=device)
    if bug == "crash" and rank == 3:
        raise SystemExit("mock bug: rank 3 exits")
    clock = Clock(mock)
    groups = {}
    for g in sorted({c[1] for c in CASES}):
        mine = None
        for start in range(0, WORLD, g):
            members = list(range(start, start + g))
            pg = dist.group.WORLD if g == WORLD else dist.new_group(members)
            if rank in members:
                mine = (pg, members)
        groups[g] = mine
    comm = None if mock else torch.cuda.Stream(device=device)
    compute = None if mock else torch.cuda.Stream(device=device)
    scale = MOCK_SCALE if mock else 1

    # The GEMM chain, sized so that it takes about TARGET_MS alone.
    if mock:
        a = torch.randn(64, 64)
        b = torch.randn(64, 64)
        chain = 4
    else:
        a = torch.randn(GEMM_M, GEMM_K, device=device, dtype=torch.bfloat16)
        b = torch.randn(GEMM_K, GEMM_N, device=device, dtype=torch.bfloat16)
        c = torch.empty(GEMM_M, GEMM_N, device=device, dtype=torch.bfloat16)
        for _ in range(10):
            torch.matmul(a, b, out=c)
        torch.cuda.synchronize()
        t0 = clock.mark()
        for _ in range(20):
            torch.matmul(a, b, out=c)
        t1 = clock.mark()
        torch.cuda.synchronize()
        one = clock.ms(t0, t1) / 20
        chain = max(1, min(64, round(TARGET_MS / max(one, 1e-3))))
        t = torch.tensor([chain], device=device)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        chain = int(t.item())
    out_c = torch.empty_like(a @ b) if mock else c

    def gemm(stream):
        if mock:
            for _ in range(chain):
                torch.matmul(a, b, out=out_c)
            return
        with torch.cuda.stream(stream):
            for _ in range(chain):
                torch.matmul(a, b, out=out_c)

    results = {"chain": chain, "cases": []}
    for name, g, rows, prefix in CASES:
        pg, members = groups[g]
        owner = members[0]
        rows_s = max(1, rows // scale)
        prefix_s = prefix // scale
        case = {"name": name, "g": g, "rows": rows, "prefix": prefix, "members": members, "kinds": {}}
        for kind in KINDS:
            rb = row_bytes(kind)
            send = pattern(rank, 1, rows_s * rb, device)
            if bug == "corrupt" and rank == 5:
                send = send ^ 1
            gathered = torch.empty(g * rows_s * rb, dtype=torch.uint8, device=device)
            pbuf = None
            if prefix_s:
                pbuf = pattern(owner, 2, prefix_s * rb, device) if rank == owner else \
                    torch.zeros(prefix_s * rb, dtype=torch.uint8, device=device)

            def do_chunk(stream=None):
                if mock:
                    all_gather(gathered, send, pg)
                    return
                with torch.cuda.stream(stream):
                    all_gather(gathered, send, pg)

            def do_prefix(stream=None):
                if pbuf is None:
                    return
                if mock:
                    dist.broadcast(pbuf, src=owner, group=pg)
                    return
                with torch.cuda.stream(stream):
                    dist.broadcast(pbuf, src=owner, group=pg)

            # The received bytes, once.
            do_chunk(comm)
            do_prefix(comm)
            clock.sync()
            ok = True
            for i, m in enumerate(members):
                want = pattern(m, 1, rows_s * rb, device)
                if not torch.equal(gathered[i * rows_s * rb:(i + 1) * rows_s * rb], want):
                    ok = False
            if pbuf is not None and not torch.equal(pbuf, pattern(owner, 2, prefix_s * rb, device)):
                ok = False
            flags = torch.tensor([0 if ok else 1], dtype=torch.int64, device=device)
            dist.all_reduce(flags, op=dist.ReduceOp.SUM)
            entry = {
                "row_bytes": rb,
                "chunk_bytes_per_member": rows * rb,
                "prefix_bytes": prefix * rb,
                "check": "ok" if int(flags.item()) == 0 else f"{int(flags.item())} ranks received wrong bytes",
                "modes": {},
            }
            for mode in MODES:
                if mode.startswith("prefix") and pbuf is None:
                    continue
                samples = []
                for it in range(args.warmup + args.iters):
                    dist.barrier()
                    clock.sync()
                    if mode == "chunk_alone":
                        s0 = clock.mark(comm); do_chunk(comm); s1 = clock.mark(comm)
                        clock.sync(); v = clock.ms(s0, s1)
                    elif mode == "prefix_alone":
                        s0 = clock.mark(comm); do_prefix(comm); s1 = clock.mark(comm)
                        clock.sync(); v = clock.ms(s0, s1)
                    elif mode == "gemm_alone":
                        s0 = clock.mark(compute); gemm(compute); s1 = clock.mark(compute)
                        clock.sync(); v = clock.ms(s0, s1)
                    elif mode == "prefix_gemm":
                        # Both launched from one start, the broadcast first; the time until both are done.
                        if mock:
                            s0 = clock.mark(); do_prefix(); gemm(None); s1 = clock.mark()
                            clock.sync(); v = clock.ms(s0, s1)
                        else:
                            start = clock.mark(compute)
                            comm.wait_event(start)
                            do_prefix(comm)
                            gemm(compute)
                            end_g, end_c = clock.mark(compute), clock.mark(comm)
                            clock.sync(); v = max(clock.ms(start, end_g), clock.ms(start, end_c))
                    else:  # chunk_gemm
                        # Both launched from one start, the all-gather first; the time until the all-gather is done.
                        if mock:
                            s0 = clock.mark(); do_chunk(); s1 = clock.mark(); gemm(None)
                            clock.sync(); v = clock.ms(s0, s1)
                        else:
                            start = clock.mark(compute)
                            comm.wait_event(start)
                            do_chunk(comm)
                            end_c = clock.mark(comm)
                            gemm(compute)
                            clock.sync(); v = clock.ms(start, end_c)
                    if it >= args.warmup:
                        samples.append(v)
                entry["modes"][mode] = samples
            case["kinds"][kind] = entry
        results["cases"].append(case)

    # Gather every rank's samples on rank 0.
    objs = [None] * WORLD
    dist.all_gather_object(objs, results)
    if rank == 0:
        with open(spool, "w") as f:
            json.dump(objs, f)
    dist.barrier()
    dist.destroy_process_group()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=30)
    args = ap.parse_args()
    if os.path.exists(args.out):
        sys.exit(f"{args.out} exists")
    if not args.mock:
        n = torch.cuda.device_count()
        if n != WORLD:
            sys.exit(f"cpx_bench needs {WORLD} visible GPUs, sees {n}")
    port = pick_port()
    spool = args.out + ".ranks"
    if os.path.exists(spool):
        sys.exit(f"{spool} exists")
    ctx = mp.get_context("spawn")
    t0 = time.time()
    procs = []
    for r in range(WORLD):
        p = ctx.Process(target=worker, args=(r, args, port, spool))
        p.start()
        procs.append(p)
    # A worker that fails leaves the others waiting in a collective: once one has failed, the rest get TERM.
    while any(p.is_alive() for p in procs):
        if any(p.exitcode not in (None, 0) for p in procs):
            time.sleep(5)
            for p in procs:
                if p.is_alive():
                    p.terminate()
        time.sleep(0.5)
    for p in procs:
        p.join()
    codes = [p.exitcode for p in procs]
    if any(c != 0 for c in codes):
        print(f"CPX1_BENCH workers failed: exit codes {codes}", flush=True)
        sys.exit(3)
    with open(spool) as f:
        per_rank = json.load(f)
    os.remove(spool)
    out = {
        "schema": "hy4-cpx1/1",
        "mode": "mock" if args.mock else "gpu",
        "rehearsal": bool(args.mock),
        "world": WORLD,
        "torch": torch.__version__,
        "nccl": None if args.mock else ".".join(str(x) for x in torch.cuda.nccl.version()),
        "iters": args.iters,
        "warmup": args.warmup,
        "gemm": {"m": GEMM_M, "n": GEMM_N, "k": GEMM_K, "target_ms": TARGET_MS,
                 "chain": per_rank[0]["chain"]},
        "latent_bytes": LATENT_B,
        "index_bytes": INDEX_B,
        "mock_bug": os.environ.get("CPX1_MOCK_BUG", "") if args.mock else "",
        "wall_s": round(time.time() - t0, 1),
        "cases": [],
    }
    for ci, (name, g, rows, prefix) in enumerate(CASES):
        base = per_rank[0]["cases"][ci]
        case = {"name": name, "g": g, "rows": rows, "prefix": prefix, "kinds": {}}
        for kind in KINDS:
            k0 = base["kinds"][kind]
            entry = {key: k0[key] for key in ("row_bytes", "chunk_bytes_per_member", "prefix_bytes", "check")}
            entry["modes"] = {}
            for mode in k0["modes"]:
                # samples[iteration][rank]
                cols = [per_rank[r]["cases"][ci]["kinds"][kind]["modes"][mode] for r in range(WORLD)]
                entry["modes"][mode] = [list(x) for x in zip(*cols)]
            case["kinds"][kind] = entry
        out["cases"].append(case)
    tmp = args.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f)
    os.replace(tmp, args.out)
    print(f"CPX1_BENCH OK {args.out} wall {out['wall_s']} s chain {out['gemm']['chain']}", flush=True)


if __name__ == "__main__":
    main()
