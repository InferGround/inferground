"""The step of Hy4's single-GPU decode GEMM measurement (criteria and record schema: dense5_gate.py).

One process on one GPU, the release's DeepGEMM (0.2.2, its Python wrapper and _C.so, the AOT cache in
DG_JIT_CACHE_DIR, nvcc refused), PDL on and deterministic algorithms on as the engine sets them, every launch on one
non-default stream (the engine's stream wrapper refuses the null stream). Per case and M in {6, 48, 192}:
  sets      main: dense5_gate CASES, plus for every FP8 case its q_ variant (the engine's own quantize-then-GEMM entry,
            r5_deepgemm_quant_dense_on_stream of the release's libdense.so, with libflat.so's per_token_group_quant;
            the BF16 activation [M, k] in, reported only); draft: dense5_gate DRAFT (reported only, its own step)
  weights   R copies (R x weight bytes >= 2 GiB, 4 <= R <= 64) so every launch reads its weights from HBM; FP8 weights
            with packed UE8M0 scales in the engine's layout (activation scales pitched to M rounded up to 4, weight
            scales (n, k / 512) with strides (1, n)); BF16 banks for kv_b in the engine's einsum layouts (query: the
            token-major q [M, 64, 256] read as [M, 64, 192] against the bank [64, 512, 192] into the head-major
            [64, M, 512]; value: the latent [M, 64, 512] against [64, 256, 512] into [M, 64, 256]); BF16 [n, k] for the
            shared experts (BF16 out)
  bitwise   eager at M 192 on copy 0 is the reference; at M 6 and 48 the output must equal its first M rows; after
            the timed bursts the last copy's eager output must equal the burst's (graph check when a graph is used)
  timing    burst: a spin kernel, then the start event, R launches (copy 0 .. R-1), the stop event; the time of a call
            is the interval / R. The spin (BURST_SPIN_CYCLES) keeps the stream busy while the host enqueues the burst,
            so the host's launch overhead is not in the interval; a sample whose enqueue took longer than the spin is
            counted in host_late. WARMUP bursts, then REPS samples, the cases in a shuffled order each round (seeded);
            us = the median. Reported only: spin_us (one launch behind a short spin, the next copy each time, median
            of REPS) and graph_us (the same R launches captured in a CUDA graph and replayed behind a spin, median of
            REPS; graph_error when capture fails).
MOCK (--mock): CPU stand-ins at small sizes (the record format and the bitwise logic, fixed stand-in times at 3.5
TB/s); DENSE5_MOCK_BUG: unequal (attn_gate M 48 row 0 changed), error (shared_down raises), late (host_late 1 on
query_b M 6).
Record: OUT/dense5.json (schema hy4-dense5/1).

Usage: dense5_bench.py --out OUT [--set main|draft] [--dense DIR] [--mock] [--only NAME,...]
  --dense  the release tree's dense group (libdense.so, libflat.so, manifest.json); main set on the GPU only
English-only code (gate: scripts/check-code-english.sh).
"""
import argparse
import ctypes
import hashlib
import json
import math
import os
import random
import statistics
import sys
import time
import traceback
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dense5_gate as G  # noqa: E402
import torch  # noqa: E402

WARMUP = 3
REPS = 15
COPY_BYTES = 2 << 30
MIN_COPIES, MAX_COPIES = 4, 64
BURST_SPIN_CYCLES = 40_000_000
SHORT_SPIN_CYCLES = 2_000_000
SEED = 20261207
BUG = os.environ.get("DENSE5_MOCK_BUG", "")


def bits(t):
    view = {1: torch.uint8, 2: torch.int16, 4: torch.int32}[t.element_size()]
    return t.contiguous().view(view)


def same_bits(a, b):
    return a.shape == b.shape and bool(torch.equal(bits(a), bits(b)))


def ue8m0_words(rows, k, g, dev):
    """Packed UE8M0 scales, 4 per int32 word (k / 512 words per row), exponents 2^-3 .. 2^2."""
    e = torch.randint(124, 130, (rows, k // 128), generator=g, device=dev, dtype=torch.int32).view(rows, k // 512, 4)
    return (e[..., 0] | (e[..., 1] << 8) | (e[..., 2] << 16) | (e[..., 3] << 24)).contiguous()


def pitched(words_rows):
    """The engine's activation scale layout: shape (rows, words), strides (1, pitch), pitch = rows rounded up to 4."""
    rows, words = words_rows.shape
    pitch = (rows + 3) & ~3
    buf = torch.zeros((words, pitch), dtype=torch.int32, device=words_rows.device)
    buf[:, :rows] = words_rows.t()
    return buf.t()[:rows]


class Case:
    """One case's weights, inputs and outputs at every M, and its launch."""

    def __init__(self, name, dev, dg, mock):
        self.name, self.dev, self.dg, self.mock = name, dev, dg, mock
        spec = G.SPECS[name]
        self.kind = spec[0]
        g = torch.Generator(device=dev).manual_seed(zlib.crc32(name.encode()))
        if mock:
            spec = self.mock_spec(spec)
        if self.kind in ("fp8", "bf16"):
            n, k = spec[1], spec[2]
            wbytes = n * k * (1 if self.kind == "fp8" else 2)
        else:
            h, d, r = spec[1], spec[2], spec[3]
            wbytes = h * d * r * 2
        self.copies = 2 if mock else max(MIN_COPIES, min(MAX_COPIES, math.ceil(COPY_BYTES / wbytes)))
        top = max(G.MS)
        if self.kind == "fp8":
            w = (torch.randn((n, k), generator=g, device=dev) * 0.5).to(torch.float8_e4m3fn)
            sbw = ue8m0_words(n, k, g, dev)
            sb = torch.zeros((k // 512, n), dtype=torch.int32, device=dev)
            sb[:] = sbw.t()
            self.w = [(w.clone(), sb.clone().t()) for _ in range(self.copies)]
            a = (torch.randn((top, k), generator=g, device=dev) * 0.5).to(torch.float8_e4m3fn)
            sa = ue8m0_words(top, k, g, dev)
            self.x = {m: (a[:m], pitched(sa[:m])) for m in G.MS}
            self.out = {m: torch.empty((m, n), dtype=torch.bfloat16, device=dev) for m in G.MS}
        elif self.kind == "bf16":
            w = (torch.randn((n, k), generator=g, device=dev) * 0.05).to(torch.bfloat16)
            self.w = [w.clone() for _ in range(self.copies)]
            a = (torch.randn((top, k), generator=g, device=dev) * 0.5).to(torch.bfloat16)
            self.x = {m: a[:m] for m in G.MS}
            self.out = {m: torch.empty((m, n), dtype=torch.bfloat16, device=dev) for m in G.MS}
        else:
            self.value = name == "kvb_value"
            source = r if self.value else 256   # value: contiguous [m, h, r]; query: rows of 256 of which r are read
            w = (torch.randn((h, d, r), generator=g, device=dev) * 0.05).to(torch.bfloat16)
            self.w = [w.clone() for _ in range(self.copies)]
            a = (torch.randn((top, h, source), generator=g, device=dev) * 0.5).to(torch.bfloat16)
            self.x = {m: a[:m] if self.value else a[:m, :, :r] for m in G.MS}
            if self.value:
                self.out = {m: torch.empty((m, h, d), dtype=torch.bfloat16, device=dev) for m in G.MS}
            else:   # head-major storage [h, m, d], passed as its [m, h, d] view
                self.out = {m: torch.empty((h, m, d), dtype=torch.bfloat16, device=dev).transpose(0, 1) for m in G.MS}
        self.rot = 0

    def read_bytes(self, m):
        return G.bytes_of(self.name, m)[0]

    @staticmethod
    def mock_spec(spec):
        if spec[0] == "einsum":
            return (spec[0], 4, min(spec[2], 32), min(spec[3], 16), spec[4])
        return (spec[0], min(spec[1], 64), min(spec[2], 512), spec[3])

    def launch(self, m, i, out=None):
        d = self.out[m] if out is None else out
        w = self.w[i]
        if self.mock:
            x = self.x[m]
            if self.kind == "fp8":
                xa, wa = x[0].float(), w[0].float()
                d.copy_((xa @ wa.t()).to(torch.bfloat16))
            elif self.kind == "bf16":
                d.copy_((x.double() @ w.double().t()).to(torch.bfloat16))
            else:
                d.copy_(torch.einsum("bhr,hdr->bhd", x.double(), w.double()).to(torch.bfloat16))
            if BUG == "error" and self.name == "shared_down":
                raise RuntimeError("mock: shared_down failed")
            return
        if self.kind == "fp8":
            self.dg.fp8_fp4_gemm_nt(self.x[m], w, d)
        elif self.kind == "bf16":
            self.dg.bf16_gemm_nt(self.x[m], w, d)
        else:
            self.dg.einsum("bhr,hdr->bhd", self.x[m], w, d)

    def fresh(self, m):
        o = self.out[m]
        if self.kind == "einsum" and not self.value:
            return torch.empty((o.shape[1], o.shape[0], o.shape[2]), dtype=o.dtype, device=o.device).transpose(0, 1)
        return torch.empty_like(o)


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class Engine:
    """The engine's quantize-then-GEMM entry: the worker's process-wide libraries preloaded in its order (libcuda,
    the torch libraries, libtvm_ffi, DeepGEMM's _C.so; as the p2 job's Tree does), then libdense.so and libflat.so of
    the release tree's dense group, each checked against the group's manifest."""

    def __init__(self, dense_dir, dg):
        import tvm_ffi
        lib = Path(torch.__file__).parent / "lib"
        order = [lib / n for n in ("libc10.so", "libc10_cuda.so", "libtorch_cpu.so", "libtorch_cuda.so", "libtorch.so")]
        order += [Path(tvm_ffi.__file__).parent / "lib" / "libtvm_ffi.so", Path(dg.__file__).with_name("_C.so")]
        self.keep = [ctypes.CDLL("libcuda.so.1", mode=ctypes.RTLD_GLOBAL)]
        self.keep += [ctypes.CDLL(str(p), mode=ctypes.RTLD_GLOBAL) for p in order]
        dense_dir = Path(dense_dir)
        manifest = json.loads((dense_dir / "manifest.json").read_text())["modules"]
        self.identity = {}
        for name in ("libdense.so", "libflat.so"):
            got = sha256_of(dense_dir / name)
            self.identity[name] = {"sha256": got, "manifest_sha256": manifest[name]["sha256"]}
            if got != manifest[name]["sha256"]:
                raise RuntimeError(f"{name} sha256 {got} is not the dense manifest's {manifest[name]['sha256']}")
        self.dense = ctypes.CDLL(str(dense_dir / "libdense.so"), mode=ctypes.RTLD_LOCAL)
        self.flat = ctypes.CDLL(str(dense_dir / "libflat.so"), mode=ctypes.RTLD_LOCAL)
        vp, i64 = ctypes.c_void_p, ctypes.c_int64
        self.launch = self.dense.r5_deepgemm_quant_dense_on_stream
        self.launch.argtypes = [vp, vp, vp, vp, ctypes.POINTER(vp * 6), ctypes.c_int, i64, i64, i64]
        self.launch.restype = ctypes.c_int
        sym = lambda lib, n: ctypes.cast(getattr(lib, n), vp).value  # noqa: E731
        self.quant = sym(self.flat, "__tvm_ffi_per_token_group_quant")
        self.gemm = sym(ctypes.CDLL(str(Path(dg.__file__).with_name("_C.so"))), "__tvm_ffi_fp8_fp4_gemm_nt")
        self.set_stream = sym(ctypes.CDLL(str(Path(tvm_ffi.__file__).parent / "lib" / "libtvm_ffi.so")),
                              "TVMFFIEnvSetStream")


class QCase:
    """The q_ variant of an FP8 case: the engine's quantize-then-GEMM call on the base case's weight copies, from a
    BF16 activation, into FP8 rows and pitched scales of its own at every M."""

    def __init__(self, base, dev, engine, mock):
        self.base, self.name, self.mock, self.engine = base, "q_" + base.name, mock, engine
        self.kind, self.value, self.copies, self.rot = "q", False, base.copies, 0
        self.w = base.w
        n, k = base.w[0][0].shape
        self.n, self.k = n, k
        g = torch.Generator(device=dev).manual_seed(zlib.crc32(self.name.encode()))
        top = max(G.MS)
        a = (torch.randn((top, k), generator=g, device=dev) * 0.5).to(torch.bfloat16)
        self.x = {m: a[:m] for m in G.MS}
        self.vals = {m: torch.empty((m, k), dtype=torch.float8_e4m3fn, device=dev) for m in G.MS}
        self.scl = {m: torch.zeros((k // 512, (m + 3) & ~3), dtype=torch.int32, device=dev) for m in G.MS}
        self.out = {m: torch.empty((m, n), dtype=torch.bfloat16, device=dev) for m in G.MS}
        self.ptrs = {(m, i): self.pointers(m, i, self.out[m]) for m in G.MS for i in range(self.copies)}

    def pointers(self, m, i, out):
        w, sb = self.w[i]
        return (ctypes.c_void_p * 6)(self.x[m].data_ptr(), self.vals[m].data_ptr(), self.scl[m].data_ptr(),
                                     w.data_ptr(), sb.data_ptr(), out.data_ptr())

    def read_bytes(self, m):
        return G.bytes_of(self.base.name, m)[0] - m * self.k + m * self.k * 2

    def launch(self, m, i, out=None):
        d = self.out[m] if out is None else out
        if self.mock:
            d.copy_((self.x[m].float() @ self.w[i][0].float().t()).to(torch.bfloat16))
            return
        p = self.ptrs[(m, i)] if out is None else self.pointers(m, i, out)
        e = self.engine
        st = e.launch(e.quant, e.gemm, e.set_stream, torch.cuda.current_stream().cuda_stream, ctypes.byref(p), 0,
                      m, self.n, self.k)
        if st:
            raise RuntimeError(f"r5_deepgemm_quant_dense_on_stream returned {st}")

    def fresh(self, m):
        return torch.empty_like(self.out[m])


def sync(mock):
    if not mock:
        torch.cuda.synchronize()


def spin_ms(mock):
    """The burst spin's own length (median of 3), for the host_late check."""
    if mock:
        return 20.0
    out = []
    for _ in range(3):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        torch.cuda._sleep(BURST_SPIN_CYCLES)
        e1.record()
        e1.synchronize()
        out.append(e0.elapsed_time(e1))
    return statistics.median(out)


def burst(case, m, mock, spin):
    """(us a call, host_late) of one burst."""
    if mock:
        for i in range(case.copies):
            case.launch(m, i)
        return case.read_bytes(m) / 3.5e12 * 1e6, 1 if BUG == "late" and case.name == "query_b" and m == 6 else 0
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda._sleep(BURST_SPIN_CYCLES)
    t0 = time.perf_counter()
    e0.record()
    for i in range(case.copies):
        case.launch(m, i)
    e1.record()
    enq_ms = (time.perf_counter() - t0) * 1e3
    e1.synchronize()
    return e0.elapsed_time(e1) * 1e3 / case.copies, int(enq_ms > 0.8 * spin)


def single(case, m, mock):
    if mock:
        return case.read_bytes(m) / 3.0e12 * 1e6
    i = case.rot % case.copies
    case.rot += 1
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda._sleep(SHORT_SPIN_CYCLES)
    e0.record()
    case.launch(m, i)
    e1.record()
    e1.synchronize()
    return e0.elapsed_time(e1) * 1e3


def graph_times(case, m, mock):
    """Report only: the burst captured in a CUDA graph, replayed behind a spin; (median us a call, error)."""
    if mock:
        return None, "mock: no graph"
    if case.kind == "q":
        return None, "not captured (the quantize-then-GEMM entry; reported eager only)"
    try:
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.graph(g, stream=s):
            for i in range(case.copies):
                case.launch(m, i)
        torch.cuda.current_stream().wait_stream(s)
        for _ in range(WARMUP):
            g.replay()
        sync(mock)
        ts = []
        for _ in range(REPS):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            torch.cuda._sleep(SHORT_SPIN_CYCLES)
            e0.record()
            g.replay()
            e1.record()
            e1.synchronize()
            ts.append(e0.elapsed_time(e1) * 1e3 / case.copies)
        # the graph's output (last copy) against an eager call of the last copy
        ref = case.fresh(m)
        case.launch(m, case.copies - 1, ref)
        sync(mock)
        ok = same_bits(case.out[m], ref)
        del g
        return statistics.median(ts), None if ok else "graph output differs from the eager call"
    except Exception as e:  # noqa: BLE001
        return None, f"{type(e).__name__}: {str(e)[:200]}"


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--set", default="main", choices=("main", "draft"))
    ap.add_argument("--dense", default="")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    mock = a.mock
    pool = G.CASES if a.set == "main" else G.DRAFT
    names = [n for n in pool if not a.only or n in a.only.split(",")]
    dev = torch.device("cpu") if mock else torch.device("cuda", 0)
    rec = {"schema": G.SCHEMA, "set": a.set, "mock": mock, "reps": REPS, "warmup": WARMUP, "seed": SEED, "cases": {},
           "copy_bytes": COPY_BYTES, "burst_spin_cycles": BURST_SPIN_CYCLES, "env": {}}
    dg = None
    t_start = time.time()
    if not mock:
        import deep_gemm as dg
        torch.cuda.set_device(0)
        torch.cuda.set_stream(torch.cuda.Stream())
        dg.set_pdl(True)
        dg.use_deterministic_algorithms(True)
        rec["env"] = {"pdl": bool(dg.get_pdl()), "deterministic": bool(dg.get_deterministic_algorithms()),
                      "num_sms": int(dg.get_num_sms()), "deep_gemm": dg.__file__, "torch": torch.__version__,
                      "device": torch.cuda.get_device_name(0), "dg_cache": os.environ.get("DG_JIT_CACHE_DIR"),
                      "deep_gemm_c_sha256": sha256_of(Path(dg.__file__).with_name("_C.so"))}
    cases = {}
    for n in names:
        rec["cases"][n] = {}
        try:
            cases[n] = Case(n, dev, dg, mock)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            for m in G.MS:
                rec["cases"][n][str(m)] = {"error": f"setup: {type(e).__name__}: {str(e)[:300]}"}
    if a.set == "main":
        engine, why = None, None
        if not mock:
            try:
                engine = Engine(a.dense, dg)
                rec["env"]["dense"] = engine.identity
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                why = f"engine: {type(e).__name__}: {str(e)[:300]}"
        for n in [n for n in names if G.SPECS[n][0] == "fp8"]:
            q = "q_" + n
            rec["cases"][q] = {}
            try:
                if why or n not in cases:
                    raise RuntimeError(why or f"no base case {n}")
                cases[q] = QCase(cases[n], dev, engine, mock)
            except Exception as e:  # noqa: BLE001
                for m in G.MS:
                    rec["cases"][q][str(m)] = {"error": f"setup: {type(e).__name__}: {str(e)[:300]}"}
    sync(mock)
    # bitwise against M 192 on copy 0, and the warm-up (every configuration loaded before timing)
    refs = {}
    for n, c in list(cases.items()):
        try:
            full = max(G.MS)
            c.launch(full, 0)
            sync(mock)
            refs[n] = c.out[full].clone()
            for m in G.MS:
                r = rec["cases"][n].setdefault(str(m), {})
                c.launch(m, 0)
                sync(mock)
                o = c.out[m]
                if BUG == "unequal" and n == "attn_gate" and m == 48:
                    o = o.clone()
                    o[0, 0] = o[0, 0] + 1
                r["nan"] = bool(torch.isnan(o.float()).any())
                if m != full:
                    r["rows_equal_full"] = same_bits(o, refs[n][:m])
                for _ in range(WARMUP):
                    burst(c, m, mock, 1e9)
            sync(mock)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            for m in G.MS:
                rec["cases"][n][str(m)] = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
            cases.pop(n)
    spin = spin_ms(mock)
    rec["burst_spin_ms"] = spin
    samples = {(n, m): [] for n in cases for m in G.MS}
    singles = {(n, m): [] for n in cases for m in G.MS}
    late = {(n, m): 0 for n in cases for m in G.MS}
    order = list(samples)
    rnd = random.Random(SEED)
    for _ in range(REPS):
        rnd.shuffle(order)
        for n, m in order:
            if n not in cases:
                continue
            try:
                us, lt = burst(cases[n], m, mock, spin)
                samples[(n, m)].append(us)
                late[(n, m)] += lt
                singles[(n, m)].append(single(cases[n], m, mock))
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                for mm in G.MS:
                    rec["cases"][n][str(mm)] = {"error": f"timing: {type(e).__name__}: {str(e)[:300]}"}
                cases.pop(n)
    for n, c in cases.items():
        for m in G.MS:
            r = rec["cases"][n][str(m)]
            s = samples[(n, m)]
            r.update(us=statistics.median(s), samples=len(s), host_late=late[(n, m)],
                     spread=round((max(s) - min(s)) / statistics.median(s), 4) if s else None,
                     spin_us=statistics.median(singles[(n, m)]) if singles[(n, m)] else None, copies=c.copies)
            if m == max(G.MS):
                # a burst's output (its last launch: the last copy) against an eager call of the last copy
                burst(c, m, mock, 1e9)
                ref = c.fresh(m)
                c.launch(m, c.copies - 1, ref)
                sync(mock)
                r["graph_equals_eager"] = same_bits(c.out[m], ref)
            gu, ge = graph_times(c, m, mock)
            r["graph_us"], r["graph_error"] = gu, ge
            rd = c.read_bytes(m)
            print(f"DENSE5_CASE {n} M={m} us={r['us']:.2f} read_TBps={rd / (r['us'] * 1e-6) / 1e12:.3f} "
                  f"spread={r['spread']} late={r['host_late']} spin_us={r['spin_us']} graph_us={gu}", flush=True)
    rec["wall_s"] = round(time.time() - t_start, 1)
    rec["compile_refused"] = []
    (out / "dense5.json").write_text(json.dumps(rec, indent=1, sort_keys=True))
    print(f"DENSE5_BENCH done cases={len(cases)} wall={rec['wall_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
