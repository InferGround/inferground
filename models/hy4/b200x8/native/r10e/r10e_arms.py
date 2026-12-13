"""The arms of Hy4's static-scheduler single-GPU job (criteria: r10e_gate.py, fixed before any data).

Test only (a measuring tool: not in the engine, not in a release asset). One step per process:

  --step stage-sdk  CPU, before the job: an SDK directory the arms load, from the release build's kernel
                    tree (--tree: its sdk/ group and the flashinfer-cubin wheel the installed SDK takes its
                    cubins from) and a libfmha.so build (--fmha: build-fmha.py's --out, the module and its
                    record). --kind base: the release's manifest and the plain module; --kind static: the
                    module built with --static-sparse and the manifest with static_sparse_scheduler true.
                    The cubins are copied from the wheel by key into cubins/<sha256>.cubin (checked against
                    the manifest), the adapter and frame from sdk/ (checked). Writes STAGED.json; refuses
                    an existing --out.
  --step preflight  CPU, no GPU visible: the judge's selftest; both staged SDK directories against their
                    pinned listings (--base-listing, --static-listing) and their manifests
                    (modules, cubins, the module records, the pinned device digest of build-fmha.py, the
                    flags and patches each must have, the same cubins, adapter and frame in both); each
                    loaded through its C ABI in a child process (modules opened, cubins registered: host
                    calls only) -> r10e-preflight.json; anything short of PREFLIGHT_OK makes NO_RESULT.
  --step arm        GPU: --arm base | static | neg on --sdk (base and neg the base SDK, static the static
                    one); the static arm also times and hashes the release's split launches on its own
                    module at the timed row counts, in the same repeats, alternating which goes first
                    -> r10e-<arm>.json (the record r10e_gate.py reads) and r10e-<arm>.sample.pt (repeat
                    0's output rows of the decision cases, every 37th row and the first 64, for a diagnosis
                    without the GPU).
  --step kernels    GPU, with FLASHINFER_LOG_LEVEL=debug: --arm on --sdk as the arm, one untimed call per
                    shape at the judge's KERNEL_ROWS between launch-log marks (the module prints each
                    launch's kernel name and grid on stdout) -> r10e-<arm>-kernels.json without launches.
  --step parse-kernels  CPU: that step's log (--log) into r10e-<arm>-kernels.json (attn_sink/sink_gate.py's
                    parse_log: per case the launches, their kernel names and grids).
  --step load       CPU: one SDK through SdkKernel(None) (the preflight's child).

The launches are the release decoder's (hy4-engine r5_native_mla/packed.rs): libadapter.so's
hy4_capacity_sparse_mla_fp8 -> libfmha.so, the 96-byte decode struct with the sinks, sm_count =
min(SM, rows of the launch) (batch_invariant, the release default), no PDL, the 384 MiB workspace and the
counter zeroed once (attn_sink/s1_arms.py's SdkKernel opens the SDK). Inputs: one generator seed, CPU
generation, the same in every arm (their sha256 recorded): a KV pool of 40,960 FP8 tokens, per shape 4,096
rows of FP8 queries, their top-k tables (attn_sink/sink_gate.make_tables: every token when the row's KV is
at most top-k, else a random top-k subset) and KV lengths (the short shape cycles the judge's SHORT_KV);
fixed sinks.

--mock runs on the CPU with small heads and widths and a stand-in kernel (a function of each row's query,
first table entry and length, the same however the rows are split): the negative control flips some
short-KV rows over SM in some repeats, timings come from a launch model, and with FLASHINFER_LOG_LEVEL=debug
it prints the module's launch lines (kernel name per the arm's scheduler). R10E_MOCK_BUG makes one arm wrong
so every verdict branch is rehearsed: static-row | static-rep | base-rep | neg-clean | slow | nan | inputs |
error | host-bound | kernel (the static arm logs the persistent scheduler over SM).
English-only code (gate: scripts/check-code-english.sh).
"""
import argparse
import ctypes
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r10e_gate as G  # noqa: E402

REPO = HERE.parents[4]
BUILDER = REPO / "models/hy4/b200x8/hy4-serve/tools/build-fmha.py"
ATTN_SINK = HERE.parent / "attn_sink"
SEED = 20261207
MAX_ROWS = max(G.ROWS)
KV_TOKENS = 40960
TOP_K = 2048
SAMPLE_ROWS = (192, G.DECISION_ROWS)
SAMPLE_STEP = 37
HASH_WORDS_SEED = 7
CLOCK_HZ = 1.9e9          # the sleep kernel counts SM clocks; the B200's clock under this load
MOCK_DIMS = {"heads": 2, "dim": 16, "vdim": 8, "top_k": 64}
MOCK_BUGS = ("static-row", "static-rep", "base-rep", "neg-clean", "slow", "nan", "inputs", "error", "host-bound",
             "kernel")
MOCK_KERNEL = "fmhaSm100fKernel_QkvE4m3OBfloat16HQk576HV512PagedKvDenseStaticTokenSparseP1VarSeqQ64Kv128%sKeepsAbForGen"
M64 = (1 << 64) - 1


def bug():
    return os.environ.get("R10E_MOCK_BUG", "")


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256(path):
    return sha256_bytes(Path(path).read_bytes())


def pinned_device_digest():
    import re
    pin = re.search(r'^DEVICE_DIGEST = "([0-9a-f]{64})"$', BUILDER.read_text(), re.M)
    return pin.group(1) if pin else None


def sdk_identity(manifest):
    """packed.rs sdk_identity, as scripts/hy4/derive-sdk.py computes it."""
    text = ""
    for name in sorted(manifest["modules"]):
        row = manifest["modules"][name]
        text += (f"module {name} built {row['device_digest']}\n" if "built" in row
                 else f"module {name} {row['bytes']} {row['sha256']}\n")
    for row in sorted(manifest["cubins"], key=lambda r: r["file"]):
        text += f"cubin {row['file']} {row['key']} {row['bytes']} {row['sha256']}\n"
    text += f"static_sparse_scheduler {str(manifest.get('static_sparse_scheduler', False)).lower()}\n"
    text += f"attention_sinks {str(manifest.get('attention_sinks', False)).lower()}\n"
    return sha256_bytes(text.encode())


# ---------------------------------------------------------------------------------------------
# stage-sdk and the SDK checks

def stage_sdk(kind, tree, fmha, out):
    tree, fmha, out = Path(tree), Path(fmha), Path(out)
    if out.exists():
        raise SystemExit(f"R10E_STAGE refused: {out} exists")
    src, wheel = tree / "sdk", tree / "flashinfer-cubin/flashinfer_cubin/cubins"
    manifest = json.loads((src / "manifest.json").read_text())
    record = json.loads((fmha / "libfmha.so.json").read_text())
    lib = (fmha / "libfmha.so").read_bytes()
    problems = check_module(record, lib, manifest, kind, release=True)
    if problems:
        raise SystemExit(f"R10E_STAGE refused: {problems}")
    if kind == "static":
        manifest["static_sparse_scheduler"] = True
    part = out.with_name(out.name + ".part")
    shutil.rmtree(part, ignore_errors=True)
    (part / "cubins").mkdir(parents=True)
    for name in ("libadapter.so", "libframe.so"):
        row = manifest["modules"][name]
        data = (src / name).read_bytes()
        if len(data) != row["bytes"] or sha256_bytes(data) != row["sha256"]:
            raise SystemExit(f"R10E_STAGE refused: {src / name} is not the manifest's")
        (part / name).write_bytes(data)
    for row in manifest["cubins"]:
        data = (wheel / row["key"]).read_bytes()
        if len(data) != row["bytes"] or sha256_bytes(data) != row["sha256"]:
            raise SystemExit(f"R10E_STAGE refused: the wheel's {row['key']} is not the manifest's")
        (part / row["file"]).write_bytes(data)
    (part / "libfmha.so").write_bytes(lib)
    shutil.copyfile(fmha / "libfmha.so.json", part / "libfmha.so.json")
    raw = (json.dumps(manifest, indent=1, sort_keys=True) + "\n").encode()
    (part / "manifest.json").write_bytes(raw)
    staged = {"kind": kind, "tree": str(tree), "fmha": str(fmha), "manifest_sha256": sha256_bytes(raw),
              "identity": sdk_identity(manifest), "libfmha_sha256": record["sha256"],
              "release_manifest_sha256": sha256(src / "manifest.json")}
    (part / "STAGED.json").write_text(json.dumps(staged, indent=1) + "\n")
    os.replace(part, out)
    print(f"R10E_STAGE {kind} -> {out} identity {staged['identity']} libfmha {record['sha256'][:16]}")
    return 0


def check_module(record, lib, manifest, kind, release=False):
    """Why the module and its record are not the `kind` arm's (an empty list when they are)."""
    p, pin = [], pinned_device_digest()
    if record.get("module") != "libfmha.so" or record.get("bytes") != len(lib) or record.get("sha256") != sha256_bytes(lib):
        p.append("libfmha.so differs from its record")
    if record.get("device_digest") != pin or manifest["modules"]["libfmha.so"].get("device_digest") != pin:
        p.append(f"device digest {record.get('device_digest')} / manifest "
                 f"{manifest['modules']['libfmha.so'].get('device_digest')}, pinned {pin}")
    if record.get("builder") != "hy4-serve/tools/build-fmha.py":
        p.append("the record names another build script")
    patches = record.get("patches")
    if kind == "base" and patches is not None:
        p.append(f"the base module is patched ({patches})")
    if kind == "static" and patches != [G.STATIC_PATCH]:
        p.append(f"the static module's patches are {patches}, not [{G.STATIC_PATCH}]")
    flag = manifest.get("static_sparse_scheduler")
    if (release or kind == "base") and flag is not False:
        p.append(f"the manifest's static_sparse_scheduler is {flag}")
    if not release and kind == "static" and flag is not True:
        p.append(f"the static manifest's static_sparse_scheduler is {flag}")
    if manifest.get("attention_sinks") is not True:
        p.append("the manifest's attention_sinks is not true")
    return p


def sdk_info(sdk):
    sdk = Path(sdk)
    raw = (sdk / "manifest.json").read_bytes()
    manifest, record = json.loads(raw), json.loads((sdk / "libfmha.so.json").read_text())
    return {"dir": str(sdk), "manifest_sha256": sha256_bytes(raw), "identity": sdk_identity(manifest),
            "static_sparse_scheduler": manifest.get("static_sparse_scheduler"), "patches": record.get("patches") or [],
            "libfmha_sha256": sha256(sdk / "libfmha.so"), "device_digest": record.get("device_digest")}


def check_sdk(sdk, kind):
    """Why a staged SDK directory is not the `kind` arm's (an empty list when it is)."""
    sdk = Path(sdk)
    manifest = json.loads((sdk / "manifest.json").read_text())
    p = check_module(json.loads((sdk / "libfmha.so.json").read_text()), (sdk / "libfmha.so").read_bytes(), manifest, kind)
    for name, row in manifest["modules"].items():
        if "built" not in row and sha256(sdk / name) != row["sha256"]:
            p.append(f"{name} differs from the manifest")
    bad = [r["file"] for r in manifest["cubins"] if not (sdk / r["file"]).is_file() or sha256(sdk / r["file"]) != r["sha256"]]
    if bad or len(manifest["cubins"]) != 47:
        p.append(f"{len(manifest['cubins'])} cubins, wrong or missing {bad[:3]}")
    return p, manifest


# ---------------------------------------------------------------------------------------------
# preflight and the load child

def listing(root):
    """sha256 of the sorted lines "<relative path> <sha256>" of every file under root, and the count."""
    root = Path(root)
    rows = sorted(f"{p.relative_to(root)} {sha256(p)}" for p in root.rglob("*") if p.is_file())
    return sha256_bytes(("\n".join(rows) + "\n").encode()), len(rows)


def preflight(a):
    out = Path(a.out)
    rec, ok = {"checks": {}}, True

    def note(name, good, detail=""):
        nonlocal ok
        ok &= bool(good)
        rec["checks"][name] = {"ok": bool(good), "detail": detail}
        print(f"R10E_PREFLIGHT {name} {'OK' if good else 'FAIL'} {str(detail)[:240]}", flush=True)

    st = subprocess.run([sys.executable, "-I", "-B", str(HERE / "r10e_gate.py"), "--selftest"], capture_output=True, text=True)
    note("gate_selftest", st.returncode == 0, (st.stdout.strip().splitlines() or [st.stderr[-200:]])[-1])
    manifests = {}
    for kind, sdk, pin in (("base", a.base_sdk, a.base_listing), ("static", a.static_sdk, a.static_listing)):
        got, count = listing(sdk)
        note(f"listing_{kind}", got == pin, f"{got} ({count} files) pinned {pin}")
    for kind, sdk in (("base", a.base_sdk), ("static", a.static_sdk)):
        problems, manifests[kind] = check_sdk(sdk, kind)
        note(f"sdk_{kind}", not problems, problems or sdk_info(sdk))
    if ok:
        b, s = manifests["base"], manifests["static"]
        same = b["cubins"] == s["cubins"] and b["modules"] == s["modules"] \
            and {k: v for k, v in b.items() if k != "static_sparse_scheduler"} == {k: v for k, v in s.items() if k != "static_sparse_scheduler"}
        note("sdk_pair", same, "the two manifests differ only in static_sparse_scheduler")
        modules = all(sha256(Path(a.base_sdk) / n) == sha256(Path(a.static_sdk) / n) for n in ("libadapter.so", "libframe.so"))
        note("sdk_modules", modules, "the same adapter and frame in both")
    if ok:
        for kind, sdk in (("base", a.base_sdk), ("static", a.static_sdk)):
            child = subprocess.run([sys.executable, "-I", "-B", str(Path(__file__).resolve()), "--step", "load", "--sdk", sdk],
                                   capture_output=True, text=True, timeout=120)
            last = (child.stdout.strip().splitlines() or [child.stderr.strip()[-300:]])[-1]
            note(f"load_{kind}", child.returncode == 0 and last.startswith("R10E_LOAD OK"), last)
    rec["ok"] = ok
    rec["sdk"] = {k: sdk_info(v) for k, v in (("base", a.base_sdk), ("static", a.static_sdk))}
    (out / "r10e-preflight.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(f"R10E_PREFLIGHT {'OK' if ok else 'REJECTED'}")
    return 0 if ok else 3


def load_child(a):
    sys.path.insert(0, str(ATTN_SINK))
    import s1_arms as S
    k = S.SdkKernel(a.sdk, None)
    print(f"R10E_LOAD OK cubins={len(k.images)} hits={k.adapter.r5_fmha_cubin_hits()} misses={k.adapter.r5_fmha_cubin_misses()}")
    return 0


# ---------------------------------------------------------------------------------------------
# inputs

def tensor_sha(t):
    import torch
    t = t.detach().contiguous().cpu()
    if t.dtype in (torch.float8_e4m3fn, torch.bfloat16):
        t = t.view(torch.uint8)
    return sha256_bytes(t.numpy().tobytes())


def make_inputs(mock, seed):
    """{shape: {...}} on the CPU and their sha256: the same in every arm for the same seed."""
    import torch
    sys.path.insert(0, str(ATTN_SINK))
    import sink_gate as sg
    dims = MOCK_DIMS if mock else {"heads": sg.HEADS, "dim": sg.DIM, "vdim": sg.VDIM, "top_k": TOP_K}
    g = torch.Generator().manual_seed(seed)
    kv = torch.randn((KV_TOKENS, dims["dim"]), generator=g).to(torch.bfloat16).to(torch.float8_e4m3fn)
    sinks = (torch.randn((dims["heads"],), generator=g) * 2.0).to(torch.float32)
    shas = {"kv": tensor_sha(kv), "sinks": tensor_sha(sinks)}
    shapes = {}
    for shape in G.SHAPES:
        if shape == "prefill":
            lens = torch.arange(1, MAX_ROWS + 1)
        elif shape == "extend":
            lens = torch.arange(6145, 6145 + MAX_ROWS)
        elif shape == "short":
            lens = torch.tensor(G.SHORT_KV)[torch.arange(MAX_ROWS) % len(G.SHORT_KV)]
        else:
            base = torch.randint(1024, 32768 - 4 + 1, (-(-MAX_ROWS // 4),), generator=g)
            lens = (base[:, None] + torch.arange(1, 5)[None, :]).reshape(-1)[:MAX_ROWS]
        assert int(lens.max()) <= KV_TOKENS
        tables = sg.make_tables(lens, dims["top_k"], g, "cpu")
        q = torch.randn((MAX_ROWS, dims["heads"], dims["dim"]), generator=g).to(torch.bfloat16).to(torch.float8_e4m3fn)
        seq_lens = torch.clamp(lens, max=dims["top_k"]).to(torch.int32).contiguous()
        shapes[shape] = {"lens": lens, "seq_lens": seq_lens, "tables": tables.contiguous(), "q8": q}
        shas[shape] = {k: tensor_sha(v) for k, v in shapes[shape].items()}
    return {"kv": kv, "sinks": sinks, "shapes": shapes, "dims": dims}, shas


# ---------------------------------------------------------------------------------------------
# the kernels

class RealKernel:
    def __init__(self, sdk, dev, dims):
        import torch
        sys.path.insert(0, str(ATTN_SINK))
        import s1_arms as S
        self.S, self.torch, self.dev, self.dims = S, torch, dev, dims
        self.k = S.SdkKernel(sdk, dev)
        self.sm = self.k.sm

    def launch(self, inp, kv, sinks, out, parts, max_seq_len):
        S, k, top_k = self.S, self.k, self.dims["top_k"]
        for first, count in parts:
            sl = slice(first, first + count)
            tensors = (out[sl], inp["q8"][sl], kv, k.workspace, k.counter, inp["tables"][sl].view(count, 1, top_k),
                       inp["seq_lens"][sl], sinks)
            views = [S.Tensor.view(t, code) for t, code in
                     zip(tensors, (S.BFLOAT, S.FP8, S.FP8, S.UINT, S.UINT, S.INT, S.INT, S.FLOAT))]
            args = S.Decode(*(ctypes.pointer(v) for v in views[:7]), int(max_seq_len), min(self.sm, count), S.SCALE, 0,
                            ctypes.pointer(views[7]))
            status = k.invoke(k.entry, k.setter, k.stream.cuda_stream, ctypes.byref(args))
            if status != 0:
                raise RuntimeError(f"the SDK returned {status} (rows {first}+{count})")

    def misses(self):
        return self.k.adapter.r5_fmha_cubin_misses()


class MockKernel:
    """A function of each row's query, first table entry and length: the same however rows are split."""

    def __init__(self, arm, dims):
        import torch
        self.torch, self.arm, self.dims, self.sm = torch, arm, dims, G.SM
        self.rep, self.shape, self.rows = 0, "", 0

    def launch(self, inp, kv, sinks, out, parts, max_seq_len):
        torch, d = self.torch, self.dims
        for first, count in parts:
            sl = slice(first, first + count)
            q = inp["q8"][sl].float()
            first_kv = kv[inp["tables"][sl, 0].clamp(min=0).long()].float()
            scale = (inp["seq_lens"][sl].float() / d["top_k"])[:, None, None]
            val = q[:, :, :d["vdim"]] * first_kv[:, None, :d["vdim"]] * scale + sinks[None, :, None]
            out[sl] = val.to(torch.bfloat16).view(count, 1, d["heads"], d["vdim"])
            if os.environ.get("FLASHINFER_LOG_LEVEL", "").lower() == "debug":
                sched = "Static" if self.arm == "static" and count > self.sm and bug() != "kernel" else "Persistent"
                name = MOCK_KERNEL % sched
                print(f"[DEBUG] TRTLLM-Gen launch info (in TllmGenFmhaKernel E4m3, E4m3, E4m3, Bfloat16, 100): kernelName = {name}",
                      flush=True)
                print(f"[DEBUG] TRTLLM-Gen launch info: numCtasX = 1, numCtasY = 1, numCtasZ = {count}, clusterDimX = 1", flush=True)
                print(f"[DEBUG] TRTLLM-Gen final launch: kernelName = {name}, multiCtasKvMode = 0, numCtasX = 1, "
                      f"numCtasY = 1, numCtasZ = {count}", flush=True)
        self.fault(inp, out)

    def fault(self, inp, out):
        b, rows, rep, arm = bug(), self.rows, self.rep, self.arm
        if arm == "neg" and rows > G.SM and b != "neg-clean":
            for r in range(rows):
                if int(inp["lens"][r]) <= 64 and (rep * 31 + r) % 11 == 0:
                    out[r] += 1.0
        if arm == "static" and b == "static-row" and self.shape == "extend" and rows == 192:
            out[5] += 1.0
        if arm == "static" and b == "static-rep" and rows == 7 and rep == 20:
            out[6] += 1.0
        if arm == "base" and b == "base-rep" and rows == 1502 and rep == 2:
            out[9] += 1.0
        if arm == "static" and b == "nan" and rows == G.DECISION_ROWS and rep == 4:
            out[0] = float("nan")
        if arm == "static" and b == "error" and rows == 1024:
            raise RuntimeError("R10E_MOCK_BUG error")

    def model_us(self, parts, rows):
        us = sum(8.0 + 0.2 * n for _, n in parts)
        if self.arm == "static" and bug() == "slow":
            us = sum(8.0 + 0.2 * n for _, n in G.launch_parts(rows, G.SM))
        return us + 0.01 * (self.rep % 3)

    def misses(self):
        return 0


# ---------------------------------------------------------------------------------------------
# the arm

def arm(a):
    import torch
    mock = a.mock
    if bug() and (not mock or bug() not in MOCK_BUGS):
        raise SystemExit(f"R10E_STEP R10E_MOCK_BUG={bug()} needs --mock and one of {MOCK_BUGS}")
    t0 = time.time()
    seed = SEED + (1 if mock and a.arm == "static" and bug() == "inputs" else 0)
    host, shas = make_inputs(mock, seed)
    dims = host["dims"]
    rec = {"schema": G.SCHEMA, "arm": a.arm, "mock": mock, "mock_bug": bug() or None, "seed": seed,
           "sdk": sdk_info(a.sdk), "inputs_sha256": shas, "dims": dims, "complete": False, "errors": [],
           "launch_rule": "base: launch_parts(rows, SM); static and neg: one launch; sm_count = min(SM, rows of the launch)"}
    if mock:
        dev, kernel = torch.device("cpu"), MockKernel(a.arm, dims)
        rec["sm"] = G.SM
    else:
        if not torch.cuda.is_available():
            raise SystemExit("R10E_STEP no CUDA device (use --mock for the CPU rehearsal)")
        dev = torch.device("cuda", 0)
        kernel = RealKernel(a.sdk, dev, dims)
        rec["sm"] = kernel.sm
        rec["device"] = torch.cuda.get_device_name(dev)
    sm = rec["sm"]
    kv = host["kv"].to(dev).view(-1, 1, 64, dims["dim"]) if not mock else host["kv"]
    sinks = host["sinks"].to(dev)
    shapes = {s: {k: v.to(dev) for k, v in host["shapes"][s].items()} for s in G.SHAPES}
    out = torch.full((MAX_ROWS, 1, dims["heads"], dims["vdim"]), float("nan"), dtype=torch.bfloat16, device=dev)
    words = out[0].numel() * 2 // 8
    hg = torch.Generator().manual_seed(HASH_WORDS_SEED)
    mult = [(torch.randint(-(1 << 62), 1 << 62, (words,), generator=hg, dtype=torch.int64) | 1).to(dev) for _ in range(2)]
    salt = torch.tensor(0x5BD1E9955BD1E995, dtype=torch.int64, device=dev)
    stream = kernel.k.stream if not mock else None
    samples = {}
    if not mock:
        torch.cuda.synchronize(dev)

    def hashes(rows):
        x = out[:rows].reshape(rows, -1).view(torch.int64)
        return torch.stack([(x * mult[0]).sum(1), ((x ^ salt) * mult[1]).sum(1)], 1).cpu()

    def hexes(h, rows_idx):
        return ["".join(format(int(v) & M64, "016x") for v in h[r].tolist()) for r in rows_idx]

    def call(inp, parts, max_seq_len, rows, rep, timed):
        """One call; (us, host_bound) when timed."""
        if mock:
            kernel.rep, kernel.rows = rep, rows
            out[:rows].fill_(float("nan"))
            kernel.launch(inp, kv, sinks, out, parts, max_seq_len)
            hb = bug() == "host-bound" and a.arm == "static" and rows == 1024 and rep < G.REPS - G.MIN_VALID + 1
            return kernel.model_us(parts, rows), hb
        with torch.cuda.stream(stream):
            out[:rows].fill_(float("nan"))
            if not timed:
                kernel.launch(inp, kv, sinks, out, parts, max_seq_len)
                return None, None
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            torch.cuda._sleep(int((1000 + 100 * len(parts)) * 1e-6 * CLOCK_HZ))
            e0.record(stream)
            kernel.launch(inp, kv, sinks, out, parts, max_seq_len)
            e1.record(stream)
            hb = e0.query()
        stream.synchronize()
        return e0.elapsed_time(e1) * 1000.0, bool(hb)

    cases = {}
    try:
        # The first launches load the cubins' modules.
        call(shapes["extend"], G.expected_parts(a.arm, 296, sm), int(host["shapes"]["extend"]["lens"][:296].max()), 296, 0, False)
        for shape in G.SHAPES:
            inp = shapes[shape]
            if mock:
                kernel.shape = shape
            cases[shape] = {}
            for rows in G.ROWS:
                parts = G.expected_parts(a.arm, rows, sm)
                max_seq_len = int(host["shapes"][shape]["lens"][:rows].max())
                for _ in range(2):
                    call(inp, parts, max_seq_len, rows, 0, False)
                pair = a.arm == "static" and rows in G.TIMING_ROWS
                split = G.launch_parts(rows, sm)
                us, hb, nan, diffs, h0 = [], [], [], [], None
                us_split, hb_split, split_diff_rows = [], [], 0
                for rep in range(G.REPS):
                    if pair and rep % 2 == 1:
                        u, b = call(inp, split, max_seq_len, rows, rep, True)
                        us_split.append(round(u, 3))
                        hb_split.append(b)
                        hs = hashes(rows)
                    u, b = call(inp, parts, max_seq_len, rows, rep, True)
                    us.append(round(u, 3))
                    hb.append(b)
                    h = hashes(rows)
                    if pair and rep % 2 == 0:
                        u, b = call(inp, split, max_seq_len, rows, rep, True)
                        us_split.append(round(u, 3))
                        hb_split.append(b)
                        hs = hashes(rows)
                    if pair:
                        split_diff_rows += int((hs != h).any(1).sum())
                    nan.append(int(out[:rows].reshape(rows, -1).isnan().any(1).sum()))
                    if rep == 0:
                        h0 = h
                        if rows in SAMPLE_ROWS:
                            pick = sorted(set(range(min(64, rows))) | set(range(0, rows, SAMPLE_STEP)))
                            samples[f"{shape}/{rows}"] = {"rows": pick, "out": out[pick].cpu().clone()}
                    else:
                        changed = (h != h0).any(1).nonzero().flatten().tolist()
                        diffs += [[rep, r, x] for r, x in zip(changed, hexes(h, changed))]
                if kernel.misses():
                    raise RuntimeError(f"cubin misses {kernel.misses()} ({shape} {rows})")
                cases[shape][str(rows)] = {"parts": parts, "sm_counts": [min(sm, n) for _, n in parts],
                                           "max_seq_len": max_seq_len, "rep0": "".join(hexes(h0, range(rows))),
                                           "diffs": diffs[:2000], "diff_count": len(diffs), "us": us,
                                           "host_bound": hb, "nan_rows": nan}
                if pair:
                    cases[shape][str(rows)].update({"split_parts": split, "us_split": us_split,
                                                    "host_bound_split": hb_split, "split_diff_rows": split_diff_rows})
            print(f"R10E_ARM {a.arm} {shape} done {time.time() - t0:.1f}s", flush=True)
        rec["complete"] = True
    except Exception as e:  # noqa: BLE001 -- recorded, the judge makes it NO_RESULT
        rec["errors"].append(f"{type(e).__name__}: {e}")
    rec["cases"] = cases
    rec["wall_s"] = round(time.time() - t0, 1)
    outdir = Path(a.out)
    (outdir / f"r10e-{a.arm}.json").write_text(json.dumps(rec) + "\n")
    torch.save(samples, outdir / f"r10e-{a.arm}.sample.pt")
    print(f"R10E_STEP {a.arm} complete={rec['complete']} errors={rec['errors'][:1]} wall={rec['wall_s']}s")
    return 0 if rec["complete"] else 1


def kernels(a):
    """One untimed call per shape at KERNEL_ROWS between launch-log marks; the module prints the launches."""
    import torch
    sys.path.insert(0, str(ATTN_SINK))
    import sink_gate as sg
    mock = a.mock
    if bug() and (not mock or bug() not in MOCK_BUGS):
        raise SystemExit(f"R10E_STEP R10E_MOCK_BUG={bug()} needs --mock and one of {MOCK_BUGS}")
    host, shas = make_inputs(mock, SEED)
    dims = host["dims"]
    rec = {"schema": G.KERNELS_SCHEMA, "arm": a.arm, "mock": mock, "sdk": sdk_info(a.sdk), "inputs_sha256": shas,
           "log_level": os.environ.get("FLASHINFER_LOG_LEVEL"), "complete": False, "errors": [], "cases": []}
    if mock:
        dev, kernel = torch.device("cpu"), MockKernel(a.arm, dims)
    else:
        if not torch.cuda.is_available():
            raise SystemExit("R10E_STEP no CUDA device (use --mock for the CPU rehearsal)")
        dev = torch.device("cuda", 0)
        kernel = RealKernel(a.sdk, dev, dims)
    sm = G.SM if mock else kernel.sm
    kv = host["kv"].to(dev).view(-1, 1, 64, dims["dim"]) if not mock else host["kv"]
    sinks = host["sinks"].to(dev)
    out = torch.full((MAX_ROWS, 1, dims["heads"], dims["vdim"]), float("nan"), dtype=torch.bfloat16, device=dev)
    try:
        for shape in G.SHAPES:
            inp = {k: v.to(dev) for k, v in host["shapes"][shape].items()}
            for rows in G.KERNEL_ROWS:
                parts = G.expected_parts(a.arm, rows, sm)
                max_seq_len = int(host["shapes"][shape]["lens"][:rows].max())
                if mock:
                    kernel.rows, kernel.shape = rows, shape
                sg.mark(f"BEGIN {shape} {rows}")
                if mock:
                    kernel.launch(inp, kv, sinks, out, parts, max_seq_len)
                else:
                    with torch.cuda.stream(kernel.k.stream):
                        kernel.launch(inp, kv, sinks, out, parts, max_seq_len)
                    kernel.k.stream.synchronize()
                sg.mark(f"END {shape} {rows}")
                rec["cases"].append(f"{shape} {rows}")
        rec["complete"] = True
    except Exception as e:  # noqa: BLE001 -- recorded, the judge makes it NO_RESULT
        rec["errors"].append(f"{type(e).__name__}: {e}")
    sg.mark("DONE")
    (Path(a.out) / f"r10e-{a.arm}-kernels.json").write_text(json.dumps(rec) + "\n")
    print(f"R10E_STEP {a.arm}-kernels complete={rec['complete']} errors={rec['errors'][:1]} cases={len(rec['cases'])}")
    return 0 if rec["complete"] else 1


def parse_kernels(a):
    """The kernels step's log into its record: per case the launches (sink_gate.parse_log)."""
    sys.path.insert(0, str(ATTN_SINK))
    import sink_gate as sg
    path = Path(a.out) / f"r10e-{a.arm}-kernels.json"
    rec = json.loads(path.read_text())
    launches = sg.parse_log(a.log)
    rec["launches"] = {case: launches.get(case, []) for case in rec.get("cases", [])}
    missing = [case for case, got in rec["launches"].items() if not got]
    path.write_text(json.dumps(rec) + "\n")
    names = sorted({x.get("final_kernel") or x.get("kernel") for got in rec["launches"].values() for x in got})
    print(f"R10E_STEP {a.arm}-parse cases={len(rec['launches'])} without_launches={len(missing)} kernels={names}")
    return 0 if rec["launches"] and not missing else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--step", required=True, choices=("stage-sdk", "preflight", "arm", "kernels", "parse-kernels", "load"))
    ap.add_argument("--kind", choices=("base", "static"))
    ap.add_argument("--tree")
    ap.add_argument("--fmha")
    ap.add_argument("--arm", choices=G.ARMS)
    ap.add_argument("--sdk")
    ap.add_argument("--base-sdk")
    ap.add_argument("--static-sdk")
    ap.add_argument("--base-listing")
    ap.add_argument("--static-listing")
    ap.add_argument("--out")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--log")
    a = ap.parse_args()
    if a.step == "stage-sdk":
        return stage_sdk(a.kind, a.tree, a.fmha, a.out)
    if a.step == "preflight":
        return preflight(a)
    if a.step == "load":
        return load_child(a)
    if a.step == "kernels":
        return kernels(a)
    if a.step == "parse-kernels":
        return parse_kernels(a)
    return arm(a)


if __name__ == "__main__":
    sys.exit(main())
