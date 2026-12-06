#!/usr/bin/env python3
"""gen_fa4.py OUT_DIR: generate DeepInfer's FA4 vision attention kernels on this machine.

Provenance: the call is DeepInfer's vision tower (vit.py:107-122: flash_attn.cute.interface._flash_attn_fwd over q, k, v of
16 heads x 64 bf16, cu_seqlens varlen, non-causal, window (-1, -1), num_splits 1, no LSE); flash-attn-4 and the CuTe DSL are
the user's own downloads (requirements-fa4.txt). This script is the host-side harvest of that call, reduced to the
three calls that create the three compile keys, in the harvest's order, so the exported objects are byte for byte the tested
ones.

No GPU: CUDA_VISIBLE_DEVICES must be empty (torch fake tensors compile without running); the scheduler's SM count, the one
device fact the compile reads (cutlass.utils.HardwareInfo), is B200's 148; any other device query raises. No CUDA toolkit:
the DSL brings its own compiler.

Checks, each fatal: the DSL imported its cu13 toolkit flavour (a cu12 driver makes it pick cu12, whose SASS differs from
the tested one); and the fatbin embedded in each exported object hashes to expected-fatbins.sha256 (the tested copy). On success
OUT_DIR holds flash_attn_fwd_{0,1,2}.o and manifest.json.
"""
import hashlib
import json
import os
import struct
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPECTED = HERE / "expected-fatbins.sha256"
CALLS = [16, 160, 320]  # first lengths of compile keys 0, 1, 2 in the harvest (qkv_split layout)
H, D = 16, 64


def fail(msg):
    print(f"GEN_FA4_FAIL {msg}", flush=True)
    sys.exit(2)


def elf_symbol_bytes(path, name):
    """The bytes of symbol `name` in an ELF64 little-endian relocatable object (its section's file image)."""
    data = Path(path).read_bytes()
    if data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        fail(f"{path}: not an ELF64 little-endian object")
    shoff, = struct.unpack_from("<Q", data, 0x28)
    shentsize, shnum = struct.unpack_from("<HH", data, 0x3A)
    sections = [struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * shentsize) for i in range(shnum)]
    for sec in sections:
        if sec[1] != 2:  # SHT_SYMTAB
            continue
        strtab = sections[sec[6]]
        for off in range(sec[4], sec[4] + sec[5], sec[9]):
            st_name, st_info, st_other, st_shndx, st_value, st_size = struct.unpack_from("<IBBHQQ", data, off)
            end = data.index(b"\0", strtab[4] + st_name)
            if data[strtab[4] + st_name:end].decode() == name:
                target = sections[st_shndx]
                start = target[4] + st_value
                return data[start:start + st_size]
    fail(f"{path}: symbol {name} not found")


def main():
    out = Path(sys.argv[1])
    if out.exists():
        fail(f"{out} exists")
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
        fail("run with CUDA_VISIBLE_DEVICES= (the kernels are compiled for B200 on the host, not on a device)")
    out.mkdir(parents=True)
    os.environ.update(FLASH_ATTENTION_ARCH="sm_100a", CUTE_DSL_ARCH="sm_100a", FLASH_ATTENTION_NUM_SMS="148")
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode
    if torch.cuda.is_available():
        fail("a GPU is visible")
    import cutlass._mlir._mlir_libs._cutlass_ir as ir
    flavour = os.path.basename(ir.__file__)
    if ".cu13." not in flavour:
        fail(f"the CuTe DSL picked {flavour}; the tested kernels are cu13 (install nvidia-cutlass-dsl[cu13] and generate on a "
             "machine whose CUDA driver supports CUDA 13, or with no driver at all)")
    import cutlass.utils

    class B200HardwareInfo:
        SM_COUNT = 148

        def __init__(self, device_id: int = 0):
            pass

        def get_device_multiprocessor_count(self) -> int:
            return self.SM_COUNT

        def __getattr__(self, name):
            raise RuntimeError(f"HardwareInfo.{name} queried at compile time: not modelled")

    cutlass.utils.HardwareInfo = B200HardwareInfo
    import flash_attn.cute.tile_scheduler as ts
    if hasattr(ts, "cutlass"):
        ts.cutlass.utils.HardwareInfo = B200HardwareInfo
    from flash_attn.cute import interface as fi

    cache = fi._flash_attn_fwd.compile_cache
    t0 = time.time()
    keys = []
    with FakeTensorMode(allow_non_fake_inputs=True):
        for n in CALLS:
            qkv = torch.empty(n, 3 * H * D, device="cuda", dtype=torch.bfloat16)
            q, k, v = (t.view(-1, H, D) for t in torch.split(qkv, [H * D] * 3, dim=1))
            cu = torch.empty(2, device="cuda", dtype=torch.int32)
            fi._flash_attn_fwd(q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=n, max_seqlen_k=n, softmax_scale=None,
                               causal=False, window_size_left=-1, window_size_right=-1, num_splits=1, pack_gqa=None,
                               return_lse=False)
            new = [key for key in cache.cache if key not in keys]
            if len(new) != 1:
                fail(f"length {n} made {len(new)} new compile keys, expected 1")
            keys += new
    expected = {}
    for line in EXPECTED.read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            digest, label = line.split()
            expected[label] = digest
    records = []
    for i, key in enumerate(keys):
        stem = f"flash_attn_fwd_{i}"
        obj = out / f"{stem}.o"
        cache.cache[key].export_to_c(str(obj), stem)
        fatbin = hashlib.sha256(elf_symbol_bytes(obj, "kernels_binary")).hexdigest()
        records.append(dict(stem=stem, first_length=CALLS[i], object_sha256=hashlib.sha256(obj.read_bytes()).hexdigest(),
                            fatbin_sha256=fatbin))
        if fatbin != expected.get(f"key{i}"):
            fail(f"{stem}: embedded fatbin {fatbin[:16]} differs from the tested copy {expected.get(f'key{i}', '?')[:16]}")
    manifest = dict(seconds=round(time.time() - t0, 1), flavour=flavour, torch=torch.__version__, objects=records)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print("GEN_FA4_OK", json.dumps(manifest), flush=True)


if __name__ == "__main__":
    main()
