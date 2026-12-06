#!/usr/bin/env python3
"""selfcheck_fa4.py LIB: CPU-only checks of a built libd41f_fa4.so, with no GPU visible.

ABI version and the variant boundaries (<= 128, <= 256, > 256); then one call with placeholder device pointers. With no device
the generated function must get past its own argument checks (types, ndim, dtype, alignment, unit strides, the 25 positions)
and fail only when it reaches CUDA; an argument complaint ("Mismatched ..." / "expected ...") means fa4_entry.cc passed the
wrong layout. Run with CUDA_VISIBLE_DEVICES= ."""
import ctypes, os, sys

if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
    sys.exit("SELFCHECK_FAIL run with CUDA_VISIBLE_DEVICES=")
lib = ctypes.CDLL(sys.argv[1])
lib.d41f_fa4_abi_version.restype = ctypes.c_int32
lib.d41f_fa4_variant.restype = ctypes.c_int32
lib.d41f_fa4_variant.argtypes = [ctypes.c_int32]
assert lib.d41f_fa4_abi_version() == 1, "ABI version"
for n, want in [(0, -1), (1, 0), (16, 0), (128, 0), (129, 1), (160, 1), (256, 1), (257, 2), (320, 2), (8549, 2)]:
    got = lib.d41f_fa4_variant(n)
    assert got == want, f"variant({n}) = {got}, expected {want}"


class Args(ctypes.Structure):
    _fields_ = [("q", ctypes.c_void_p), ("k", ctypes.c_void_p), ("v", ctypes.c_void_p), ("out", ctypes.c_void_p),
                ("cu_seqlens", ctypes.c_void_p), ("total", ctypes.c_int64), ("batch", ctypes.c_int64),
                ("q_row_stride", ctypes.c_int64), ("k_row_stride", ctypes.c_int64), ("v_row_stride", ctypes.c_int64),
                ("out_row_stride", ctypes.c_int64), ("num_heads", ctypes.c_int32), ("head_dim", ctypes.c_int32),
                ("max_seqlen", ctypes.c_int32), ("device", ctypes.c_int32), ("softmax_scale", ctypes.c_float),
                ("reserved", ctypes.c_int32), ("stream", ctypes.c_void_p)]


base = 1 << 32  # placeholder device addresses, 16-byte aligned, never dereferenced on the host
a = Args(base, base + (1 << 24), base + (2 << 24), base + (3 << 24), base + (4 << 24), 300, 1, 3072, 3072, 3072, 1024,
         16, 64, 300, 0, 0.125, 0, None)
err = ctypes.create_string_buffer(1024)
lib.d41f_fa4_varlen_fwd.restype = ctypes.c_int32
rc = lib.d41f_fa4_varlen_fwd(ctypes.byref(a), err, ctypes.c_size_t(1024))
msg = err.value.decode(errors="replace")
print(f"call rc={rc} reason={msg[:400]}")
if rc == 0:
    sys.exit("SELFCHECK_FAIL the call returned 0 without a device")
if "Mismatched" in msg or "expected" in msg.lower() or "Expects" in msg:
    sys.exit(f"SELFCHECK_FAIL argument layout rejected: {msg[:300]}")
print("SELFCHECK_OK")
