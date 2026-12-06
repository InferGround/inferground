#!/usr/bin/env bash
# dense-gemv-build.sh - build the batched dense GEMV fp4 C ABI (cell-4 D2a).
# CPU-only, default OFF. Mirrors scripts/dsv4/deepgemm-build.sh in shape: one
# nvcc line producing a shared library the ig-kernels crate links only when
# IG_DENSE_FP8=1. Requires the cutlass include tree at IG_CUTLASS_PATH (the
# local sandbox copy carries a CUDA 12.8 compatibility patch; the remote CUDA
# 13 build needs no patch).
#
# Usage:
#   IG_CUTLASS_PATH=<cutlass-root> dense-gemv-build.sh --out <dir>   (build libdense_gemv_cabi.so)
#   IG_CUTLASS_PATH=<cutlass-root> dense-gemv-build.sh --selftest --out <dir>
#                                 (symbols in the built lib + the e2m1 pack/unpack probe)
set -uo pipefail

WT="$(cd "$(dirname "$0")/../.." && pwd)"
OUR_SRC="$WT/models/dsv4/b200x8/ig-kernels/cuda"
CUDA_HOME_DIR="${CUDA_HOME:-/usr/local/cuda-13.0}"
NVCC="${NVCC:-$CUDA_HOME_DIR/bin/nvcc}"
OUT=""

while [ $# -gt 0 ]; do
  case "$1" in
    --out) OUT="$2"; shift 2 ;;
    --selftest) SELFTEST=1; shift ;;
    *) echo "dense-gemv-build: unknown arg $1" >&2; exit 2 ;;
  esac
done

if [ "${SELFTEST:-0}" = "1" ]; then
  if [ -z "$OUT" ]; then echo "dense-gemv-build: --selftest needs --out" >&2; exit 2; fi
  LIB="$OUT/libdense_gemv_cabi.so"
  for sym in ig_dense_gemv_fp4_batched ig_dense_gemv_fp4_available \
             ig_dense_gemv_quant_act ig_dense_gemv_quant_w; do
    nm -D "$LIB" 2>/dev/null | grep "$sym" >/dev/null \
      || { echo "DENSE_GEMV_CABI_SELFTEST_FAIL missing symbol $sym" >&2; exit 1; }
  done
  # D3 N1 defence asset: a host-only pack/unpack round-trip probe over the same
  # cutlass float_to_e2m1_x8 the quantizers use. It packs 8 known floats,
  # decodes the packed nibbles back to f32 and fails when any dequant error
  # exceeds the e2m1 floor (0.5), plus a compile-time size check that a packed
  # x8 group is exactly 4 bytes (the N1 root cause was a 16-byte uint4 store of
  # a 4-byte pack). Compiled from a heredoc so no extra source file can drift
  # from this gate.
  if [ -z "${IG_CUTLASS_PATH:-}" ]; then
    echo "DENSE_GEMV_CABI_SELFTEST_FAIL IG_CUTLASS_PATH is required for the pack/unpack probe" >&2
    exit 1
  fi
  CUTLASS="$IG_CUTLASS_PATH"
  if [ ! -d "$CUTLASS/include" ]; then
    echo "DENSE_GEMV_CABI_SELFTEST_FAIL IG_CUTLASS_PATH=$CUTLASS has no include/" >&2
    exit 1
  fi
  probe_dir="$(mktemp -d "${TMPDIR:-/tmp}/dense-gemv-probe.XXXXXX")"
  trap 'rm -rf "$probe_dir"' EXIT
  cat > "$probe_dir/e2m1_probe.cu" <<'PROBE_EOF'
// e2m1 pack/unpack round-trip probe (host-only, no GPU). Packs 8 known floats
// with cutlass::detail::float_to_e2m1_x8 (the exact function
// dense_gemv_quant.cu uses), decodes the packed nibbles back to f32 and fails
// when the max dequant error exceeds the e2m1 floor (0.5).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include "cutlass/array.h"
#include "cutlass/numeric_conversion.h"

// e2m1 decode: bit 3 sign, bits 2:1 exponent (bias 1), bit 0 mantissa.
static float e2m1_decode(unsigned nib) {
    const unsigned mag = nib & 7u;
    float v = 0.0f;
    switch (mag) {
        case 0: v = 0.0f; break;
        case 1: v = 0.5f; break;
        case 2: v = 1.0f; break;
        case 3: v = 1.5f; break;
        case 4: v = 2.0f; break;
        case 5: v = 3.0f; break;
        case 6: v = 4.0f; break;
        default: v = 6.0f; break;
    }
    return (nib & 8u) ? -v : v;
}

int main() {
    // The N1 root cause was a 16-byte reinterpret_cast store of a 4-byte pack;
    // this compile-time check keeps that class of store impossible to pass.
    static_assert(sizeof(cutlass::Array<cutlass::float_e2m1_t, 8>) == 4,
                  "packed e2m1 x8 must be exactly 4 bytes (one uint32 slot)");
    const float inputs[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    cutlass::Array<float, 8> a;
    for (int i = 0; i < 8; ++i) a[i] = inputs[i];
    cutlass::Array<cutlass::float_e2m1_t, 8> packed = cutlass::detail::float_to_e2m1_x8(a);
    const uint32_t bits = reinterpret_cast<const uint32_t &>(packed);
    double max_err = 0.0;
    for (int i = 0; i < 8; ++i) {
        const float back = e2m1_decode((bits >> (4 * i)) & 0xFu);
        const double err = std::fabs((double)inputs[i] - (double)back);
        if (err > max_err) max_err = err;
    }
    printf("E2M1_PROBE bits=%08x max_err=%.9g floor=0.5\n", bits, max_err);
    if (max_err > 0.5) {
        fprintf(stderr, "E2M1_PROBE_FAIL max_err=%.9g exceeds the e2m1 floor 0.5\n", max_err);
        return 1;
    }
    printf("E2M1_PROBE_OK\n");
    return 0;
}
PROBE_EOF
  "$NVCC" -x cu -std=c++17 --expt-relaxed-constexpr \
    -I"$CUTLASS/include" -I"$CUTLASS/tools/util/include" -I"$CUTLASS/examples/common" \
    -o "$probe_dir/e2m1_probe" "$probe_dir/e2m1_probe.cu" \
    || { echo "DENSE_GEMV_CABI_SELFTEST_FAIL pack/unpack probe compile failed" >&2; exit 1; }
  "$probe_dir/e2m1_probe" \
    || { echo "DENSE_GEMV_CABI_SELFTEST_FAIL pack/unpack probe failed" >&2; exit 1; }

  # D3 SFA slot probe (defence asset, host-only): transcribes the fixed
  # quant_w SFA write (one scale per (row, 32-K block), ONLY the row's own
  # slot: sl = row % 32, rg = (row % 128) / 32) and the kernel's own read
  # formula (gemv_blockscaled.h ptr_SF_A offset + SF_offset_by_k) for two
  # rows x one K block with distinct per-row scales. Fails when the two rows'
  # scales do not land in the kernel-read slots (the pre-fix replication
  # wrote every row-slot, so rows raced on the same bytes). Also asserts the
  # quant_act SFB chunk-slot write equals the kernel SFB read (single row, so
  # no race by construction). The negative control re-checks that the old
  # replicated write target differs from the kernel-read slot, so the probe
  # discriminates the bug class.
  cat > "$probe_dir/sfa_slot_probe.cu" <<'PROBE_EOF'
// sfa_slot_probe.cu - host-only SFA/SFB scale-slot contract check.
// No GPU: transcribes the quantizer writes and the kernel reads as index
// math and compares them.
#include <cstdint>
#include <cstdio>

static constexpr int kBlk = 32;
static constexpr int kSFBlk = 64;

int main() {
    // Shape: K = 32 (one 32-K block), N = 2 rows, one 128-row block.
    const int in_dim = 32, out_dim = 2;
    const int kblks64 = (in_dim + kSFBlk - 1) / kSFBlk;  // 1
    const float scale_row[2] = {1.5f, 3.0f};  // distinct per-row scales

    float wscale[512];
    for (float &v : wscale) v = -1.0f;  // poison: only written slots may be read

    // quant_w (fixed): row r writes sl = r % 32, rg = (r % 128) / 32, chunk
    // c slot ((c >> 2) << 9) + (c & 3), block base mb * kblks64 * 512.
    for (int row = 0; row < out_dim; ++row) {
        const float s = scale_row[row];
        const int mb = row / 128;
        const int sl = row % 32;
        const int rg = (row % 128) / 32;
        for (int c = 0; c <= 1; ++c) {  // chunks 2*kb, 2*kb+1 of the only block
            const int slot = ((c >> 2) << 9) + (c & 3);
            wscale[mb * kblks64 * 512 + sl * 16 + rg * 4 + slot] = s;
        }
    }

    // Kernel read index (gemv_blockscaled.h): SF_blocks_by_M = (m+127)>>7,
    // SF_blocks_by_K = (k / 16 + 3) >> 2, then
    // ((m>>7)*SF_blocks_by_K)<<9 + (m&0x1f)<<4 + ((m&0x7f)>>5)<<2 + chunk slot.
    const int SF_blocks_by_K = (in_dim / 16 + 3) >> 2;
    auto kernel_sfa_index = [&](int m, int c) {
        return ((((m >> 7) * SF_blocks_by_K) << 9) + ((m & 0x1f) << 4)
                + (((m & 0x7f) >> 5) << 2) + (((c >> 2) << 9) + (c & 3)));
    };

    int fails = 0;
    if (wscale[kernel_sfa_index(0, 0)] != scale_row[0]
        || wscale[kernel_sfa_index(0, 1)] != scale_row[0]) {
        fprintf(stderr, "SFA_SLOT_FAIL row 0 slots do not hold row 0's scale\n");
        ++fails;
    }
    if (wscale[kernel_sfa_index(1, 0)] != scale_row[1]
        || wscale[kernel_sfa_index(1, 1)] != scale_row[1]) {
        fprintf(stderr, "SFA_SLOT_FAIL row 1 slots do not hold row 1's scale\n");
        ++fails;
    }
    if (kernel_sfa_index(0, 0) == kernel_sfa_index(1, 0)) {
        fprintf(stderr, "SFA_SLOT_FAIL the two rows' slots collide\n");
        ++fails;
    }
    // Negative control: the pre-fix replication (every sl in 0..31, every rg
    // in 0..3) wrote row 1's scale into row 0's slot too. The kernel never
    // reads that target for row 1, so the two targets must differ or this
    // probe could not have caught the bug.
    {
        const int old_target = 0 * kblks64 * 512 + 0 * 16 + 0 * 4
                             + (((0) >> 2) << 9) + (0 & 3);
        if (old_target == kernel_sfa_index(1, 0)) {
            fprintf(stderr, "SFA_SLOT_FAIL negative control is not discriminative\n");
            ++fails;
        }
    }

    // quant_act (SFB): one K block writes chunk slots c = 2*blk and 2*blk+1
    // into ((c >> 2) << 9) + (c & 3). The kernel reads SFB at
    // ptr_SF_B + ((SF_idx >> 2) << 9) + (SF_idx & 3), SF_idx = k / 16, the
    // same chunk slot. M = 1: exactly one row, so no slot race by
    // construction; assert write == read for both chunks.
    {
        float xscale[512];
        for (float &v : xscale) v = -1.0f;
        const float sact = 2.25f;
        for (int c = 0; c <= 1; ++c)
            xscale[((c >> 2) << 9) + (c & 3)] = sact;
        if (xscale[((0 >> 2) << 9) + (0 & 3)] != sact
            || xscale[((1 >> 2) << 9) + (1 & 3)] != sact) {
            fprintf(stderr, "SFA_SLOT_FAIL SFB chunk slots do not match the kernel read\n");
            ++fails;
        }
    }

    if (fails) return 1;
    printf("SFA_SLOT_PROBE row0=%d,%d row1=%d,%d sfblks=%d OK\n",
           kernel_sfa_index(0, 0), kernel_sfa_index(0, 1),
           kernel_sfa_index(1, 0), kernel_sfa_index(1, 1), kblks64);
    return 0;
}
PROBE_EOF
  "$NVCC" -x cu -std=c++17 \
    -I"$CUTLASS/include" -I"$CUTLASS/tools/util/include" -I"$CUTLASS/examples/common" \
    -o "$probe_dir/sfa_slot_probe" "$probe_dir/sfa_slot_probe.cu" \
    || { echo "DENSE_GEMV_CABI_SELFTEST_FAIL SFA slot probe compile failed" >&2; exit 1; }
  "$probe_dir/sfa_slot_probe" \
    || { echo "DENSE_GEMV_CABI_SELFTEST_FAIL SFA slot probe failed" >&2; exit 1; }

  # D3 PTX-path-off gate (defence asset): the cutlass gemv PTX path writes
  # only the low 16 bits of an ElementAccumulator float via an "=h" output
  # constraint (partial-write UB), so CUDA_PTX_FP4FP6_CVT_ENABLED must be
  # OFF in the C ABI build. Positive control: the exact build override
  # (-DCUTLASS_ARCH_MMA_SM100_ENABLED=1, which stops cutlass arch/config.h
  # from deriving the flag from the sm_100a feature defines) must compile
  # this TU cleanly. Negative control: WITHOUT the override, the device pass
  # must hit #error PTX_CVT_PATH_ON (the feature macro is forced on so the
  # check stays meaningful on toolkits that predefine it).
  cat > "$probe_dir/ptx_path_probe.cu" <<'PROBE_EOF'
// ptx_path_probe.cu - compile-time gate for the gemv PTX cvt path.
#include "cutlass/gemm/device/gemv_blockscaled.h"
#if defined(CUDA_PTX_FP4FP6_CVT_ENABLED)
#error PTX_CVT_PATH_ON
#endif
__global__ void k() {}
int main() { return 0; }
PROBE_EOF
  "$NVCC" -x cu -std=c++17 \
    -I"$CUTLASS/include" -I"$CUTLASS/tools/util/include" -I"$CUTLASS/examples/common" \
    -DCUTLASS_ARCH_MMA_SM100_ENABLED=1 \
    -gencode arch=compute_100a,code=sm_100a -c \
    -o "$probe_dir/ptx_path_probe.o" "$probe_dir/ptx_path_probe.cu" \
    || { echo "DENSE_GEMV_CABI_SELFTEST_FAIL PTX path probe failed to compile WITH the override" >&2; exit 1; }
  if "$NVCC" -x cu -std=c++17 \
    -I"$CUTLASS/include" -I"$CUTLASS/tools/util/include" -I"$CUTLASS/examples/common" \
    -D__CUDA_ARCH_FEAT_SM100_ALL=1 \
    -gencode arch=compute_100a,code=sm_100a -c \
    -o "$probe_dir/ptx_path_neg.o" "$probe_dir/ptx_path_probe.cu" 2>"$probe_dir/ptx_path_neg.log"; then
    echo "DENSE_GEMV_CABI_SELFTEST_FAIL PTX path negative control compiled (override not discriminative)" >&2
    exit 1
  fi
  grep -q "PTX_CVT_PATH_ON" "$probe_dir/ptx_path_neg.log" \
    || { echo "DENSE_GEMV_CABI_SELFTEST_FAIL PTX path negative control failed for the wrong reason"; cat "$probe_dir/ptx_path_neg.log" >&2; exit 1; }

  # On-.so check: the built library must carry no e2m1 unpack SASS ops (the
  # broken PTX path's signature; the f32 fallback unpacks e2m1 in integer
  # ops only). cuobjdump ships with the same toolkit as nvcc.
  CUOBJDUMP="${CUDA_HOME_DIR}/bin/cuobjdump"
  [ -x "$CUOBJDUMP" ] || CUOBJDUMP="$(command -v cuobjdump || true)"
  if [ -z "$CUOBJDUMP" ]; then
    echo "DENSE_GEMV_CABI_SELFTEST_FAIL cuobjdump not found (needed for the on-.so e2m1 op check)" >&2
    exit 1
  fi
  if "$CUOBJDUMP" --dump-sass "$LIB" 2>/dev/null | grep -E 'F2FP[^ ;]*E2M1' >/dev/null; then
    echo "DENSE_GEMV_CABI_SELFTEST_FAIL built .so carries e2m1 unpack SASS ops (broken PTX path live)" >&2
    exit 1
  fi
  echo "DENSE_GEMV_CABI_SELFTEST_OK"
  exit 0
fi

if [ -z "$OUT" ]; then echo "dense-gemv-build: --out is required" >&2; exit 2; fi
# D2a review fix: IG_CUTLASS_PATH is a hard requirement. Unset means the
# cutlass include tree is missing, so refuse instead of silently falling
# back to a machine-specific path (the runtime switch fails loud too).
if [ -z "${IG_CUTLASS_PATH:-}" ]; then
  echo "dense-gemv-build: IG_CUTLASS_PATH is required (cutlass include tree); refusing" >&2
  exit 1
fi
CUTLASS="$IG_CUTLASS_PATH"
if [ ! -d "$CUTLASS/include" ]; then
  echo "dense-gemv-build: IG_CUTLASS_PATH=$CUTLASS has no include/ (refusing)" >&2
  exit 1
fi

mkdir -p "$OUT"
# --default-stream=per-thread: the engine records CUDA graphs on its own
# per-thread stream (ig-kernels is compiled the same way), so the quantizer
# and GEMV launches must join the calling thread's stream to be capturable
# and ordered with the engine's kernels.
#
# -DCUTLASS_ARCH_MMA_SM100_ENABLED=1 (D3 fix, do NOT delete): cutlass
# arch/config.h guards the SM100a/SM100f feature defines on
# !defined(CUTLASS_ARCH_MMA_SM100_ENABLED), and float_subbyte.h derives
# CUDA_PTX_FP4FP6_CVT_ENABLED from those defines. Predefining the base macro
# keeps that flag undefined, so gemv_blockscaled.h's blockscaled_multiply_add
# compiles the f32 fallback instead of the PTX path whose "=h" output writes
# only the low 16 bits of an ElementAccumulator float (partial-write UB:
# the returned float's sign/exponent/top-mantissa bits are register garbage).
# On CUDA 13 + sm_100a the feature-macro chain is on by default and this
# defect corrupts every GEMV output; the selftest probes below pin the flag
# off and the built .so free of the e2m1 unpack ops.
"$NVCC" -x cu -std=c++17 --expt-relaxed-constexpr --default-stream=per-thread \
  -I"$CUTLASS/include" -I"$CUTLASS/tools/util/include" -I"$CUTLASS/examples/common" \
  -I"$OUR_SRC" \
  -DCUTLASS_ARCH_MMA_SM100_ENABLED=1 \
  -gencode arch=compute_100a,code=sm_100a -O3 -shared -Xcompiler -fPIC \
  -o "$OUT/libdense_gemv_cabi.so" \
  "$OUR_SRC/dense_gemv_cabi.cpp" "$OUR_SRC/dense_gemv_quant.cu" \
  || { echo "DENSE_GEMV_CABI_BUILD_FAIL"; exit 1; }
echo "DENSE_GEMV_CABI_BUILD_OK $OUT/libdense_gemv_cabi.so"
