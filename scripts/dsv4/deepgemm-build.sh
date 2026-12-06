#!/usr/bin/env bash
# scripts/dsv4/deepgemm-build.sh -- S1 W-D: acquire + build the DeepGEMM C ABI.
#
# CPU-only (no GPU, no lease). It pins the vendored DeepGEMM release SHA and
# the two submodule SHAs, verifies a set of source hashes, materializes the
# installed include layout DeepJIT expects, and builds
#   <out>/libdeep_gemm_cabi.so        (Rust FFI target)
#   <out>/deep_gemm_cabi_selftest     (device functional gate driver)
#
# ROUTE-E0 addition (B-16.2 minimum first step, CPU-only, default OFF): the
# expert-shape route lane is built here too and never touches the W-D sources.
#   <out>/dg_expert_plan_check                host-only CPU self-check binary
#   <out>/libdeep_gemm_expert_route.so        dg_expert_gate (expert shapes)
#   <out>/dg_expert_gate                      driver for the device gate
# Third-round R3-D3 adds no TU and no C ABI entry: the contiguous grouped-chain
# microbenchmark case (DS_EXPERT_CONTIG_M) lives in the existing
# dg_expert_moe_gate.cpp and reaches dg_gemm_contiguous_1d1d through the same
# route library, so the only build change here is -pthread (its host reference
# is row-parallel).
# The three W-D sources remain hash-pinned. The native host build also
# isolates its C++ symbols and cuBLASLt policy from the Torch plugin.
#
# Vendor accounting: the W-D GEMM path includes sm100_fp8_fp4_gemm_1d1d.cuh,
# which does not include deep_gemm/impls/smxx_layout.cuh. The M0 probe one-line
# smxx_layout.cuh fix (smem_buffer rename, needed only by the JIT SF-pack
# kernels) is therefore NOT applied: host packed UE8M0 scale factors come from
# W-B, so the CUDA GEMM sources remain unchanged.
#
# Usage: scripts/dsv4/deepgemm-build.sh [--src DIR] [--work DIR] [--out DIR]
#                                      [--no-clean] [--cpu-only | --cabi-only]
#
#   --cpu-only   build and run only the host-side legs (the ROUTE-E0 CPU
#                self-check and the route .so). Skips nvcc entirely, so it runs
#                in a sandbox with an old host compiler and no CUDA 13.
#   --cabi-only  build the isolated CUDA host shared library only.
#
# English-only code (gate: scripts/check-code-english.sh).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SRC="${DEEPGEMM_SRC:-}"
WORK="${DEEPGEMM_WORK:-/tmp/deepgemm-wd}"
OUT=""
OUT_EXPLICIT=0
CLEAN=1
CPU_ONLY=0
CABI_ONLY=0
HOST_CXX="${HOST_CXX:-g++}"
CUDA_HOME_DIR="${CUDA_HOME:-/usr/local/cuda}"

DG_REPO="${DEEPGEMM_REPO_URL:-https://codeload.github.com/deepseek-ai/DeepGEMM/tar.gz}"
DJ_REPO="${DEEPJIT_REPO_URL:-https://codeload.github.com/deepseek-ai/DeepJIT/tar.gz}"
CL_REPO="${CUTLASS_REPO_URL:-https://codeload.github.com/NVIDIA/cutlass/tar.gz}"
DG_SHA="057ca5964aae0879ff2e0eb71ee05a3cb0ba3df7"
DJ_SHA="2efdab421e1cfb17fe8bc20e11ca72aa6d0e6c43"
CL_SHA="f3fde58372d33e9a5650ba7b80fc48b3b49d40c8"
NVCC="${NVCC:-$CUDA_HOME_DIR/bin/nvcc}"
# Pinned hashes of OUR W-D C ABI sources. Any edit turns this build red, which
# is what makes "the default path is untouched by ROUTE-E0" machine-checkable.
CABI_CPP_SHA="ea86a9312f1f18801876fc425e9279259dd4901edfe8740a4b870621cc493373"
CABI_H_SHA="57d395c8c5734501326bd41119f2a1012d9e7ea176d0315ab1629c3a7216ec87"
CABI_SELFTEST_SHA="968a720b2cae00bdcf5ccc0a3cd6d377de2312dc7d74e689ff252cf26a60bf11"

while [ $# -gt 0 ]; do
  case "$1" in
    --src)      SRC="$2"; shift 2 ;;
    --work)     WORK="$2"; shift 2 ;;
    --out)      OUT="$2"; OUT_EXPLICIT=1; shift 2 ;;
    --no-clean) CLEAN=0; shift ;;
    --cpu-only) CPU_ONLY=1; shift ;;
    --cabi-only) CABI_ONLY=1; shift ;;
    -h|--help)  sed -n "2,36p" "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [ "$CPU_ONLY" = 1 ] && [ "$CABI_ONLY" = 1 ]; then
  echo "--cpu-only and --cabi-only are mutually exclusive" >&2
  exit 2
fi

# OUT is derived from WORK only after --work has been parsed. The earlier form
# derived it from the pre-parse default, so "--work X" without "--out" wrote the
# artifacts into the old default directory instead of X/out.
if [ "$OUT_EXPLICIT" != 1 ]; then
  OUT="${DEEPGEMM_OUT:-$WORK/out}"
fi

OUR_SRC="$ROOT/models/dsv4/b200x8/ig-kernels/cuda/deepgemm"
SHIM="$OUR_SRC/torch_shim"
PKG="$WORK/pkg"

log() { printf "\n=== %s ===\n" "$*"; }

log "environment"
if [ "$CPU_ONLY" = 1 ]; then
  echo "mode: --cpu-only (no nvcc, host compiler only)"
else
  command -v "$NVCC" >/dev/null || { echo "FATAL: nvcc not found: $NVCC" >&2; exit 1; }
  "$NVCC" --version | tail -2
fi
"$HOST_CXX" --version | head -1
echo "host: $(hostname)"
echo "our sources: $OUR_SRC"

log "verify our (W-D) C ABI sources are unchanged"
verify_ours() {
  local file="$1" want="$2" got
  [ -f "$file" ] || { echo "FATAL: missing $file" >&2; exit 1; }
  got="$(sha256sum "$file" | awk '{print $1}')"
  echo "$(basename "$file") $got"
  [ "$got" = "$want" ] || { echo "FATAL: $file hash mismatch (want $want)" >&2; exit 1; }
}
verify_ours "$OUR_SRC/deep_gemm_cabi.cpp" "$CABI_CPP_SHA"
verify_ours "$OUR_SRC/deep_gemm_cabi.h" "$CABI_H_SHA"
verify_ours "$OUR_SRC/deep_gemm_cabi_selftest.cpp" "$CABI_SELFTEST_SHA"

if [ -z "$SRC" ]; then
  log "acquire pinned upstream sources"
  mkdir -p "$WORK"
  fetch() {
    local url="$1" dst="$2"
    if [ ! -d "$dst" ]; then
      echo "--- $(basename "$url")"
      curl -sSL "$url" -o "$WORK/src.tgz"
      tar xzf "$WORK/src.tgz" -C "$WORK"
    fi
  }
  fetch "$DG_REPO/$DG_SHA" "$WORK/DeepGEMM-$DG_SHA"
  fetch "$DJ_REPO/$DJ_SHA" "$WORK/DeepJIT-$DJ_SHA"
  fetch "$CL_REPO/$CL_SHA" "$WORK/cutlass-$CL_SHA"
  DG_ROOT="$WORK/DeepGEMM-$DG_SHA"
  DJ_ROOT="$WORK/DeepJIT-$DJ_SHA"
  CL_ROOT="$WORK/cutlass-$CL_SHA"
else
  log "using existing upstream checkout at $SRC"
  DG_ROOT="$SRC"
  DJ_ROOT="$SRC/third-party/deep_jit"
  CL_ROOT="$SRC/third-party/cutlass"
fi

log "verify pinned upstream file hashes"
verify() {
  local file="$1" want="$2" got
  got="$(sha256sum "$file" | awk '{print $1}')"
  echo "$(basename "$file") $got"
  [ "$got" = "$want" ] || { echo "FATAL: $file hash mismatch (want $want)" >&2; exit 1; }
}
verify "$DG_ROOT/csrc/jit_kernels/impls/sm100_fp8_fp4_gemm_1d1d.hpp" "cc9d1099e6ccca0e1adc5df0e931c60d53bd163ae57953dc0b8f8cfb8bdf8481"
verify "$DG_ROOT/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d.cuh" "88dd217719c153b805ee9a791a8c612c078c42a65205a14b7c9ee4f1d0fce110"
verify "$DJ_ROOT/include/deep_jit/backend/cuda/backend.hpp" "4d595b86c4d4c861c59684844232014150632b4c3028682f86ba301cf519275b"
verify "$CL_ROOT/include/cutlass/version.h" "471048c340f3a7d8b2bc1618919fd4368c05f357755e2445c34fda652182783d"
[ -f "$DG_ROOT/csrc/runtime/jit.hpp" ] || { echo "FATAL: missing DeepGEMM csrc/runtime/jit.hpp" >&2; exit 1; }

log "build installed include layout (deep_gemm + cutlass + cute)"
mkdir -p "$PKG/include" "$OUT"
ln -sfn "$DG_ROOT/deep_gemm/include/deep_gemm" "$PKG/include/deep_gemm"
ln -sfn "$CL_ROOT/include/cutlass" "$PKG/include/cutlass"
ln -sfn "$CL_ROOT/include/cute" "$PKG/include/cute"

if [ "$CABI_ONLY" = 0 ]; then
# ---------------------------------------------------------------- ROUTE-E0 --
# Host-only legs first: they need no CUDA toolkit at all, so the sandbox and
# the B200 sync stage both get a real, runnable build-leg artifact.
log "ROUTE-E0 host leg 1/3: CPU-only expert plan + container self-check"
"$HOST_CXX" -std=c++17 -O2 -Wall -Wextra -I"$OUR_SRC" \
  "$OUR_SRC/dg_expert_plan_check.cpp" "$OUR_SRC/dg_expert_plan_check_main.cpp" \
  "$OUR_SRC/dg_expert_slab_md5.cpp" \
  -o "$OUT/dg_expert_plan_check"
"$OUT/dg_expert_plan_check" | tee "$OUT/dg_expert_plan_check.log"
grep -q '"verdict":"PASS"' "$OUT/dg_expert_plan_check.log" || {
  echo "FATAL: expert plan/container self-check FAILED (see $OUT/dg_expert_plan_check.log)" >&2; exit 1; }
echo "DG_EXPERT_PLAN_CHECK_PASS"

log "ROUTE-E0 host leg 2/3: CPU-only expert MoE plan + fused-twin self-check (P2)"
"$HOST_CXX" -std=c++17 -O2 -Wall -Wextra -I"$OUR_SRC" \
  "$OUR_SRC/dg_expert_moe_plan_check.cpp" "$OUR_SRC/dg_expert_moe_plan_check_main.cpp" \
  -o "$OUT/dg_expert_moe_plan_check"
"$OUT/dg_expert_moe_plan_check" | tee "$OUT/dg_expert_moe_plan_check.log"
grep -q '"verdict":"PASS"' "$OUT/dg_expert_moe_plan_check.log" || {
  echo "FATAL: expert MoE plan/fused-twin self-check FAILED (see $OUT/dg_expert_moe_plan_check.log)" >&2; exit 1; }
echo "DG_EXPERT_MOE_PLAN_CHECK_PASS"

log "ROUTE-E0 host leg 3/3: expert-shape device gate object + route library"
ROUTE_SO=""
CUDA_INC=""
if [ -f "$CUDA_HOME_DIR/include/cuda_runtime.h" ]; then
  CUDA_INC="-I$CUDA_HOME_DIR/include"
else
  echo "DG_EXPERT_GATE_NO_CUDA_HEADERS (no cuda_runtime.h under CUDA_HOME=$CUDA_HOME_DIR)"
fi
if [ -n "$CUDA_INC" ]; then
  "$HOST_CXX" -std=c++17 -O2 -Wall -Wextra -I"$OUR_SRC" "$CUDA_INC" -fPIC \
    -c "$OUR_SRC/dg_expert_plan_check.cpp" -o "$OUT/dg_expert_plan_check.o"
  "$HOST_CXX" -std=c++17 -O2 -Wall -Wextra -I"$OUR_SRC" "$CUDA_INC" -fPIC \
    -c "$OUR_SRC/deep_gemm_cabi_expert.cpp" -o "$OUT/dg_expert_gate.o"
  # Paired A/B item vi: host-only slab fingerprints, shared by the route library
  # and the CPU-only self-check so both arms print the md5 of the slab they used.
  "$HOST_CXX" -std=c++17 -O2 -Wall -Wextra -I"$OUR_SRC" "$CUDA_INC" -fPIC \
    -c "$OUR_SRC/dg_expert_slab_md5.cpp" -o "$OUT/dg_expert_slab_md5.o"
  # P2 (cell-4 items 2+5): the masked m-grouped expert MoE device gate host
  # code, plus the CPU-only plan check the Rust lane calls through the same
  # library. Its dg_expert_fused_silu_mul_quant symbol stays undefined in the
  # --cpu-only leg on purpose (the AOT kernel is compiled further down in the
  # full leg); the gate is never called without DS_EXPERT_DG=1 anyway.
  # R3-D3: the contiguous grouped-chain case keeps its host reference
  # row-parallel (std::thread), so the gate object and every link it lands in
  # take -pthread. Measured on glibc 2.31 the driver already loaded libpthread
  # transitively through libcudart; the flag makes it a declared dependency
  # instead of an accident of the CUDA link line.
  "$HOST_CXX" -std=c++17 -O2 -Wall -Wextra -I"$OUR_SRC" "$CUDA_INC" -fPIC -pthread \
    -c "$OUR_SRC/dg_expert_moe_gate.cpp" -o "$OUT/dg_expert_moe_gate.o"
  "$HOST_CXX" -std=c++17 -O2 -Wall -Wextra -I"$OUR_SRC" "$CUDA_INC" -fPIC \
    -c "$OUR_SRC/dg_expert_moe_plan_check.cpp" -o "$OUT/dg_expert_moe_plan_check.o"
  # P2 AOT kernel: compile the fused silu-mul-quant TU BEFORE the first driver
  # link -- dg_expert_moe_gate.o references dg_expert_fused_silu_mul_quant and
  # the expert-shape driver below links against this library, so the symbol
  # must be defined here (the later P2 block re-links idempotently).
  "$NVCC" -std=c++17 -O2 -I"$OUR_SRC" -I"$CUDA_HOME_DIR/include" \
    -gencode arch=compute_100a,code=sm_100a -Xcompiler -fPIC \
    -c "$OUR_SRC/dg_expert_silu_mul_quant.cu" -o "$OUT/dg_expert_silu_mul_quant.o"
  # The dg_* host launcher symbols stay undefined here on purpose: they are
  # provided at load time by libdeep_gemm_cabi.so, which the Rust lane links.
  "$HOST_CXX" -shared -pthread "$OUT/dg_expert_plan_check.o" "$OUT/dg_expert_gate.o" \
    "$OUT/dg_expert_slab_md5.o" "$OUT/dg_expert_moe_gate.o" \
    "$OUT/dg_expert_moe_plan_check.o" "$OUT/dg_expert_silu_mul_quant.o" \
    -o "$OUT/libdeep_gemm_expert_route.so" -L"$CUDA_HOME_DIR/lib64" -lcudart
  ROUTE_SO="$OUT/libdeep_gemm_expert_route.so"
  if [ "$CPU_ONLY" = 1 ]; then
    # In --cpu-only there is no nvcc stage, so report the driver link honestly
    # instead of faking it. In the full leg the driver is linked after the W-D
    # library has been built, further down, and logs exactly one LINKED line.
    if [ -f "$OUT/libdeep_gemm_cabi.so" ]; then
      "$HOST_CXX" -std=c++17 -O2 -Wall -Wextra -I"$OUR_SRC" "$CUDA_INC" -pthread \
        "$OUR_SRC/dg_expert_gate_main.cpp" -o "$OUT/dg_expert_gate" \
        -L"$OUT" -ldeep_gemm_expert_route -ldeep_gemm_cabi -L"$CUDA_HOME_DIR/lib64" -lcudart \
        -Wl,-rpath,"$OUT" -Wl,-rpath,"$CUDA_HOME_DIR/lib64"
      echo "DG_EXPERT_GATE_LINKED"
    else
      echo "DG_EXPERT_GATE_BIN_SKIPPED reason=libdeep_gemm_cabi.so absent (nvcc stage not run)"
    fi
  fi
else
  echo "DG_EXPERT_GATE_SYNTAX_SKIPPED reason=no cuda_runtime.h (the syntax check needs the CUDA headers)"
fi
# ---------------------------------------------------------------------------

if [ "$CPU_ONLY" = 1 ]; then
  log "result (--cpu-only)"
  {
    for f in "$OUT/dg_expert_plan_check" "$OUT/dg_expert_moe_plan_check" "$ROUTE_SO"; do
      [ -f "$f" ] && md5sum "$f"
    done
  } > "$OUT/artifact-md5.txt"
  cat "$OUT/artifact-md5.txt"
  echo "BUILD_DONE mode=cpu-only out=$OUT"
  echo "package_root=$PKG"
  exit 0
fi
fi

# The legacy C ABI uses a Torch shim whose cuBLASLt accessor returns null.
# Build its standalone handle policy in a private host-header copy so the
# pinned Torch plugin can keep its own process-level handle setting.
LEGACY_HOST_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/dsv4-deepgemm-host.XXXXXXXX")"
trap 'rm -rf -- "$LEGACY_HOST_ROOT"' EXIT
verify "$DG_ROOT/csrc/runtime/runtime.hpp" "ec2bec12ed6e3b0777e9cd9eeb219e2177eae276ed45326d0f298aae43d3396a"
cp -a -- "$DG_ROOT/csrc" "$LEGACY_HOST_ROOT/"
awk '
  /DG_USE_PYTORCH_CUBLASLT_HANDLE/ {
    print "        use_pytorch_managed_cublaslt_handle = false;"
    count++
    next
  }
  { print }
  END { if (count != 1) exit 1 }
' "$DG_ROOT/csrc/runtime/runtime.hpp" > "$LEGACY_HOST_ROOT/csrc/runtime/runtime.hpp"

INC=(
  "-I$SHIM"
  "-I$LEGACY_HOST_ROOT"
  "-I$DG_ROOT"
  "-I$PKG/include"
  "-I$CL_ROOT/include"
  "-I$CL_ROOT/tools/util/include"
  "-I$DJ_ROOT/include"
  "-I$CUDA_HOME_DIR/include"
  "-I$CUDA_HOME_DIR/include/cccl"
)
LIBS=(-L"$CUDA_HOME_DIR/lib64" -lcudart -lcuda -lcublasLt -lcublas)
COMMON=(-std=c++20 --expt-relaxed-constexpr -ccbin "$(command -v "$HOST_CXX" || echo /usr/bin/g++)" -O2 "${INC[@]}")

log "compile libdeep_gemm_cabi.so and its device selftest"
# Stage-2 W2a: dg_expert_moe_planner.cpp adds dg_set_mk_alignment and
# dg_expert_moe_block_m (the G2 BLOCK_M probe). It is a separate TU precisely
# so the hash-pinned W-D sources verified above stay byte-identical; the new
# symbols sit in the same .so the engine and the device gate already link.
# Keep the legacy DeepGEMM and DeepJIT C++ runtime private when a pinned
# Torch DeepGEMM plugin is loaded by the same native worker.
"$NVCC" "${COMMON[@]}" -shared -Xcompiler -fPIC \
  -Xlinker "--version-script=$OUR_SRC/deep_gemm_cabi.exports" \
  "$OUR_SRC/deep_gemm_cabi.cpp" "$OUR_SRC/deep_gemm_cabi_selftest.cpp" \
  "$OUR_SRC/deep_gemm_cabi_jitinfo.cpp" "$OUR_SRC/dg_expert_moe_planner.cpp" \
  -o "$OUT/libdeep_gemm_cabi.so" "${LIBS[@]}"

log "verify exported C ABI surface"
for sym in dg_init dg_last_error dg_mk_alignment dg_gemm_1d1d dg_gemm_contiguous_1d1d dg_selftest dg_jit_info_json \
           dg_set_mk_alignment dg_expert_moe_block_m dg_expert_moe_planner_error; do
  nm -D "$OUT/libdeep_gemm_cabi.so" | grep " T $sym" >/dev/null || { echo "FATAL: missing $sym" >&2; exit 1; }
  echo "exported $sym"
done
# The complete dynamic surface is the version script's explicit C ABI.
want="$(awk '/^[[:space:]]+dg_[[:alnum:]_]+;$/ { sub(/;$/, "", $1); print $1 }' \
  "$OUR_SRC/deep_gemm_cabi.exports" | sort)"
got="$(nm -D --defined-only "$OUT/libdeep_gemm_cabi.so" | awk 'NF >= 3 { print $3 }' | sort)"
[ "$want" = "$got" ] || { echo "FATAL: unexpected legacy DeepGEMM dynamic exports" >&2; exit 1; }

if [ "$CABI_ONLY" = 1 ]; then
  echo "BUILD_DONE mode=cabi-only out=$OUT"
  exit 0
fi

"$NVCC" "${COMMON[@]}" -Xcompiler -fPIC \
  "$OUR_SRC/deep_gemm_cabi.cpp" "$OUR_SRC/deep_gemm_cabi_selftest.cpp" "$OUR_SRC/deep_gemm_cabi_selftest_main.cpp" \
  -o "$OUT/deep_gemm_cabi_selftest" "${LIBS[@]}"

log "link the ROUTE-E0 expert-shape driver against the W-D library"
"$HOST_CXX" -std=c++17 -O2 -Wall -Wextra -I"$OUR_SRC" -I"$CUDA_HOME_DIR/include" -pthread \
  "$OUR_SRC/dg_expert_gate_main.cpp" -o "$OUT/dg_expert_gate" \
  -L"$OUT" -ldeep_gemm_expert_route -ldeep_gemm_cabi -L"$CUDA_HOME_DIR/lib64" -lcudart \
  -Wl,-rpath,"$OUT" -Wl,-rpath,"$CUDA_HOME_DIR/lib64"
echo "DG_EXPERT_GATE_LINKED"

log "ROUTE-E0 P2: compile the fused silu-mul-fp8-quant kernel (AOT, nvcc)"
# Plain CUDA (bf16 / fp8 intrinsics, no DeepGEMM includes), so a portable arch
# list works. AGENTS.md: arch flags go through -gencode arch=compute_Xa,
# code=sm_Xa, never -arch=sm_Xa. IG_EXPERT_DG_ARCH overrides the default 100a.
DG_EXPERT_DG_ARCH="${DG_EXPERT_DG_ARCH:-100a}"
DG_EXPERT_DG_GENCODE=()
for a in $DG_EXPERT_DG_ARCH; do
  DG_EXPERT_DG_GENCODE+=(-gencode "arch=compute_${a},code=sm_${a}")
done
"$NVCC" -std=c++17 -O2 -I"$OUR_SRC" -I"$CUDA_HOME_DIR/include" \
  "${DG_EXPERT_DG_GENCODE[@]}" -Xcompiler -fPIC \
  -c "$OUR_SRC/dg_expert_silu_mul_quant.cu" -o "$OUT/dg_expert_silu_mul_quant.o"
echo "DG_EXPERT_SILU_MUL_QUANT_COMPILED arch=$DG_EXPERT_DG_ARCH"

log "re-link the route library with the AOT kernel"
"$HOST_CXX" -shared -pthread "$OUT/dg_expert_plan_check.o" "$OUT/dg_expert_gate.o" \
  "$OUT/dg_expert_slab_md5.o" "$OUT/dg_expert_moe_gate.o" \
  "$OUT/dg_expert_moe_plan_check.o" "$OUT/dg_expert_silu_mul_quant.o" \
  -o "$OUT/libdeep_gemm_expert_route.so" -L"$CUDA_HOME_DIR/lib64" -lcudart

log "link the ROUTE-E0 P2 expert MoE gate driver"
"$HOST_CXX" -std=c++17 -O2 -Wall -Wextra -I"$OUR_SRC" -I"$CUDA_HOME_DIR/include" -pthread \
  "$OUR_SRC/dg_expert_moe_gate_main.cpp" -o "$OUT/dg_expert_moe_gate" \
  -L"$OUT" -ldeep_gemm_expert_route -ldeep_gemm_cabi -L"$CUDA_HOME_DIR/lib64" -lcudart \
  -Wl,-rpath,"$OUT" -Wl,-rpath,"$CUDA_HOME_DIR/lib64"
echo "DG_EXPERT_MOE_GATE_LINKED"

log "artifact md5 registry"
{
  for f in "$OUT/libdeep_gemm_cabi.so" "$OUT/deep_gemm_cabi_selftest" \
           "$OUT/dg_expert_plan_check" "$OUT/dg_expert_moe_plan_check" \
           "$OUT/libdeep_gemm_expert_route.so" "$OUT/dg_expert_gate" \
           "$OUT/dg_expert_moe_gate" "$OUT/dg_expert_slab_md5.o" \
           "$OUT/dg_expert_silu_mul_quant.o"; do
    [ -f "$f" ] && md5sum "$f"
  done
} | tee "$OUT/artifact-md5.txt"
ls -la "$OUT/libdeep_gemm_cabi.so" "$OUT/deep_gemm_cabi_selftest"

log "result"
echo "DEEPGEMM_CABI_BUILD_PASS dg_sha=$DG_SHA dj_sha=$DJ_SHA cutlass_sha=$CL_SHA"
echo "BUILD_DONE mode=full out=$OUT"
echo "package_root=$PKG"
echo "artifacts: see $OUT/artifact-md5.txt"
