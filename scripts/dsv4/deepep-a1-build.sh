#!/usr/bin/env bash
# DeepEP A1 build + CPU-side stub test (CPU-only: no GPU, no GPU lease).
#
# Builds the vendored DeepEP v1.2.1 intranode kernels for sm_100a exactly as the
# A0 probe did (zero upstream patches, one extra nvcc flag), then compiles our
# self-written host container, the C ABI wrapper and the routing/combine glue,
# links them against the upstream objects and runs a GPU-free stub test that
# covers argument validation, error codes, the NVL size hint, the host-container
# layout arithmetic, the peer handshake framing and the dtype conversions.
#
# Flow:
#   upstream sources (git clone, or --src) -> verify pinned file hashes
#   -> compile runtime/layout/intranode.cu -> archive -> compile our sources
#   -> link -> run deep_ep_a1_cpu_test -> print A1_BUILD_PASS.
#
# Usage:
#   scripts/dsv4/deepep-a1-build.sh [--work DIR] [--src DIR] [--tag TAG] [--no-clean]
#
# Environment tunables:
#   DEEPEP_REPO_URL   git remote (default https://github.com/deepseek-ai/DeepEP)
#   DEEPEP_TAG        upstream tag (default v1.2.1)
#   DEEPEP_WORK       scratch directory (default /tmp/deepep-a1)
#   DEEPEP_SRC        existing upstream checkout to reuse (skips the clone)
#   NVCC              nvcc binary (default nvcc)
#   DEEPEP_ARCH       gencode target (default arch=compute_100a,code=sm_100a)
#   CUDA_LIB          toolkit lib dir holding libcuda.so or stubs/libcuda.so
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
# IG_EP_LL=1 adds the low-latency C ABI bridge (step A2.11 below), a development path: its build
# script is not part of the public tree, and the release build (build.sh) unsets IG_EP_LL. Fail
# here with the reason, before any compilation, instead of at a missing file.
if [ "${IG_EP_LL:-0}" = "1" ] && [ ! -f "$ROOT/scripts/dsv4/ll-cabi/build-ll-cabi.sh" ]; then
  echo "FATAL: IG_EP_LL=1 asks for the low-latency C ABI, a development path whose build script" \
       "(scripts/dsv4/ll-cabi/build-ll-cabi.sh) is not in this tree; unset IG_EP_LL to build the" \
       "release DeepEP library" >&2
  exit 1
fi
REPO_URL="${DEEPEP_REPO_URL:-https://github.com/deepseek-ai/DeepEP}"
TAG="${DEEPEP_TAG:-v1.2.1}"
WORK="${DEEPEP_WORK:-/tmp/deepep-a1}"
SRC="${DEEPEP_SRC:-}"
NVCC="${NVCC:-nvcc}"
ARCH="${DEEPEP_ARCH:-arch=compute_100a,code=sm_100a}"
CLEAN=1
LANE_AGRS=0
# Stage-2 round-6: IG_INTRANODE_COMBINE_TRACE support for the vendored
# intranode::combine. Default 0 = the pinned recipe, byte for byte: no copy, no
# patch, no extra include/define, no extra object. 1 = copy the upstream sources
# into the work dir, apply scripts/dsv4/patches/intranode-combine-trace.patch
# there, verify the applied hashes, add the trace -I/-D and compile the extra
# traced TU. The pinned checkout is never touched either way. How the build learns
# about it: the explicit --combine-trace flag below (a2_build / b200-sync pass it
# when IG_INTRANODE_COMBINE_TRACE=1), never an inherited variable.
COMBINE_TRACE=0

# A0-pinned upstream hashes; the A1 adapter is only valid against this source.
EXPECT_RUNTIME="a9e9d51c832944c0463d18bf1ffceecd57789b562034638089bbca153b095fec"
EXPECT_LAYOUT="a67b604f155eb2348043085fff259ac0569c950c28fbd995ec5d80422df2ead4"
EXPECT_INTRANODE="3ed695b9ad2ac7dcf893631d94c84d635ead384ee47ed1d7f05b1cb4f9fcbb2b"
# Trace-path pins (only read with --combine-trace): the pristine files the patch
# touches must be exactly these (a drifted upstream cannot be patched into
# something else), and the applied result must hash to exactly the recorded
# values (so the patch itself is reproducible and a hand-edited work dir fails).
EXPECT_API="52f53c3ee3947bc1ea0b5d0820efe7ae07359199a2d12213aff408375fd575ea"
EXPECT_API_TRACED="7fd53d05c07107235a1281a65ded509b06304d32fddd0aa4f0c360527961f4b3"
EXPECT_INTRANODE_TRACE="885571672a3df74002ef1803cb0dbb6255bfc69d8b09f84ecf0a503a24d152a9"
EXPECT_PATCH="b75d9d34066c335d31f525a6764e4c6533b50052669a232e4b3922754521cd1c"

while [ $# -gt 0 ]; do
  case "$1" in
    --work)     WORK="$2"; shift 2;;
    --src)      SRC="$2"; shift 2;;
    --tag)      TAG="$2"; shift 2;;
    --no-clean) CLEAN=0; shift;;
    # Build-time switch, explicit on purpose: a value that only travels as an
    # inherited environment variable was silently lost between the sync shell
    # and the final cabi link (measured 2026-10-12: nm had the accessor symbol
    # while strings had no lane marker, i.e. the macro never reached the
    # compile). Explicit parameters cannot be lost that way.
    --lane-agrs) LANE_AGRS=1; shift;;
    # Same rule for the intranode-combine trace: the flag is the contract, and it
    # carries both the source patch and the DEEP_EP_INTRANODE_COMBINE_TRACE define
    # the C ABI's call site needs.
    --combine-trace) COMBINE_TRACE=1; shift;;
    -h|--help)  sed -n '2,30p' "$0"; exit 0;;
    *) echo "unknown argument: $1" >&2; exit 2;;
  esac
done

OUR_SRC="$ROOT/models/dsv4/b200x8/ig-kernels/cuda/deepep_a1"
OUT="$WORK/out"
CABI_OUT="$WORK/cabi"

log() { printf '\n=== %s ===\n' "$*"; }

if [ "$CLEAN" = 1 ]; then rm -rf "$WORK"; fi
mkdir -p "$WORK" "$OUT" "$CABI_OUT"

log "environment"
"$NVCC" --version | tail -3
echo "host: $(hostname)"
echo "our sources: $OUR_SRC"

if [ -z "$SRC" ]; then
  log "acquire $REPO_URL tag=$TAG"
  rm -rf "$WORK/repo"
  # git is the primary path (the B200 host reaches GitHub directly). Some
  # CPU-only sandboxes block git but allow HTTPS, so fall back to the codeload
  # tarball; the pinned file-hash check below still authenticates the source.
  if ! timeout 180 git clone --quiet --depth 1 --branch "$TAG" "$REPO_URL" "$WORK/repo" 2>/dev/null; then
    echo "note: git clone failed, falling back to tarball download"
    rm -rf "$WORK/repo" "$WORK/DeepEP-${TAG#v}"
    curl -sSL "${DEEPEP_TARBALL_URL:-https://codeload.github.com/deepseek-ai/DeepEP/tar.gz/refs/tags/$TAG}" \
      -o "$WORK/deepep.tgz"
    tar xzf "$WORK/deepep.tgz" -C "$WORK"
    mv "$WORK/DeepEP-${TAG#v}" "$WORK/repo"
  fi
  SRC="$WORK/repo"
else
  log "using existing upstream source at $SRC"
fi
[ -f "$SRC/csrc/kernels/intranode.cu" ] || { echo "FATAL: $SRC is not a DeepEP checkout" >&2; exit 1; }

log "verify pinned upstream file hashes"
verify() {
  local file="$1" want="$2" got
  got="$(sha256sum "$file" | awk '{print $1}')"
  echo "$(basename "$file") $got"
  [ "$got" = "$want" ] || { echo "FATAL: $file hash mismatch (want $want)" >&2; exit 1; }
}
verify "$SRC/csrc/kernels/runtime.cu" "$EXPECT_RUNTIME"
verify "$SRC/csrc/kernels/layout.cu" "$EXPECT_LAYOUT"
verify "$SRC/csrc/kernels/intranode.cu" "$EXPECT_INTRANODE"

# Stage-2 round-6: IG_INTRANODE_COMBINE_TRACE support (--combine-trace only).
# The patch is applied to a COPY in the work dir, never to the pinned checkout, so
# the tree stays reproducible and a second build is independent. The applied
# result is hash-pinned: a drifted patch or a hand edit fails the build instead of
# silently changing what the short lane ships. With the flag absent, nothing below
# runs: SRC is compiled in place with the historical flags and objects.
KSRC="$SRC"
TRACE_FLAGS=()
KERNEL_TUS=(runtime layout intranode)
if [ "$COMBINE_TRACE" = "1" ]; then
  log "IG_INTRANODE_COMBINE_TRACE support (--combine-trace)"
  PATCH_FILE="$ROOT/scripts/dsv4/patches/intranode-combine-trace.patch"
  [ -f "$PATCH_FILE" ] || {
    echo "FATAL: patched intranode trace requested but $PATCH_FILE is missing" >&2; exit 1; }
  patch_got="$(sha256sum "$PATCH_FILE" | awk '{print $1}')"
  echo "patch $patch_got"
  [ "$patch_got" = "$EXPECT_PATCH" ] || {
    echo "FATAL: $PATCH_FILE hash mismatch (want $EXPECT_PATCH)" >&2
    echo "       the patch is a pinned artifact; regenerate/repin it on purpose" >&2; exit 1; }
  verify "$SRC/csrc/kernels/api.cuh" "$EXPECT_API"
  KSRC="$WORK/traced-src"
  rm -rf "$KSRC"
  mkdir -p "$KSRC"
  cp -a "$SRC/csrc" "$KSRC/csrc"
  # --dry-run first: a patch that does not apply cleanly is a build failure, never
  # a half-patched tree. -F0 forbids fuzz: a drifted upstream tree must fail
  # instead of being patched approximately (the hash pins below are the second
  # guard, this is the first).
  ( cd "$KSRC" && patch -p1 -F0 --dry-run --silent < "$PATCH_FILE" ) || {
    echo "FATAL: $PATCH_FILE does not apply to the pinned tree" >&2; exit 1; }
  ( cd "$KSRC" && patch -p1 -F0 --silent < "$PATCH_FILE" ) || {
    echo "FATAL: $PATCH_FILE failed to apply" >&2; exit 1; }
  verify "$KSRC/csrc/kernels/api.cuh" "$EXPECT_API_TRACED"
  verify "$KSRC/csrc/kernels/intranode_trace.cu" "$EXPECT_INTRANODE_TRACE"
  # intranode.cu must be untouched by the patch: that is what makes the shipped
  # combine PTX identical by construction (the gate re-proves it per arch).
  verify "$KSRC/csrc/kernels/intranode.cu" "$EXPECT_INTRANODE"
  # The traced TU needs the DSV4 trace header, and the C ABI needs the define that
  # selects the combine_traced call site; both travel in COMMON so the upstream and
  # our own objects see the same build.
  TRACE_FLAGS=(-I"$OUR_SRC" -DDEEP_EP_INTRANODE_COMBINE_TRACE=1)
  KERNEL_TUS=(runtime layout intranode intranode_trace)
  echo "trace: source=$KSRC patch=$PATCH_FILE flags=${TRACE_FLAGS[*]} tus=${KERNEL_TUS[*]}"
fi

INC=(-I"$KSRC/csrc/kernels" -I"$KSRC/csrc")
# --expt-relaxed-constexpr is the one flag the A0 probe added relative to the
# recon recipe: intranode.cu:730/734 calls std::numeric_limits<int>::max()
# inside __global__ combine. Upstream's torch extension always adds it.
#
# DEEPEP_DISABLE_SM90=1 is the documented A1 fallback: it drops the TMA path
# (and the cooperative/cluster launches) for the plain <<<>>> path, which also
# avoids the TMA dynamic-shared-memory attribute call that failed at runtime on
# the leased B200 (intranode.cu:491 -> launch.cuh:47).
EXTRA_FLAGS=()
if [ "${DEEPEP_DISABLE_SM90:-0}" = "1" ]; then
  EXTRA_FLAGS+=(-DDISABLE_SM90_FEATURES)
  echo "note: DEEPEP_DISABLE_SM90=1 - building the non-TMA fallback path"
fi
# -fPIC: the A2.5a shared library needs position-independent host code (our
# thread_local error strings otherwise fail with R_X86_64_TPOFF32); harmless for
# the executable driver links.
COMMON=(-O3 -std=c++17 -DDISABLE_NVSHMEM -DDISABLE_AGGRESSIVE_PTX_INSTRS=1
        "-gencode=$ARCH" -rdc=true
        --ptxas-options=--register-usage-level=10 --expt-relaxed-constexpr
        -Xcompiler -fPIC
        "${EXTRA_FLAGS[@]}" "${TRACE_FLAGS[@]}")

log "compile upstream kernels (sm_100a)"
KERNEL_OBJS=()
for f in "${KERNEL_TUS[@]}"; do
  echo "--- $f.cu"
  "$NVCC" -c "${COMMON[@]}" "${INC[@]}" "$KSRC/csrc/kernels/$f.cu" -o "$OUT/$f.o"
  KERNEL_OBJS+=("$f.o")
done
( cd "$OUT" && ar rcs libdeep_ep_kernels.a "${KERNEL_OBJS[@]}" )
ls -la "$OUT/libdeep_ep_kernels.a"

# C2.0 adoption-lane build bridge (IG_EP_NCCL_AG_RS=1). Default OFF: nothing is
# compiled, nothing is linked, and libdeep_ep_cabi.so is the pre-C2 recipe. When
# armed, the NCCL AG/RS wrapper joins THIS .so (one library, so the Rust engine
# needs no call-surface change) and deep_ep_cabi.cpp sees DEEP_EP_NCCL_AG_RS.
ROUTE_C0_DIR="$ROOT/models/dsv4/b200x8/ig-kernels/cuda/route_c0"
LANE_FLAGS=()
LANE_LINK=()
LANE_OBJ=()
LANE_EXTRA=()
if [ "$LANE_AGRS" = "1" ]; then
  log "adoption lane build bridge (--lane-agrs)"
  [ -f "$ROUTE_C0_DIR/deep_ep_nccl_ag_rs.cpp" ] || {
    echo "FATAL: lane wrapper missing at $ROUTE_C0_DIR" >&2; exit 1; }
  NCCL_H="${NCCL_INCLUDE_DIR:-/usr/include}"
  [ -f "$NCCL_H/nccl.h" ] || {
    echo "FATAL: nccl.h not found under $NCCL_H (set NCCL_INCLUDE_DIR)" >&2; exit 1; }
  LANE_FLAGS=(-DDEEP_EP_NCCL_AG_RS=1 -I"$ROUTE_C0_DIR" -I"$NCCL_H")
  if [ -n "${NCCL_LIB_DIR:-}" ]; then
    LANE_LINK=(-L"$NCCL_LIB_DIR" -lnccl)
  else
    LANE_LINK=(-lnccl)
  fi
  echo "--- deep_ep_nccl_ag_rs.cpp (lane wrapper, NCCL includes ${NCCL_H})"
  "$NVCC" -c "${COMMON[@]}" "${INC[@]}" "${LANE_FLAGS[@]}" -x cu \
    "$ROUTE_C0_DIR/deep_ep_nccl_ag_rs.cpp" -o "$CABI_OUT/deep_ep_nccl_ag_rs.o"
  LANE_OBJ=("$CABI_OUT/deep_ep_nccl_ag_rs.o")
  # Every link command that pulls deep_ep_cabi.o needs the wrapper object and
  # NCCL too: the driver and test links failed with undefined\
  # deep_ep_agrs_* references until this was added (2026-10-12).
  LANE_EXTRA=("${LANE_OBJ[@]}" "${LANE_LINK[@]}")
else
  echo "note: --lane-agrs absent - adoption lane not built (default OFF)"
fi

log "compile A1/A2 adapter sources"
OUR_FILES=(
  "$OUR_SRC/deep_ep_cabi.cpp"
  "$OUR_SRC/deep_ep_host_container.cpp"
  # Stage-1.4 S4-lite-EP3 W2: the AgRs all-gather / reduce-scatter kernels
  # (default off; the object is only referenced when IG_EP_AGRS=1 at runtime).
  "$OUR_SRC/deep_ep_agrs_kernels.cu"
  "$ROUTE_C0_DIR/deep_ep_agrs_dev_route_launch.cu"
  # Q1 sub-item (iv) P-B counted-completion carrier (default off; the kernels
  # are only launched when IG_EP_CFT_COUNTED=1, and the CPU test below is the
  # 0-lease self-proof of the protocol arithmetic).
  "$OUR_SRC/deep_ep_cft_counted_kernels.cu"
  # N4-b deterministic carrier (default off; the kernels are only launched
  # when the buffer is created with deterministic=1 -- IG_DETERMINISTIC=1).
  "$OUR_SRC/deep_ep_deterministic_kernels.cu"
  "$OUR_SRC/deep_ep_glue.cpp"
  "$OUR_SRC/deep_ep_moe_align.cpp"
  "$OUR_SRC/deep_ep_a1_cpu_test.cpp"
  "$OUR_SRC/deep_ep_a2_cpu_test.cpp"
  "$OUR_SRC/deep_ep_cft_cpu_test.cpp"
  "$OUR_SRC/deep_ep_a2_driver.cpp"
)
for src in "${OUR_FILES[@]}"; do
  obj="$CABI_OUT/$(basename "${src%.*}").o"
  echo "--- $(basename "$src")"
  extra=()
  if [ "$(basename "${src%.*}")" = "deep_ep_cabi" ]; then
    extra=("${LANE_FLAGS[@]}")
  fi
  # -x cu: the glue carries __global__ kernels; without it nvcc treats the
  # .cpp as host-only and rejects blockIdx/<<<>>>.
  "$NVCC" -c "${COMMON[@]}" "${INC[@]}" -I"$OUR_SRC" "${extra[@]}" -x cu "$src" -o "$obj"
done

# Register budget guard (a launch on B200 once failed this way): the first
# deterministic scan kernel kept a 64-element per-thread array that ptxas
# promoted to registers -- 139 regs at its 1024-thread block (142K regs
# demanded vs the 64K register file), so the <<<1, 1024>>> launch failed with
# cudaErrorLaunchOutOfResources and the cabi reported "deterministic sort
# launch failed" at the first prefill dispatch. The kernel now carries
# __launch_bounds__(1024, 1) (fits or the compile fails) AND this gate makes
# the register budget visible on every sandbox build: >64 regs for the
# 1024-thread block can never launch.
log "N4-b scan register budget gate"
DET_PTXAS_LOG="$CABI_OUT/det_ptxas_v.log"
"$NVCC" -c "${COMMON[@]}" "${INC[@]}" -I"$OUR_SRC" -x cu --ptxas-options=-v \
  "$OUR_SRC/deep_ep_deterministic_kernels.cu" -o "$CABI_OUT/deep_ep_deterministic_kernels_v.o" \
  2> "$DET_PTXAS_LOG"
scan_regs="$(awk '/scan_kernel/ {found=1} found && /Used [0-9]+ registers/ {for (i=1; i<=NF; ++i) if ($i == "Used") {print $(i+1); exit}}' "$DET_PTXAS_LOG")"
echo "scan_kernel registers = ${scan_regs:-?} (budget 64 for its 1024-thread block)"
[ -n "$scan_regs" ] && [ "$scan_regs" -le 64 ] || {
  echo "FATAL: scan_kernel uses ${scan_regs:-unknown} registers (> 64) for its 1024-thread block;" >&2
  echo "       the launch would fail with cudaErrorLaunchOutOfResources" >&2
  exit 1
}

if [ -z "${CUDA_LIB:-}" ]; then
  CUDA_LIB="$(dirname "$(command -v "$NVCC")")/../lib64"
fi
LIB_FLAGS=()
if [ -f "$CUDA_LIB/stubs/libcuda.so" ]; then
  LIB_FLAGS+=(-L"$CUDA_LIB/stubs")
fi
LIB_FLAGS+=(-L"$CUDA_LIB")

# nvlink removes device code it believes no host reference reaches. The
# dispatch/combine kernels are selected through the SWITCH_RANKS function-pointer
# dispatch, and that inference dropped them from the final fatbin, so the first
# launch failed with cudaErrorSymbolNotFound (cuobjdump-verified, 2026-10-01).
# --ignore-host-info keeps every device entry reachable at runtime.
NV_LINK_FLAGS=(-Xnvlink --ignore-host-info)

log "link A1 test against upstream objects"
"$NVCC" -std=c++17 -rdc=true "-gencode=$ARCH" \
  "$CABI_OUT/deep_ep_cabi.o" "$CABI_OUT/deep_ep_host_container.o" \
  "$CABI_OUT/deep_ep_agrs_kernels.o" "$CABI_OUT/deep_ep_agrs_dev_route_launch.o" \
  "$CABI_OUT/deep_ep_cft_counted_kernels.o" \
  "$CABI_OUT/deep_ep_deterministic_kernels.o" \
  "$CABI_OUT/deep_ep_glue.o" "$CABI_OUT/deep_ep_moe_align.o" \
  "$CABI_OUT/deep_ep_a1_cpu_test.o" \
  "$OUT/libdeep_ep_kernels.a" \
  "${NV_LINK_FLAGS[@]}" \
  "${LIB_FLAGS[@]}" "${LANE_EXTRA[@]}" -lcudadevrt -lcudart -lcuda -o "$CABI_OUT/deep_ep_a1_cpu_test"

log "run A1 CPU stub test (no CUDA work beyond a device-count probe)"
"$CABI_OUT/deep_ep_a1_cpu_test"

log "link A2 CPU stub test (host-only wiring; needs no upstream objects)"
"$NVCC" -std=c++17 -rdc=true "-gencode=$ARCH" \
  "$CABI_OUT/deep_ep_moe_align.o" "$CABI_OUT/deep_ep_a2_cpu_test.o" \
  "${NV_LINK_FLAGS[@]}" \
  "${LIB_FLAGS[@]}" "${LANE_EXTRA[@]}" -lcudadevrt -lcudart -o "$CABI_OUT/deep_ep_a2_cpu_test"

log "run A2 CPU stub test (moe_align, expert->rank, weight attribution)"
"$CABI_OUT/deep_ep_a2_cpu_test"

log "link + run the counted-completion CPU self-proof (Q1 (iv) P-B, 0 lease)"
"$NVCC" -std=c++17 -rdc=true "-gencode=$ARCH" \
  "$CABI_OUT/deep_ep_cft_cpu_test.o" \
  "${NV_LINK_FLAGS[@]}" \
  "${LIB_FLAGS[@]}" "${LANE_EXTRA[@]}" -lcudadevrt -lcudart -o "$CABI_OUT/deep_ep_cft_cpu_test"
"$CABI_OUT/deep_ep_cft_cpu_test"
"$CABI_OUT/deep_ep_cft_cpu_test" --dry-run

log "link A2 two-rank driver (not run here: it needs the B200 lease)"
"$NVCC" -std=c++17 -rdc=true "-gencode=$ARCH" \
  "$CABI_OUT/deep_ep_cabi.o" "$CABI_OUT/deep_ep_host_container.o" \
  "$CABI_OUT/deep_ep_agrs_kernels.o" "$CABI_OUT/deep_ep_agrs_dev_route_launch.o" \
  "$CABI_OUT/deep_ep_cft_counted_kernels.o" \
  "$CABI_OUT/deep_ep_deterministic_kernels.o" \
  "$CABI_OUT/deep_ep_glue.o" "$CABI_OUT/deep_ep_moe_align.o" \
  "$CABI_OUT/deep_ep_a2_driver.o" \
  "$OUT/libdeep_ep_kernels.a" \
  "${NV_LINK_FLAGS[@]}" \
  "${LIB_FLAGS[@]}" "${LANE_EXTRA[@]}" -lcudadevrt -lcudart -lcuda -o "$CABI_OUT/deep_ep_a2_driver"

log "build libdeep_ep_cabi.so for the Rust engine (A2.5a, nvcc device link)"
"$NVCC" -shared -std=c++17 -rdc=true "-gencode=$ARCH" \
  "$CABI_OUT/deep_ep_cabi.o" "$CABI_OUT/deep_ep_host_container.o" \
  "$CABI_OUT/deep_ep_agrs_kernels.o" "$CABI_OUT/deep_ep_agrs_dev_route_launch.o" \
  "$CABI_OUT/deep_ep_cft_counted_kernels.o" \
  "$CABI_OUT/deep_ep_deterministic_kernels.o" \
  "$CABI_OUT/deep_ep_glue.o" "$CABI_OUT/deep_ep_moe_align.o" \
  "$OUT/libdeep_ep_kernels.a" \
  "${NV_LINK_FLAGS[@]}" \
  "${LIB_FLAGS[@]}" "${LANE_EXTRA[@]}" -lcudadevrt -lcudart -lcuda \
  -o "$CABI_OUT/libdeep_ep_cabi.so"

# Build-time self-proof of the lane artifact: when
# --lane-agrs is given, the produced .so MUST carry the lane marker string and
# the lane accessor export. A green outer stamp is not evidence; this assertion
# is what turns a silent "macro never reached the compile" into a BUILD failure.
if [ "$LANE_AGRS" = "1" ]; then
  lane_marker_hits="$(strings -a "$CABI_OUT/libdeep_ep_cabi.so" | grep -c 'agrs-lane' || true)"
  lane_nm_exports="$(nm -D "$CABI_OUT/libdeep_ep_cabi.so" | grep -c 'deep_ep_buffer_nccl_agrs_active' || true)"
  echo "LANE_ARTIFACT_ASSERT marker_hits=$lane_marker_hits nm_exports=$lane_nm_exports"
  if [ "${lane_marker_hits:-0}" -eq 0 ] || [ "${lane_nm_exports:-0}" -eq 0 ]; then
    echo "FATAL: --lane-agrs was given but the cabi .so does not prove it carries the" >&2
    echo "       lane (marker_hits=$lane_marker_hits nm_exports=$lane_nm_exports)" >&2
    exit 1
  fi
fi

# Build-time self-proof of the trace artifact (same rule): with --combine-trace the
# .so MUST export the traced host entry and carry the combine_traced device code.
# A green build stamp is not evidence that the patch and the define actually
# reached the compile, so this turns a silent no-op into a build failure.
if [ "$COMBINE_TRACE" = "1" ]; then
  trace_so_symbols="$(cuobjdump -symbols "$CABI_OUT/libdeep_ep_cabi.so" 2>/dev/null || true)"
  trace_exports="$(nm -D "$CABI_OUT/libdeep_ep_cabi.so" 2>/dev/null || true)"
  trace_dev="$(grep -c 'intranode14combine_traced' <<< "$trace_so_symbols" || true)"
  trace_ring="$(grep -c 'IntranodeCombineTraceRing' <<< "$trace_so_symbols" || true)"
  echo "COMBINE_TRACE_ARTIFACT_ASSERT device_symbols=$trace_dev ring_refs=${trace_ring:-0}"
  if [ "${trace_dev:-0}" -eq 0 ]; then
    echo "FATAL: --combine-trace was given but the cabi .so carries no combine_traced" >&2
    echo "       device code (patch or define never reached the compile)" >&2
    exit 1
  fi
  if ! grep -q 'deep_ep_intranode_combine_trace_dump' <<< "$trace_exports"; then
    echo "FATAL: --combine-trace was given but the .so does not export the trace dump" >&2
    exit 1
  fi
fi

log "verify the shared library exports the C ABI and keeps dispatch/combine"
# Capture the symbol dumps instead of piping cuobjdump into `grep -q`: with
# `set -o pipefail`, grep -q exits on the first match and cuobjdump can die of
# SIGPIPE, which made this otherwise-green gate fail intermittently once the
# trace kernel enlarged the fatbin (observed on the 2026-10-23 A1 run).
so_exports="$(nm -D "$CABI_OUT/libdeep_ep_cabi.so" 2>/dev/null || true)"
so_symbols="$(cuobjdump -symbols "$CABI_OUT/libdeep_ep_cabi.so" 2>/dev/null || true)"
if grep -q " T deep_ep_buffer_create" <<< "$so_exports" \
   && grep -q "intranode8dispatch" <<< "$so_symbols" \
   && grep -q "7combineI13__nv_bfloat16" <<< "$so_symbols"; then
  echo "libdeep_ep_cabi.so OK (exports create; dispatch/combine device code present)"
else
  echo "FATAL: libdeep_ep_cabi.so is missing exports or dispatch/combine device code" >&2
  exit 1
fi

# N4-b defence asset: the .so fatbin must carry all six deterministic kernels
# (deep_ep_a1::det). nvlink drops device entries it believes unreferenced; the
# det kernels are only reachable through their host launch stubs, so a dropped
# symbol would surface at runtime as cudaErrorSymbolNotFound inside the same
# "deterministic sort launch failed" line. The register gate above covers the
# 2026-10-16 failure; this assertion covers the other failure mode of the same
# check chain.
det_so_symbols="$(cuobjdump -symbols "$CABI_OUT/libdeep_ep_cabi.so" | grep -c 'deep_ep_a13det' || true)"
echo "DET_ARTIFACT_ASSERT det_symbols=$det_so_symbols (want >= 6)"
if [ "${det_so_symbols:-0}" -lt 6 ]; then
  echo "FATAL: libdeep_ep_cabi.so does not carry the deterministic kernels" >&2
  exit 1
fi

# A2.11: gated LL C ABI build bridge. IG_EP_LL is the same switch the runtime
# uses; unset it and neither deep_ep_ll_cabi.cpp nor deep_ep_ll_kernels.cu is
# compiled, so the default build is byte-for-byte the pre-A2.11 recipe.
if [ "${IG_EP_LL:-0}" = "1" ]; then
  log "LL C ABI build bridge (IG_EP_LL=1)"
  # NVSHMEM include/lib + --expt-relaxed-constexpr live in the dedicated script
  # so the plain (non-LL) build never needs NVSHMEM headers.
  bash "$ROOT/scripts/dsv4/ll-cabi/build-ll-cabi.sh" --src "$SRC" --out "$CABI_OUT"
else
  echo "note: IG_EP_LL unset - LL C ABI not built (default OFF)"
fi

log "verify the driver fatbin retains the dispatch/combine kernels"
driver_symbols="$(cuobjdump -symbols "$CABI_OUT/deep_ep_a2_driver" 2>/dev/null || true)"
if grep -q "intranode8dispatch" <<< "$driver_symbols" \
   && grep -q "7combineI13__nv_bfloat16" <<< "$driver_symbols"; then
  echo "driver device symbols OK (dispatch/combine present)"
else
  echo "FATAL: driver fatbin is missing dispatch/combine device code" >&2
  exit 1
fi

log "driver dry-run on a GPU-free host (must report no device, not crash)"
if "$CABI_OUT/deep_ep_a2_driver" --mode smoke --tokens 8 --hidden 64 --experts 8 --topk 2 \
     --runs 1 >/dev/null 2>&1; then
  echo "note: driver unexpectedly exited 0 (a GPU is present?)"
else
  echo "driver reported no usable device (expected on the CPU-only build host)"
fi

log "codegen check"
cuobjdump -lelf "$OUT/intranode.o" | head -2
sha256sum "$OUT/libdeep_ep_kernels.a"

log "result"
echo "A1_BUILD_PASS tag=$TAG arch=$ARCH combine_trace=$COMBINE_TRACE"
echo "artifacts: $OUT/libdeep_ep_kernels.a"
echo "           $CABI_OUT/deep_ep_a1_cpu_test  $CABI_OUT/deep_ep_a2_cpu_test"
echo "           $CABI_OUT/deep_ep_cft_cpu_test"
echo "           $CABI_OUT/deep_ep_a2_driver"
