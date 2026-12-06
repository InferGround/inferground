/* dg_trtllm_fp4.cu - host half of the trtllm-gen FP4 routed-MoE expert path.
 *
 * P2-M4: the prototype's launch path (proto/p2-m2-trtllm-bmm-abi.cu) promoted
 * into a library entry. See dg_trtllm_fp4.h for the ABI, the weight-row order
 * and the capture contract.
 *
 * This is a HOST-ONLY translation unit (no __global__), exactly like the
 * prototype, so it builds with nvcc and with g++ and the CPU gate can run its
 * self-check with no GPU and no CUDA toolchain. The three kernels it needs live
 * in dg_trtllm_fp4_dev.cu behind dg_trtllm_fp4_dev.h.
 *
 * What it does that the prototype did not:
 *   1. `prepare` reads the vendored cubins, warms the module cache with a
 *      zero-work launch (so no driver call can happen inside a capture) and
 *      uploads the weight images built from the engine's MXFP4 expert slab.
 *   2. The weight rows go through the reference implementation's
 *      pre-permutation (`w31`), re-proved per row against the same expression
 *      P2-M4 scored 786432/786432 bit-identical; scales are re-emitted into
 *      R128c4 from the packed UE8M0 words.
 *   3. `launch` is launch-only: quantiser, device-side plan builder, GEMM1,
 *      GEMM2. No allocation, no readback, no sync, no environment read.
 *
 * Compiled only under the build switch IG_TRTLLM_FP4=1, as its own static
 * library, so the default build compiles none of this and links nothing new.
 *
 * English-only code (gate: scripts/check-code-english.sh).
 */

#include "dg_trtllm_fp4.h"

#include <cctype>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include <unistd.h>

#include <cuda.h>
#include <cuda_runtime.h>

#include "dg_trtllm_fp4_dev.h"

// The numeric layer is shared with the device TU, which is the only place its
// kernels belong: without this the host object would also carry the three
// `__global__` definitions (nvcc defines __CUDACC__ for the host pass too) and
// the archive would hold two copies of each. The header keeps them internal
// (P2-M4 follow-up) as a second line of defence for the prototype and
// the CPU gate, which both include it under a CUDA compiler as well.
#define P2M3_HOST_ONLY 1
#include "dg_trtllm_fp4_mx.h"

// The vendored trtllm-gen export headers. The include path (the artifact's
// `include/` directory) is added by the build (models/dsv4/b200x8/ig-kernels/build.rs)
// and by the CPU gate script; the quoted form resolves flashinferMetaInfo.h
// through it and trtllm/gen/* relative to the export directory.
//
// The four TLLM_* switches are the vendored header's own export contract
// (prototype build: p2-m2-build.sh DEFS[]):
//   TLLM_GEN_EXPORT_INTERFACE   take the cubin-load path, not nvcc/nvrtc
//   TLLM_GEN_EXPORT_FLASHINFER  use the flashinfer meta manifest + getCubin
//   TLLM_ENABLE_CUDA            enable the real cuTensorMapEncodeTiled bodies
//   TLLM_GEN_GEMM_CUBIN_PATH    the artifact prefix the loader joins to
//                               "<FunctionName>.cubin" (the shipped .so bakes
//                               exactly this string, build.ninja:76)
#ifndef TLLM_GEN_EXPORT_INTERFACE
#define TLLM_GEN_EXPORT_INTERFACE 1
#endif
#ifndef TLLM_GEN_EXPORT_FLASHINFER
#define TLLM_GEN_EXPORT_FLASHINFER 1
#endif
#ifndef TLLM_ENABLE_CUDA
#define TLLM_ENABLE_CUDA 1
#endif
#ifndef TLLM_GEN_GEMM_CUBIN_PATH
#define TLLM_GEN_GEMM_CUBIN_PATH "5988e15c0e6d006c6a64c0f6c6748b4d3150c1af/batched_gemm-3d40263-3e19f0a/"
#endif
// The include root is the shim the build creates (see build.rs):
//   <shim>/flashinfer/trtllm/batched_gemm/trtllmGen_bmm_export -> vendored export dir
//   <shim>/flashinfer/trtllm/batched_gemm/flashinferMetaInfo.h  -> vendored meta header
// The absolute-style include is what the 15 MB meta header itself uses for its
// own includes, so the whole closure must be reached through ONE path form or
// the `#pragma once` headers would be parsed twice.
#include <flashinfer/trtllm/batched_gemm/trtllmGen_bmm_export/BatchedGemmInterface.h>

namespace btg = batchedGemm::batchedGemm;
namespace tgen = batchedGemm::trtllm::gen;

// The one python-coupled symbol of the vendored loader: it wants the cubin
// bytes, we read the vendored file. Defined below; declared here because the
// vendored header calls it.
namespace flashinfer::trtllm_cubin_loader {
std::string getCubin(std::string const& kernelName, std::string const& sha256);
}

namespace {

constexpr int32_t kTileM = DG_TRTLLM_FP4_TILE_M;
constexpr int32_t kTileN = DG_TRTLLM_FP4_TILE_N;
constexpr size_t kParamBytes = DG_TRTLLM_FP4_PARAM_BYTES;

constexpr char kArtifactPrefix[] =
    "5988e15c0e6d006c6a64c0f6c6748b4d3150c1af/batched_gemm-3d40263-3e19f0a/";
constexpr char kGemm1Cubin[] =
    "Bmm_MxE4m3_MxE2m1MxE4m3_Fp32_Ab32_Bb32_Cb32_t128x8x512u2_s3_et128x8_m128x8x32_c1x1x1_rM_"
    "TN_transOut_schPd2x1x2x3_biasFp32M_bN_tma_ldgstsSf_rgTma_clmp_swiGlu_dynB_sm100f.cubin";
constexpr char kGemm2Cubin[] =
    "Bmm_Bfloat16_MxE2m1MxE4m3_Fp32_Ab32_Bb32_t128x8x512u2_s3_et128x8_m128x8x32_c1x1x1_rM_TN_"
    "transOut_schPd2x1x2x3_biasFp32M_bN_rgTma_clmp_dynB_sm100f.cubin";
// Pinned vendored byte counts (VENDOR.md "The six cubins"). A size gate, not a
// hash gate: scripts/dsv4/p2-vendor-verify.sh owns the sha256 manifest.
constexpr long kGemm1CubinBytes = 348744;
constexpr long kGemm2CubinBytes = 329840;

// DSV4 gated-act constants (P2-M3 lease evidence: clamp 10, alpha 1, beta 0,
// per-expert arrays because the ABI is per-expert).
constexpr float kClampLimit = 10.0f;
constexpr float kGatedActAlpha = 1.0f;
constexpr float kGatedActBeta = 0.0f;

int64_t align_up(int64_t v, int64_t m) { return ((v + m - 1) / m) * m; }
int32_t div_up(int32_t v, int32_t m) { return (v + m - 1) / m; }

// The reference implementation's weight-row shuffle
// (flashinfer/utils.py:967-1034 srcToDstBlk32RowMap, tiled in 32-row groups).
int64_t shuffle_row(int64_t q) {
  int64_t const inner = q % 32;
  return (q / 32) * 32 + 8 * (inner % 4) + inner / 4;
}
int64_t shuffle_row_inv(int64_t p) {
  int64_t const inner = p % 32;
  return (p / 32) * 32 + 4 * (inner % 8) + inner / 8;
}

uint64_t fnv1a64(void const* data, size_t bytes) {
  auto const* p = static_cast<uint8_t const*>(data);
  uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < bytes; ++i) {
    h ^= p[i];
    h *= 1099511628211ull;
  }
  return h;
}

// Upper bound on the token-dim CTA count over every top-k distribution, i.e.
// the value the launcher passes as mMaxNumCtasInTokenDim and therefore grid.y
// (flashinfer runner.h:97-123; the prototype's getMaxNumCtasInBatchDim).
int32_t max_ctas_for(int32_t rows_cap, int32_t top_k, int32_t experts) {
  int32_t const pairs = rows_cap * top_k;
  int32_t const filled = pairs < experts ? pairs : experts;
  int32_t max_ctas = filled;
  int32_t const remaining = pairs - filled;
  if (remaining > 0) max_ctas += remaining / kTileN;
  return max_ctas;
}

int32_t sf_c_bytes_for(int32_t rows_buf, int32_t inter) {
  return static_cast<int32_t>(p2m3::sf_bytes(p2m3::SfLayout::R8c4, rows_buf, inter));
}

// The token-dim CTA bound THIS BUILD admits. Mirrored in the engine as
// moe_trtllm::LAUNCHER_MAX_CTAS (same pin, re-derived in its tests); a plan past
// it does not fail at launch -- TMA silently clips the descriptor tail -- so the
// capacity entry refuses instead.
//
// 6172 IS DERIVED, NOT CHOSEN. The ceiling is the largest rows_cap with
// max_ctas_for(rows_cap) <= this bound:
//   max_ctas(8191) = 32 + (6*8191 - 32) / 8 = 32 + 6139 = 6171
//   max_ctas(8192) = 32 + (6*8192 - 32) / 8 = 32 + 6140 = 6172
//   max_ctas(8193) = 32 + 6140             = 6172   (integer division)
//   max_ctas(8194) = 32 + (6*8194 - 32) / 8 = 32 + 6141 = 6173
// so ceiling(6171) = 8191 < 8192 <= ceiling(6172) = 8193: 6172 is the SMALLEST
// bound that carries the 8192-row merged cell (PREFILL_ROWS_CAP).
//
// It is allowed to differ from the vendored KernelParams::MaxNumCtas (2048)
// because that constant is only the DEFAULT of setKernelParams' 33rd positional
// parameter: BatchedGemmInterface::run fills the slot with numCtaBatch, which is
// this launch's max_ctas (BatchedGemmInterface.h:736, getGridDim), and
// setKernelParams turns it into the TMA token extent (cgaOffset = maxNumCtas ->
// paddedTokensInBatchDim, KernelParams.h:518-523/549-553). MaxNumCtas itself
// only sizes the ctaIdxXyTo* arrays, written by the STATIC-batch branch alone
// (KernelParams.h:467-503); the routed MoE plan takes the dynamic else branch
// and reads the device buffers instead. Passing a larger VALUE therefore does
// not grow the 17472-byte parameter block -- changing MaxNumCtas would, and
// would need a cubin respin.
constexpr int32_t kLauncherMaxCtas = 6172;

// Byte extents of the capacity-sized plan group, from ONE capacity.
//
// Single source of truth for prepare's first-time allocation and for
// dg_trtllm_fp4_set_rows_cap's reallocation: if the two used different
// expressions a grown plan would read past a buffer sized by the other one, and
// the plan kernel would not fault -- it would read the next expert's bytes.
// The group is exactly the set that scales with rows_cap/max_ctas/rows_buf;
// every scalar and counter (nonexit, total, csr_counts, trace, plan_stat,
// gate_acc, clamp/alpha/beta/scale_c, bounds_shadow) and the per-layer weight
// images stay outside it.
struct PlanSizes {
  size_t accum{0};
  size_t act{0};
  size_t actsf{0};
  size_t c1{0};
  size_t sfc1{0};
  size_t c2{0};
  size_t route{0};
  size_t cta_batch{0};
  size_t cta_mn{0};
  size_t src_row{0};
  size_t row_live{0};
  size_t dg_src_row{0};
  size_t snap_dg{0};
  size_t snap_ours{0};
  size_t self_in{0};
  size_t self_out{0};
  size_t ids_shadow{0};
};

PlanSizes plan_sizes(int32_t rows_cap, int32_t hidden, int32_t inter, int32_t top_k,
                     int32_t max_ctas, int32_t rows_buf, int32_t sf_c_bytes) {
  size_t const rc = static_cast<size_t>(rows_cap);
  size_t const h = static_cast<size_t>(hidden);
  PlanSizes s;
  s.accum = rc * h * sizeof(float);
  s.act = rc * h;
  s.actsf = rc * static_cast<size_t>(hidden / 32);
  s.c1 = static_cast<size_t>(rows_buf) * static_cast<size_t>(inter);
  s.sfc1 = static_cast<size_t>(sf_c_bytes);
  s.c2 = static_cast<size_t>(rows_buf) * h * 2;
  s.route = sizeof(int32_t) * static_cast<size_t>(max_ctas) * static_cast<size_t>(kTileN);
  s.cta_batch = sizeof(int32_t) * static_cast<size_t>(max_ctas);
  s.cta_mn = s.cta_batch;
  s.src_row = sizeof(int32_t) * static_cast<size_t>(top_k) * rc;
  s.row_live = sizeof(int32_t) * rc;
  s.dg_src_row = s.src_row;
  s.snap_dg = sizeof(float) * rc * h;
  s.snap_ours = s.snap_dg;
  s.self_in = s.src_row;
  s.self_out = s.src_row;
  s.ids_shadow = s.src_row;
  return s;
}

// The probe must reduce the rows the LAST plan actually wrote, not the whole
// capacity: a launch at `rows` carries max_ctas_for(rows) token-dim CTAs, i.e.
// mc * tile_n padded rows, and every row past that is untouched allocation.
// Scanning the capacity is what made IG_EXPERT_TRTLLM_SELFCHECK (default ON)
// cost (rows_buf_on - rows_buf_off) * (hidden*2 + inter) bytes per layer after
// a wider capacity was installed: 2.37 GB/step/rank at rows_cap 1024.
int32_t probe_rows_buf_for(int32_t rows_buf, int32_t rows, int32_t top_k, int32_t experts) {
  if (rows_buf <= 0 || rows <= 0) return 0;
  int32_t const written = max_ctas_for(rows, top_k, experts) * kTileN;
  return written < rows_buf ? written : rows_buf;
}

// ---------------------------------------------------------------------------
// One role's slab as the engine holds it (native_layout.rs, packed UE8M0
// words, expert-major).
// ---------------------------------------------------------------------------
struct RoleView {
  uint8_t const* weight{nullptr};
  uint32_t const* sf{nullptr};
  int32_t rows{0};
  int32_t cols{0};
  int32_t packed_sf_k{0};
  int64_t w_expert{0};
  int64_t w_row{0};
  int64_t sf_expert{0};
  int64_t sf_word{0};
  int64_t sf_row{0};

  int64_t bytes_per_row() const { return cols / 2; }
  uint8_t const* row(int32_t expert, int32_t row_idx) const {
    return weight + static_cast<int64_t>(expert) * w_expert + static_cast<int64_t>(row_idx) * w_row;
  }
  uint8_t sf_byte(int32_t expert, int32_t row_idx, int32_t blk) const {
    int64_t const at = static_cast<int64_t>(expert) * sf_expert +
                       static_cast<int64_t>(blk / 4) * sf_word +
                       static_cast<int64_t>(row_idx) * sf_row;
    uint32_t const w = sf[at];
    return static_cast<uint8_t>((w >> (8 * (blk % 4))) & 0xFFu);
  }
  /// Bytes this view spans (used by the audit and the engine's size check).
  int64_t weight_span(int32_t experts) const {
    return static_cast<int64_t>(experts - 1) * w_expert +
           static_cast<int64_t>(rows - 1) * w_row + bytes_per_row();
  }
  int64_t sf_span_words(int32_t experts) const {
    return static_cast<int64_t>(experts - 1) * sf_expert +
           static_cast<int64_t>(packed_sf_k - 1) * sf_word +
           static_cast<int64_t>(rows - 1) * sf_row + 1;
  }
};

struct PermAudit {
  int64_t bijection_errors{0};
  int64_t reference_misses{0};
  int64_t spot_rows{0};
  int64_t spot_bytes{0};
  int64_t spot_mismatches{0};
};

// GEMM1's physical row p of expert g carries the UP role row q/2 for even
// q = shuffleInv(p) and the GATE role row (q-1)/2 for odd q. ONE definition,
// used by the emitter and by the audit, and identical to p2-m4-parity.h's
// `pairingRows("w31")`: up at shuffle(2m), gate at shuffle(2m+1).
struct RowSource {
  bool gate_role;
  int32_t row;
};
RowSource row_source(int64_t p) {
  int64_t const q = shuffle_row_inv(p);
  RowSource r;
  r.gate_role = (q & 1) != 0;
  r.row = static_cast<int32_t>(q >> 1);
  return r;
}

void emit_gemm1(RoleView const& gate, RoleView const& up, int32_t experts, int32_t inter,
                int32_t hidden, std::vector<uint8_t>* out_w, std::vector<uint8_t>* out_sf,
                std::vector<uint8_t>* out_linear, PermAudit* audit) {
  int32_t const rows_per_expert = 2 * inter;
  int64_t const row_bytes = hidden / 2;
  int64_t const total_rows = static_cast<int64_t>(experts) * rows_per_expert;
  int64_t const blocks = hidden / 32;
  out_w->assign(static_cast<size_t>(total_rows * row_bytes), 0);
  out_linear->assign(static_cast<size_t>(total_rows * blocks), 0);
  std::vector<uint8_t> hits(static_cast<size_t>(rows_per_expert), 0);
  for (int32_t g = 0; g < experts; ++g) {
    std::fill(hits.begin(), hits.end(), 0);
    for (int32_t p = 0; p < rows_per_expert; ++p) {
      RowSource const src = row_source(p);
      RoleView const& role = src.gate_role ? gate : up;
      int32_t const m = src.row;
      if (m < 0 || m >= role.rows) {
        ++audit->bijection_errors;
        continue;
      }
      if (hits[static_cast<size_t>(p)] != 0) ++audit->bijection_errors;
      hits[static_cast<size_t>(p)] = 1;
      int64_t const dst_row = static_cast<int64_t>(g) * rows_per_expert + p;
      std::memcpy(out_w->data() + dst_row * row_bytes, role.row(g, m),
                  static_cast<size_t>(row_bytes));
      for (int64_t b = 0; b < blocks; ++b) {
        (*out_linear)[static_cast<size_t>(dst_row * blocks + b)] =
            role.sf_byte(g, m, static_cast<int32_t>(b));
      }
    }
  }
  *out_sf = p2m3::sf_emit(p2m3::SfLayout::R128c4, out_linear->data(), total_rows, hidden);
}

void emit_gemm2(RoleView const& down, int32_t experts, int32_t hidden, int32_t inter,
                std::vector<uint8_t>* out_w, std::vector<uint8_t>* out_sf,
                std::vector<uint8_t>* out_linear) {
  int64_t const row_bytes = inter / 2;
  int64_t const total_rows = static_cast<int64_t>(experts) * hidden;
  int64_t const blocks = inter / 32;
  out_w->assign(static_cast<size_t>(total_rows * row_bytes), 0);
  out_linear->assign(static_cast<size_t>(total_rows * blocks), 0);
  for (int32_t g = 0; g < experts; ++g) {
    for (int32_t p = 0; p < hidden; ++p) {
      // GEMM2's pinned tactic (config[2742]) sets mUseShuffledMatrix=1 with
      // mEpilogueTileM=128, i.e. the 32-row shuffle block of the vendored
      // srcToDstBlk32RowMap, so the CALLER owns the A-row reorder exactly as it
      // does for GEMM1 (vendored GemmOptions.h:998-1008/1013-1019,
      // BatchedGemmInterface.h:296-298). The image must therefore read the role
      // through the inverse map: image[p] = down.row(shuffle_row_inv(p)). GEMM1
      // already does this (row_source); identity here permuted d_c2's hidden
      // channels inside every 32-row group, with the magnitude intact.
      int32_t const m = static_cast<int32_t>(shuffle_row_inv(p));
      int64_t const dst_row = static_cast<int64_t>(g) * hidden + p;
      std::memcpy(out_w->data() + dst_row * row_bytes, down.row(g, m),
                  static_cast<size_t>(row_bytes));
      for (int64_t b = 0; b < blocks; ++b) {
        (*out_linear)[static_cast<size_t>(dst_row * blocks + b)] =
            down.sf_byte(g, m, static_cast<int32_t>(b));
      }
    }
  }
  *out_sf = p2m3::sf_emit(p2m3::SfLayout::R128c4, out_linear->data(), total_rows, inter);
}

// The parity-derived reference check: for every sampled stored channel m the
// image must hold the UP role's row m at physical row shuffle(2m) and the GATE
// role's row m at physical row shuffle(2m+1). Weight bytes AND scale bytes, so
// a correct weight order with a wrong scale order cannot pass.
void audit_gemm1_reference(RoleView const& gate, RoleView const& up, int32_t experts,
                           int32_t inter, int32_t hidden, std::vector<uint8_t> const& w,
                           std::vector<uint8_t> const& linear, int32_t stride, PermAudit* audit) {
  int64_t const row_bytes = hidden / 2;
  int64_t const blocks = hidden / 32;
  if (stride < 1) stride = 1;
  for (int32_t g = 0; g < experts; ++g) {
    for (int32_t m = 0; m < inter; m += stride) {
      int64_t const rows[2] = {shuffle_row(2 * m), shuffle_row(2 * m + 1)};
      for (int pass = 0; pass < 2; ++pass) {
        RoleView const& role = pass == 0 ? up : gate;
        int64_t const dst_row = static_cast<int64_t>(g) * 2 * inter + rows[pass];
        ++audit->spot_rows;
        audit->spot_bytes += row_bytes;
        if (std::memcmp(w.data() + dst_row * row_bytes, role.row(g, m),
                        static_cast<size_t>(row_bytes)) != 0) {
          ++audit->spot_mismatches;
          ++audit->reference_misses;
        }
        for (int64_t b = 0; b < blocks; ++b) {
          if (linear[static_cast<size_t>(dst_row * blocks + b)] !=
              role.sf_byte(g, m, static_cast<int32_t>(b))) {
            ++audit->spot_mismatches;
            break;
          }
        }
      }
    }
  }
}

void audit_gemm2_reference(RoleView const& down, int32_t experts, int32_t hidden, int32_t inter,
                           std::vector<uint8_t> const& w, std::vector<uint8_t> const& linear,
                           int32_t stride, PermAudit* audit) {
  int64_t const row_bytes = inter / 2;
  int64_t const blocks = inter / 32;
  if (stride < 1) stride = 1;
  for (int32_t g = 0; g < experts; ++g) {
    for (int32_t p = 0; p < hidden; p += stride) {
      // Same pre-permutation as the emitter: physical row p carries the role's
      // row shuffle_row_inv(p), weight bytes and scale bytes. A reference that
      // baked in the identity order would agree with an identity emitter and
      // never go red, which is exactly how the defect survived.
      int32_t const m = static_cast<int32_t>(shuffle_row_inv(p));
      int64_t const dst_row = static_cast<int64_t>(g) * hidden + p;
      ++audit->spot_rows;
      audit->spot_bytes += row_bytes;
      if (std::memcmp(w.data() + dst_row * row_bytes, down.row(g, m),
                      static_cast<size_t>(row_bytes)) != 0) {
        ++audit->spot_mismatches;
        ++audit->reference_misses;
      }
      for (int64_t b = 0; b < blocks; ++b) {
        if (linear[static_cast<size_t>(dst_row * blocks + b)] !=
            down.sf_byte(g, m, static_cast<int32_t>(b))) {
          ++audit->spot_mismatches;
          break;
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Vendored cubin lookup: explicit override, then the worktree layout relative
// to the running binary, then the build-time path. Resolved once in prepare.
// ---------------------------------------------------------------------------
bool read_file(std::string const& path, std::string* out) {
  std::FILE* f = std::fopen(path.c_str(), "rb");
  if (f == nullptr) return false;
  std::fseek(f, 0, SEEK_END);
  long const n = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  out->assign(static_cast<size_t>(n < 0 ? 0 : n), '\0');
  size_t const got = out->empty() ? 0 : std::fread(&(*out)[0], 1, out->size(), f);
  std::fclose(f);
  return static_cast<long>(got) == n;
}

// ---------------------------------------------------------------------------
// The cubin's own parameter-block declaration, read out of the ELF's embedded
// PTX (`.nv_debug_ptx_txt`). This is the number the driver actually copies, so
// it -- not sizeof() -- is the ABI the kernel expects. Ported from the
// prototype (proto/p2-m2-trtllm-bmm-abi.cu), which is what makes the check
// toolkit-independent: the host struct is 17472 under CUDA 12 and 17536 under
// CUDA 13, while the block is 17472 in both.
// ---------------------------------------------------------------------------
struct ElfSection {
  std::string name;
  uint64_t off{0};
  uint64_t size{0};
};

uint64_t le_u64(std::string const& b, size_t o) {
  uint64_t v = 0;
  if (o + 8 <= b.size()) std::memcpy(&v, b.data() + o, 8);
  return v;
}
uint32_t le_u32(std::string const& b, size_t o) {
  uint32_t v = 0;
  if (o + 4 <= b.size()) std::memcpy(&v, b.data() + o, 4);
  return v;
}
uint16_t le_u16(std::string const& b, size_t o) {
  uint16_t v = 0;
  if (o + 2 <= b.size()) std::memcpy(&v, b.data() + o, 2);
  return v;
}

std::vector<ElfSection> read_elf_sections(std::string const& bytes) {
  std::vector<ElfSection> out;
  if (bytes.size() < 64 || bytes[0] != 0x7f || bytes[1] != 'E') return out;
  uint64_t const shoff = le_u64(bytes, 0x28);
  uint16_t const shentsize = le_u16(bytes, 0x3a);
  uint16_t const shnum = le_u16(bytes, 0x3c);
  uint16_t const shstrndx = le_u16(bytes, 0x3e);
  if (shoff == 0 || shnum == 0 || shentsize < 64 ||
      shoff + static_cast<uint64_t>(shentsize) * shnum > bytes.size()) {
    return out;
  }
  std::vector<std::pair<uint32_t, std::pair<uint64_t, uint64_t>>> raw;
  raw.reserve(shnum);
  for (uint16_t i = 0; i < shnum; ++i) {
    size_t const b = shoff + static_cast<size_t>(i) * shentsize;
    // Elf64_Shdr: sh_name 0, sh_type 4, sh_flags 8, sh_addr 16, sh_offset 24,
    // sh_size 32.
    raw.push_back({le_u32(bytes, b), {le_u64(bytes, b + 24), le_u64(bytes, b + 32)}});
  }
  if (shstrndx >= raw.size()) return out;
  uint64_t const str_off = raw[shstrndx].second.first;
  for (auto const& r : raw) {
    if (str_off + r.first >= bytes.size()) continue;
    char const* name = bytes.c_str() + str_off + r.first;
    out.push_back({std::string(name, ::strnlen(name, 256)), r.second.first, r.second.second});
  }
  return out;
}

bool elf_slice(std::string const& bytes, std::vector<ElfSection> const& secs, char const* want,
               std::string* out) {
  for (auto const& s : secs) {
    if (s.name == want && s.off + s.size <= bytes.size()) {
      out->assign(bytes, static_cast<size_t>(s.off), static_cast<size_t>(s.size));
      return true;
    }
  }
  return false;
}

/// What one cubin declares about its parameter block.
struct CubinAbi {
  bool ok{false};
  int64_t param_bytes{0};
  int64_t param_align{0};
  std::string target;
  std::string entry;
  std::string maxntid;
};

CubinAbi read_cubin_abi(std::string const& path) {
  CubinAbi abi;
  std::string bytes;
  if (!read_file(path, &bytes)) return abi;
  std::vector<ElfSection> const secs = read_elf_sections(bytes);
  std::string ptx;
  if (!elf_slice(bytes, secs, ".nv_debug_ptx_txt", &ptx)) return abi;
  size_t const t = ptx.find(".target ");
  if (t != std::string::npos) {
    abi.target = ptx.substr(t + 8, ptx.find_first_of(" \n", t + 8) - (t + 8));
  }
  size_t const e = ptx.find(".entry ");
  if (e != std::string::npos) {
    size_t b = e + 7;
    while (b < ptx.size() && ptx[b] == ' ') ++b;
    size_t const end = ptx.find_first_of("( \n", b);
    abi.entry = ptx.substr(b, end - b);
  }
  size_t const p = ptx.find(".param .align ");
  if (p == std::string::npos) return abi;
  size_t const q = p + 14;
  abi.param_align = static_cast<int64_t>(::strtoul(ptx.c_str() + q, nullptr, 10));
  size_t const br = ptx.find(']', q);
  size_t const lb = ptx.rfind('[', br);
  if (br == std::string::npos || lb == std::string::npos) return abi;
  abi.param_bytes = static_cast<int64_t>(::strtoul(ptx.c_str() + lb + 1, nullptr, 10));
  size_t const m = ptx.find(".maxntid ");
  if (m != std::string::npos) {
    abi.maxntid = ptx.substr(m + 9, ptx.find('\n', m) - (m + 9));
  }
  abi.ok = abi.param_bytes > 0 && abi.param_align > 0;
  return abi;
}

// ---------------------------------------------------------------------------
// The ABI check itself, as a PURE function of the five numbers that matter, so
// the CPU self-check can feed it a CUDA-13 host shape (17536/128) on a CUDA-12
// machine -- which is the case a measured run hit and the reason
// this exists.
//
//   A  field_span == 17448            the pinned field layout (a field inserted,
//                                     removed or resized in the middle moves it)
//   B  roundUp(field_span, cubin_align) == cubin_bytes
//                                     the span + the kernel's own alignment is
//                                     exactly what the driver copies
//   C  cubin_bytes == 17472           the pinned cubin block
//   D  cubin_align == 64              the pinned cubin alignment
//   E  header_bytes >= cubin_bytes    the host struct must cover the block
//   F  0 <= header_bytes - field_span < struct_align
//                                     the difference is tail padding only
//   G  struct_align >= cubin_align    the host alignment satisfies the kernel's
//   H  header_bytes <= 32 KiB         the kernel parameter limit
// A pass on a CUDA-13 header (17536/128) and a CUDA-12 one (17472/64) is the
// whole point; a real layout drift fails A or B regardless of the toolkit.
// ---------------------------------------------------------------------------
constexpr int32_t kAbiFailSpan = 1 << 0;
constexpr int32_t kAbiFailRoundUp = 1 << 1;
constexpr int32_t kAbiFailCubinBytes = 1 << 2;
constexpr int32_t kAbiFailCubinAlign = 1 << 3;
constexpr int32_t kAbiFailHeaderShort = 1 << 4;
constexpr int32_t kAbiFailTailPadding = 1 << 5;
constexpr int32_t kAbiFailStructAlign = 1 << 6;
constexpr int32_t kAbiFailParamLimit = 1 << 7;
constexpr int32_t kAbiFailCubinPair = 1 << 8;
constexpr int32_t kAbiFailOffsets = 1 << 9;
constexpr int32_t kAbiFailManifest = 1 << 10;
constexpr int32_t kAbiFailTactics = 1 << 11;
constexpr int32_t kAbiFailTiles = 1 << 12;
/// Convenience alias: a cubin whose block no longer matches the pinned 17472
/// trips either kAbiFailCubinBytes or kAbiFailRoundUp depending on the value.
constexpr int32_t kAbiFailFromCubin = kAbiFailCubinBytes | kAbiFailRoundUp;

struct AbiVerdict {
  bool ok{false};
  int64_t checks{0};
  int64_t failed{0};
  int32_t mask{0};
  int64_t round_up{0};

  void check(bool pass, int32_t bit) {
    ++checks;
    if (!pass) {
      ++failed;
      mask |= bit;
    }
  }
};

AbiVerdict abi_check(int64_t header_bytes, int64_t field_span, int64_t struct_align,
                     int64_t cubin_bytes, int64_t cubin_align) {
  AbiVerdict v;
  v.round_up = cubin_align > 0 ? ((field_span + cubin_align - 1) / cubin_align) * cubin_align : -1;
  v.check(field_span == DG_TRTLLM_FP4_FIELD_SPAN, kAbiFailSpan);
  v.check(v.round_up == cubin_bytes, kAbiFailRoundUp);
  v.check(cubin_bytes == DG_TRTLLM_FP4_PARAM_BYTES, kAbiFailCubinBytes);
  v.check(cubin_align == DG_TRTLLM_FP4_PARAM_ALIGN, kAbiFailCubinAlign);
  v.check(header_bytes >= cubin_bytes, kAbiFailHeaderShort);
  int64_t const tail = header_bytes - field_span;
  v.check(tail >= 0 && struct_align > 0 && tail < struct_align, kAbiFailTailPadding);
  v.check(struct_align >= cubin_align, kAbiFailStructAlign);
  v.check(header_bytes <= 32 * 1024, kAbiFailParamLimit);
  v.ok = v.failed == 0;
  return v;
}

long file_size(std::string const& path) {
  std::FILE* f = std::fopen(path.c_str(), "rb");
  if (f == nullptr) return -1;
  std::fseek(f, 0, SEEK_END);
  long const n = std::ftell(f);
  std::fclose(f);
  return n;
}

std::string exe_dir() {
  char buf[4096];
  ssize_t const n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
  if (n <= 0) return std::string();
  buf[n] = '\0';
  std::string s(buf);
  size_t const slash = s.rfind('/');
  return slash == std::string::npos ? std::string() : s.substr(0, slash);
}

std::string join(std::string const& a, std::string const& b) {
  if (a.empty()) return b;
  if (a.back() == '/') return a + b;
  return a + "/" + b;
}

std::vector<std::string> cubin_dir_candidates() {
  std::vector<std::string> out;
  if (char const* env = std::getenv("DG_TRTLLM_FP4_CUBIN_DIR")) {
    if (env[0] != '\0') out.push_back(env);
  }
  std::string dir = exe_dir();  // <wt>/models/dsv4/target/<profile>
  for (int i = 0; i < 3 && !dir.empty(); ++i) {
    size_t const slash = dir.rfind('/');
    dir = slash == std::string::npos ? std::string() : dir.substr(0, slash);
  }
  if (!dir.empty()) {
    out.push_back(join(dir, "ig-kernels/vendor/flashinfer/0.6.16.post3/100a/cubins"));
  }
#ifdef DG_TRTLLM_FP4_CUBIN_DIR_BUILD
  out.push_back(DG_TRTLLM_FP4_CUBIN_DIR_BUILD);
#endif
  return out;
}

std::string resolve_cubin_dir() {
  std::vector<std::string> const candidates = cubin_dir_candidates();
  for (auto const& c : candidates) {
    if (file_size(join(join(c, kArtifactPrefix), kGemm1Cubin)) >= 0) return c;
  }
  return candidates.empty() ? std::string() : candidates.front();
}

// ---------------------------------------------------------------------------
// BatchedGemmData for one GEMM of this shape, in one place so the two GEMMs
// cannot drift in the transposed-view convention
// (trtllm_batched_gemm_runner.cu:331-332: M is the weight's output-channel dim,
// N the token dim) or in the 17472-byte parameter block it feeds.
// ---------------------------------------------------------------------------
void fill_data(btg::BatchedGemmData* d, int32_t experts, int32_t tokens, int32_t m, int32_t k,
               int32_t max_ctas) {
  *d = btg::BatchedGemmData{};
  d->mProblemDimensions.mNumBatches = experts;
  d->mProblemDimensions.mNumTokens = tokens;
  d->mProblemDimensions.mBatchM = false;  // transposeMmaOutput
  d->mProblemDimensions.mBatchedN = std::vector<int32_t>{};
  d->mProblemDimensions.mM = m;
  d->mProblemDimensions.mN = tokens;
  d->mProblemDimensions.mK = k;
  d->mProblemDimensions.mValidM = m;
  d->mProblemDimensions.mValidN = tokens;
  d->mProblemDimensions.mValidK = k;
  d->mProblemDimensions.mMaxNumCtasInTokenDim = max_ctas;
}

bool check_device(cudaError_t rc, char const* what) {
  if (rc == cudaSuccess) return true;
  std::fprintf(stderr, "dg_trtllm_fp4: %s failed: %s\n", what, cudaGetErrorString(rc));
  return false;
}

// The engine hands the plan/scalar buffers around as void*; the vendored
// InputBuffers declares them typed, so make the one conversion explicit.
template <typename T>
T* as(void* p) {
  return static_cast<T*>(p);
}

struct State {
  DgTrtllmFp4Shape shape{};
  bool ready{false};
  int32_t max_ctas{0};
  int32_t rows_buf{0};
  int32_t sm_count{0};
  int32_t sf_c_bytes{0};
  int32_t experts{0};
  int32_t hidden{0};
  int32_t inter{0};
  int32_t top_k{0};
  int32_t rows_cap{0};

  btg::BatchedGemmInterface::ModuleCache cache;

  // Activation, intermediates, plan and scalars are shared by every slot: the
  // step graph runs one layer at a time, and the plan tables are per-launch
  // device values. Only the WEIGHTS are per layer.
  void* d_act{nullptr};
  void* d_actsf{nullptr};
  void* d_c1{nullptr};
  void* d_sfc1{nullptr};
  void* d_c2{nullptr};
  void* d_route{nullptr};
  void* d_cta_batch{nullptr};
  void* d_cta_mn{nullptr};
  void* d_nonexit{nullptr};
  void* d_total{nullptr};
  void* d_src_row{nullptr};
  void* d_row_live{nullptr};
  void* d_plan_stat{nullptr};
  // Table instrumentation shadows (see dg_trtllm_fp4_table_dump).
  void* d_dg_src_row{nullptr};
  void* d_csr_counts{nullptr};
  // plan-side shadows: its input table, its output table, and the CSR tables it
  // was handed (see dg_trtllm_fp4_table_self).
  void* d_trace{nullptr};
  void* d_snap_dg{nullptr};
  void* d_snap_ours{nullptr};
  int32_t snap_rows{0};
  void* d_trace_diag{nullptr};
  void* d_self_in{nullptr};
  void* d_self_out{nullptr};
  void* d_ids_shadow{nullptr};
  void* d_bounds_shadow{nullptr};
  int32_t last_slot{0};
  const void* last_counts{nullptr};
  const void* last_route{nullptr};
  const void* last_src_row{nullptr};
  const void* last_ids{nullptr};
  const void* last_bounds{nullptr};
  void* d_clamp{nullptr};
  void* d_alpha{nullptr};
  void* d_beta{nullptr};
  void* d_scale_c{nullptr};
  void* d_gate_acc{nullptr};
  // Measurement only: the f32 accumulator the gate arm finalizes into, so the
  // numeric gate can compare two [rows, hidden] f32 results element by element.
  void* d_accum{nullptr};
};
State g;

/// One layer's weight images and the two tactics they are launched with.
struct Slot {
  bool prepared{false};
  btg::BatchedGemmConfig cfg1{};
  btg::BatchedGemmConfig cfg2{};
  void* d_a1{nullptr};
  void* d_sfa1{nullptr};
  void* d_a2{nullptr};
  void* d_sfa2{nullptr};
};
std::vector<Slot> g_slots;

void free_all() {
  void** bufs[] = {&g.d_act,   &g.d_actsf,   &g.d_c1,      &g.d_sfc1,  &g.d_c2,
                   &g.d_route, &g.d_cta_batch, &g.d_cta_mn, &g.d_nonexit, &g.d_total,
                   &g.d_src_row, &g.d_row_live, &g.d_plan_stat, &g.d_dg_src_row,
                   &g.d_csr_counts, &g.d_trace, &g.d_trace_diag, &g.d_self_in, &g.d_self_out,
                   &g.d_ids_shadow, &g.d_bounds_shadow,
                   &g.d_clamp, &g.d_alpha, &g.d_beta,
                   &g.d_scale_c, &g.d_gate_acc, &g.d_accum};
  for (void** p : bufs) {
    if (*p != nullptr) {
      cudaFree(*p);
      *p = nullptr;
    }
  }
  for (auto& sl : g_slots) {
    for (void** p : {&sl.d_a1, &sl.d_sfa1, &sl.d_a2, &sl.d_sfa2}) {
      if (*p != nullptr) {
        cudaFree(*p);
        *p = nullptr;
      }
    }
    sl.prepared = false;
  }
  g_slots.clear();
  g.cache.clear();
  g.ready = false;
}

bool alloc_zero(void** out, size_t bytes) {
  if (bytes == 0) bytes = 4;
  if (cudaMalloc(out, bytes) != cudaSuccess) return false;
  return cudaMemset(*out, 0, bytes) == cudaSuccess;
}

// ===========================================================================
// CPU-only self-check
// ===========================================================================
int sc_failures = 0;
void sc_check(bool ok, char const* what, std::string const& detail = std::string()) {
  std::printf("  [%s] %s%s%s\n", ok ? " ok " : "FAIL", what, detail.empty() ? "" : " ",
              detail.c_str());
  if (!ok) ++sc_failures;
}

std::string fmt(char const* f, ...) {
  char buf[512];
  va_list ap;
  va_start(ap, f);
  std::vsnprintf(buf, sizeof(buf), f, ap);
  va_end(ap);
  return std::string(buf);
}

// Synthetic role slab with per-(expert,row,block) content, so a swapped row or
// a swapped scale byte is visible.
struct SynthRole {
  std::vector<uint8_t> w;
  std::vector<uint32_t> sf;
  RoleView view;
};

SynthRole make_synth_role(int32_t experts, int32_t rows, int32_t cols, uint32_t salt) {
  SynthRole r;
  int32_t const row_bytes = cols / 2;
  int32_t const sf_k = cols / 32;
  int32_t const packed = div_up(sf_k, 4);
  int32_t const tma_mn = static_cast<int32_t>(align_up(rows, 4));
  r.w.assign(static_cast<size_t>(experts) * rows * row_bytes, 0);
  r.sf.assign(static_cast<size_t>(experts) * tma_mn * packed, 0u);
  for (int32_t e = 0; e < experts; ++e) {
    for (int32_t i = 0; i < rows; ++i) {
      for (int32_t b = 0; b < row_bytes; ++b) {
        r.w[(static_cast<size_t>(e) * rows + i) * row_bytes + b] =
            static_cast<uint8_t>((e * 131 + i * 17 + b * 7 + salt) & 0xFF);
      }
      for (int32_t p = 0; p < packed; ++p) {
        uint32_t word = 0;
        for (int32_t j = 0; j < 4; ++j) {
          int32_t const blk = p * 4 + j;
          uint32_t const byte = blk < sf_k
                                    ? static_cast<uint32_t>((e * 53 + i * 11 + blk * 3 + salt) & 0xFE)
                                    : 0u;
          word |= byte << (8 * j);
        }
        // The arena's real packed form (native_layout::pack_ue8m0_mn_major):
        // word-column major, `tma_mn` rows contiguous inside one word column.
        r.sf[(static_cast<size_t>(e) * packed + p) * tma_mn + i] = word;
      }
    }
  }
  r.view.weight = r.w.data();
  r.view.sf = r.sf.data();
  r.view.rows = rows;
  r.view.cols = cols;
  r.view.packed_sf_k = packed;
  // Contiguous per-role image: one role's bytes per expert, mn-major words.
  r.view.w_expert = static_cast<int64_t>(rows) * row_bytes;
  r.view.w_row = row_bytes;
  r.view.sf_expert = static_cast<int64_t>(tma_mn) * packed;
  r.view.sf_word = tma_mn;
  r.view.sf_row = 1;
  return r;
}

// Synthetic role whose row m is filled with the byte m, in every weight byte and
// in every 32-element scale block. It makes an emitted image's row identity
// readable directly: a physical row whose first weight byte (or whose first
// scale byte) is m carries the role's row m. Rows must fit one byte.
SynthRole make_index_role(int32_t experts, int32_t rows, int32_t cols) {
  SynthRole r;
  int32_t const row_bytes = cols / 2;
  int32_t const sf_k = cols / 32;
  int32_t const packed = div_up(sf_k, 4);
  int32_t const tma_mn = static_cast<int32_t>(align_up(rows, 4));
  r.w.assign(static_cast<size_t>(experts) * rows * row_bytes, 0);
  r.sf.assign(static_cast<size_t>(experts) * tma_mn * packed, 0u);
  for (int32_t e = 0; e < experts; ++e) {
    for (int32_t i = 0; i < rows; ++i) {
      uint8_t const byte = static_cast<uint8_t>(i & 0xFF);
      std::memset(r.w.data() + (static_cast<int64_t>(e) * rows + i) * row_bytes, byte,
                  static_cast<size_t>(row_bytes));
      for (int32_t p = 0; p < packed; ++p) {
        uint32_t word = 0;
        for (int32_t j = 0; j < 4; ++j) {
          int32_t const blk = p * 4 + j;
          uint32_t const sf_byte = blk < sf_k ? static_cast<uint32_t>(byte) : 0u;
          word |= sf_byte << (8 * j);
        }
        r.sf[static_cast<size_t>(e) * packed * tma_mn + static_cast<size_t>(p) * tma_mn + i] = word;
      }
    }
  }
  r.view.weight = r.w.data();
  r.view.sf = r.sf.data();
  r.view.rows = rows;
  r.view.cols = cols;
  r.view.packed_sf_k = packed;
  r.view.w_expert = static_cast<int64_t>(rows) * row_bytes;
  r.view.w_row = row_bytes;
  r.view.sf_expert = static_cast<int64_t>(tma_mn) * packed;
  r.view.sf_word = tma_mn;
  r.view.sf_row = 1;
  return r;
}

// How many role rows of an index-filled GEMM2 image (row i = byte i) violate
// image[shuffle_row(m)] == m. Weight bytes and scale bytes are counted
// separately, so a right weight order with a wrong scale order cannot pass.
struct RowOrderMismatch {
  int64_t weight{0};
  int64_t scale{0};
};
RowOrderMismatch count_row_order_mismatches(std::vector<uint8_t> const& w,
                                            std::vector<uint8_t> const& linear, int32_t experts,
                                            int32_t hidden, int32_t inter) {
  RowOrderMismatch out;
  int64_t const row_bytes = inter / 2;
  int64_t const blocks = inter / 32;
  for (int32_t g = 0; g < experts; ++g) {
    for (int32_t m = 0; m < hidden; ++m) {
      int64_t const dst_row = static_cast<int64_t>(g) * hidden + shuffle_row(m);
      if (w[static_cast<size_t>(dst_row * row_bytes)] != static_cast<uint8_t>(m & 0xFF)) {
        ++out.weight;
      }
      for (int64_t b = 0; b < blocks; ++b) {
        if (linear[static_cast<size_t>(dst_row * blocks + b)] !=
            static_cast<uint8_t>(m & 0xFF)) {
          ++out.scale;
          break;
        }
      }
    }
  }
  return out;
}

}  // namespace

// The vendored loader's only external symbol.
namespace flashinfer::trtllm_cubin_loader {
std::string getCubin(std::string const& kernelName, std::string const& sha256) {
  static std::string const root = resolve_cubin_dir();
  std::string const path = join(root, kernelName);
  std::string bytes;
  if (!read_file(path, &bytes)) {
    std::fprintf(stderr,
                 "dg_trtllm_fp4: CUBIN_MISSING %s (sha256 arg '%s' ignored; the vendored tree "
                 "must carry this artifact)\n",
                 path.c_str(), sha256.c_str());
    return std::string();
  }
  return bytes;
}
}  // namespace flashinfer::trtllm_cubin_loader

// ===========================================================================
// The C ABI
// ===========================================================================
extern "C" int dg_trtllm_fp4_prepare(int32_t slot, const DgTrtllmFp4Shape* shape,
                                     const DgTrtllmFp4Role* gate, const DgTrtllmFp4Role* up,
                                     const DgTrtllmFp4Role* down, DgTrtllmFp4Audit* audit) {
  if (audit != nullptr) std::memset(audit, 0, sizeof(*audit));
  if (shape == nullptr || gate == nullptr || up == nullptr || down == nullptr) {
    return DG_TRTLLM_FP4_ERR_ARG;
  }
  if (slot < 0 || slot >= DG_TRTLLM_FP4_MAX_SLOTS) return DG_TRTLLM_FP4_ERR_ARG;
  if (shape->abi_version != DG_TRTLLM_FP4_ABI_VERSION) return DG_TRTLLM_FP4_ERR_ARG;
  int32_t const E = shape->experts;
  int32_t const H = shape->hidden;
  int32_t const I = shape->inter;
  int32_t const K = shape->top_k;
  // Mutable: a re-prepare adopts the INSTALLED capacity (see the geometry check
  // below), because rows_cap may only move through
  // dg_trtllm_fp4_set_rows_cap.
  int32_t RC = shape->rows_cap;
  if (E <= 0 || E > 1024 || H <= 0 || I <= 0 || K <= 0 || K > E || RC <= 0) {
    return DG_TRTLLM_FP4_ERR_SHAPE;
  }
  // The pinned layouts need 128-row groups on M and a 512-element inner run
  // (K/32 must be a multiple of 16 for the TMA SF view; see
  // p2m3::check_activation_scale).
  if (H % 512 != 0 || I % 128 != 0) return DG_TRTLLM_FP4_ERR_SHAPE;
  if (gate->rows != I || gate->cols != H || up->rows != I || up->cols != H) {
    return DG_TRTLLM_FP4_ERR_SHAPE;
  }
  if (down->rows != H || down->cols != I) return DG_TRTLLM_FP4_ERR_SHAPE;
  for (DgTrtllmFp4Role const* r : {gate, up, down}) {
    if (r->weight == nullptr || r->sf_words == nullptr) return DG_TRTLLM_FP4_ERR_ARG;
    if (r->packed_sf_k != div_up(r->cols / 32, 4)) return DG_TRTLLM_FP4_ERR_SHAPE;
    // A row must not overlap the next one, and no stride may be negative: a
    // negative or too-small stride would silently read another expert's (or
    // another row's) bytes and produce a plausible but wrong GEMM.
    if (r->weight_row_stride < r->cols / 2) return DG_TRTLLM_FP4_ERR_SHAPE;
    if (r->weight_expert_stride < 0 || r->sf_expert_stride < 0 || r->sf_word_stride < 0 ||
        r->sf_row_stride < 0) {
      return DG_TRTLLM_FP4_ERR_SHAPE;
    }
    if (r->sf_word_stride * (r->packed_sf_k - 1) + r->sf_row_stride * (r->rows - 1) <= 0) {
      return DG_TRTLLM_FP4_ERR_SHAPE;
    }
  }

  bool const first = !g.ready;
  if (!first) {
    // One geometry per process: the activation/intermediate/plan buffers are
    // shared by every layer and their geometry is (E, H, I, K). `rows_cap` is
    // NOT part of it any more -- it is a capacity that only
    // dg_trtllm_fp4_set_rows_cap may raise, because a two-phase lane prepares
    // at the decode width and grows once for prefill. A re-prepare must not
    // move it silently: use the installed capacity for the rest of this call.
    if (g.experts != E || g.hidden != H || g.inter != I || g.top_k != K) {
      return DG_TRTLLM_FP4_ERR_SHAPE;
    }
    RC = g.rows_cap;
  }
  if (static_cast<int32_t>(g_slots.size()) < slot + 1) {
    g_slots.resize(static_cast<size_t>(slot) + 1);
  }
  Slot& sl = g_slots[static_cast<size_t>(slot)];
  if (sl.prepared) {
    // Re-preparing a slot replaces its weight images in place.
    for (void** p : {&sl.d_a1, &sl.d_sfa1, &sl.d_a2, &sl.d_sfa2}) {
      if (*p != nullptr) {
        cudaFree(*p);
        *p = nullptr;
      }
    }
    sl.prepared = false;
  }

  if (first) {
    g.shape = *shape;
    g.experts = E;
    g.hidden = H;
    g.inter = I;
    g.top_k = K;
    g.rows_cap = RC;
  }

  // ---- 1. the pinned ABI: EVERY host-side check, no early return ----------
  //
  // Order matters for diagnosability, not for correctness: all of these are
  // pure host work, so they all run and every verdict is recorded in the audit
  // (the previous version returned at the first failure, which is why a lease
  // log showed the permutation/spot counters as 0 and could not say whether
  // they had even run).
  using KP = ::batchedGemm::KernelParams;
  int64_t checks = 0, failed = 0, mask = 0, stage = 0;
  auto chk = [&](bool pass, int32_t bit) {
    ++checks;
    if (!pass) {
      ++failed;
      mask |= bit;
      if (stage == 0) stage = 1;
    }
  };

  int64_t const field_span =
      static_cast<int64_t>(offsetof(KP, ptrDynamicTileCounter) + sizeof(KP::ptrDynamicTileCounter));
  int64_t const header_bytes = static_cast<int64_t>(sizeof(KP));
  int64_t const struct_align = static_cast<int64_t>(alignof(KP));

  // The cubin half of the contract: its OWN declared parameter block, out of
  // its embedded PTX. Independent of the toolkit's CUtensorMap alignment.
  std::string const cubin_root = resolve_cubin_dir();
  std::string const cubin1 = join(join(cubin_root, kArtifactPrefix), kGemm1Cubin);
  std::string const cubin2 = join(join(cubin_root, kArtifactPrefix), kGemm2Cubin);
  CubinAbi const abi1 = read_cubin_abi(cubin1);
  CubinAbi const abi2 = read_cubin_abi(cubin2);
  int64_t const cubin_bytes = abi1.ok ? abi1.param_bytes : 0;
  int64_t const cubin_align = abi1.ok ? abi1.param_align : 0;
  AbiVerdict const av =
      abi_check(header_bytes, field_span, struct_align, cubin_bytes, cubin_align);
  checks += av.checks;
  failed += av.failed;
  mask |= av.mask;
  if (av.failed != 0 && stage == 0) stage = 1;
  // Both cubins must be readable and agree on the block: they are launched with
  // the same host struct, so a disagreement would mean one of them was never
  // meant for this ABI.
  chk(abi1.ok && abi2.ok && abi1.param_bytes == abi2.param_bytes &&
          abi1.param_align == abi2.param_align && !abi1.entry.empty(),
      kAbiFailCubinPair);
  if (abi1.ok && abi2.ok && abi1.param_bytes != abi2.param_bytes && stage == 0) stage = 1;

  // The pinned field offsets. The layer above proves the END of the struct; this
  // proves nothing was inserted, removed or resized in the middle.
  {
    struct Off {
      size_t got;
      size_t want;
    } const pinned[] = {
        {offsetof(KP, tmaA), 0},          {offsetof(KP, tmaB), 128},
        {offsetof(KP, tmaC), 256},        {offsetof(KP, tmaSfA), 384},
        {offsetof(KP, tmaSfB), 512},      {offsetof(KP, ptrA), 768},
        {offsetof(KP, ptrB), 784},        {offsetof(KP, ptrC), 800},
        {offsetof(KP, ptrSfA), 896},      {offsetof(KP, ptrSfB), 904},
        {offsetof(KP, ptrSfC), 944},      {offsetof(KP, ptrRouteMap), 952},
        {offsetof(KP, numTokens), 960},   {offsetof(KP, numBatches), 964},
        {offsetof(KP, ptrNumNonExitingCtas), 968},
        {offsetof(KP, ptrTotalNumPaddedTokens), 976},
        {offsetof(KP, ptrCtaIdxXyToBatchIdx), 984},
        {offsetof(KP, ptrCtaIdxXyToMnLimit), 992},
        {offsetof(KP, ctaIdxXyToBatchIdx), 1008},
        {offsetof(KP, ctaIdxXyToMnLimit), 9200},
        {offsetof(KP, ptrDynamicTileCounter), 17440},
    };
    size_t bad = 0;
    for (auto const& f : pinned) {
      if (f.got != f.want) ++bad;
    }
    chk(bad == 0, kAbiFailOffsets);
    if (bad != 0 && stage == 0) stage = 1;
  }

  auto bmm = btg::BatchedGemmInterface();
  size_t const n_cfgs = bmm.getNumBatchedGemmConfigs();
  chk(n_cfgs == static_cast<size_t>(DG_TRTLLM_FP4_MANIFEST_CONFIGS), kAbiFailManifest);
  if (n_cfgs != static_cast<size_t>(DG_TRTLLM_FP4_MANIFEST_CONFIGS) && stage == 0) stage = 2;

  auto const* cfgs = bmm.getBatchedGemmConfigs();
  auto index_of = [&](char const* fileName) -> int32_t {
    std::string fn(fileName);
    fn.resize(fn.size() - 6);  // drop ".cubin"
    fn[0] = static_cast<char>(std::tolower(static_cast<unsigned char>(fn[0])));
    for (size_t i = 0; i < n_cfgs; ++i) {
      if (cfgs[i].mFunctionName != nullptr && fn == cfgs[i].mFunctionName) {
        return static_cast<int32_t>(i);
      }
    }
    return -1;
  };
  int32_t const idx1 = index_of(kGemm1Cubin);
  int32_t const idx2 = index_of(kGemm2Cubin);
  chk(idx1 == DG_TRTLLM_FP4_CONFIG_GEMM1 && idx2 == DG_TRTLLM_FP4_CONFIG_GEMM2,
      kAbiFailTactics);
  if ((idx1 != DG_TRTLLM_FP4_CONFIG_GEMM1 || idx2 != DG_TRTLLM_FP4_CONFIG_GEMM2) && stage == 0) {
    stage = 3;
  }
  bool tiles_ok = false;
  if (idx1 >= 0 && idx2 >= 0) {
    sl.cfg1 = cfgs[idx1];
    sl.cfg2 = cfgs[idx2];
    tiles_ok = sl.cfg1.mOptions.mTileN == kTileN && sl.cfg2.mOptions.mTileN == kTileN &&
               sl.cfg1.mOptions.mTileM == kTileM && sl.cfg2.mOptions.mTileM == kTileM;
  }
  chk(tiles_ok, kAbiFailTiles);
  if (!tiles_ok && stage == 0) stage = 3;

  if (audit != nullptr) {
    audit->param_bytes = cubin_bytes;
    audit->cubin_param_bytes = cubin_bytes;
    audit->cubin_param_align = cubin_align;
    audit->header_param_bytes = header_bytes;
    audit->field_span_bytes = field_span;
    audit->struct_align_bytes = struct_align;
    audit->checks_run = checks;
    audit->checks_failed = failed;
    audit->fail_mask = mask;
    audit->audit_stage = failed == 0 ? 0 : stage;
    audit->manifest_configs = static_cast<int64_t>(n_cfgs);
    audit->config_gemm1 = idx1;
    audit->config_gemm2 = idx2;
  }
  // Always say both numbers, so a pass is as readable as a failure: the host
  // struct's size is a toolkit fact (17472/64 under CUDA 12, 17536/128 under
  // CUDA 13) and the cubin's block is the ABI.
  if (slot == 0 || failed != 0) {
    std::fprintf(stderr,
                 "dg_trtllm_fp4: ABI_AUDIT_%s header_param_bytes=%lld field_span=%lld "
                 "struct_align=%lld round_up=%lld cubin_param_bytes=%lld cubin_param_align=%lld "
                 "cubin_target='%s' cubin_entry='%s' checks=%lld failed=%lld mask=0x%llx stage=%lld "
                 "manifest=%zu cfg_gemm1=%d cfg_gemm2=%d\n",
                 failed == 0 ? "OK" : "FAIL", static_cast<long long>(header_bytes),
                 static_cast<long long>(field_span), static_cast<long long>(struct_align),
                 static_cast<long long>(av.round_up), static_cast<long long>(cubin_bytes),
                 static_cast<long long>(cubin_align), abi1.target.c_str(), abi1.entry.c_str(),
                 static_cast<long long>(checks), static_cast<long long>(failed),
                 static_cast<unsigned long long>(mask), static_cast<long long>(stage), n_cfgs, idx1,
                 idx2);
  }
  if (failed != 0) {
    return DG_TRTLLM_FP4_ERR_AUDIT;
  }

  if (first) {
    if (!check_device(cudaFree(nullptr), "cudaFree(0)")) return DG_TRTLLM_FP4_ERR_DEVICE;
    int dev = 0;
    if (!check_device(cudaGetDevice(&dev), "cudaGetDevice")) return DG_TRTLLM_FP4_ERR_DEVICE;
    if (!check_device(cudaDeviceGetAttribute(&g.sm_count, cudaDevAttrMultiProcessorCount, dev),
                      "cudaDeviceGetAttribute")) {
      return DG_TRTLLM_FP4_ERR_DEVICE;
    }
    g.max_ctas = max_ctas_for(RC, K, E);
    g.rows_buf = g.max_ctas * kTileN;
    g.sf_c_bytes = sf_c_bytes_for(g.rows_buf, I);
  }
  if (audit != nullptr) {
    audit->plan_max_ctas = g.max_ctas;
    audit->plan_rows_buf = g.rows_buf;
    audit->plan_sf_c_bytes = g.sf_c_bytes;
  }

  // ---- 2. weight preparation (host) --------------------------------------
  auto view = [](DgTrtllmFp4Role const& r) {
    RoleView v;
    v.weight = static_cast<uint8_t const*>(r.weight);
    v.sf = static_cast<uint32_t const*>(r.sf_words);
    v.rows = r.rows;
    v.cols = r.cols;
    v.packed_sf_k = r.packed_sf_k;
    v.w_expert = r.weight_expert_stride;
    v.w_row = r.weight_row_stride;
    v.sf_expert = r.sf_expert_stride;
    v.sf_word = r.sf_word_stride;
    v.sf_row = r.sf_row_stride;
    return v;
  };
  RoleView const gv = view(*gate);
  RoleView const uv = view(*up);
  RoleView const dv = view(*down);
  PermAudit perm;
  auto const stride1 = static_cast<int32_t>((static_cast<int64_t>(E) * 2 * I / 64) < 1
                                                ? 1
                                                : (static_cast<int64_t>(E) * 2 * I / 64));
  auto const stride2 =
      static_cast<int32_t>((static_cast<int64_t>(E) * H / 64) < 1 ? 1
                                                                 : (static_cast<int64_t>(E) * H / 64));

  std::vector<uint8_t> w1, sf1, lin1;
  emit_gemm1(gv, uv, E, I, H, &w1, &sf1, &lin1, &perm);
  audit_gemm1_reference(gv, uv, E, I, H, w1, lin1, stride1, &perm);
  size_t const bytes_a1 = static_cast<size_t>(E) * 2 * I * (H / 2);
  size_t const bytes_sfa1 = static_cast<size_t>(
      p2m3::sf_bytes(p2m3::SfLayout::R128c4, static_cast<int64_t>(E) * 2 * I, H));
  if (w1.size() != bytes_a1 || sf1.size() != bytes_sfa1) {
    return DG_TRTLLM_FP4_ERR_AUDIT;
  }
  uint64_t const fnv_w1 = fnv1a64(w1.data(), w1.size());
  uint64_t const fnv_sf1 = fnv1a64(sf1.data(), sf1.size());
  bool ok = alloc_zero(&sl.d_a1, bytes_a1) && alloc_zero(&sl.d_sfa1, bytes_sfa1);
  if (ok) ok = check_device(cudaMemcpy(sl.d_a1, w1.data(), bytes_a1, cudaMemcpyHostToDevice), "A1");
  if (ok) {
    ok = check_device(cudaMemcpy(sl.d_sfa1, sf1.data(), bytes_sfa1, cudaMemcpyHostToDevice), "SfA1");
  }
  std::vector<uint8_t>().swap(w1);
  std::vector<uint8_t>().swap(sf1);
  std::vector<uint8_t>().swap(lin1);
  if (!ok) {
    for (void** p : {&sl.d_a1, &sl.d_sfa1, &sl.d_a2, &sl.d_sfa2}) {
      if (*p != nullptr) {
        cudaFree(*p);
        *p = nullptr;
      }
    }
    return DG_TRTLLM_FP4_ERR_DEVICE;
  }

  std::vector<uint8_t> w2, sf2, lin2;
  emit_gemm2(dv, E, H, I, &w2, &sf2, &lin2);
  audit_gemm2_reference(dv, E, H, I, w2, lin2, stride2, &perm);
  size_t const bytes_a2 = static_cast<size_t>(E) * H * (I / 2);
  size_t const bytes_sfa2 = static_cast<size_t>(
      p2m3::sf_bytes(p2m3::SfLayout::R128c4, static_cast<int64_t>(E) * H, I));
  if (w2.size() != bytes_a2 || sf2.size() != bytes_sfa2) {
    free_all();
    return DG_TRTLLM_FP4_ERR_AUDIT;
  }
  uint64_t const fnv_w2 = fnv1a64(w2.data(), w2.size());
  uint64_t const fnv_sf2 = fnv1a64(sf2.data(), sf2.size());
  ok = alloc_zero(&sl.d_a2, bytes_a2) && alloc_zero(&sl.d_sfa2, bytes_sfa2);
  if (ok) ok = check_device(cudaMemcpy(sl.d_a2, w2.data(), bytes_a2, cudaMemcpyHostToDevice), "A2");
  if (ok) {
    ok = check_device(cudaMemcpy(sl.d_sfa2, sf2.data(), bytes_sfa2, cudaMemcpyHostToDevice), "SfA2");
  }
  std::vector<uint8_t>().swap(w2);
  std::vector<uint8_t>().swap(sf2);
  std::vector<uint8_t>().swap(lin2);
  if (!ok) {
    for (void** p : {&sl.d_a1, &sl.d_sfa1, &sl.d_a2, &sl.d_sfa2}) {
      if (*p != nullptr) {
        cudaFree(*p);
        *p = nullptr;
      }
    }
    return DG_TRTLLM_FP4_ERR_DEVICE;
  }

  if (audit != nullptr) {
    audit->perm_bijection_errors = perm.bijection_errors;
    audit->perm_reference_misses = perm.reference_misses;
    audit->spot_rows = perm.spot_rows;
    audit->spot_bytes = perm.spot_bytes;
    audit->spot_mismatches = perm.spot_mismatches;
    audit->gemm1_weight_fnv = fnv_w1;
    audit->gemm1_sf_fnv = fnv_sf1;
    audit->gemm2_weight_fnv = fnv_w2;
    audit->gemm2_sf_fnv = fnv_sf2;
    audit->sf_bijection_errors = 0;
  }
  if (perm.bijection_errors != 0 || perm.spot_mismatches != 0) {
    return DG_TRTLLM_FP4_ERR_AUDIT;
  }

  // ---- 3. activation, intermediates, plan, epilogue scalars --------------
  if (first) {
  if (first) {
  // The capacity-sized group's extents come from ONE function (plan_sizes), the
  // same one dg_trtllm_fp4_set_rows_cap reallocates from: a grown plan must be
  // byte-compatible with what prepare allocated, or the plan kernel reads the
  // next expert's bytes instead of faulting.
  PlanSizes const ps =
      plan_sizes(RC, g.hidden, g.inter, K, g.max_ctas, g.rows_buf, g.sf_c_bytes);
  ok = alloc_zero(&g.d_accum, ps.accum) && alloc_zero(&g.d_act, ps.act) &&
       alloc_zero(&g.d_actsf, ps.actsf) &&
       alloc_zero(&g.d_c1, ps.c1) && alloc_zero(&g.d_sfc1, ps.sfc1) &&
       alloc_zero(&g.d_c2, ps.c2);
  if (ok) ok = check_device(cudaMalloc(&g.d_route, ps.route), "route");
  if (ok) ok = check_device(cudaMalloc(&g.d_cta_batch, ps.cta_batch), "cta_batch");
  if (ok) ok = check_device(cudaMalloc(&g.d_cta_mn, ps.cta_mn), "cta_mn");
  if (ok) ok = check_device(cudaMalloc(&g.d_nonexit, sizeof(int32_t)), "nonexit");
  if (ok) ok = check_device(cudaMalloc(&g.d_total, sizeof(int32_t)), "total");
  if (ok) ok = check_device(cudaMalloc(&g.d_src_row, ps.src_row), "src_row");
  if (ok) ok = check_device(cudaMalloc(&g.d_row_live, ps.row_live), "row_live");
  if (ok) ok = check_device(cudaMalloc(&g.d_dg_src_row, ps.dg_src_row), "dg_src_row_shadow");
  if (ok) ok = check_device(cudaMalloc(&g.d_csr_counts, sizeof(int32_t) * E), "csr_counts_shadow");
  if (ok) ok = check_device(cudaMalloc(&g.d_trace, sizeof(float) * 8), "trace");
  if (ok) ok = check_device(cudaMalloc(&g.d_snap_dg, ps.snap_dg), "snap_dg");
  if (ok) ok = check_device(cudaMalloc(&g.d_snap_ours, ps.snap_ours), "snap_ours");
  if (ok) ok = check_device(cudaMalloc(&g.d_trace_diag, sizeof(int32_t) * 16), "trace_diag");
  if (ok) ok = check_device(cudaMalloc(&g.d_self_in, ps.self_in), "self_in");
  if (ok) ok = check_device(cudaMalloc(&g.d_self_out, ps.self_out), "self_out");
  if (ok) ok = check_device(cudaMalloc(&g.d_ids_shadow, ps.ids_shadow), "ids_shadow");
  if (ok) ok = check_device(cudaMalloc(&g.d_bounds_shadow, sizeof(int32_t) * (E + 1)), "bounds_shadow");
  if (ok) ok = check_device(cudaMalloc(&g.d_plan_stat, sizeof(int64_t) * 12), "plan_stat");
  if (ok) ok = check_device(cudaMalloc(&g.d_gate_acc, sizeof(int64_t) * DG_TRTLLM_FP4_PROBE_COUNTERS), "probe");
  if (ok) ok = check_device(cudaMalloc(&g.d_clamp, sizeof(float) * E), "clamp");
  if (ok) ok = check_device(cudaMalloc(&g.d_alpha, sizeof(float) * E), "alpha");
  if (ok) ok = check_device(cudaMalloc(&g.d_beta, sizeof(float) * E), "beta");
  if (ok) ok = check_device(cudaMalloc(&g.d_scale_c, sizeof(float)), "scale_c");
  if (!ok) {
    free_all();
    return DG_TRTLLM_FP4_ERR_DEVICE;
  }
  {
    std::vector<float> clamp(static_cast<size_t>(E), kClampLimit);
    std::vector<float> alpha(static_cast<size_t>(E), kGatedActAlpha);
    std::vector<float> beta(static_cast<size_t>(E), kGatedActBeta);
    float const one = 1.0f;
    ok = check_device(cudaMemcpy(g.d_clamp, clamp.data(), sizeof(float) * E,
                                 cudaMemcpyHostToDevice), "clamp") &&
         check_device(cudaMemcpy(g.d_alpha, alpha.data(), sizeof(float) * E,
                                 cudaMemcpyHostToDevice), "alpha") &&
         check_device(cudaMemcpy(g.d_beta, beta.data(), sizeof(float) * E,
                                 cudaMemcpyHostToDevice), "beta") &&
         check_device(cudaMemcpy(g.d_scale_c, &one, sizeof(float), cudaMemcpyHostToDevice),
                      "scale_c");
    if (!ok) {
      free_all();
      return DG_TRTLLM_FP4_ERR_DEVICE;
    }
  }
  if (cudaMemset(g.d_src_row, 0xFF, sizeof(int32_t) * K * RC) != cudaSuccess ||
      cudaMemset(g.d_row_live, 0, sizeof(int32_t) * RC) != cudaSuccess ||
      cudaMemset(g.d_plan_stat, 0, sizeof(int64_t) * 12) != cudaSuccess ||
      cudaMemset(g.d_gate_acc, 0, sizeof(int64_t) * DG_TRTLLM_FP4_PROBE_COUNTERS) != cudaSuccess) {
    free_all();
    return DG_TRTLLM_FP4_ERR_DEVICE;
  }
  }  // first

  // ---- 4. the vendored cubins, then warm the module cache ----------------
  // The zero-work launch below is what makes `launch` capture-legal: it is the
  // only path that can reach cuModuleLoadData, and it happens here, outside any
  // captured region.
  if (first) {
    std::string const root = resolve_cubin_dir();
    std::string const p1 = join(join(root, kArtifactPrefix), kGemm1Cubin);
    std::string const p2 = join(join(root, kArtifactPrefix), kGemm2Cubin);
    long const s1 = file_size(p1);
    long const s2 = file_size(p2);
    if (s1 != kGemm1CubinBytes || s2 != kGemm2CubinBytes) {
      std::fprintf(stderr,
                   "dg_trtllm_fp4: CUBIN_DIR_UNUSABLE root='%s' gemm1=%ld (pinned %ld) gemm2=%ld "
                   "(pinned %ld); set DG_TRTLLM_FP4_CUBIN_DIR or run from the worktree that "
                   "carries the vendored tree\n",
                   root.c_str(), s1, kGemm1CubinBytes, s2, kGemm2CubinBytes);
      free_all();
      return DG_TRTLLM_FP4_ERR_CUBIN;
    }
  }
  btg::BatchedGemmData d1{};
  fill_data(&d1, E, RC, 2 * I, H, g.max_ctas);
  btg::BatchedGemmData d2{};
  fill_data(&d2, E, RC, H, I, g.max_ctas);
  if (!bmm.isValidConfig(sl.cfg1, d1) || !bmm.isValidConfig(sl.cfg2, d2)) {
    free_all();
    return DG_TRTLLM_FP4_ERR_AUDIT;
  }
  int32_t const zero = 0;
  if (cudaMemcpy(g.d_nonexit, &zero, sizeof(zero), cudaMemcpyHostToDevice) != cudaSuccess ||
      cudaMemcpy(g.d_total, &zero, sizeof(zero), cudaMemcpyHostToDevice) != cudaSuccess) {
    free_all();
    return DG_TRTLLM_FP4_ERR_DEVICE;
  }
  d1.mInputBuffers.mPtrA = sl.d_a1;
  d1.mInputBuffers.mPtrSfA = sl.d_sfa1;
  d1.mInputBuffers.mPtrB = g.d_act;
  d1.mInputBuffers.mPtrSfB = g.d_actsf;
  d1.mOutputBuffers.mPtrC = g.d_c1;
  d1.mOutputBuffers.mPtrSfC = g.d_sfc1;
  d1.mInputBuffers.mPtrRouteMap = as<int32_t const>(g.d_route);
  d1.mInputBuffers.mPtrNumNonExitingCtas = as<int32_t const>(g.d_nonexit);
  d1.mInputBuffers.mPtrTotalNumPaddedTokens = as<int32_t const>(g.d_total);
  d1.mInputBuffers.mPtrCtaIdxXyToBatchIdx = as<int32_t const>(g.d_cta_batch);
  d1.mInputBuffers.mPtrCtaIdxXyToMnLimit = as<int32_t const>(g.d_cta_mn);
  d1.mInputBuffers.mPtrScaleC = as<float const>(g.d_scale_c);
  d1.mInputBuffers.mPtrScaleAct = as<float const>(g.d_alpha);
  d1.mInputBuffers.mPtrScaleGate = as<float const>(g.d_alpha);
  d1.mInputBuffers.mPtrClampLimit = as<float const>(g.d_clamp);
  d1.mInputBuffers.mPtrGatedActAlpha = as<float const>(g.d_alpha);
  d1.mInputBuffers.mPtrGatedActBeta = as<float const>(g.d_beta);
  int32_t const err1 = bmm.run(sl.cfg1, nullptr, d1, nullptr, g.sm_count, /*usePdl=*/false,
                               nullptr, std::ref(g.cache));
  if (err1 != 0) {
    std::fprintf(stderr, "dg_trtllm_fp4: warm GEMM1 refused rc=%d\n", err1);
    free_all();
    return DG_TRTLLM_FP4_ERR_DEVICE;
  }
  d2.mInputBuffers.mPtrA = sl.d_a2;
  d2.mInputBuffers.mPtrSfA = sl.d_sfa2;
  d2.mInputBuffers.mPtrB = g.d_c1;
  d2.mInputBuffers.mPtrSfB = g.d_sfc1;
  d2.mOutputBuffers.mPtrC = g.d_c2;
  d2.mInputBuffers.mPtrNumNonExitingCtas = as<int32_t const>(g.d_nonexit);
  d2.mInputBuffers.mPtrTotalNumPaddedTokens = as<int32_t const>(g.d_total);
  d2.mInputBuffers.mPtrCtaIdxXyToBatchIdx = as<int32_t const>(g.d_cta_batch);
  d2.mInputBuffers.mPtrCtaIdxXyToMnLimit = as<int32_t const>(g.d_cta_mn);
  d2.mInputBuffers.mPtrScaleC = as<float const>(g.d_scale_c);
  int32_t const err2 = bmm.run(sl.cfg2, nullptr, d2, nullptr, g.sm_count, /*usePdl=*/false,
                               nullptr, std::ref(g.cache));
  if (err2 != 0) {
    std::fprintf(stderr, "dg_trtllm_fp4: warm GEMM2 refused rc=%d\n", err2);
    free_all();
    return DG_TRTLLM_FP4_ERR_DEVICE;
  }
  if (!check_device(cudaStreamSynchronize(nullptr), "warm sync")) {
    free_all();
    return DG_TRTLLM_FP4_ERR_DEVICE;
  }
  }  // first
  sl.prepared = true;
  g.ready = true;
  return DG_TRTLLM_FP4_OK;
}

extern "C" int dg_trtllm_fp4_prepare_images(int32_t slot, const DgTrtllmFp4Shape* shape,
                                           const void* w1, const void* sf1, const void* w2,
                                           const void* sf2, DgTrtllmFp4Audit* audit) {
  if (shape == nullptr || w1 == nullptr || sf1 == nullptr || w2 == nullptr || sf2 == nullptr) {
    return DG_TRTLLM_FP4_ERR_ARG;
  }
  if (shape->abi_version != DG_TRTLLM_FP4_ABI_VERSION) return DG_TRTLLM_FP4_ERR_ARG;
  if (slot < 0 || slot >= DG_TRTLLM_FP4_MAX_SLOTS) return DG_TRTLLM_FP4_ERR_ARG;
  // The kernel-side state (descriptors, buffers, tactic) is set up by the shipped
  // prepare; this entry then REPLACES only the two weight images and their scales
  // with the caller's bytes, so the launch path under test is the shipped one.
  // The shipped prepare() rejects null roles (ERR_ARG) before it touches the
  // device: it needs the arena's gate|up and down ROWS to run its emit + audit.
  // Building those rows from an already-emitted image is a host-side inverse
  // permutation (see p2-m4-lib-parity.cu's header note), not something this entry
  // can fake, so it says so instead of returning an opaque 1.
  std::printf("ds: PREPARE_IMAGES_REFUSED reason=images_entry_needs_role_rows "
              "(pass the arena role views to dg_trtllm_fp4_prepare; use "
              "dg_trtllm_fp4_dump_arena to obtain them)\n");
  std::fflush(stdout);
  return DG_TRTLLM_FP4_ERR_ARG;
  Slot& sl = g_slots[static_cast<size_t>(slot)];
  int64_t const E = shape->experts, I = shape->inter, H = shape->hidden;
  size_t const w1_bytes = static_cast<size_t>(E) * 2 * I * (H / 2);
  size_t const sf1_bytes = static_cast<size_t>(p2m3::sf_bytes(p2m3::SfLayout::R128c4, E * 2 * I, H));
  size_t const w2_bytes = static_cast<size_t>(E) * H * (I / 2);
  size_t const sf2_bytes = static_cast<size_t>(p2m3::sf_bytes(p2m3::SfLayout::R128c4, E * H, I));
  if (cudaMemcpy(sl.d_a1, w1, w1_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
    return DG_TRTLLM_FP4_ERR_DEVICE;
  }
  if (cudaMemcpy(sl.d_sfa1, sf1, sf1_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
    return DG_TRTLLM_FP4_ERR_DEVICE;
  }
  if (cudaMemcpy(sl.d_a2, w2, w2_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
    return DG_TRTLLM_FP4_ERR_DEVICE;
  }
  if (cudaMemcpy(sl.d_sfa2, sf2, sf2_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
    return DG_TRTLLM_FP4_ERR_DEVICE;
  }
  std::printf("ds: PREPARE_IMAGES slot=%d experts=%lld hidden=%lld inter=%lld bytes[w1=%zu sf1=%zu "
              "w2=%zu sf2=%zu] (images taken verbatim; the emit step is bypassed)\n",
              slot, static_cast<long long>(E), static_cast<long long>(H),
              static_cast<long long>(I), w1_bytes, sf1_bytes, w2_bytes, sf2_bytes);
  std::fflush(stdout);
  return DG_TRTLLM_FP4_OK;
}

extern "C" int dg_trtllm_fp4_launch(int32_t slot, const void* act_f32, const void* csr_bounds,
                                    const void* csr_ids, const void* csr_counts,
                                    const void* dg_src_row, uint32_t rows, uint32_t t_cap,
                                    void* stream) {
  if (!g.ready) return DG_TRTLLM_FP4_ERR_STATE;
  if (slot < 0 || slot >= static_cast<int32_t>(g_slots.size()) ||
      !g_slots[static_cast<size_t>(slot)].prepared) {
    return DG_TRTLLM_FP4_ERR_STATE;
  }
  Slot const& sl = g_slots[static_cast<size_t>(slot)];
  if (act_f32 == nullptr || csr_bounds == nullptr || csr_ids == nullptr || csr_counts == nullptr ||
      dg_src_row == nullptr) {
    return DG_TRTLLM_FP4_ERR_ARG;
  }
  int32_t const r = static_cast<int32_t>(rows);
  int32_t const tc = static_cast<int32_t>(t_cap);
  if (r <= 0 || r > g.rows_cap) return DG_TRTLLM_FP4_ERR_STATE;
  // The plan decodes the DG-encoded source row (`expert * t_cap + i`), so the
  // stride must be the one the table was BUILT with, and it must cover the rows
  // this launch maps: rows <= t_cap <= rows_cap. Decode passes the masked
  // capacity T; prefill (IG_EXPERT_TRTLLM_PREFILL=1) passes the prepare
  // capacity, because a receive wider than one alignment step has no masked
  // chain to inherit a table from. A wrong stride is not a slow path, it is
  // rows written into the wrong expert block, so it is refused here.
  if (tc <= 0 || tc > g.rows_cap || r > tc) return DG_TRTLLM_FP4_ERR_ARG;
  // grid.y is a host-static bound on the token-dim CTA count, so it must be
  // computed from THIS launch's receive rows (a captured step replays one host
  // shape, so the value is stable across replays). Using the prepare-time bound
  // instead would launch the capacity's CTAs and let the surplus early-exit --
  // correct, but it costs ~50 empty CTAs per M-tile, which is exactly the
  // padding the tight plan exists to avoid.
  int32_t const mc = max_ctas_for(r, g.top_k, g.experts);
  if (mc <= 0 || mc > g.max_ctas) return DG_TRTLLM_FP4_ERR_STATE;

  // ---- 1. activation: f32 receive rows -> E4M3 + linear [T, K/32] E8M0 ----
  // The linear layout is load-bearing: the routed MxE4m3 contract wants linear
  // [T, K/32] scales and the engine's packed-word buffer has the same numel
  // (so the launcher's vec_size heuristic accepts it) but the wrong bytes. The
  // CPU self-check runs p2m3::check_activation_scale on both.
  if (dg_trtllm_fp4_dev_quant(act_f32, g.d_act, g.d_actsf, r, g.hidden, stream) != 0) {
    return DG_TRTLLM_FP4_ERR_DEVICE;
  }

  // Remember this call's inputs, so the table instrumentation can shadow them
  // (host stores only: no device call, capture-legal).
  g.last_slot = slot;
  g.last_src_row = dg_src_row;
  g.last_counts = csr_counts;
  g.last_route = g.d_route;
  g.last_ids = csr_ids;
  g.last_bounds = csr_bounds;

  // ---- 2. the tight padded plan, on the device ---------------------------
  // `tc` (not g.rows_cap) is the DG table's stride: the decode arm's table is
  // built at the masked capacity T, the prefill arm's at the prepare capacity.
  if (dg_trtllm_fp4_dev_plan(csr_bounds, csr_ids, csr_counts, dg_src_row, g.experts, tc,
                             mc, r, g.top_k, kTileN, g.d_route, g.d_cta_batch, g.d_cta_mn,
                             g.d_nonexit, g.d_total, g.d_src_row, g.d_row_live, g.d_plan_stat,
                             stream) != 0) {
    return DG_TRTLLM_FP4_ERR_DEVICE;
  }

  // ---- 3. GEMM1 (gate|up, swiGlu) then GEMM2 (down) ----------------------
  auto bmm = btg::BatchedGemmInterface();
  btg::BatchedGemmData d1{};
  fill_data(&d1, g.experts, r, 2 * g.inter, g.hidden, mc);
  d1.mInputBuffers.mPtrA = sl.d_a1;
  d1.mInputBuffers.mPtrSfA = sl.d_sfa1;
  d1.mInputBuffers.mPtrB = g.d_act;
  d1.mInputBuffers.mPtrSfB = g.d_actsf;
  d1.mOutputBuffers.mPtrC = g.d_c1;
  d1.mOutputBuffers.mPtrSfC = g.d_sfc1;
  d1.mInputBuffers.mPtrRouteMap = as<int32_t const>(g.d_route);
  d1.mInputBuffers.mPtrNumNonExitingCtas = as<int32_t const>(g.d_nonexit);
  d1.mInputBuffers.mPtrTotalNumPaddedTokens = as<int32_t const>(g.d_total);
  d1.mInputBuffers.mPtrCtaIdxXyToBatchIdx = as<int32_t const>(g.d_cta_batch);
  d1.mInputBuffers.mPtrCtaIdxXyToMnLimit = as<int32_t const>(g.d_cta_mn);
  d1.mInputBuffers.mPtrScaleC = as<float const>(g.d_scale_c);
  d1.mInputBuffers.mPtrScaleAct = as<float const>(g.d_alpha);
  d1.mInputBuffers.mPtrScaleGate = as<float const>(g.d_alpha);
  d1.mInputBuffers.mPtrClampLimit = as<float const>(g.d_clamp);
  d1.mInputBuffers.mPtrGatedActAlpha = as<float const>(g.d_alpha);
  d1.mInputBuffers.mPtrGatedActBeta = as<float const>(g.d_beta);
  if (bmm.run(sl.cfg1, nullptr, d1, stream, g.sm_count, /*usePdl=*/false, nullptr,
              std::ref(g.cache)) != 0) {
    return DG_TRTLLM_FP4_ERR_DEVICE;
  }

  btg::BatchedGemmData d2{};
  fill_data(&d2, g.experts, r, g.hidden, g.inter, mc);
  d2.mInputBuffers.mPtrA = sl.d_a2;
  d2.mInputBuffers.mPtrSfA = sl.d_sfa2;
  d2.mInputBuffers.mPtrB = g.d_c1;      // GEMM1's C IS GEMM2's B
  d2.mInputBuffers.mPtrSfB = g.d_sfc1;  // ... and its R8c4 SfC IS GEMM2's SfB
  d2.mOutputBuffers.mPtrC = g.d_c2;
  d2.mInputBuffers.mPtrNumNonExitingCtas = as<int32_t const>(g.d_nonexit);
  d2.mInputBuffers.mPtrTotalNumPaddedTokens = as<int32_t const>(g.d_total);
  d2.mInputBuffers.mPtrCtaIdxXyToBatchIdx = as<int32_t const>(g.d_cta_batch);
  d2.mInputBuffers.mPtrCtaIdxXyToMnLimit = as<int32_t const>(g.d_cta_mn);
  d2.mInputBuffers.mPtrScaleC = as<float const>(g.d_scale_c);
  if (bmm.run(sl.cfg2, nullptr, d2, stream, g.sm_count, /*usePdl=*/false, nullptr,
              std::ref(g.cache)) != 0) {
    return DG_TRTLLM_FP4_ERR_DEVICE;
  }
  return DG_TRTLLM_FP4_OK;
}

extern "C" const void* dg_trtllm_fp4_output(void) { return g.d_c2; }
extern "C" const void* dg_trtllm_fp4_src_row(void) { return g.d_src_row; }
extern "C" const void* dg_trtllm_fp4_accum(void) { return g.d_accum; }
extern "C" uint32_t dg_trtllm_fp4_rows_buf(void) { return static_cast<uint32_t>(g.rows_buf); }
extern "C" uint32_t dg_trtllm_fp4_max_ctas(void) { return static_cast<uint32_t>(g.max_ctas); }
extern "C" uint32_t dg_trtllm_fp4_tile_n(void) { return static_cast<uint32_t>(kTileN); }
extern "C" int32_t dg_trtllm_fp4_rows_cap(void) { return g.rows_cap; }
extern "C" int dg_trtllm_fp4_ready(void) { return g.ready ? 1 : 0; }
extern "C" int dg_trtllm_fp4_slots(void) {
  int n = 0;
  for (auto const& sl : g_slots) {
    if (sl.prepared) ++n;
  }
  return n;
}
extern "C" void dg_trtllm_fp4_release(void) { free_all(); }

extern "C" int dg_trtllm_fp4_set_rows_cap(int32_t rows_cap) {
  if (!g.ready) return DG_TRTLLM_FP4_ERR_STATE;
  if (rows_cap <= 0) return DG_TRTLLM_FP4_ERR_ARG;
  // Idempotent, and monotone: the capacity is a high-water mark. A shrink would
  // have to move pointers a captured decode graph may already hold, and no
  // phase needs it (the prefill width is the wider one), so it is refused.
  if (rows_cap == g.rows_cap) return DG_TRTLLM_FP4_OK;
  if (rows_cap < g.rows_cap) return DG_TRTLLM_FP4_ERR_ARG;

  int32_t const max_ctas = max_ctas_for(rows_cap, g.top_k, g.experts);
  int32_t const rows_buf = max_ctas * kTileN;
  int32_t const sf_c_bytes = sf_c_bytes_for(rows_buf, g.inter);
  if (max_ctas <= 0 || max_ctas > kLauncherMaxCtas || sf_c_bytes <= 0) {
    // A plan past the launcher's token-dim bound does not fail at launch: it
    // silently clips the TMA tail. Refuse the capacity instead.
    return DG_TRTLLM_FP4_ERR_ARG;
  }
  PlanSizes const ps =
      plan_sizes(rows_cap, g.hidden, g.inter, g.top_k, max_ctas, rows_buf, sf_c_bytes);

  // No launch may be in flight: the frees below would pull memory out from under
  // it. The caller is a phase seam outside every capture (the engine asserts
  // ep_capture_guard::armed() == false before calling), so one device
  // synchronise here is the cheap belt-and-braces, once per process.
  if (!check_device(cudaDeviceSynchronize(), "set_rows_cap sync")) {
    return DG_TRTLLM_FP4_ERR_DEVICE;
  }
  // Free the old group FIRST, so the peak is one plan group and not two: the
  // grow from the decode group to the prefill group is ~103 MB/rank and must
  // not double while both sets exist.
  void** const group[] = {&g.d_accum,     &g.d_act,      &g.d_actsf,   &g.d_c1,
                          &g.d_sfc1,      &g.d_c2,       &g.d_route,   &g.d_cta_batch,
                          &g.d_cta_mn,    &g.d_src_row,  &g.d_row_live, &g.d_dg_src_row,
                          &g.d_snap_dg,   &g.d_snap_ours, &g.d_self_in, &g.d_self_out,
                          &g.d_ids_shadow};
  for (void** p : group) {
    if (*p != nullptr) {
      cudaFree(*p);
      *p = nullptr;
    }
  }
  // Same allocation sequence and the same zeroing rule as prepare's first pass
  // (zero the six buffers a stale read could turn into a fake result; leave the
  // plan/table buffers to the kernels that write them).
  bool ok = alloc_zero(&g.d_accum, ps.accum) && alloc_zero(&g.d_act, ps.act) &&
            alloc_zero(&g.d_actsf, ps.actsf) && alloc_zero(&g.d_c1, ps.c1) &&
            alloc_zero(&g.d_sfc1, ps.sfc1) && alloc_zero(&g.d_c2, ps.c2);
  if (ok) ok = check_device(cudaMalloc(&g.d_route, ps.route), "route");
  if (ok) ok = check_device(cudaMalloc(&g.d_cta_batch, ps.cta_batch), "cta_batch");
  if (ok) ok = check_device(cudaMalloc(&g.d_cta_mn, ps.cta_mn), "cta_mn");
  if (ok) ok = check_device(cudaMalloc(&g.d_src_row, ps.src_row), "src_row");
  if (ok) ok = check_device(cudaMalloc(&g.d_row_live, ps.row_live), "row_live");
  if (ok) ok = check_device(cudaMalloc(&g.d_dg_src_row, ps.dg_src_row), "dg_src_row_shadow");
  if (ok) ok = check_device(cudaMalloc(&g.d_snap_dg, ps.snap_dg), "snap_dg");
  if (ok) ok = check_device(cudaMalloc(&g.d_snap_ours, ps.snap_ours), "snap_ours");
  if (ok) ok = check_device(cudaMalloc(&g.d_self_in, ps.self_in), "self_in");
  if (ok) ok = check_device(cudaMalloc(&g.d_self_out, ps.self_out), "self_out");
  if (ok) ok = check_device(cudaMalloc(&g.d_ids_shadow, ps.ids_shadow), "ids_shadow");
  if (!ok) {
    // Fail loud and unusable rather than launch into a half-freed plan: every
    // later entry sees !g.ready and returns ERR_STATE.
    free_all();
    return DG_TRTLLM_FP4_ERR_DEVICE;
  }
  // Prepare's post-state for the two device-initialised members of the group.
  // The counters (plan_stat, gate_acc) are deliberately NOT reset: they belong
  // to the steps of the phase that just ended.
  if (cudaMemset(g.d_src_row, 0xFF, ps.src_row) != cudaSuccess ||
      cudaMemset(g.d_row_live, 0, ps.row_live) != cudaSuccess) {
    free_all();
    return DG_TRTLLM_FP4_ERR_DEVICE;
  }
  g.rows_cap = rows_cap;
  g.max_ctas = max_ctas;
  g.rows_buf = rows_buf;
  g.sf_c_bytes = sf_c_bytes;
  // The table instrumentation caches the plan's route pointer; it just moved.
  if (g.last_route != nullptr) g.last_route = g.d_route;
  return DG_TRTLLM_FP4_OK;
}

extern "C" int dg_trtllm_fp4_probe(const void* ref, uint32_t rows, float tol_abs, float tol_rel,
                                   int reset, void* stream) {
  if (!g.ready) return DG_TRTLLM_FP4_ERR_STATE;
  if (rows == 0 || rows > static_cast<uint32_t>(g.rows_cap)) return DG_TRTLLM_FP4_ERR_ARG;
  DgTrtllmFp4ProbeArgs a{};
  a.act_e4m3 = g.d_act;
  a.act_sf = g.d_actsf;
  a.c1_e4m3 = g.d_c1;
  a.c2_bf16 = g.d_c2;
  // The accumulator only carries this layer's result in the gate arm (the plain
  // arm finalizes straight into the engine's `moe_out`, which the library does
  // not own); reduce it there and skip it otherwise so a stale buffer can never
  // read as a broken result.
  a.accum_f32 = ref != nullptr ? g.d_accum : nullptr;
  a.ref_f32 = ref;
  a.row_live = g.d_row_live;
  a.rows = static_cast<int32_t>(rows);
  a.hidden = g.hidden;
  a.inter = g.inter;
  // Bound the c1/c2 scan by the rows THIS launch's plan wrote (mc * tile_n), not
  // by the installed capacity: with SELFCHECK on (the default) the capacity
  // version made every probed layer read the whole plan group, which after a
  // prefill-width capacity is ~55 MB per layer / ~2.37 GB per step per rank for
  // bytes no kernel touched. The kernel-side loops are rows_buf * inter and
  // rows_buf * hidden, so this is the only place the bound is decided.
  a.rows_buf = probe_rows_buf_for(g.rows_buf, static_cast<int32_t>(rows), g.top_k, g.experts);
  a.reset = reset != 0 ? 1 : 0;
  a.tol_abs = tol_abs;
  a.tol_rel = tol_rel;
  int const rc = dg_trtllm_fp4_dev_probe(&a, g.d_gate_acc, stream);
  return rc == 0 ? DG_TRTLLM_FP4_OK : DG_TRTLLM_FP4_ERR_DEVICE;
}

extern "C" int dg_trtllm_fp4_row_live_fill(uint32_t rows, void* stream) {
  if (!g.ready || rows == 0 || rows > static_cast<uint32_t>(g.rows_cap)) return DG_TRTLLM_FP4_ERR_ARG;
  // Only zero/nonzero matters to the probe's row filter, so a byte fill is
  // enough; the next plan writes the real per-row mask anyway.
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  return cudaMemsetAsync(g.d_row_live, 1, sizeof(int32_t) * static_cast<size_t>(rows), s) ==
                 cudaSuccess
             ? DG_TRTLLM_FP4_OK
             : DG_TRTLLM_FP4_ERR_DEVICE;
}

extern "C" int dg_trtllm_fp4_probe_read(int64_t* out, int32_t n) {
  if (out == nullptr || n <= 0 || n > DG_TRTLLM_FP4_PROBE_COUNTERS) return DG_TRTLLM_FP4_ERR_ARG;
  if (g.d_gate_acc == nullptr) return DG_TRTLLM_FP4_ERR_STATE;
  return dg_trtllm_fp4_dev_probe_read(g.d_gate_acc, out, n) == 0 ? DG_TRTLLM_FP4_OK
                                                               : DG_TRTLLM_FP4_ERR_DEVICE;
}

extern "C" int dg_trtllm_fp4_table_dump(const void* dg_src_row, const void* csr_counts,
                                        uint32_t experts, uint32_t rows, void* stream) {
  if (!g.ready) return DG_TRTLLM_FP4_ERR_STATE;
  if (dg_src_row == nullptr && csr_counts == nullptr) return DG_TRTLLM_FP4_ERR_ARG;
  if (experts != static_cast<uint32_t>(g.experts) || rows == 0 || rows > static_cast<uint32_t>(g.rows_cap)) {
    return DG_TRTLLM_FP4_ERR_ARG;
  }
  // Either pointer may be null: the caller shadows the DG table BEFORE its own
  // CSR build (the table is what the previous layer's DG arm left there) and the
  // CSR counts AFTER it (they are the union over all k slots, which the DG
  // chain's per-chain counts row is not).
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  if (dg_src_row != nullptr && cudaMemcpyAsync(g.d_dg_src_row, dg_src_row,
                                               sizeof(int32_t) * g.top_k * rows,
                                               cudaMemcpyDeviceToDevice, s) != cudaSuccess) {
    return DG_TRTLLM_FP4_ERR_DEVICE;
  }
  if (csr_counts != nullptr && cudaMemcpyAsync(g.d_csr_counts, csr_counts,
                                               sizeof(int32_t) * experts,
                                               cudaMemcpyDeviceToDevice, s) != cudaSuccess) {
    return DG_TRTLLM_FP4_ERR_DEVICE;
  }
  return DG_TRTLLM_FP4_OK;
}

// COVER: which rows did each finalize write? A row is "written" when any element
// is non-zero. Both sides start from a zeroed [rows, dim] buffer, so this is the
// support of each result, and a difference here is a coverage bug, not a numeric
// one. Host scan of two f32 buffers, epilogue only.
// SNAP: copy BOTH sides of one layer at the only moment they are both final --
// the DG chain's result left in `moe_out` by layer L-1, and our accumulator from
// layer L-1 -- with two D2D copies (graph nodes), then compare them at the
// epilogue. This is the method the epilogue-time gate could not use, because by
// then the DG buffer had been cleared by the next layer.
// DUMP OPERANDS (`IG_EXPERT_TRTLLM_DUMP_OPERANDS=<dir>`, epilogue only): write one
// layer's REAL operands in the layout the parity driver reads, so the same
// comparison that was bit-exact against flashinfer can be run on engine bytes with
// no engine running.
static bool dump_bin(std::string const& dir, char const* name, void const* host, size_t bytes,
                     std::string* err) {
  std::string const path = dir + "/" + name;
  std::FILE* f = std::fopen(path.c_str(), "wb");
  if (f == nullptr) {
    *err = "cannot open " + path;
    return false;
  }
  size_t const wrote = std::fwrite(host, 1, bytes, f);
  std::fclose(f);
  if (wrote != bytes) {
    *err = "short write " + path;
    return false;
  }
  return true;
}

// Dump the ARENA role rows the engine hands to `prepare` (strided views), as dense
// host arrays: `prepare` emits the kernel image FROM these, so a parity container
// built from them reproduces the engine's image exactly (no double permutation).
extern "C" int dg_trtllm_fp4_dump_arena(const DgTrtllmFp4Role* gate, const DgTrtllmFp4Role* up,
                                        const DgTrtllmFp4Role* down, uint32_t experts,
                                        const char* dir) {
  if (gate == nullptr || up == nullptr || down == nullptr || dir == nullptr || experts == 0) {
    return DG_TRTLLM_FP4_ERR_ARG;
  }
  std::string const d(dir);
  std::string err;
  auto materialise = [&](DgTrtllmFp4Role const& r, std::vector<uint8_t>* w, std::vector<uint8_t>* sf,
                         int32_t* rows_out, int32_t* words_out) {
    int64_t const row_bytes = r.cols / 2;                    /* packed FP4: 2 per byte */
    int64_t const words = (r.cols / 32 + 3) / 4;             /* packed E8M0 words per row */
    w->assign(static_cast<size_t>(experts) * r.rows * row_bytes, 0);
    sf->assign(static_cast<size_t>(experts) * r.rows * words, 0);
    for (uint32_t e = 0; e < experts; ++e) {
      for (int32_t m = 0; m < r.rows; ++m) {
        uint8_t const* src_w = static_cast<uint8_t const*>(r.weight) +
                               static_cast<int64_t>(e) * r.weight_expert_stride +
                               static_cast<int64_t>(m) * r.weight_row_stride;
        std::memcpy(w->data() + (static_cast<size_t>(e) * r.rows + m) * row_bytes, src_w,
                    static_cast<size_t>(row_bytes));
        for (int64_t j = 0; j < words; ++j) {
          uint8_t const* src_sf = static_cast<uint8_t const*>(r.sf_words) +
                                  static_cast<int64_t>(e) * r.sf_expert_stride +
                                  static_cast<int64_t>(m) * r.sf_row_stride * 4 +
                                  j * r.sf_word_stride * 4;
          (*sf)[(static_cast<size_t>(e) * r.rows + m) * words + j] = src_sf[0];
        }
      }
    }
    *rows_out = r.rows;
    *words_out = static_cast<int32_t>(words);
  };
  std::vector<uint8_t> gw, gsf, uw, usf, dw, dsf;
  int32_t g_rows = 0, g_words = 0, d_rows = 0, d_words = 0;
  materialise(*gate, &gw, &gsf, &g_rows, &g_words);
  materialise(*up, &uw, &usf, &g_rows, &g_words);
  materialise(*down, &dw, &dsf, &d_rows, &d_words);
  bool const ok = dump_bin(d, "gemm1_arena_weights.bin", gw.data(), gw.size(), &err) &&
                  dump_bin(d, "gemm1_arena_scale.bin", gsf.data(), gsf.size(), &err) &&
                  dump_bin(d, "gemm1_arena_up_weights.bin", uw.data(), uw.size(), &err) &&
                  dump_bin(d, "gemm1_arena_up_scale.bin", usf.data(), usf.size(), &err) &&
                  dump_bin(d, "gemm2_arena_weights.bin", dw.data(), dw.size(), &err) &&
                  dump_bin(d, "gemm2_arena_scale.bin", dsf.data(), dsf.size(), &err);
  std::printf("ds: ARENA_DUMP dir=%s experts=%u gate_rows=%d rows_words=%d down_rows=%d "
              "down_words=%d bytes=[g=%zu gsf=%zu u=%zu usf=%zu d=%zu dsf=%zu] ok=%d\n",
              dir, experts, g_rows, g_words, d_rows, d_words, gw.size(), gsf.size(), uw.size(),
              usf.size(), dw.size(), dsf.size(), ok ? 1 : 0);
  std::fflush(stdout);
  return ok ? DG_TRTLLM_FP4_OK : DG_TRTLLM_FP4_ERR_DEVICE;
}

extern "C" int dg_trtllm_fp4_dump_operands(const char* dir, uint32_t rows, void* /*stream*/) {
  if (!g.ready || dir == nullptr || rows == 0 || rows > static_cast<uint32_t>(g.rows_cap)) {
    return DG_TRTLLM_FP4_ERR_ARG;
  }
  std::string const d(dir);
  std::string err;
  int32_t const E = g.experts, H = g.hidden, I = g.inter;
  int64_t const m1 = 2 * static_cast<int64_t>(I), m2 = H;
  int32_t const nb1 = H / 32;
  auto fetch = [&](void const* dev, size_t bytes, std::vector<uint8_t>* out) {
    out->assign(bytes, 0);
    return cudaMemcpy(out->data(), dev, bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
  };
  std::vector<uint8_t> act, asf, w1, sfa1, w2, sfa2;
  std::vector<int32_t> route, ctab, ctamn, ids;
  if (!fetch(g.d_act, static_cast<size_t>(rows) * H, &act) ||
      !fetch(g.d_actsf, static_cast<size_t>(rows) * nb1, &asf) ||
      !fetch(g_slots[g.last_slot].d_a1, static_cast<size_t>(E) * m1 * (H / 2), &w1) ||
      !fetch(g_slots[g.last_slot].d_sfa1,
             static_cast<size_t>(p2m3::sf_bytes(p2m3::SfLayout::R128c4, E * m1, H)), &sfa1) ||
      !fetch(g_slots[g.last_slot].d_a2, static_cast<size_t>(E) * m2 * (I / 2), &w2) ||
      !fetch(g_slots[g.last_slot].d_sfa2,
             static_cast<size_t>(p2m3::sf_bytes(p2m3::SfLayout::R128c4, E * m2, I)), &sfa2)) {
    std::printf("ds: OPERAND_DUMP_FAIL dir=%s err=device-to-host copy of the weight/activation "
                "tensors failed\n", dir);
    std::fflush(stdout);
    return DG_TRTLLM_FP4_ERR_DEVICE;
  }
  route.assign(static_cast<size_t>(g.max_ctas) * kTileN, 0);
  ctab.assign(g.max_ctas, 0);
  ctamn.assign(g.max_ctas, 0);
  if (g.last_ids != nullptr) {
    std::vector<int32_t> slot_major(static_cast<size_t>(g.top_k) * rows, 0);
    if (cudaMemcpy(slot_major.data(), g.last_ids, sizeof(int32_t) * slot_major.size(),
                   cudaMemcpyDeviceToHost) != cudaSuccess) {
      return DG_TRTLLM_FP4_ERR_DEVICE;
    }
    ids.assign(static_cast<size_t>(rows) * g.top_k, 0);
    for (int32_t s2 = 0; s2 < g.top_k; ++s2) {
      for (uint32_t r = 0; r < rows; ++r) {
        ids[static_cast<size_t>(r) * g.top_k + s2] = slot_major[static_cast<size_t>(s2) * rows + r];
      }
    }
  }
  if (cudaMemcpy(route.data(), g.d_route, sizeof(int32_t) * route.size(), cudaMemcpyDeviceToHost) !=
          cudaSuccess ||
      cudaMemcpy(ctab.data(), g.d_cta_batch, sizeof(int32_t) * ctab.size(),
                 cudaMemcpyDeviceToHost) != cudaSuccess ||
      cudaMemcpy(ctamn.data(), g.d_cta_mn, sizeof(int32_t) * ctamn.size(),
                 cudaMemcpyDeviceToHost) != cudaSuccess) {
    return DG_TRTLLM_FP4_ERR_DEVICE;
  }
  // gemm1_weights_scale_linear: expert 0's LOGICAL [m1, nb1] scale matrix, rebuilt
  // from the physical R128c4 bytes.
  std::vector<uint8_t> sfa1_linear(static_cast<size_t>(m1) * nb1, 0);
  for (int64_t i = 0; i < m1; ++i) {
    for (int32_t j = 0; j < nb1; ++j) {
      int64_t const off = p2m3::sf_offset(p2m3::SfLayout::R128c4, i, j, E * m1, H, p2m3::kSfBlock);
      sfa1_linear[static_cast<size_t>(i) * nb1 + j] = sfa1[static_cast<size_t>(off)];
    }
  }
  std::vector<float> topk_w(static_cast<size_t>(rows) * g.top_k, 0.0f); // not held by the library
  bool ok = dump_bin(d, "hidden_states.bin", act.data(), act.size(), &err) &&
            dump_bin(d, "hidden_states_scale.bin", asf.data(), asf.size(), &err) &&
            dump_bin(d, "gemm1_weights.bin", w1.data(), w1.size(), &err) &&
            dump_bin(d, "gemm1_weights_scale.bin", sfa1.data(), sfa1.size(), &err) &&
            dump_bin(d, "gemm1_weights_scale_linear.bin", sfa1_linear.data(), sfa1_linear.size(), &err) &&
            dump_bin(d, "gemm2_weights.bin", w2.data(), w2.size(), &err) &&
            dump_bin(d, "gemm2_weights_scale.bin", sfa2.data(), sfa2.size(), &err) &&
            dump_bin(d, "route_map.bin", route.data(), route.size() * 4, &err) &&
            dump_bin(d, "cta_batch.bin", ctab.data(), ctab.size() * 4, &err) &&
            dump_bin(d, "cta_mn_limit.bin", ctamn.data(), ctamn.size() * 4, &err) &&
            dump_bin(d, "topk_ids.bin", ids.data(), ids.size() * 4, &err) &&
            dump_bin(d, "topk_weights.bin", topk_w.data(), topk_w.size() * 4, &err);
  std::FILE* m = std::fopen((d + "/meta.txt").c_str(), "w");
  if (m != nullptr) {
    std::fprintf(m,
                 "source=engine slot=%d rows=%u experts=%d hidden=%d inter=%d top_k=%d "
                 "max_ctas=%d tile_n=%d\n"
                 "hidden_states=[%u,%d]uint8 hidden_states_scale=[%u,%d]uint8 "
                 "gemm1_weights=[%d,%lld,%d]uint8 gemm1_weights_scale=R128c4 gemm1_weights_scale_linear=[%lld,%d]uint8\n"
                 "gemm2_weights=[%d,%lld,%d]uint8 gemm2_weights_scale=R128c4 route_map=[%d]int32 "
                 "cta_batch=[%d]int32 cta_mn_limit=[%d]int32 topk_ids=[%u,%d]int32 "
                 "topk_weights=ZEROS_NOT_HELD_BY_LIBRARY\n",
                 g.last_slot, rows, E, H, I, g.top_k, g.max_ctas, static_cast<int>(kTileN), rows, H,
                 rows, nb1, E, (long long)m1, H / 2, (long long)m1, nb1, E, (long long)m2, I / 2,
                 g.max_ctas * static_cast<int>(kTileN), g.max_ctas, g.max_ctas, rows, g.top_k);
    std::fclose(m);
  }
  if (!ok) {
    std::printf("ds: OPERAND_DUMP_FAIL dir=%s err=%s\n", dir, err.c_str());
    std::fflush(stdout);
    return DG_TRTLLM_FP4_ERR_DEVICE;
  }
  std::printf("ds: OPERAND_DUMP dir=%s slot=%d rows=%u experts=%d max_ctas=%d bytes=%zu "
              "(parity layout; topk_weights are zero because the library does not hold them)\n",
              dir, g.last_slot, rows, E, g.max_ctas,
              act.size() + asf.size() + w1.size() + sfa1.size() + w2.size() + sfa2.size());
  std::fflush(stdout);
  return DG_TRTLLM_FP4_OK;
}

extern "C" int dg_trtllm_fp4_snap(const void* dg_buf, uint32_t rows, void* stream) {
  if (!g.ready || dg_buf == nullptr || rows == 0 || rows > static_cast<uint32_t>(g.rows_cap)) {
    return DG_TRTLLM_FP4_ERR_ARG;
  }
  size_t const n = static_cast<size_t>(rows) * static_cast<size_t>(g.hidden);
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  if (cudaMemcpyAsync(g.d_snap_dg, dg_buf, sizeof(float) * n, cudaMemcpyDeviceToDevice, s) !=
      cudaSuccess) {
    return DG_TRTLLM_FP4_ERR_DEVICE;
  }
  if (cudaMemcpyAsync(g.d_snap_ours, g.d_accum, sizeof(float) * n, cudaMemcpyDeviceToDevice, s) !=
      cudaSuccess) {
    return DG_TRTLLM_FP4_ERR_DEVICE;
  }
  g.snap_rows = static_cast<int32_t>(rows);
  return DG_TRTLLM_FP4_OK;
}

extern "C" int dg_trtllm_fp4_snap_compare(int32_t layer, void* /*stream*/) {
  if (!g.ready) return 2;
  int32_t const rows = g.snap_rows;
  if (rows <= 0) {
    std::printf("ds: SNAP_COMPARE layer=%d state=never_taken (no SNAP call reached the layer hook)\n",
                layer);
    std::fflush(stdout);
    return 2;
  }
  size_t const n = static_cast<size_t>(rows) * static_cast<size_t>(g.hidden);
  std::vector<float> a(n, 0.0f), b(n, 0.0f);
  if (cudaMemcpy(a.data(), g.d_snap_dg, sizeof(float) * n, cudaMemcpyDeviceToHost) != cudaSuccess) return 2;
  if (cudaMemcpy(b.data(), g.d_snap_ours, sizeof(float) * n, cudaMemcpyDeviceToHost) != cudaSuccess) return 2;
  double s_d2 = 0.0, s_b2 = 0.0, mx = 0.0;
  int64_t nz_dg = 0, nz_ours = 0;
  std::string first;
  int32_t shown = 0;
  int32_t const dim = g.hidden;
  for (int64_t i = 0; i < static_cast<int64_t>(n); ++i) {
    double const dg = a[static_cast<size_t>(i)];
    double const ou = b[static_cast<size_t>(i)];
    if (dg != 0.0) ++nz_dg;
    if (ou != 0.0) ++nz_ours;
    double const d = ou - dg;
    s_d2 += d * d;
    s_b2 += dg * dg;
    if (std::fabs(d) > mx) mx = std::fabs(d);
    if (shown < 5 && (d != 0.0)) {
      first += fmt(" (%lld,%lld,%.3e,%.3e,%.3f)", static_cast<long long>(i / dim),
                   static_cast<long long>(i % dim), dg, ou, dg != 0.0 ? ou / dg : 0.0);
      ++shown;
    }
  }
  double const rel = s_b2 > 0.0 ? std::sqrt(s_d2 / s_b2) : std::nan("");
  std::printf("ds: SNAP_COMPARE layer=%d rows=%d dim=%d elements=%lld dg_nonzero=%lld "
              "ours_nonzero=%lld rel_rms=%.6e max_abs=%.6e first=[%s ]\n",
              layer, rows, dim, static_cast<long long>(n), static_cast<long long>(nz_dg),
              static_cast<long long>(nz_ours), rel, mx, first.c_str());
  if (nz_dg == 0) {
    std::printf("ds: SNAP_EMPTY layer=%d dg_ptr=%p ours_ptr=%p (the DG arm's result is not in the "
                "buffer that was snapshotted)\n", layer, g.d_snap_dg, g.d_snap_ours);
  }
  std::fflush(stdout);
  return nz_dg > 0 ? 0 : 1;
}

extern "C" int dg_trtllm_fp4_cover(const void* ref, uint32_t rows, uint32_t dim) {
  if (!g.ready || ref == nullptr || rows == 0 || dim == 0) return DG_TRTLLM_FP4_ERR_ARG;
  if (rows > static_cast<uint32_t>(g.rows_cap)) return DG_TRTLLM_FP4_ERR_ARG;
  size_t const n = static_cast<size_t>(rows) * dim;
  std::vector<float> got(n, 0.0f), ref_host(n, 0.0f);
  if (cudaMemcpy(got.data(), g.d_accum, sizeof(float) * n, cudaMemcpyDeviceToHost) != cudaSuccess) {
    return DG_TRTLLM_FP4_ERR_DEVICE;
  }
  if (cudaMemcpy(ref_host.data(), ref, sizeof(float) * n, cudaMemcpyDeviceToHost) != cudaSuccess) {
    return DG_TRTLLM_FP4_ERR_DEVICE;
  }
  int64_t written_a = 0, written_d = 0, only_a = 0, only_d = 0;
  std::string first_only;
  int32_t shown = 0;
  for (uint32_t r = 0; r < rows; ++r) {
    bool a = false, d = false;
    for (uint32_t c = 0; c < dim; ++c) {
      size_t const at = static_cast<size_t>(r) * dim + c;
      if (got[at] != 0.0f) a = true;
      if (ref_host[at] != 0.0f) d = true;
      if (a && d) break;
    }
    if (a) ++written_a;
    if (d) ++written_d;
    if (a && !d) {
      ++only_a;
      if (shown < 5) { first_only += fmt(" %u", r); ++shown; }
    }
    if (d && !a) ++only_d;
  }
  std::printf("ds: COVER rows=%u dim=%u arm=trtllm written=%lld zero=%lld | arm=dg written=%lld "
              "zero=%lld | only_trtllm=%lld only_dg=%lld first_only_trtllm=[%s ]\n",
              rows, dim, static_cast<long long>(written_a),
              static_cast<long long>(static_cast<int64_t>(rows) - written_a),
              static_cast<long long>(written_d),
              static_cast<long long>(static_cast<int64_t>(rows) - written_d),
              static_cast<long long>(only_a), static_cast<long long>(only_d),
              first_only.c_str());
  std::fflush(stdout);
  return (only_a == 0 && only_d == 0) ? 0 : 1;
}

extern "C" int dg_trtllm_fp4_selfdot(int32_t channel, float* out8, void* stream) {
  if (!g.ready || out8 == nullptr) return DG_TRTLLM_FP4_ERR_STATE;
  if (g.last_counts == nullptr || g.last_route == nullptr) return DG_TRTLLM_FP4_ERR_STATE;
  if (channel < 0 || channel >= g.inter) return DG_TRTLLM_FP4_ERR_ARG;
  int32_t const E = g.experts;
  int32_t const H = g.hidden;
  // The weights live per LAYER (one prepared slot per layer): comparing layer
  // L's C1 against slot 0's image is what made all three traces read a zero
  // weight byte while the kernel produced ~1.0 (a measured run).
  int32_t const last = g.last_slot;
  int32_t const kb_total = H / 32;
  // Copy the small tables and the activation of the FIRST 128 rows to the host,
  // so the selection is auditable and the trace line can show which side is
  // zero when a reference comes back 0.
  std::vector<int32_t> counts(static_cast<size_t>(E), 0);
  std::vector<int32_t> route(static_cast<size_t>(g.rows_cap), 0);
  std::vector<uint8_t> act(static_cast<size_t>(g.rows_cap) * H, 0);
  std::vector<uint8_t> asf(static_cast<size_t>(g.rows_cap) * kb_total, 0);
  if (cudaMemcpy(counts.data(), g.last_counts, sizeof(int32_t) * E, cudaMemcpyDeviceToHost) != cudaSuccess) return DG_TRTLLM_FP4_ERR_DEVICE;
  if (cudaMemcpy(route.data(), g.last_route, sizeof(int32_t) * g.rows_cap, cudaMemcpyDeviceToHost) != cudaSuccess) return DG_TRTLLM_FP4_ERR_DEVICE;
  if (cudaMemcpy(act.data(), g.d_act, static_cast<size_t>(g.rows_cap) * H, cudaMemcpyDeviceToHost) != cudaSuccess) return DG_TRTLLM_FP4_ERR_DEVICE;
  if (cudaMemcpy(asf.data(), g.d_actsf, static_cast<size_t>(g.rows_cap) * kb_total, cudaMemcpyDeviceToHost) != cudaSuccess) return DG_TRTLLM_FP4_ERR_DEVICE;

  // bases[] with the plan kernel's rule.
  std::vector<int32_t> bases(static_cast<size_t>(E), 0);
  int32_t base = 0;
  for (int32_t e = 0; e < E; ++e) {
    bases[e] = base;
    base += div_up(counts[e], kTileN) * kTileN;
  }
  // Collect padded rows whose activation is genuinely non-zero (a dead/padding
  // row has all-zero codes, and a trace on one proves nothing -- lease
  // a measured run hit exactly that).
  struct Pick { int32_t padded_row, expert, act_row, nonzero_blocks; uint8_t sf0; uint8_t amax_code; };
  std::vector<Pick> picks;
  for (int32_t pr = 0; pr < base && static_cast<int32_t>(picks.size()) < 64; ++pr) {
    int32_t const act_row = route[pr];
    if (act_row < 0 || act_row >= g.rows_cap) continue;
    int32_t nz = 0;
    for (int32_t kb = 0; kb < kb_total; ++kb) {
      bool any = false;
      for (int32_t j = 0; j < 32; ++j) {
        uint8_t const b = act[static_cast<size_t>(act_row) * H + kb * 32 + j];
        if ((b & 0x7Fu) != 0) { any = true; break; }
      }
      if (any) ++nz;
    }
    if (nz == 0) continue;
    // The expert that owns this padded row, from the plan's own bases.
    int32_t e = -1;
    for (int32_t k = 0; k < E; ++k) {
      int32_t const hi = bases[k] + div_up(counts[k], kTileN) * kTileN;
      if (pr >= bases[k] && pr < hi) { e = k; break; }
    }
    if (e < 0) continue;
    uint8_t amax = 0;
    for (int32_t j = 0; j < 32; ++j) {
      uint8_t const b = act[static_cast<size_t>(act_row) * H + j];
      if ((b & 0x7Fu) > amax) amax = static_cast<uint8_t>(b & 0x7Fu);
    }
    picks.push_back(Pick{pr, e, act_row, nz, asf[static_cast<size_t>(act_row) * kb_total], amax});
  }
  if (picks.empty()) {
    std::printf("ds: EXPERT_TRTLLM_CHAIN_TRACE rows=%d padded=%d live_act_rows=0 (no padded row has a "
                "non-zero activation: nothing to trace)\n", g.rows_cap, base);
    std::fflush(stdout);
    out8[0] = 0.0f;
    return DG_TRTLLM_FP4_OK;
  }
  // First, middle and last live row: a systematic vs sporadic difference is worth
  // having at the same cost.
  int32_t const idx[3] = {0, static_cast<int32_t>(picks.size()) / 2,
                          static_cast<int32_t>(picks.size()) - 1};
  size_t const stride = H;
  for (int32_t t = 0; t < 3; ++t) {
    Pick const& p = picks[static_cast<size_t>(idx[t])];
    DgTrtllmFp4SelfDotArgs a{};
    a.act_e4m3 = g.d_act;
    a.act_sf = g.d_actsf;
    a.w1_e4m3 = g_slots[last].d_a1;
    a.w1_sf = g_slots[last].d_sfa1;
    a.c1_e4m3 = g.d_c1;
    a.c1_sf = g.d_sfc1;
    a.act_row = p.act_row;
    a.expert = p.expert;
    a.channel = channel;
    a.hidden = H;
    a.inter = g.inter;
    a.padded_row = p.padded_row;
    a.diag = g.d_trace_diag;
    a.nibble_swap = 0;
    if (cudaMemsetAsync(g.d_trace, 0, sizeof(float) * 8, reinterpret_cast<cudaStream_t>(stream)) !=
        cudaSuccess) {
      return DG_TRTLLM_FP4_ERR_DEVICE;
    }
    if (dg_trtllm_fp4_dev_selfdot(&a, static_cast<float*>(g.d_trace), stream) != 0) {
      return DG_TRTLLM_FP4_ERR_DEVICE;
    }
    float t5[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (cudaMemcpy(t5, g.d_trace, sizeof(t5), cudaMemcpyDeviceToHost) != cudaSuccess) {
      return DG_TRTLLM_FP4_ERR_DEVICE;
    }
    // The FP4 packing convention: run the reference with the other nibble order
    // too, so ONE lease settles it against the kernel's own value.
    a.nibble_swap = 1;
    if (dg_trtllm_fp4_dev_selfdot(&a, static_cast<float*>(g.d_trace), stream) != 0) {
      return DG_TRTLLM_FP4_ERR_DEVICE;
    }
    float c1_sf = t5[5];
    float const ref_act = t5[6];
    // Did GEMM1's epilogue actually write the output scales? The first 16 bytes
    // of the SfC region answer it without any interpretation.
    int32_t const sfc_at = static_cast<int32_t>(
        p2m3::sf_offset(p2m3::SfLayout::R8c4, p.padded_row, channel / 32, 8, g.inter,
                        p2m3::kSfBlock));
    uint8_t sfc_head[16] = {0};
    bool sfc_zero = true;
    uint32_t sfc_sum = 0;
    if (cudaMemcpy(sfc_head, g.d_sfc1, sizeof(sfc_head), cudaMemcpyDeviceToHost) == cudaSuccess) {
      for (int i = 0; i < 16; ++i) { sfc_sum += sfc_head[i]; if (sfc_head[i] != 0) sfc_zero = false; }
    }
    uint8_t sfc_byte = 0;
    if (cudaMemcpy(&sfc_byte, static_cast<uint8_t const*>(g.d_sfc1) + sfc_at, sizeof(uint8_t),
                   cudaMemcpyDeviceToHost) == cudaSuccess) { /* best effort */ }
    // Hard self-consistency: the reference, the activation of its own up/gate and
    // the printed numbers must agree. When they do not, the line says so and
    // `ratio` must not be read (a measured run quoted ref=0.484 next
    // to up/gate whose product is 0.118).
    bool const ref_ok = std::fabs(ref_act - t5[1]) <=
                        1.0e-6f * (std::fabs(ref_act) + std::fabs(t5[1]) + 1.0f);
    float t5s[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (cudaMemcpy(t5s, g.d_trace, sizeof(t5s), cudaMemcpyDeviceToHost) != cudaSuccess) {
      return DG_TRTLLM_FP4_ERR_DEVICE;
    }
    // The weight byte and its R128c4 scale for channel 0, block 0.
    uint8_t w0 = 0, wsf0 = 0;
    int32_t const ch = p.expert * 2 * g.inter + 2 * channel;
    if (cudaMemcpy(&w0, static_cast<uint8_t const*>(g_slots[last].d_a1) + static_cast<int64_t>(ch) * H,
                   sizeof(uint8_t), cudaMemcpyDeviceToHost) == cudaSuccess) { /* best effort */ }
    int64_t const sf_at = p2m3::sf_offset(p2m3::SfLayout::R128c4, ch, 0, 128, H, p2m3::kSfBlock);
    if (cudaMemcpy(&wsf0, static_cast<uint8_t const*>(g_slots[last].d_sfa1) + sf_at, sizeof(uint8_t),
                   cudaMemcpyDeviceToHost) == cudaSuccess) { /* best effort */ }
    uint8_t const a0 = act[static_cast<size_t>(p.act_row) * stride + 0];
    uint8_t const a1 = act[static_cast<size_t>(p.act_row) * stride + 1];
    uint8_t const a2 = act[static_cast<size_t>(p.act_row) * stride + 2];
    int32_t dg_diag[12] = {0};
    if (cudaMemcpy(dg_diag, g.d_trace_diag, sizeof(int32_t) * 12, cudaMemcpyDeviceToHost) !=
        cudaSuccess) {
      return DG_TRTLLM_FP4_ERR_DEVICE;
    }
    // Attribution: how many expert blocks contain this padded row (exactly one
    // is expected), plus the three numbers that name the owner.
    int32_t owners = 0;
    for (int32_t k = 0; k < E; ++k) {
      int32_t const hi = bases[k] + div_up(counts[k], kTileN) * kTileN;
      if (p.padded_row >= bases[k] && p.padded_row < hi) ++owners;
    }
    float const ratio = t5[1] != 0.0f ? t5[0] / t5[1] : std::nanf("");
    // The 8 receive rows of this padded row's tile, so "does the kernel gather
    // what we think" is answerable by inspection.
    int32_t const tile_lo = (p.padded_row / kTileN) * kTileN;
    int32_t tile_rows[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int32_t i = 0; i < kTileN; ++i) {
      int32_t const at = tile_lo + i;
      tile_rows[i] = at < g.rows_cap ? route[at] : -1;
    }
    std::printf("ds: EXPERT_TRTLLM_CHAIN_TRACE i=%d/%d expert=%d padded_row=%d act_row=%d "
                "channel=%d slot=%d w_off=%lld w_sf_off=%lld bases=%d n_e=%d n_blocks=%d "
                "act_sf0=%u act_amax_code=%u act_code01=[%u %u %u] "
                "route_map=%d owners=%d tile=%d tile_rows=[%d %d %d %d %d %d %d %d] "
                "w_byte=%u w_sf=%u c1_byte=%.0f c1_sf=%.6e c1_sf_byte=%u c1_sf_at=%d "
                "sfc_zero=%d sfc_sum=%u kernel_c1=%.6e ref=%.6e "
                "ratio=%.6e up=%.6e gate=%.6e ref_act=%.6e ref_ok=%d "
                "ref_swap=%.6e ratio_swap=%.6e\n",
                idx[t], static_cast<int32_t>(picks.size()), p.expert, p.padded_row, p.act_row,
                channel, last,
                static_cast<long long>(static_cast<int64_t>(p.expert * 2 * g.inter + 2 * channel) * H),
                static_cast<long long>(p2m3::sf_offset(p2m3::SfLayout::R128c4,
                                                       p.expert * 2 * g.inter + 2 * channel, 0, 128,
                                                       H, p2m3::kSfBlock)),
                bases[p.expert], counts[p.expert], p.nonzero_blocks, static_cast<unsigned>(p.sf0),
                static_cast<unsigned>(p.amax_code), static_cast<unsigned>(a0),
                static_cast<unsigned>(a1), static_cast<unsigned>(a2), route[p.padded_row], owners,
                tile_lo,
                tile_rows[0], tile_rows[1], tile_rows[2], tile_rows[3], tile_rows[4], tile_rows[5],
                tile_rows[6], tile_rows[7],
                static_cast<unsigned>(w0), static_cast<unsigned>(wsf0), t5[2], c1_sf,
                static_cast<unsigned>(sfc_byte), sfc_at, sfc_zero ? 1 : 0, sfc_sum, t5[0], t5[1],
                ratio, t5[3], t5[4], ref_act, ref_ok ? 1 : 0, t5s[1],
                t5s[1] != 0.0f ? t5[0] / t5s[1] : std::nanf(""));
    if (!ref_ok) {
      std::printf("ds: REF_INCONSISTENT i=%d/%d ref=%.6e ref_act=%.6e up=%.6e gate=%.6e "
                  "(the reference disagrees with silu(gate)*up from its own printed terms; do "
                  "NOT read ratio until this is fixed)\n",
                  idx[t], static_cast<int32_t>(picks.size()), t5[1], ref_act, t5[3], t5[4]);
      std::fflush(stdout);
    }
    std::printf("ds: EXPERT_TRTLLM_CHAIN_DIAG i=%d/%d terms=%d nonfinite=%d sf255=%d code_nan=%d "
                "first_bad=[k=%d acode=%d wcode=%d asf=%d wsf=%d] gate_nonfinite=%d\n",
                idx[t], static_cast<int32_t>(picks.size()), dg_diag[0], dg_diag[1], dg_diag[2],
                dg_diag[3], dg_diag[4], dg_diag[5], dg_diag[6], dg_diag[7], dg_diag[8],
                dg_diag[9]);
    std::fflush(stdout);
    if (t == 0) {
      out8[0] = t5[0];
      out8[1] = t5[1];
      out8[2] = t5[2];
      out8[3] = t5[3];
      out8[4] = t5[4];
      out8[5] = static_cast<float>(p.expert);
      out8[6] = static_cast<float>(p.padded_row);
      out8[7] = static_cast<float>(p.act_row);
    }
  }
  return DG_TRTLLM_FP4_OK;
}

extern "C" int dg_trtllm_fp4_table_self(void* stream) {
  if (!g.ready) return DG_TRTLLM_FP4_ERR_STATE;
  if (g.last_src_row == nullptr || g.last_ids == nullptr || g.last_bounds == nullptr) {
    return DG_TRTLLM_FP4_ERR_STATE;
  }
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  // All three are D2D copies, i.e. graph nodes, so this is legal inside the
  // captured region -- which is where it must run: the DG arm of the same layer
  // overwrites the region right after this branch.
  if (cudaMemcpyAsync(g.d_self_in, g.last_src_row, sizeof(int32_t) * g.top_k * g.rows_cap,
                      cudaMemcpyDeviceToDevice, s) != cudaSuccess) {
    return DG_TRTLLM_FP4_ERR_DEVICE;
  }
  if (cudaMemcpyAsync(g.d_self_out, g.d_src_row, sizeof(int32_t) * g.top_k * g.rows_cap,
                      cudaMemcpyDeviceToDevice, s) != cudaSuccess) {
    return DG_TRTLLM_FP4_ERR_DEVICE;
  }
  if (cudaMemcpyAsync(g.d_ids_shadow, g.last_ids, sizeof(int32_t) * g.top_k * g.rows_cap,
                      cudaMemcpyDeviceToDevice, s) != cudaSuccess) {
    return DG_TRTLLM_FP4_ERR_DEVICE;
  }
  if (cudaMemcpyAsync(g.d_bounds_shadow, g.last_bounds, sizeof(int32_t) * (g.experts + 1),
                      cudaMemcpyDeviceToDevice, s) != cudaSuccess) {
    return DG_TRTLLM_FP4_ERR_DEVICE;
  }
  return DG_TRTLLM_FP4_OK;
}

extern "C" int dg_trtllm_fp4_table_diff(uint32_t experts, uint32_t rows, void* /*stream*/) {
  if (!g.ready) return 2;
  if (experts != static_cast<uint32_t>(g.experts) || rows == 0 || rows > static_cast<uint32_t>(g.rows_cap)) {
    return 2;
  }
  // Deliberately NO stream synchronisation in this function: a blocking
  // cudaMemcpy already waits for the stream's queued work, and a sync is illegal
  // inside a capture -- that is what refused the capture in lease
  // a measured run when a sync+D2H ran inside the region. The engine calls
  // this from its step epilogue only.
  size_t const kk = static_cast<size_t>(g.top_k) * rows;
  std::vector<int32_t> counts(experts, 0);
  std::vector<int32_t> dg(kk, 0), mine(kk, 0), self_in(kk, 0), live(rows, 0);
  std::vector<int32_t> ids(kk, 0), bounds(experts + 1, 0);
  if (cudaMemcpy(counts.data(), g.d_csr_counts, sizeof(int32_t) * experts,
                 cudaMemcpyDeviceToHost) != cudaSuccess) return 2;
  if (cudaMemcpy(dg.data(), g.d_dg_src_row, sizeof(int32_t) * kk, cudaMemcpyDeviceToHost) != cudaSuccess) return 2;
  if (cudaMemcpy(mine.data(), g.d_src_row, sizeof(int32_t) * kk, cudaMemcpyDeviceToHost) != cudaSuccess) return 2;
  if (cudaMemcpy(self_in.data(), g.d_self_in, sizeof(int32_t) * kk, cudaMemcpyDeviceToHost) != cudaSuccess) return 2;
  if (cudaMemcpy(ids.data(), g.d_ids_shadow, sizeof(int32_t) * kk, cudaMemcpyDeviceToHost) != cudaSuccess) return 2;
  if (cudaMemcpy(bounds.data(), g.d_bounds_shadow, sizeof(int32_t) * (experts + 1),
                 cudaMemcpyDeviceToHost) != cudaSuccess) return 2;
  if (cudaMemcpy(live.data(), g.d_row_live, sizeof(int32_t) * rows, cudaMemcpyDeviceToHost) != cudaSuccess) return 2;

  std::vector<int32_t> bases(experts, 0);
  int32_t base = 0;
  int32_t pairs = 0;
  for (uint32_t e = 0; e < experts; ++e) {
    bases[e] = base;
    pairs += counts[e];
    base += div_up(counts[e], kTileN) * kTileN;
  }
  int64_t live_rows = 0;
  for (uint32_t r = 0; r < rows; ++r) live_rows += live[r] != 0 ? 1 : 0;

  // (A) The grouping-independent comparison. `src_row` is global-slot indexed,
  //     but the OFFSET inside an expert's padded block is relative to the chain's
  //     own bucket: the DG arm groups g_slots = floor(T/rows) slots per chain (2
  //     at 64 rows / T=128) while the trtllm path uses one chain of k slots, so
  //     the same (slot, row) pair legitimately sits at different offsets. What
  //     must agree is the SENTINEL (pair or no pair) and WHICH EXPERT the pair
  //     belongs to -- those are the routing, and they are what a convention bug
  //     would break. Offsets are reported separately, as information.
  int64_t src_bad = 0;
  int64_t offset_only = 0;
  int32_t src_shown = 0;
  std::string src_first;
  for (size_t at = 0; at < kk; ++at) {
    int32_t const a = self_in[at];
    int32_t const b = dg[at];
    bool const same_side = (a < 0) == (b < 0);
    bool const same_expert = a < 0 || b < 0 || (a / g.rows_cap) == (b / g.rows_cap);
    if (!same_side || !same_expert) {
      ++src_bad;
      if (src_shown < 16) {
        size_t const sl = at / rows, r = at % rows;
        src_first += fmt(" (%zu,%zu,ours=%d,dg=%d,expert_ours=%d,expert_dg=%d)", sl, r, a, b,
                         a < 0 ? -1 : a / g.rows_cap, b < 0 ? -1 : b / g.rows_cap);
        ++src_shown;
      }
    } else if (a >= 0 && a != b) {
      ++offset_only;
    }
  }
  std::printf("ds: SRC_DIFF ok=%d rows=%u k=%d pairs=%d padded=%d live=%lld bad=%lld "
              "offset_only=%lld first=[%s ] (our CSR's src_row vs the DG chain's for THIS layer: "
              "sentinel and EXPERT identity must agree; offsets are chain-relative -- the DG arm "
              "groups floor(T/rows)=%d slots per chain, the trtllm path uses one chain of k -- so "
              "`offset_only` counts the legitimate grouping difference)\n",
              src_bad == 0 ? 1 : 0, rows, g.top_k, pairs, base,
              static_cast<long long>(live_rows), static_cast<long long>(src_bad),
              static_cast<long long>(offset_only), src_first.c_str(),
              rows > 0 ? static_cast<int>(g.rows_cap / rows) : 0);
  std::printf("ds: TABLE_BASES pairs=%d padded=%d live=%lld bases=[", pairs, base,
              static_cast<long long>(live_rows));
  for (uint32_t e = 0; e < experts; ++e) std::printf("%s%d", e == 0 ? "" : " ", bases[e]);
  std::printf("]\n");
  if (src_bad != 0) {
    // The raw selection inputs, so a slot/row convention question is answered by
    // the log: `ids` in this ABI is [k, rows] slot-major, `bounds` is [E+1].
    std::printf("ds: SRC_INPUT bounds=[");
    for (uint32_t e = 0; e <= experts && e < 8; ++e) std::printf("%s%d", e == 0 ? "" : " ", bounds[e]);
    std::printf(" ..] ids_first8=[");
    for (uint32_t i = 0; i < 8 && i < static_cast<uint32_t>(kk); ++i) {
      std::printf("%s%d", i == 0 ? "" : " ", ids[i]);
    }
    std::printf("]\n");
  }
  std::fflush(stdout);
  return src_bad == 0 ? 0 : 1;
}

/* The plan counters (real rows / sum counts / active CTAs / padded total /
 * calls / src_row misses), filled by the plan kernel of the LAST launch. Read
 * together with the probe so one step epilogue prints both. */
extern "C" int dg_trtllm_fp4_plan_read(int64_t* out, int32_t n) {
  if (out == nullptr || n <= 0 || n > 12) return DG_TRTLLM_FP4_ERR_ARG;
  if (g.d_plan_stat == nullptr) return DG_TRTLLM_FP4_ERR_STATE;
  return dg_trtllm_fp4_dev_probe_read(g.d_plan_stat, out, n) == 0 ? DG_TRTLLM_FP4_OK
                                                                : DG_TRTLLM_FP4_ERR_DEVICE;
}

// ===========================================================================
// CPU-only self-check (no driver call, no GPU). Run by
// scripts/dsv4/p2-m4-library-selftest.sh and available to any host-side gate.
// ===========================================================================
extern "C" int dg_trtllm_fp4_selftest(int verbose) {
  sc_failures = 0;
  std::printf("== dg_trtllm_fp4 self-check (CPU only, no CUDA driver call) ==\n");

  // ---- A. the pinned kernel ABI (toolkit-independent) ---------------------
  //
  // The check is `roundUp(field_span, cubin_align) == cubin_param_bytes` plus
  // "the host struct covers the block, the rest is tail padding", NOT
  // `sizeof() == 17472`: the host struct is 17472/64 under CUDA 12 and
  // 17536/128 under CUDA 13 (CUtensorMap's alignment), while the cubin's block
  // is 17472/64 in both. Comparing sizeof directly refused a correct CUDA-13
  // build (a measured run) -- so the CUDA-13 shape is a POSITIVE
  // case here, and it runs on a CUDA-12 machine.
  {
    using KP = ::batchedGemm::KernelParams;
    int64_t const span =
        static_cast<int64_t>(offsetof(KP, ptrDynamicTileCounter) + sizeof(KP::ptrDynamicTileCounter));
    int64_t const header = static_cast<int64_t>(sizeof(KP));
    int64_t const align = static_cast<int64_t>(alignof(KP));

    // The cubin's own declaration, from the vendored bytes (host-side, no GPU).
    std::string const root = resolve_cubin_dir();
    std::string const p1 = join(join(root, kArtifactPrefix), kGemm1Cubin);
    std::string const p2 = join(join(root, kArtifactPrefix), kGemm2Cubin);
    CubinAbi const a1 = read_cubin_abi(p1);
    CubinAbi const a2 = read_cubin_abi(p2);
    if (!a1.ok || !a2.ok) {
      std::printf(
          "  [skip] cubin PTX unreadable (set DG_TRTLLM_FP4_CUBIN_DIR); the manifest gate is "
          "scripts/dsv4/p2-vendor-verify.sh\n");
    } else {
      std::printf("  AUDIT_ABI header_param_bytes=%lld field_span=%lld struct_align=%lld "
                  "cubin_param_bytes=%lld cubin_param_align=%lld cubin_target='%s'\n",
                  static_cast<long long>(header), static_cast<long long>(span),
                  static_cast<long long>(align), static_cast<long long>(a1.param_bytes),
                  static_cast<long long>(a1.param_align), a1.target.c_str());
      sc_check(a1.param_bytes == DG_TRTLLM_FP4_PARAM_BYTES &&
                   a1.param_align == DG_TRTLLM_FP4_PARAM_ALIGN,
               "the vendored cubins declare the pinned 17472 B / 64 B block",
               fmt("(gemm1 %lld/%lld, gemm2 %lld/%lld)", static_cast<long long>(a1.param_bytes),
                   static_cast<long long>(a1.param_align),
                   static_cast<long long>(a2.param_bytes),
                   static_cast<long long>(a2.param_align)));
      sc_check(a1.param_bytes == a2.param_bytes && a1.param_align == a2.param_align,
               "both cubins agree on the parameter block");
      sc_check(a1.target.find("sm_100") != std::string::npos && !a1.entry.empty(),
               "the cubin targets sm_100f and names its entry",
               fmt("(target=%s)", a1.target.c_str()));
      AbiVerdict const real = abi_check(header, span, align, a1.param_bytes, a1.param_align);
      sc_check(real.ok, "the live host/cubin pair passes the ABI audit on this toolkit",
               fmt("(header=%lld span=%lld align=%lld round_up=%lld cubin=%lld/%lld)",
                   static_cast<long long>(header), static_cast<long long>(span),
                   static_cast<long long>(align), static_cast<long long>(real.round_up),
                   static_cast<long long>(a1.param_bytes),
                   static_cast<long long>(a1.param_align)));
    }

    // The CUDA-13 host shape: sizeof 17536, alignof 128. This is the case the
    // strict comparison refused, and it must pass.
    AbiVerdict const t13 = abi_check(17536, DG_TRTLLM_FP4_FIELD_SPAN, 128,
                                     DG_TRTLLM_FP4_PARAM_BYTES, DG_TRTLLM_FP4_PARAM_ALIGN);
    sc_check(t13.ok, "a CUDA-13 header (17536 B, align 128) passes the ABI audit",
             fmt("(mask=0x%x round_up=%lld)", t13.mask, static_cast<long long>(t13.round_up)));
    AbiVerdict const t12 = abi_check(DG_TRTLLM_FP4_PARAM_BYTES, DG_TRTLLM_FP4_FIELD_SPAN, 64,
                                     DG_TRTLLM_FP4_PARAM_BYTES, DG_TRTLLM_FP4_PARAM_ALIGN);
    sc_check(t12.ok, "a CUDA-12 header (17472 B, align 64) passes the ABI audit");

    // Negatives: a real layout drift must fail on BOTH toolkits.
    struct Neg {
      char const* what;
      int64_t header, span, align, cubin_bytes, cubin_align;
      int32_t bit;
    } const negs[] = {
        {"a field inserted in the middle (span 17456)", 17536, 17456, 128, 17472, 64,
         kAbiFailSpan},
        {"the cubin block grew (17504)", 17536, 17448, 128, 17504, 64, kAbiFailFromCubin},
        {"the host struct is smaller than the block", 17440, 17448, 64, 17472, 64,
         kAbiFailHeaderShort},
        {"the kernel alignment exceeds the host's", 17536, 17448, 64, 17472, 128,
         kAbiFailStructAlign},
    };
    for (auto const& n : negs) {
      AbiVerdict const v =
          abi_check(n.header, n.span, n.align, n.cubin_bytes, n.cubin_align);
      sc_check(!v.ok && (v.mask & n.bit) != 0, n.what, fmt("(mask=0x%x)", v.mask));
    }
  }

  // ---- B. the vendored manifest and the two pinned tactics ---------------
  {
    auto bmm = btg::BatchedGemmInterface();
    sc_check(bmm.getNumBatchedGemmConfigs() == DG_TRTLLM_FP4_MANIFEST_CONFIGS,
             "manifest length is the pinned 3418",
             fmt("(%zu)", bmm.getNumBatchedGemmConfigs()));
    auto const* cfgs = bmm.getBatchedGemmConfigs();
    int32_t found1 = -1, found2 = -1;
    auto fn_of = [](char const* file) {
      std::string fn(file);
      fn.resize(fn.size() - 6);
      fn[0] = static_cast<char>(std::tolower(static_cast<unsigned char>(fn[0])));
      return fn;
    };
    std::string const f1 = fn_of(kGemm1Cubin);
    std::string const f2 = fn_of(kGemm2Cubin);
    for (size_t i = 0; i < bmm.getNumBatchedGemmConfigs(); ++i) {
      if (cfgs[i].mFunctionName == nullptr) continue;
      std::string const fn = cfgs[i].mFunctionName;
      if (fn == f1) found1 = static_cast<int32_t>(i);
      if (fn == f2) found2 = static_cast<int32_t>(i);
    }
    sc_check(found1 == DG_TRTLLM_FP4_CONFIG_GEMM1, "GEMM1 tactic is config[1293]",
             fmt("(found %d)", found1));
    sc_check(found2 == DG_TRTLLM_FP4_CONFIG_GEMM2, "GEMM2 tactic is config[2742]",
             fmt("(found %d)", found2));
    if (found1 >= 0 && found2 >= 0) {
      auto const& o1 = cfgs[found1].mOptions;
      auto const& o2 = cfgs[found2].mOptions;
      sc_check(o1.mTileM == kTileM && o1.mTileN == kTileN && o2.mTileM == kTileM &&
                   o2.mTileN == kTileN,
               "both tactics are the 128x8 tile the plan is built for");
      sc_check(static_cast<int>(o1.mFusedAct) == 1 && static_cast<int>(o2.mFusedAct) == 0,
               "GEMM1 carries the fused gated act, GEMM2 does not");
      sc_check(o1.mSfLayoutA == tgen::SfLayout::R128c4 && o1.mSfLayoutB == tgen::SfLayout::Linear &&
                   o1.mSfLayoutC == tgen::SfLayout::R8c4,
               "GEMM1 sf layouts A=R128c4 B=Linear C=R8c4");
      sc_check(o2.mSfLayoutA == tgen::SfLayout::R128c4 && o2.mSfLayoutB == tgen::SfLayout::R8c4,
               "GEMM2 sf layouts A=R128c4 B=R8c4");
      sc_check(tgen::dtypeToString(o1.mDtypeA) == "MxE2m1" &&
                   tgen::dtypeToString(o1.mDtypeB) == "MxE4m3" &&
                   tgen::dtypeToString(o1.mDtypeC) == "MxE4m3",
               "GEMM1 dtypes E2M1 x E4M3 -> E4M3");
      sc_check(tgen::dtypeToString(o2.mDtypeC) == "Bfloat16", "GEMM2 output is bf16");
    }
  }

  // ---- C. plan geometry at the two documented shapes ---------------------
  {
    struct Case {
      int32_t rows_cap, top_k, experts, max_ctas, rows_buf, sf_c;
    } const cases[] = {
        {64, 6, 32, 76, 608, 38912},      // the 64-token cell
        {384, 6, 32, 316, 2528, 161792},  // the 384-token cell
    };
    for (auto const& c : cases) {
      int32_t const mc = max_ctas_for(c.rows_cap, c.top_k, c.experts);
      int32_t const rb = mc * kTileN;
      int32_t const sf = sf_c_bytes_for(rb, 2048);
      sc_check(mc == c.max_ctas && rb == c.rows_buf && sf == c.sf_c,
               "plan geometry matches the documented extent",
               fmt("(t=%d max_ctas=%d rows_buf=%d SfC=%d)", c.rows_cap, mc, rb, sf));
    }
    sc_check(max_ctas_for(64, 6, 32) <= 2048, "grid.y within the launcher's MaxNumCtas");
    // The launch-time bound (the tight one grid.y uses): the batch lane's 48
    // receive rows and the R=1 leg's 8 rows. These are the numbers the M0
    // sweep's primary shape used (76 at 64 tokens), so the padding the lease
    // measured is the padding this plan produces.
    sc_check(max_ctas_for(48, 6, 32) == 64 && max_ctas_for(8, 6, 32) == 34,
             "launch-time grid.y bound matches the tight plan",
             fmt("(rows=48 -> %d, rows=8 -> %d)", max_ctas_for(48, 6, 32),
                 max_ctas_for(8, 6, 32)));

    // The probe's scan bound: the rows the launch's plan wrote (mc * tile_n),
    // clamped by the buffer. Scanning the capacity instead is what made the
    // default-on self-check read the whole plan group.
    sc_check(probe_rows_buf_for(6368, 128, 6, 32) == 992,
             "probe scan is the launch's plan, not the installed capacity",
             fmt("(rows_buf=6368 rows=128 -> %d)", probe_rows_buf_for(6368, 128, 6, 32)));
    sc_check(probe_rows_buf_for(6368, 1024, 6, 32) == 6368,
             "probe scan is the whole buffer at the capacity width");
    sc_check(probe_rows_buf_for(992, 1024, 6, 32) == 992,
             "probe scan never exceeds rows_buf");
    sc_check(probe_rows_buf_for(6368, 64, 6, 32) == 608,
             "probe scan follows the tight plan down to the 64-row cell");
    sc_check(probe_rows_buf_for(0, 128, 6, 32) == 0 && probe_rows_buf_for(992, 0, 6, 32) == 0,
             "probe scan is zero for a degenerate bound");

    // The capacity-sized group at this line's two widths: the delta is the
    // ~103 MB/rank that used to be allocated inside the adopt sequence and is
    // now allocated at the prefill seam.
    auto group_bytes = [](int32_t rc) {
      int32_t const mc = max_ctas_for(rc, 6, 32);
      int32_t const rb = mc * kTileN;
      PlanSizes const s = plan_sizes(rc, 4096, 2048, 6, mc, rb, sf_c_bytes_for(rb, 2048));
      return s.accum + s.act + s.actsf + s.c1 + s.sfc1 + s.c2 + s.route + s.cta_batch +
             s.cta_mn + s.src_row + s.row_live + s.dg_src_row + s.snap_dg + s.snap_ours +
             s.self_in + s.self_out + s.ids_shadow;
    };
    size_t const group_off = group_bytes(128);
    size_t const group_on = group_bytes(1024);
    sc_check(group_off == 17074528u && group_on == 120431712u,
             "capacity-sized group matches the analysis' byte table",
             fmt("(128 -> %zu B, 1024 -> %zu B)", group_off, group_on));
    sc_check(group_on - group_off == 103357184u,
             "the prefill capacity adds the documented ~103 MB/rank",
             fmt("(delta %zu B)", group_on - group_off));
  }

  // ---- D. the weight-row permutation and the parity-derived reference ----
  {
    int32_t const E = 3;
    int32_t const I = 256;  // inter
    int32_t const H = 1024; // hidden
    SynthRole gate = make_synth_role(E, I, H, 1u);
    SynthRole up = make_synth_role(E, I, H, 2u);
    SynthRole down = make_synth_role(E, H, I, 3u);

    PermAudit perm;
    std::vector<uint8_t> w1, sf1, lin1;
    emit_gemm1(gate.view, up.view, E, I, H, &w1, &sf1, &lin1, &perm);
    sc_check(perm.bijection_errors == 0, "GEMM1 row map is a bijection",
             fmt("(%lld bad)", static_cast<long long>(perm.bijection_errors)));
    sc_check(static_cast<int64_t>(w1.size()) == static_cast<int64_t>(E) * 2 * I * (H / 2) &&
                 static_cast<int64_t>(sf1.size()) ==
                     p2m3::sf_bytes(p2m3::SfLayout::R128c4, static_cast<int64_t>(E) * 2 * I, H),
             "GEMM1 images have the exact contract extents",
             fmt("(w=%zu sf=%zu)", w1.size(), sf1.size()));
    PermAudit ref = perm;
    audit_gemm1_reference(gate.view, up.view, E, I, H, w1, lin1, 1, &ref);
    sc_check(ref.spot_mismatches == 0 && ref.spot_rows > 0,
             "every row matches the parity-derived w31 pairing",
             fmt("(%lld rows, %lld B, %lld bad)", static_cast<long long>(ref.spot_rows),
                 static_cast<long long>(ref.spot_bytes),
                 static_cast<long long>(ref.spot_mismatches)));

    // Negative control: the logical pairing (gate at m, up at m + I) must fail
    // the same audit, otherwise the check has no teeth.
    std::vector<uint8_t> wrong_w(w1.size(), 0), wrong_lin(lin1.size(), 0);
    int64_t const row_bytes = H / 2;
    for (int32_t g = 0; g < E; ++g) {
      for (int32_t m = 0; m < I; ++m) {
        std::memcpy(wrong_w.data() + (static_cast<int64_t>(g) * 2 * I + m) * row_bytes,
                    gate.view.row(g, m), static_cast<size_t>(row_bytes));
        std::memcpy(wrong_w.data() + (static_cast<int64_t>(g) * 2 * I + I + m) * row_bytes,
                    up.view.row(g, m), static_cast<size_t>(row_bytes));
        for (int32_t b = 0; b < H / 32; ++b) {
          wrong_lin[static_cast<size_t>((static_cast<int64_t>(g) * 2 * I + m) * (H / 32) + b)] =
              gate.view.sf_byte(g, m, b);
          wrong_lin[static_cast<size_t>((static_cast<int64_t>(g) * 2 * I + I + m) * (H / 32) + b)] =
              up.view.sf_byte(g, m, b);
        }
      }
    }
    PermAudit neg;
    audit_gemm1_reference(gate.view, up.view, E, I, H, wrong_w, wrong_lin, 1, &neg);
    sc_check(neg.spot_mismatches > 0, "negative control: the logical pairing is rejected",
             fmt("(%lld bad)", static_cast<long long>(neg.spot_mismatches)));

    // GEMM2's A rows are pre-permuted by the same 32-row map as GEMM1's (its
    // own tactic sets mUseShuffledMatrix=1), so the reference audit must read
    // the role through shuffle_row_inv and accept the emitter -- and it is the
    // pre-fix identity audit that must no longer agree with it.
    PermAudit perm2;
    std::vector<uint8_t> w2, sf2, lin2;
    emit_gemm2(down.view, E, H, I, &w2, &sf2, &lin2);
    audit_gemm2_reference(down.view, E, H, I, w2, lin2, 1, &perm2);
    sc_check(perm2.spot_mismatches == 0 && perm2.spot_rows > 0,
             "GEMM2's A rows are pre-permuted by the same 32-row map",
             fmt("(%lld rows, %lld bad)", static_cast<long long>(perm2.spot_rows),
                 static_cast<long long>(perm2.spot_mismatches)));

    // The emitters must be the literal-formula emission, not merely a
    // permutation: compare against the independent reference walk.
    std::vector<uint8_t> const ref_sf1 =
        p2m3::sf_emit_reference(p2m3::SfLayout::R128c4, lin1.data(),
                                static_cast<int64_t>(E) * 2 * I, H);
    std::vector<uint8_t> const ref_sf2 = p2m3::sf_emit_reference(
        p2m3::SfLayout::R128c4, lin2.data(), static_cast<int64_t>(E) * H, I);
    sc_check(ref_sf1 == sf1 && ref_sf2 == sf2,
             "R128c4 images equal the literal-formula reference");
  }

  // ---- D2. the strided (interleaved) form is the same bytes ----------------
  // The DG carrier hands GEMM1's two roles as ONE interleaved image with an
  // expert stride of two roles (native_layout.rs::from_layouts_merged). This
  // check builds exactly that image from the same synthetic slabs and asserts
  // the emitter produces a byte-identical GEMM1 image -- the failure it pins is
  // a measured run, where the roles were read as contiguous and came
  // back empty.
  {
    int32_t const E = 3, I = 256, H = 1024;
    SynthRole gate = make_synth_role(E, I, H, 1u);
    SynthRole up = make_synth_role(E, I, H, 2u);
    int64_t const gate_bytes = static_cast<int64_t>(I) * (H / 2);
    int64_t const tma = static_cast<int64_t>(align_up(I, 4));
    int64_t const packed = div_up(H / 32, 4);
    std::vector<uint8_t> merged_w(static_cast<size_t>(E * 2 * gate_bytes), 0);
    std::vector<uint32_t> merged_sf(static_cast<size_t>(E * 2 * tma * packed), 0u);
    for (int32_t g = 0; g < E; ++g) {
      std::memcpy(merged_w.data() + static_cast<int64_t>(g) * 2 * gate_bytes,
                  gate.w.data() + static_cast<int64_t>(g) * gate_bytes,
                  static_cast<size_t>(gate_bytes));
      std::memcpy(merged_w.data() + static_cast<int64_t>(g) * 2 * gate_bytes + gate_bytes,
                  up.w.data() + static_cast<int64_t>(g) * gate_bytes,
                  static_cast<size_t>(gate_bytes));
      for (int64_t p = 0; p < packed; ++p) {
        for (int64_t m = 0; m < tma; ++m) {
          int64_t const at = static_cast<int64_t>(g) * 2 * tma * packed + p * 2 * tma + m;
                    merged_sf[static_cast<size_t>(at)] =
              gate.sf[static_cast<size_t>((static_cast<int64_t>(g) * packed + p) * tma + m)];
          merged_sf[static_cast<size_t>(at + tma)] =
              up.sf[static_cast<size_t>((static_cast<int64_t>(g) * packed + p) * tma + m)];
        }
      }
    }
    DgTrtllmFp4Role rg{};
    rg.weight = merged_w.data();
    rg.sf_words = merged_sf.data();
    rg.rows = I;
    rg.cols = H;
    rg.packed_sf_k = static_cast<int32_t>(packed);
    rg.weight_expert_stride = 2 * gate_bytes;
    rg.weight_row_stride = H / 2;
    rg.sf_expert_stride = 2 * tma * packed;
    rg.sf_word_stride = 2 * tma;
    rg.sf_row_stride = 1;
    DgTrtllmFp4Role ru = rg;
    ru.weight = static_cast<uint8_t const*>(rg.weight) + gate_bytes;
    ru.sf_words = static_cast<uint32_t const*>(rg.sf_words) + tma;
    auto view = [](DgTrtllmFp4Role const& r) {
      RoleView v;
      v.weight = static_cast<uint8_t const*>(r.weight);
      v.sf = static_cast<uint32_t const*>(r.sf_words);
      v.rows = r.rows;
      v.cols = r.cols;
      v.packed_sf_k = r.packed_sf_k;
      v.w_expert = r.weight_expert_stride;
      v.w_row = r.weight_row_stride;
      v.sf_expert = r.sf_expert_stride;
      v.sf_word = r.sf_word_stride;
      v.sf_row = r.sf_row_stride;
      return v;
    };
    PermAudit pa;
    std::vector<uint8_t> sw, ssf, slin;
    emit_gemm1(view(rg), view(ru), E, I, H, &sw, &ssf, &slin, &pa);
    PermAudit pr;
    std::vector<uint8_t> cw, csf, clin;
    emit_gemm1(gate.view, up.view, E, I, H, &cw, &csf, &clin, &pr);
    sc_check(sw == cw && ssf == csf && pa.bijection_errors == 0,
             "an interleaved gate|up image with role strides emits the same GEMM1 image",
             fmt("(w %zu vs %zu, sf %zu vs %zu)", sw.size(), cw.size(), ssf.size(), csf.size()));
    int64_t const role_span = (static_cast<int64_t>(E - 1) * 2 + 1) * gate_bytes;
    sc_check(view(rg).weight_span(E) == role_span && view(ru).weight_span(E) == role_span &&
                 gate_bytes + view(ru).weight_span(E) ==
                     static_cast<int64_t>(merged_w.size()),
             "the strided views tile the interleaved image",
             fmt("(gate %lld, up %lld, image %zu)",
                 static_cast<long long>(view(rg).weight_span(E)),
                 static_cast<long long>(view(ru).weight_span(E)), merged_w.size()));
  }

  // ---- D3. GEMM2's A row order is the vendored 32-row shuffle -------------
  // GEMM2's pinned tactic (config[2742]) sets mUseShuffledMatrix=1 and
  // mEpilogueTileM=128, i.e. the 32-row block of the vendored
  // srcToDstBlk32RowMap, so the CALLER must pre-permute the A rows exactly as
  // for GEMM1 (vendored GemmOptions.h:639-641/998-1008/1013-1019,
  // BatchedGemmInterface.h:296-298). Emitting the identity order instead left
  // d_c2's hidden channels permuted inside every 32-row group: same magnitude,
  // no NaN, wrong content.
  //
  // T1 anchors the map the emitter ACTUALLY produces against the vendored
  // vector; T2 walks a synthetic down role whose row i is filled with i and
  // asserts image[shuffle_row(m)] == m for weight bytes AND scale bytes. Both
  // negative controls are the pre-fix behaviour: the inverse map in T1 and the
  // identity image in T2, so neither can pass by construction.
  {
    // The vendored vector in source order (GemmOptions.h:998-1008):
    //   srcToDstBlk32RowMap[src] = 8*(src%4) + src/4, tiled in 32-row groups.
    constexpr int32_t kVendored[32] = {0,  8,  16, 24, 1,  9,  17, 25, 2,  10, 18,
                                       26, 3,  11, 19, 27, 4,  12, 20, 28, 5,  13,
                                       21, 29, 6,  14, 22, 30, 7,  15, 23, 31};

    // T1: one expert, 32 rows, 64 columns (two scale blocks per row).
    int32_t const H1 = 32, I1 = 64;
    SynthRole one = make_index_role(1, H1, I1);
    std::vector<uint8_t> t1w, t1sf, t1lin;
    emit_gemm2(one.view, 1, H1, I1, &t1w, &t1sf, &t1lin);
    int64_t const t1_row_bytes = I1 / 2;
    std::vector<int32_t> emitted(32, -1);
    int64_t duplicate_hits = 0;
    for (int32_t p = 0; p < 32; ++p) {
      int32_t const m = t1w[static_cast<size_t>(p) * t1_row_bytes];
      if (m < 0 || m >= 32 || emitted[static_cast<size_t>(m)] >= 0) {
        ++duplicate_hits;
        continue;
      }
      emitted[static_cast<size_t>(m)] = p;
    }
    int64_t t1_bad = 0;
    int64_t negative_bad = 0;
    char map_text[256];
    int map_len = 0;
    for (int32_t i = 0; i < 32; ++i) {
      int32_t const got = emitted[static_cast<size_t>(i)];
      if (got != kVendored[i]) ++t1_bad;
      // Negative control: using the INVERSE as the forward map is what a
      // wrong-direction fix (or the pre-fix identity, for most rows) produces.
      if (static_cast<int32_t>(shuffle_row_inv(i)) == kVendored[i]) ++negative_bad;
      map_len += std::snprintf(map_text + map_len, sizeof(map_text) - static_cast<size_t>(map_len),
                               "%s%d", i == 0 ? "" : ",", got);
    }
    std::printf("  AUDIT_GEMM2_ROW_MAP src_to_dst=%s\n", map_text);
    sc_check(duplicate_hits == 0 && t1_bad == 0,
             "T1 emitted 32-entry map == vendored srcToDstBlk32RowMap",
             fmt("(bad=%lld, duplicate=%lld)", static_cast<long long>(t1_bad),
                 static_cast<long long>(duplicate_hits)));
    sc_check(negative_bad > 0,
             "T1 negative control: the inverse map is NOT the vendored map",
             fmt("(%lld of 32 entries differ)", static_cast<long long>(32 - negative_bad)));

    // T2: three experts, 256 rows, 256 columns, so a row index fits one byte
    // and eight 32-row groups are covered per expert.
    int32_t const E2 = 3, H2 = 256, I2 = 256;
    SynthRole idx = make_index_role(E2, H2, I2);
    std::vector<uint8_t> iw, isf, ilin;
    emit_gemm2(idx.view, E2, H2, I2, &iw, &isf, &ilin);
    RowOrderMismatch const good = count_row_order_mismatches(iw, ilin, E2, H2, I2);
    sc_check(good.weight == 0 && good.scale == 0,
             "T2 image[shuffle_row(m)] == m (weight bytes and scale bytes)",
             fmt("(%lld weight rows, %lld scale rows bad)",
                 static_cast<long long>(good.weight), static_cast<long long>(good.scale)));

    // The identity image IS what the pre-fix emitter produced (physical row p
    // carried down.row(p), and down's row p reads back as p).
    int64_t const row_bytes2 = I2 / 2;
    int64_t const blocks2 = I2 / 32;
    std::vector<uint8_t> idw(static_cast<size_t>(static_cast<int64_t>(E2) * H2 * row_bytes2), 0);
    std::vector<uint8_t> idlin(static_cast<size_t>(static_cast<int64_t>(E2) * H2 * blocks2), 0);
    for (int32_t g = 0; g < E2; ++g) {
      for (int32_t p = 0; p < H2; ++p) {
        int64_t const at = static_cast<int64_t>(g) * H2 + p;
        std::memset(idw.data() + at * row_bytes2, p, static_cast<size_t>(row_bytes2));
        std::memset(idlin.data() + at * blocks2, p, static_cast<size_t>(blocks2));
      }
    }
    RowOrderMismatch const pre_fix = count_row_order_mismatches(idw, idlin, E2, H2, I2);
    sc_check(pre_fix.weight > 0 && pre_fix.scale > 0,
             "T2 negative control: the identity (pre-fix) image is rejected",
             fmt("(%lld weight rows, %lld scale rows bad)",
                 static_cast<long long>(pre_fix.weight), static_cast<long long>(pre_fix.scale)));
  }

  // ---- E. the linear activation-scale contract ---------------------------
  {
    int64_t const T = 64, H = 4096;
    std::vector<uint8_t> lin(static_cast<size_t>(T * (H / 32)), 120);
    std::vector<uint8_t> packed(static_cast<size_t>(T * (H / 32)), 120);
    p2m3::ActScaleCheck const a = p2m3::check_activation_scale(
        T, H, p2m3::ActScaleBuffer{lin.data(), static_cast<int64_t>(lin.size()),
                                   p2m3::SfBufferKind::Linear, H / 32});
    sc_check(a.accepted() && a.vec_size == 32, "linear [T, K/32] accepted (vec_size 32)",
             a.detail);
    p2m3::ActScaleCheck const b = p2m3::check_activation_scale(
        T, H, p2m3::ActScaleBuffer{packed.data(), static_cast<int64_t>(packed.size()),
                                   p2m3::SfBufferKind::EnginePackedWords128, 4});
    sc_check(b.verdict == p2m3::ActScaleVerdict::RejectLayout,
             "the engine's packed-word buffer is rejected by layout", b.detail);
    std::vector<uint8_t> swz(static_cast<size_t>(p2m3::sf_bytes(p2m3::SfLayout::R128c4, T, H)), 0);
    p2m3::ActScaleCheck const c = p2m3::check_activation_scale(
        T, H, p2m3::ActScaleBuffer{swz.data(), static_cast<int64_t>(swz.size()),
                                   p2m3::SfBufferKind::R128c4, H / 32});
    sc_check(c.verdict == p2m3::ActScaleVerdict::RejectSize,
             "an R128c4-padded buffer at t64 is rejected by size", c.detail);
    p2m3::ActScaleCheck const d = p2m3::check_activation_scale(
        T, H, p2m3::ActScaleBuffer{lin.data(), static_cast<int64_t>(lin.size()),
                                   p2m3::SfBufferKind::Linear, H / 32 + 1});
    sc_check(d.verdict == p2m3::ActScaleVerdict::RejectStride,
             "a non-contiguous row stride is rejected", d.detail);
  }

  // ---- F. the f32 quantiser twin agrees with the proven bf16 one ----------
  // Values that are exact in bf16 must produce identical E4M3 bytes and scale
  // bytes on both twins, which is what makes the new f32 entry safe to use on
  // the engine's f32 receive buffer.
  {
    int64_t const rows = 6, cols = 128;
    std::vector<float> f(static_cast<size_t>(rows * cols));
    std::vector<uint16_t> b(static_cast<size_t>(rows * cols));
    for (int64_t i = 0; i < rows * cols; ++i) {
      float const v = static_cast<float>((static_cast<int32_t>(i * 37) % 511) - 255) / 64.0f;
      f[static_cast<size_t>(i)] = v;
      uint32_t const bits = [&] {
        uint32_t u = 0;
        std::memcpy(&u, &v, sizeof(u));
        return (u + 0x8000u) & 0xFFFF0000u;  // RNE to bf16
      }();
      b[static_cast<size_t>(i)] = static_cast<uint16_t>(bits >> 16);
    }
    std::vector<uint8_t> qf, sff, qb, sfb;
    p2m3::quantize_act_f32_cpu(f.data(), rows, cols, p2m3::SfLayout::Linear, rows, &qf, &sff);
    p2m3::quantize_act_cpu(b.data(), rows, cols, p2m3::SfLayout::Linear, rows, &qb, &sfb);
    sc_check(qf == qb && sff == sfb,
             "f32 twin == bf16 twin on bf16-exact values (E4M3 bytes and E8M0 bytes)");
  }

  // ---- G. buffer extents the plan implies, at the production shape -------
  {
    int32_t const E = 32, H = 4096, I = 2048, RC = 64;
    int32_t const mc = max_ctas_for(RC, 6, E);
    int32_t const rb = mc * kTileN;
    int64_t const bytes_a1 = static_cast<int64_t>(E) * 2 * I * (H / 2);
    int64_t const bytes_sfa1 =
        p2m3::sf_bytes(p2m3::SfLayout::R128c4, static_cast<int64_t>(E) * 2 * I, H);
    int64_t const bytes_a2 = static_cast<int64_t>(E) * H * (I / 2);
    int64_t const bytes_sfa2 =
        p2m3::sf_bytes(p2m3::SfLayout::R128c4, static_cast<int64_t>(E) * H, I);
    int64_t const bytes_c1 = static_cast<int64_t>(rb) * I;
    int64_t const bytes_c2 = static_cast<int64_t>(rb) * H * 2;
    sc_check(bytes_a1 == 268435456 && bytes_sfa1 == 16777216 && bytes_a2 == 134217728 &&
                 bytes_sfa2 == 8388608 && bytes_c1 == 1245184 && bytes_c2 == 4980736,
             "production buffer extents (A1 256 MiB, SfA1 16 MiB, A2 128 MiB, SfA2 8 MiB)",
             fmt("(A1=%lld SfA1=%lld A2=%lld SfA2=%lld C1=%lld C2=%lld)",
                 static_cast<long long>(bytes_a1), static_cast<long long>(bytes_sfa1),
                 static_cast<long long>(bytes_a2), static_cast<long long>(bytes_sfa2),
                 static_cast<long long>(bytes_c1), static_cast<long long>(bytes_c2)));
    int64_t const total_extra = bytes_a1 + bytes_sfa1 + bytes_a2 + bytes_sfa2 +
                                static_cast<int64_t>(RC) * H + static_cast<int64_t>(RC) * (H / 32) +
                                bytes_c1 + sf_c_bytes_for(rb, I) + bytes_c2;
    sc_check(total_extra == 434354176, "armed-lane core device residency is 414.2 MiB",
             fmt("(%lld B)", static_cast<long long>(total_extra)));
  }

  // ---- H. the vendored cubins (size gate; hashes live in the manifest) ---
  {
    std::string const root = resolve_cubin_dir();
    std::string const p1 = join(join(root, kArtifactPrefix), kGemm1Cubin);
    std::string const p2 = join(join(root, kArtifactPrefix), kGemm2Cubin);
    long const s1 = file_size(p1);
    long const s2 = file_size(p2);
    if (root.empty() || s1 < 0 || s2 < 0) {
      std::printf(
          "  [skip] vendored cubins not found (set DG_TRTLLM_FP4_CUBIN_DIR); the manifest gate "
          "is scripts/dsv4/p2-vendor-verify.sh\n");
    } else {
      sc_check(s1 == kGemm1CubinBytes && s2 == kGemm2CubinBytes,
               "vendored GEMM1/GEMM2 cubins carry the pinned byte counts",
               fmt("(gemm1=%ld gemm2=%ld root=%s)", s1, s2, root.c_str()));
    }
  }

  std::printf("-- dg_trtllm_fp4 self-check: %d failure(s)\n", sc_failures);
  return sc_failures;
}
