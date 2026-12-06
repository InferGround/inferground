/* dg_trtllm_fp4_dev.cu - the three device kernels of the trtllm-gen FP4 expert
 * path (P2-M4), plus the CUDA-error-free entry points the host half calls.
 *
 * Compiled by nvcc only, and only under the build switch IG_TRTLLM_FP4=1. The
 * arithmetic of the quantiser is the proven P2-M3 set (dg_trtllm_fp4_mx.h), so
 * the kernel here adds no new rounding rule: it is the same warp-per-block
 * reduction, the same E8M0 byte and the same E4M3 step the lease proof covered,
 * reading f32 instead of bf16 (the engine's receive buffer is f32).
 *
 * None of these launches allocates, reads back or synchronises, so they are
 * capture-legal on the stream they are given.
 *
 * English-only code (gate: scripts/check-code-english.sh).
 */

#include "dg_trtllm_fp4_dev.h"

#include <cuda_runtime.h>

#include "dg_trtllm_fp4_mx.h"

namespace {

__device__ __forceinline__ int32_t div_up_d(int32_t v, int32_t m) { return (v + m - 1) / m; }

// ---------------------------------------------------------------------------
// The tight padded plan. One block, thread 0 walks the experts (<= 1024) to
// prefix the padded offsets, then every thread writes the rows it owns.
//
// The DG masked layout gives every expert `t_cap` capacity rows
// (padded row = expert * t_cap + i); trtllm-gen's dynamic batch instead wants
// each expert's rows CONTIGUOUS and padded only to the token tile
// (padded row = base[expert] + i), because its grid.y is a host-side upper
// bound on the token-dim CTA count and every CTA's row range comes from
// ctaIdxXyToMnLimit. That re-indexing is the whole job: the routing decision
// itself is the engine's, reused through the merged CSR table.
// ---------------------------------------------------------------------------
__global__ void plan_kernel(int32_t const* __restrict__ bounds, int32_t const* __restrict__ ids,
                            int32_t const* __restrict__ counts,
                            int32_t const* __restrict__ dg_src_row, int32_t experts, int32_t t_cap,
                            int32_t max_ctas, int32_t rows, int32_t top_k, int32_t tile_n,
                            int32_t* __restrict__ route_map, int32_t* __restrict__ cta_batch,
                            int32_t* __restrict__ cta_mn_limit, int32_t* __restrict__ nonexit,
                            int32_t* __restrict__ total, int32_t* __restrict__ out_src_row,
                            int32_t* __restrict__ row_live, int64_t* __restrict__ stat) {
  // skips / out_of_range are BLOCK totals, not per-thread samples: every thread
  // folds its own hits in with atomicAdd on these two shared slots, and thread 0
  // publishes the totals after the barrier below. Before this fix they were
  // per-thread locals and only thread 0's copies reached stat[5]/stat[6], while
  // the top_k*rows entries are strided across blockDim.x threads -- so a log
  // line reading out_of_range=0 was ONE thread's sample (1/blockDim of the
  // table) and is not evidence that the merged table was intact. Historical
  // EXPERT_TRTLLM_SELFCHECK lines must not be read as a table-integrity proof
  // for that reason.
  __shared__ int32_t sh_skips;
  __shared__ int32_t sh_out_of_range;
  extern __shared__ int32_t shared[];  // bases[experts] | scratch
  int32_t* bases = shared;
  if (threadIdx.x == 0) {
    sh_skips = 0;
    sh_out_of_range = 0;
    int32_t base = 0;
    int32_t cta = 0;
    int64_t real_rows = 0;
    int64_t sum_counts = 0;
    for (int32_t g = 0; g < experts; ++g) {
      int32_t const n = counts[g];
      int32_t const padded = div_up_d(n, tile_n) * tile_n;
      bases[g] = base;
      for (int32_t i = 0; i < padded / tile_n; ++i) {
        cta_batch[cta] = g;
        int32_t const lim = (i + 1) * tile_n < n ? (i + 1) * tile_n : n;
        // MnLimit is an absolute padded-row index: the epilogue's guard stops
        // before the padding rows inside the last tile of an expert.
        cta_mn_limit[cta] = base + lim;
        ++cta;
      }
      base += padded;
      real_rows += n;
      sum_counts += n;
    }
    // CTA entries past the active count are never read (the kernel early-exits
    // on ctaIdx >= numNonExitingCtas), so they stay zero.
    for (int32_t c = cta; c < max_ctas; ++c) {
      cta_batch[c] = 0;
      cta_mn_limit[c] = 0;
    }
    nonexit[0] = cta;
    total[0] = base;
    stat[0] = sum_counts;
    stat[1] = base;
    stat[2] = cta;
    stat[3] = base;
    atomicAdd(reinterpret_cast<unsigned long long*>(&stat[4]), 1ull);
  }
  __syncthreads();
  // routeMap: padded row -> receive row. Padding rows carry 0 (never gathered,
  // because ctaIdxXyToMnLimit stops before them, but they must stay legal).
  for (int32_t g = 0; g < experts; ++g) {
    int32_t const n = counts[g];
    int32_t const padded = div_up_d(n, tile_n) * tile_n;
    int32_t const base = bases[g];
    int32_t const lo = bounds[g];
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < padded;
         i += static_cast<int32_t>(blockDim.x)) {
      route_map[base + i] = i < n ? ids[lo + i] : 0;
    }
  }
  // src_row: the finalize reads src[src_row[s*rows + r]] for receive row r and
  // slot s, so each entry must point into THE EXPERT THAT SLOT s SELECTED --
  // `dg_src_row` already carries it (`v = expert * t_cap + i`), and the expert
  // comes from v, NOT from whichever bucket we happen to be walking. Writing it
  // inside the per-expert loop above (v1) used the loop's `bases[g]` for every
  // slot of a row, which pointed the other slots into the wrong expert block --
  // and, near the end of the padded range, past it. That is the numeric break
  // a measured run shipped: correct timings, wrong output.
  for (int32_t j = static_cast<int32_t>(threadIdx.x); j < top_k * rows;
       j += static_cast<int32_t>(blockDim.x)) {
    int32_t const v = dg_src_row[j];
    if (v >= 0) {
      int32_t const g = v / t_cap;
      if (g < experts) {
        out_src_row[j] = bases[g] + (v % t_cap);
      } else {
        // A source row naming an expert outside the local range is a genuine
        // table corruption, not a merge artefact.
        out_src_row[j] = -1;
        atomicAdd(&sh_out_of_range, 1);
      }
    } else {
      // The DG masked table itself leaves this slot with no padded row when the
      // router picked the same expert twice in one receive row: the merged
      // bucket carries that (row, expert) pair once, so the second slot has no
      // row of its own. The DG finalize sees exactly the same -1 here (it reads
      // this table), so the armed path must preserve the sentinel and let the
      // accumulate skip it -- writing row 0 instead would add an unrelated
      // expert row's contribution with this slot's weight.
      out_src_row[j] = -1;
      atomicAdd(&sh_skips, 1);
    }
  }
  // Liveness per RECEIVE row: a row the plan mapped (any slot has a padded row).
  // The gate must compare only these, or it compares rows the lane never routed
  // (the fixed-recv capacity is larger than the real receive).
  __syncthreads();
  for (int32_t r = static_cast<int32_t>(threadIdx.x); r < rows;
       r += static_cast<int32_t>(blockDim.x)) {
    int32_t live = 0;
    for (int32_t s = 0; s < top_k; ++s) {
      if (dg_src_row[s * rows + r] >= 0) live = 1;
    }
    if (row_live != nullptr) row_live[r] = live;
    if (live) atomicAdd(reinterpret_cast<unsigned long long*>(&stat[8]), 1ull);
  }
  if (threadIdx.x == 0 && stat != nullptr) {
    // stat[5]/stat[6] are the block-wide totals published above; stat[7]/stat[9]
    // are host-known inputs/derived values, written here so a reader can check
    // that the plan and the launch used the same `rows`.
    stat[5] = sh_skips;
    stat[6] = sh_out_of_range;
    stat[7] = rows;
    stat[9] = max_ctas;
  }
}

__global__ void bump_kernel(int64_t* __restrict__ p) {
  atomicAdd(reinterpret_cast<unsigned long long*>(p), 1ull);
}

__global__ void zero_i64_kernel(int64_t* __restrict__ p, int n) {
  int const i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < n) p[i] = 0;
}

// Top-1 decision agreement of the two expert results: one BLOCK per live receive
// row, the argmax over the hidden dimension of `got` and of `ref`. A row agrees
// when the two indices are equal, so the host reports `top1 = match / rows` next
// to the relative RMS.
//
// WHAT THIS IS AND IS NOT: this gate compares the expert segment, which is
// earlier than the logits, so the decision is the per-row argmax of the hidden
// vector, NOT the vocabulary top-1 (the two-arm logits gate answers that one).
// Ties resolve to the smaller index on both sides, so the comparison is
// deterministic; a NaN never wins a max, so a broken side cannot match by
// accident.
__global__ void top1_kernel(float const* __restrict__ got, float const* __restrict__ ref,
                            int32_t rows, int32_t dim, int32_t const* __restrict__ row_live,
                            int64_t* __restrict__ acc) {
  int32_t const r = static_cast<int32_t>(blockIdx.x);
  if (r >= rows) return;
  if (row_live != nullptr && row_live[r] == 0) return;
  __shared__ float s_val_a[256];
  __shared__ float s_val_b[256];
  __shared__ int32_t s_idx_a[256];
  __shared__ int32_t s_idx_b[256];
  float best_a = -INFINITY, best_b = -INFINITY;
  int32_t ia = 0, ib = 0;
  for (int32_t i = static_cast<int32_t>(threadIdx.x); i < dim; i += static_cast<int32_t>(blockDim.x)) {
    float const a = got[static_cast<int64_t>(r) * dim + i];
    float const b = ref[static_cast<int64_t>(r) * dim + i];
    if (a > best_a) {
      best_a = a;
      ia = i;
    }
    if (b > best_b) {
      best_b = b;
      ib = i;
    }
  }
  s_val_a[threadIdx.x] = best_a;
  s_val_b[threadIdx.x] = best_b;
  s_idx_a[threadIdx.x] = ia;
  s_idx_b[threadIdx.x] = ib;
  __syncthreads();
  if (threadIdx.x == 0) {
    float va = -INFINITY, vb = -INFINITY;
    int32_t ta = 0, tb = 0;
    for (int32_t t = 0; t < static_cast<int32_t>(blockDim.x); ++t) {
      if (s_val_a[t] > va || (s_val_a[t] == va && s_idx_a[t] < ta)) {
        va = s_val_a[t];
        ta = s_idx_a[t];
      }
      if (s_val_b[t] > vb || (s_val_b[t] == vb && s_idx_b[t] < tb)) {
        vb = s_val_b[t];
        tb = s_idx_b[t];
      }
    }
    atomicAdd(reinterpret_cast<unsigned long long*>(&acc[39]), 1ull);
    if (ta == tb) atomicAdd(reinterpret_cast<unsigned long long*>(&acc[38]), 1ull);
  }
}

// Numeric gate: compare the padded bf16 output of the last launch against the
// DG chain's f32 accumulator for the same layer and step. Padded rows have no
// reference row and are skipped by the caller passing `rows` = receive rows.
__global__ void gate_kernel(float const* __restrict__ got, float const* __restrict__ ref,
                            int32_t rows, int32_t dim, float tol_abs, float tol_rel,
                            int32_t const* __restrict__ row_live, int64_t* __restrict__ acc) {
  int32_t const r = static_cast<int32_t>(blockIdx.y);
  if (r >= rows) return;
  // Only rows the plan mapped carry an armed result; the rest are the
  // fixed-recv capacity's padding and belong to neither side of the comparison.
  if (row_live != nullptr && row_live[r] == 0) {
    if (blockIdx.x == 0 && threadIdx.x == 0 && blockIdx.y == 0) {
      atomicAdd(reinterpret_cast<unsigned long long*>(&acc[26]), 1ull);
    }
    return;
  }
  __shared__ int64_t s_exact;
  __shared__ int64_t s_within;
  __shared__ int64_t s_over;
  __shared__ float s_max;
  __shared__ float s_d2;
  __shared__ float s_b2;
  if (threadIdx.x == 0) {
    s_exact = 0;
    s_within = 0;
    s_over = 0;
    s_max = 0.0f;
    s_d2 = 0.0f;
    s_b2 = 0.0f;
  }
  __syncthreads();
  float local_max = 0.0f;
  float local_d2 = 0.0f;
  float local_b2 = 0.0f;
  int64_t local_exact = 0, local_within = 0, local_over = 0;
  for (int32_t i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x); i < dim;
       i += static_cast<int32_t>(blockDim.x * gridDim.x)) {
    float const a = got[static_cast<int64_t>(r) * dim + i];
    float const b = ref[static_cast<int64_t>(r) * dim + i];
    float const d = a - b;
    float const ad = fabsf(d);
    if (ad > local_max) local_max = ad;
    local_d2 += d * d;
    local_b2 += b * b;
    if (ad == 0.0f) {
      ++local_exact;
    } else if (ad <= tol_abs + tol_rel * fabsf(b)) {
      ++local_within;
    } else {
      ++local_over;
    }
  }
  atomicAdd(reinterpret_cast<unsigned long long*>(&s_exact), (unsigned long long)local_exact);
  atomicAdd(reinterpret_cast<unsigned long long*>(&s_within), (unsigned long long)local_within);
  atomicAdd(reinterpret_cast<unsigned long long*>(&s_over), (unsigned long long)local_over);
  atomicMax(reinterpret_cast<unsigned int*>(&s_max), __float_as_uint(local_max));
  atomicAdd(&s_d2, local_d2);
  atomicAdd(&s_b2, local_b2);
  __syncthreads();
  if (threadIdx.x == 0) {
    atomicAdd(reinterpret_cast<unsigned long long*>(&acc[2]), (unsigned long long)s_exact);
    atomicAdd(reinterpret_cast<unsigned long long*>(&acc[3]), (unsigned long long)s_over);
    atomicMax(reinterpret_cast<unsigned int*>(&acc[0]), __float_as_uint(s_max));
    // The denominator of the per-element evidence is the SAME population as the
    // numerator: exact + within + over is every element this row's blocks saw.
    atomicAdd(reinterpret_cast<unsigned long long*>(&acc[1]),
              (unsigned long long)(s_exact + s_within + s_over));
    atomicAdd(reinterpret_cast<unsigned long long*>(&acc[22]), (unsigned long long)s_within);
    // The two sums for the relative-RMS criterion (float slots 24/25).
    atomicAdd(reinterpret_cast<float*>(&acc[24]), s_d2);
    atomicAdd(reinterpret_cast<float*>(&acc[25]), s_b2);
    if (blockIdx.x == 0) {
      // One row per (call, row) with blockIdx.x == 0, and one call per
      // (blockIdx.x == 0, blockIdx.y == 0): the population is then
      //   compared == gate_rows * hidden   and   gate_rows == gate_calls * rows
      // both of which the host asserts before judging anything.
      atomicAdd(reinterpret_cast<unsigned long long*>(&acc[23]), 1ull);
      if (blockIdx.y == 0) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&acc[4]), 1ull);
      }
    }
  }
}


// ---------------------------------------------------------------------------
// GEMM1 self-dot: the reference implementation of one output element, computed
// from the very bytes the kernel reads. This is the bisect that separates "the
// kernel is fed the wrong bytes/layout" from "the bytes themselves are wrong".
//
// GEMM1 is the fused gate|up GEMM: pre-activation channel pair (2c, 2c+1) of the
// expert's 2*inter rows activates to output channel c, and the kernel stores the
// activated value as one E4M3 byte with an R8c4 scale. Both halves are
// recomputed here in f64 from the E4M3 activation + block-32 scales and the
// E4M3 weight image + R128c4 scales.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float e4m3_bits_to_f32_dev(uint32_t b) {
  int32_t const sign = (b >> 7) & 1;
  int32_t const exp = (b >> 3) & 0xF;
  int32_t const mant = b & 0x7;
  float v;
  if (exp == 0) {
    v = static_cast<float>(mant) * 0x1p-9f;
  } else if (exp == 15 && mant == 7) {
    v = nanf("");
  } else {
    v = (1.0f + mant * 0.125f) * exp2f(static_cast<float>(exp - 7));
  }
  return sign ? -v : v;
}

__device__ __forceinline__ float e8m0_dev(uint32_t b) { return exp2f(static_cast<float>(b) - 127.0f); }

// E2M1 (OCP mxfp4) nibble -> float: sign, 2-bit exponent, 1-bit mantissa, and no
// NaN/Inf codes at all. `0x7` is +6, `0xf` is -6.
__device__ __forceinline__ float e2m1_nibble_dev(uint32_t n) {
  uint32_t const s = (n >> 3) & 1u;
  uint32_t const e = (n >> 1) & 3u;
  uint32_t const m = n & 1u;
  float v;
  if (e == 0u) {
    v = 0.5f * static_cast<float>(m);
  } else {
    v = (1.0f + 0.5f * static_cast<float>(m)) * exp2f(static_cast<float>(e) - 1.0f);
  }
  return s ? -v : v;
}

// Diagnostics for one reference dot product: how many terms were non-finite and
// the first one, so a NaN never comes back unexplained. Filled by refdot().
struct RefDot {
  double sum;       // sum over the FINITE terms
  int32_t n_terms;  // total terms visited
  int32_t n_nonfinite;
  int32_t n_sf255;  // E8M0 scale bytes == 255 (exp2f(128) overflows to inf)
  int32_t n_code_nan;  // E4M3 0x7f/0xff
  int32_t first_k, first_acode, first_wcode, first_asf, first_wsf;
};

__device__ double selfdot_one(uint8_t const* __restrict__ act, uint8_t const* __restrict__ asf,
                              int64_t act_row, int32_t channel, int32_t hidden,
                              uint8_t const* __restrict__ w1, uint8_t const* __restrict__ w1sf,
                              int32_t swap, RefDot* d) {
  double acc = 0.0;
  int32_t const kblocks = hidden / 32;
  for (int32_t kb = 0; kb < kblocks; ++kb) {
    uint32_t const asf_b = asf[act_row * kblocks + kb];
    uint32_t const wsf_b = w1sf[p2m3::sf_offset(p2m3::SfLayout::R128c4, channel, kb, 128, hidden,
                                               p2m3::kSfBlock)];
    float const sa = e8m0_dev(asf_b);
    float const sw = e8m0_dev(wsf_b);
    if (asf_b == 255u) ++d->n_sf255;
    if (wsf_b == 255u) ++d->n_sf255;
    uint8_t const* a = act + act_row * hidden + static_cast<int64_t>(kb) * 32;
    // The weight row is FP4-PACKED: hidden/2 bytes per row, two E2M1 values per
    // byte. `swap` picks which nibble is the even k, so one launch settles the
    // packing convention against the kernel's own value.
    uint8_t const* wrow =
        w1 + static_cast<int64_t>(channel) * (hidden / 2) + static_cast<int64_t>(kb) * 16;
    for (int j = 0; j < 32; ++j) {
      uint32_t const ab = a[j];
      uint32_t const packed_byte = wrow[j >> 1];
      bool const high = ((j & 1) != 0) != (swap != 0);
      uint32_t const nib = high ? ((packed_byte >> 4) & 0xFu) : (packed_byte & 0xFu);
      uint32_t const wb = nib;
      double const term = static_cast<double>(e4m3_bits_to_f32_dev(ab) * sa) *
                          static_cast<double>(e2m1_nibble_dev(wb) * sw);
      ++d->n_terms;
      if ((ab & 0x7Fu) == 0x7Fu) ++d->n_code_nan;
      if (!(term == term) || term - term != 0.0) {
        if (d->n_nonfinite == 0) {
          d->first_k = kb * 32 + j;
          d->first_acode = static_cast<int32_t>(ab);
          d->first_wcode = static_cast<int32_t>(wb);
          d->first_asf = static_cast<int32_t>(asf_b);
          d->first_wsf = static_cast<int32_t>(wsf_b);
        }
        ++d->n_nonfinite;
        continue;  // never poison the sum
      }
      acc += term;
    }
  }
  return acc;
}

__global__ void selfdot_kernel(uint8_t const* __restrict__ act, uint8_t const* __restrict__ asf,
                               int64_t act_row, int32_t expert, int32_t channel, int32_t hidden,
                               int32_t inter, uint8_t const* __restrict__ w1,
                               uint8_t const* __restrict__ w1sf, uint8_t const* __restrict__ c1,
                               uint8_t const* __restrict__ c1sf, int32_t padded_row,
                               float* __restrict__ out, int32_t* __restrict__ diag,
                               int32_t a_swap) {
  int32_t const base_ch = expert * 2 * inter + 2 * channel; /* (up, gate) pair */
  RefDot du{0.0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  RefDot dg{0.0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  int32_t const swap = a_swap;
  float const up = static_cast<float>(selfdot_one(act, asf, act_row, base_ch, hidden, w1, w1sf, swap, &du));
  float const gate =
      static_cast<float>(selfdot_one(act, asf, act_row, base_ch + 1, hidden, w1, w1sf, swap, &dg));
  if (diag != nullptr) {
    diag[0] = du.n_terms;
    diag[1] = du.n_nonfinite;
    diag[2] = du.n_sf255;
    diag[3] = du.n_code_nan;
    diag[4] = du.first_k;
    diag[5] = du.first_acode;
    diag[6] = du.first_wcode;
    diag[7] = du.first_asf;
    diag[8] = du.first_wsf;
    diag[9] = dg.n_nonfinite;
    diag[10] = dg.n_sf255;
    diag[11] = dg.n_code_nan;
  }
  // The fused gated activation the kernel applies: x0 = the even physical row
  // (up), x1 = the odd one (gate) -> silu(gate) * up.
  float const silu_gate = gate / (1.0f + expf(-gate));
  float const ref_act = silu_gate * up;                 /* silu(gate) * up */
  float const ref = ref_act;                            /* the reference IS this */
  int32_t const c1_byte = c1[static_cast<int64_t>(padded_row) * inter + channel];
  float const sc = e8m0_dev(c1sf[p2m3::sf_offset(p2m3::SfLayout::R8c4, padded_row,
                                                channel / 32, 8, inter, p2m3::kSfBlock)]);
  out[0] = static_cast<float>(c1_byte) * sc; /* the kernel's activated, quantised value */
  out[1] = ref;                              /* the reference from the same bytes */
  out[5] = sc;                               /* the R8c4 output scale this row used */
  out[6] = ref_act;                          /* silu(gate) * up, printed separately */
  out[2] = static_cast<float>(c1_byte);      /* the raw byte, for reading the scale */
  out[3] = up;
  out[4] = gate;
}

// ---------------------------------------------------------------------------
// The probe: reduce the REAL buffers so a lease line says what the numbers are.
// Four small kernels, all accumulating into one device counter array -- no
// readback, so the whole thing is legal inside a captured step.
// ---------------------------------------------------------------------------
__global__ void probe_e4m3_kernel(uint8_t const* __restrict__ p, int64_t n, int64_t* __restrict__ c) {
  int64_t const i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t const stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  int64_t nonfinite = 0, zeros = 0;
  uint32_t mx = 0;
  for (int64_t at = i; at < n; at += stride) {
    uint32_t const b = p[at];
    if (b == 0x7Fu || b == 0xFFu) ++nonfinite;
    if (b == 0) ++zeros;
    if (b > mx) mx = b;
  }
  if (nonfinite) atomicAdd(reinterpret_cast<unsigned long long*>(&c[0]), (unsigned long long)nonfinite);
  if (zeros) atomicAdd(reinterpret_cast<unsigned long long*>(&c[1]), (unsigned long long)zeros);
  atomicMax(reinterpret_cast<unsigned int*>(&c[2]), mx);
}

__global__ void probe_sf_kernel(uint8_t const* __restrict__ p, int64_t n, int64_t* __restrict__ c) {
  int64_t const i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t const stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  int64_t zero = 0, one = 0, ff = 0, sum = 0;
  for (int64_t at = i; at < n; at += stride) {
    uint32_t const b = p[at];
    if (b == 0) ++zero;
    if (b == 127) ++one;
    if (b == 255) ++ff;
    sum += b;
  }
  if (zero) atomicAdd(reinterpret_cast<unsigned long long*>(&c[0]), (unsigned long long)zero);
  if (one) atomicAdd(reinterpret_cast<unsigned long long*>(&c[1]), (unsigned long long)one);
  if (ff) atomicAdd(reinterpret_cast<unsigned long long*>(&c[2]), (unsigned long long)ff);
  if (sum) atomicAdd(reinterpret_cast<unsigned long long*>(&c[3]), (unsigned long long)sum);
}

// NB: `mx` is a BF16 bit pattern; the host widens it (bits << 16) before reading
// it as a float. A measured run printed it raw and a good 1.0 looked
// like the denormal 2.35e-41.
__global__ void probe_bf16_kernel(uint16_t const* __restrict__ p, int64_t n, int64_t* __restrict__ c) {
  int64_t const i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t const stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  int64_t nonfinite = 0, zeros = 0;
  uint32_t mx = 0;
  for (int64_t at = i; at < n; at += stride) {
    uint32_t const bits = p[at];
    if ((bits & 0x7F80u) == 0x7F80u) ++nonfinite;
    if (bits == 0 || bits == 0x8000u) ++zeros;
    uint32_t const abs = bits & 0x7FFFu;
    if (abs > mx) mx = abs;
  }
  if (nonfinite) atomicAdd(reinterpret_cast<unsigned long long*>(&c[0]), (unsigned long long)nonfinite);
  if (zeros) atomicAdd(reinterpret_cast<unsigned long long*>(&c[1]), (unsigned long long)zeros);
  atomicMax(reinterpret_cast<unsigned int*>(&c[2]), mx);
}

// STEP_SAMPLES: copy eight channels of one live row from both sides, plus the
// per-side zero counts, into the counter array. One tiny launch, no allocation.
__global__ void sample_kernel(float const* __restrict__ armed, float const* __restrict__ ref,
                             int32_t rows, int32_t dim, int32_t const* __restrict__ row_live,
                             int64_t* __restrict__ acc) {
  // The counters arrive with acc[27] = 0; the first block claims the first live
  // row, everyone else waits for it to be published.
  __shared__ int32_t s_row;
  if (threadIdx.x == 0) {
    s_row = -1;
    for (int32_t r = 0; r < rows; ++r) {
      if (row_live == nullptr || row_live[r] != 0) { s_row = r; break; }
    }
  }
  __syncthreads();
  int32_t const first = s_row;
  if (first >= 0 && blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
    acc[27] = first;
    for (int32_t c = 0; c < 8 && c < dim; ++c) {
      int64_t const at = static_cast<int64_t>(first) * dim + c;
      uint64_t const a = static_cast<uint64_t>(__float_as_uint(armed[at]));
      uint64_t const b = static_cast<uint64_t>(__float_as_uint(ref[at]));
      acc[28 + c] = static_cast<int64_t>((a << 32) | b);
    }
  }
  int32_t const r = static_cast<int32_t>(blockIdx.y);
  if (r >= rows || (row_live != nullptr && row_live[r] == 0)) return;
  int64_t zero_a = 0, zero_b = 0;
  for (int32_t i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x); i < dim;
       i += static_cast<int32_t>(blockDim.x * gridDim.x)) {
    int64_t const at = static_cast<int64_t>(r) * dim + i;
    if (armed[at] == 0.0f) ++zero_a;
    if (ref[at] == 0.0f) ++zero_b;
  }
  if (zero_a) atomicAdd(reinterpret_cast<unsigned long long*>(&acc[36]), (unsigned long long)zero_a);
  if (zero_b) atomicAdd(reinterpret_cast<unsigned long long*>(&acc[37]), (unsigned long long)zero_b);
}

__global__ void probe_f32_kernel(float const* __restrict__ p, int64_t n, int64_t* __restrict__ c) {
  int64_t const i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t const stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  int64_t nonfinite = 0, zeros = 0;
  uint32_t mx = 0;
  for (int64_t at = i; at < n; at += stride) {
    float const v = p[at];
    if (!isfinite(v)) ++nonfinite;
    if (v == 0.0f) ++zeros;
    uint32_t const abs = __float_as_uint(fabsf(v));
    if (abs > mx) mx = abs;
  }
  if (nonfinite) atomicAdd(reinterpret_cast<unsigned long long*>(&c[0]), (unsigned long long)nonfinite);
  if (zeros) atomicAdd(reinterpret_cast<unsigned long long*>(&c[1]), (unsigned long long)zeros);
  atomicMax(reinterpret_cast<unsigned int*>(&c[2]), mx);
}

// Counter slots (int64, device). Keep in sync with the public header.
enum {
  kProbeGateMax = 0,
  kProbeGateCompared = 1,
  kProbeGateExact = 2,
  kProbeGateOver = 3,
  kProbeGateCalls = 4,
  kProbeActNonfinite = 5,
  kProbeActZeros = 6,
  kProbeActMaxCode = 7,
  kProbeSfZeros = 8,
  kProbeSfOnes = 9,
  kProbeSfMax = 10,
  kProbeSfSum = 11,
  kProbeC1Nonfinite = 12,
  kProbeC1Zeros = 13,
  kProbeC1MaxCode = 14,
  kProbeC2Nonfinite = 15,
  kProbeC2Zeros = 16,
  kProbeC2MaxAbs = 17,
  kProbeAccNonfinite = 18,
  kProbeAccZeros = 19,
  kProbeAccMaxAbs = 20,
  kProbeCalls = 21,
  kProbeGateWithin = 22,
  kProbeGateRows = 23,
  kProbeGateSumD2 = 24, /* float, low 4 bytes of the slot */
  kProbeGateSumB2 = 25, /* float, low 4 bytes of the slot */
  kProbeGateSkippedRows = 26,
  // STEP_SAMPLES block: [27] the sampled row, [28..35] eight packed (armed, ref)
  // pairs of that row, [36]/[37] armed/reference zero counts.
  kProbeSampleRow = 27,
  kProbeSampleFirst = 28,
  kProbeZeroArmed = 36,
  kProbeZeroRef = 37,
  // TOP-1 decision agreement over the same live rows: [38] argmax match,
  // [39] rows compared. top1 = 38 / 39, host-side.
  kProbeTop1Match = 38,
  kProbeTop1Rows = 39,
  kProbeSlots = 40
};

}  // namespace

extern "C" int dg_trtllm_fp4_dev_selfdot(const DgTrtllmFp4SelfDotArgs* a, float* out, void* stream) {
  if (a == nullptr || out == nullptr) return 1;
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  selfdot_kernel<<<1, 1, 0, s>>>(
      static_cast<uint8_t const*>(a->act_e4m3), static_cast<uint8_t const*>(a->act_sf), a->act_row,
      a->expert, a->channel, a->hidden, a->inter, static_cast<uint8_t const*>(a->w1_e4m3),
      static_cast<uint8_t const*>(a->w1_sf), static_cast<uint8_t const*>(a->c1_e4m3),
      static_cast<uint8_t const*>(a->c1_sf), a->padded_row, out,
      static_cast<int32_t*>(a->diag), a->nibble_swap);
  cudaError_t const rc = cudaGetLastError();
  return rc == cudaSuccess ? 0 : static_cast<int>(rc);
}

extern "C" int dg_trtllm_fp4_dev_probe(const DgTrtllmFp4ProbeArgs* a, void* counters, void* stream) {
  if (a == nullptr || counters == nullptr) return 1;
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  auto* c = static_cast<int64_t*>(counters);
  if (a->reset != 0) {
    zero_i64_kernel<<<1, 64, 0, s>>>(c, kProbeSlots);
    if (cudaGetLastError() != cudaSuccess) return 1;
  }
  int const threads = 256;
  auto blocks_for = [](int64_t n) {
    int64_t const b = (n + 255) / 256;
    return static_cast<unsigned>(b < 1 ? 1 : (b > 512 ? 512 : b));
  };
  if (a->act_e4m3 != nullptr && a->rows > 0 && a->hidden > 0) {
    int64_t const n = static_cast<int64_t>(a->rows) * a->hidden;
    probe_e4m3_kernel<<<blocks_for(n), threads, 0, s>>>(
        static_cast<uint8_t const*>(a->act_e4m3), n, c + kProbeActNonfinite);
  }
  if (a->act_sf != nullptr && a->rows > 0 && a->hidden > 0) {
    int64_t const n = static_cast<int64_t>(a->rows) * (a->hidden / 32);
    probe_sf_kernel<<<blocks_for(n), threads, 0, s>>>(
        static_cast<uint8_t const*>(a->act_sf), n, c + kProbeSfZeros);
  }
  if (a->c1_e4m3 != nullptr && a->rows_buf > 0 && a->inter > 0) {
    int64_t const n = static_cast<int64_t>(a->rows_buf) * a->inter;
    probe_e4m3_kernel<<<blocks_for(n), threads, 0, s>>>(
        static_cast<uint8_t const*>(a->c1_e4m3), n, c + kProbeC1Nonfinite);
  }
  if (a->c2_bf16 != nullptr && a->rows_buf > 0 && a->hidden > 0) {
    int64_t const n = static_cast<int64_t>(a->rows_buf) * a->hidden;
    probe_bf16_kernel<<<blocks_for(n), threads, 0, s>>>(
        static_cast<uint16_t const*>(a->c2_bf16), n, c + kProbeC2Nonfinite);
  }
  if (a->accum_f32 != nullptr && a->rows > 0 && a->hidden > 0) {
    int64_t const n = static_cast<int64_t>(a->rows) * a->hidden;
    probe_f32_kernel<<<blocks_for(n), threads, 0, s>>>(
        static_cast<float const*>(a->accum_f32), n, c + kProbeAccNonfinite);
  }
  if (a->ref_f32 != nullptr && a->accum_f32 != nullptr && a->rows > 0) {
    dim3 const grid(16u, static_cast<uint32_t>(a->rows), 1u);
    gate_kernel<<<grid, threads, 0, s>>>(
        static_cast<float const*>(a->accum_f32), static_cast<float const*>(a->ref_f32), a->rows,
        a->hidden, a->tol_abs, a->tol_rel, static_cast<int32_t const*>(a->row_live),
        c + kProbeGateMax);
  }
  if (a->ref_f32 != nullptr && a->accum_f32 != nullptr && a->rows > 0) {
    dim3 const sgrid(4u, static_cast<uint32_t>(a->rows), 1u);
    sample_kernel<<<sgrid, threads, 0, s>>>(static_cast<float const*>(a->accum_f32),
                                            static_cast<float const*>(a->ref_f32), a->rows,
                                            a->hidden, static_cast<int32_t const*>(a->row_live),
                                            c);
    // TOP-1: one block per live row, the decision-level companion of the
    // relative RMS. 256 threads cover a 4096-wide hidden vector in 16 rounds.
    int32_t const top1_block = a->hidden >= 256 ? 256 : (a->hidden > 0 ? a->hidden : 1);
    top1_kernel<<<static_cast<uint32_t>(a->rows), top1_block, 0, s>>>(
        static_cast<float const*>(a->accum_f32), static_cast<float const*>(a->ref_f32), a->rows,
        a->hidden, static_cast<int32_t const*>(a->row_live), c);
  }
  // Count the call itself, device-side (still no readback).
  bump_kernel<<<1, 1, 0, s>>>(c + kProbeCalls);
  cudaError_t const rc = cudaGetLastError();
  return rc == cudaSuccess ? 0 : static_cast<int>(rc);
}


extern "C" int dg_trtllm_fp4_dev_probe_read(const void* counters, int64_t* out, int32_t n) {
  if (counters == nullptr || out == nullptr || n <= 0) return 1;
  cudaError_t const rc = cudaMemcpy(out, counters, sizeof(int64_t) * static_cast<size_t>(n),
                                    cudaMemcpyDeviceToHost);
  return rc == cudaSuccess ? 0 : static_cast<int>(rc);
}

extern "C" int dg_trtllm_fp4_dev_quant(const void* x_f32, void* q, void* sf, int32_t rows,
                                       int32_t cols, void* stream) {
  cudaError_t const rc = p2m3::p2m3_launch_quantize_act_f32(
      static_cast<float const*>(x_f32), static_cast<uint8_t*>(q), static_cast<uint8_t*>(sf), rows,
      cols, rows, p2m3::SfLayout::Linear, reinterpret_cast<cudaStream_t>(stream));
  return rc == cudaSuccess ? 0 : static_cast<int>(rc);
}

extern "C" int dg_trtllm_fp4_dev_plan(const void* bounds, const void* ids, const void* counts,
                                      const void* dg_src_row, int32_t experts, int32_t t_cap,
                                      int32_t max_ctas, int32_t rows, int32_t top_k,
                                      int32_t tile_n, void* route_map, void* cta_batch,
                                      void* cta_mn, void* nonexit, void* total,
                                      void* out_src_row, void* row_live, void* stat,
                                      void* stream) {
  if (experts <= 0 || experts > 1024) return 1;
  // The plan kernel overwrites the per-call stat slots but ACCUMULATES stat[4]
  // and stat[8] with atomicAdd. Without a per-call reset those two would carry
  // the sum of every earlier plan call, and the self check then compares this
  // call's pair count against a cumulative live-row count -- exactly the
  // EXPERT_TRTLLM_SELFCHECK_FAIL (plan_pairs=37 vs plan_live_rows=1566, k=6)
  // seen at step 0. Zero the whole stat block on the same stream first; the
  // assignment slots are rewritten by the kernel anyway.
  cudaError_t const zrc = cudaMemsetAsync(stat, 0, sizeof(int64_t) * 12,
                                          reinterpret_cast<cudaStream_t>(stream));
  if (zrc != cudaSuccess) return static_cast<int>(zrc);
  plan_kernel<<<1, 128, sizeof(int32_t) * static_cast<size_t>(experts),
                reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<int32_t const*>(bounds), static_cast<int32_t const*>(ids),
      static_cast<int32_t const*>(counts), static_cast<int32_t const*>(dg_src_row), experts, t_cap,
      max_ctas, rows, top_k, tile_n, static_cast<int32_t*>(route_map),
      static_cast<int32_t*>(cta_batch), static_cast<int32_t*>(cta_mn),
      static_cast<int32_t*>(nonexit), static_cast<int32_t*>(total),
      static_cast<int32_t*>(out_src_row), static_cast<int32_t*>(row_live),
      static_cast<int64_t*>(stat));
  cudaError_t const rc = cudaGetLastError();
  return rc == cudaSuccess ? 0 : static_cast<int>(rc);
}

