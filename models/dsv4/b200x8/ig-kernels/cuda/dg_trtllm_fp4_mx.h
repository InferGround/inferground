/* P2-M3 numeric layer for the trtllm-gen route-(B) prototype.
 *
 * Three objects, all against the vendored trtllm-gen contract:
 *
 *   1. Block-32 MX quantizer: bf16 [rows, K] -> E4M3 [rows, K] plus one E8M0
 *      byte per 32 consecutive K elements, written either in the linear
 *      [rows, K/32] layout or swizzled. One CPU twin (this header) and one
 *      device kernel (bottom of this header, only under __CUDACC__); both call
 *      the same P2M3_HD arithmetic functions, so the twin cannot drift from
 *      the kernel by construction.
 *
 *   2. Scale-factor layout emitters: Linear, R8c4 and R128c4. The normative
 *      formulas are in the vendored trtllm-gen header
 *      `trtllm/gen/SfLayoutDecl.h:36-69`:
 *        Linear  SF(i,j) at (i, j/b)                    [m, n/b]
 *        R8c4    SF(i,j) at (i/8, (j/b)/4, i%8, (j/b)%4)  [ceil(m/8), ceil(n/b/4), 8, 4]
 *        R128c4  SF(i,j) at (i/128, (j/b)/4, i%32, (i%128)/32, (j/b)%4)
 *                                                        [ceil(m/128), ceil(n/b/4), 32, 4, 4]
 *      There are two host implementations on purpose: `sf_emit` walks the
 *      physical output order and inverts the formula (the production emitter),
 *      `sf_emit_reference` walks (i, j) and applies the formula literally. The
 *      unit test compares them byte for byte plus a bijection check.
 *
 *   3. The linear [T, K/32] activation-scale contract. trtllm-gen derives
 *      vec_size = T*K/numel(hidden_states_scale) and accepts only 32 for
 *      MxE4m3 hidden states (flashinfer
 *      csrc/trtllm_fused_moe_kernel_launcher.cu:2516-2518 and :2568-2580).
 *      `check_activation_scale` reproduces that derivation and adds the two
 *      structural facts the size heuristic cannot see (layout kind and row
 *      stride). See the comment above it for the 128-row-padded case where
 *      the heuristic alone accepts a swizzled buffer.
 *
 * Rounding rules (both are the engine's, not invented here):
 *   - The E8M0 scale byte is the smallest power of two >= amax/448, clamped to
 *     [0, 254], amax <= 0 -> 127: the exact rule of
 *     models/dsv4/b200x8/ig-kernels/cuda/deepgemm/dg_expert_moe_common.h:88-109 and
 *     ig_fp8_act_quant.cu fp8_scale_byte (reused, not retyped, and the test
 *     compares against that header directly).
 *     Independent confirmation of the *rule*:
 *       * flashinfer's own MXFP8 quantizer uses
 *         `float_to_ue8m0_fast`, which its docstring pins to
 *         "__nv_cvt_float_to_e8m0(value, __NV_SATFINITE, cudaRoundPosInf)"
 *         (flashinfer-0.6.16.post3/flashinfer/quantization/
 *          quantization_cute_dsl_utils.py:157-205): exponent plus one when the
 *          mantissa is non-zero, i.e. round toward +inf.
 *       * CUDA's header documents the same conversion as "Input number's
 *         absolute value is rounded to the closest power of two in the
 *         direction specified via rounding" (cuda_fp8.h:357-368); the host
 *         implementation asserts the only legal roundings are cudaRoundZero
 *         and cudaRoundPosInf and maps PosInf to a round-up conversion
 *         (cuda_fp8.hpp:704-740).
 *   - The E4M3 value step is round-to-nearest-even with saturation at +-448
 *     (`__NV_SATFINITE`, `__NV_E4M3`): the engine kernel calls
 *     `__nv_cvt_float_to_fp8(res, __NV_SATFINITE, __NV_E4M3)`
 *     (dg_expert_silu_mul_quant.cu:148) and flashinfer's quantizer issues
 *     `cvt.rn.satfinite.e4m3x2.f32` (quantization_cute_dsl_utils.py:246-310).
 *     The host twin below reimplements that conversion in integer/double
 *     arithmetic; the unit test proves it bit-identical to CUDA's own host
 *     `__nv_cvt_float_to_fp8` over the whole bf16 domain.
 *   - The value is `x / scale` (an exact scaling by a power of two), never
 *     `x * (1/448)`; for a power-of-two scale the two are bit-identical, and
 *     `x / scale` is what the engine kernel does.
 *
 * What this file deliberately does NOT do: decide the per-GEMM layout. The
 * pinned configs say (vendored manifest, probed through the vendored headers):
 *   config[1293] GEMM1: mSfLayoutA=R128c4, mSfLayoutB=Linear, mSfLayoutC=R8c4
 *   config[2742] GEMM2: mSfLayoutA=R128c4, mSfLayoutB=R8c4,   mSfLayoutC=R8c4
 * (C scales are unused when dtype C is Bfloat16, as in GEMM2.) All three
 * layouts are implemented here so the caller picks by config, and the
 * prototype prints the choice.
 *
 * English-only code (gate: scripts/check-code-english.sh).
 */
#ifndef P2_M3_MX_QUANT_H
#define P2_M3_MX_QUANT_H

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#if defined(__CUDACC__)
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#define P2M3_HD __host__ __device__
#else
#define P2M3_HD
#endif

namespace p2m3 {

// ---------------------------------------------------------------------------
// Constants and the trtllm-gen SfLayout enumeration (same integer values, so a
// caller can pass a probed config value through without a translation table).
// ---------------------------------------------------------------------------
constexpr int kSfBlock = 32;              // b: MX block size for MxFP8/MxFP4
constexpr float kE4m3Max = 448.0f;        // ig_fp8_act_quant.cu kE4m3Max
constexpr int kEngineZeroScaleByte = 127; // scale 1.0 for amax <= 0 (engine rule)

enum class SfLayout : int {
  Linear = 0,   // trtllm-gen SfLayout::Linear
  R8c4 = 1,     // trtllm-gen SfLayout::R8c4
  R128c4 = 3,   // trtllm-gen SfLayout::R128c4
};

inline const char* sf_layout_name(SfLayout l) {
  switch (l) {
    case SfLayout::Linear: return "linear";
    case SfLayout::R8c4: return "r8c4";
    case SfLayout::R128c4: return "r128c4";
  }
  return "?";
}

// ---------------------------------------------------------------------------
// bf16 codec. The quantizer consumes the same bf16 bytes the engine's
// activations arrive as, so the block amax is exact.
// ---------------------------------------------------------------------------
P2M3_HD inline float bf16_bits_to_f32(uint16_t b) {
  const uint32_t x = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &x, sizeof(f));
  return f;
}

// ---------------------------------------------------------------------------
// E8M0 rule. Byte = smallest exponent e with 2^(e-127) >= amax/448, clamped to
// [0, 254]; amax <= 0 -> 127. This is dg_expert_moe::fp8_scale_byte and
// ig_fp8_act_quant.cu fp8_scale_byte, operation for operation:
//   target = amax / 448                       (f32 division, div.rn)
//   e      = ceil(log2(target))               (exact bit test, no libm)
//   byte   = clamp(e + 127, 0, 254)
// The subnormal branch below is the engine's, including the fact that the
// clamp turns an underflowed target (amax < 448*2^-149, below the bf16 domain)
// into byte 0. Keeping the division (rather than flashinfer's multiply by
// 1/448) is what makes the byte bit-identical to the engine's existing
// quantizer; for every positive bf16 amax the two forms produce the same byte
// (tested exhaustively over the 32640 positive bf16 values).
// ---------------------------------------------------------------------------
P2M3_HD inline int fp8_ceil_log2_byte(float target) {
  uint32_t bits = 0;
#if defined(__CUDA_ARCH__)
  bits = __float_as_uint(target);
#else
  std::memcpy(&bits, &target, sizeof(bits));
#endif
  const int exp = static_cast<int>((bits >> 23) & 0xFFu);
  const uint32_t mant = bits & 0x7FFFFFu;
  int e;
  if (exp == 0) {
#if defined(__CUDA_ARCH__)
    const int p = 31 - __clz(mant);
#else
    const int p = 31 - __builtin_clz(mant);
#endif
    e = (mant == (1u << p)) ? (p - 149) : (p - 148);
  } else {
    e = (mant == 0u) ? (exp - 127) : (exp - 126);
  }
  e += 127;
  if (e < 0) e = 0;
  if (e > 254) e = 254;
  return e;
}

P2M3_HD inline int fp8_scale_byte(float amax) {
  if (!(amax > 0.0f)) return kEngineZeroScaleByte;
  const float target = amax / kE4m3Max;
  if (!(target > 0.0f)) return 0;  // f32 underflow; see the comment above
  return fp8_ceil_log2_byte(target);
}

// E8M0 byte -> scale, exactly 2^(byte-127). Byte 0 is 2^-127 (the E8M0 encoding
// of the smallest scale), which is what the trtllm-gen kernel multiplies with.
P2M3_HD inline float e8m0_byte_to_scale(int byte) {
  const uint32_t bits = (byte == 0) ? 0x00400000u : (static_cast<uint32_t>(byte) << 23);
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

// ---------------------------------------------------------------------------
// E4M3 value step: round-to-nearest-even, saturating at +-448.
//
// Device: the hardware instruction through __nv_cvt_float_to_fp8, i.e. exactly
// what the engine kernel calls. Host: an independent exact implementation, so
// the twin is not a copy of the CUDA header and can be compared against it.
//
// Host algorithm: scale |x| by a power of two so that the E4M3 grid step is 1,
// round with llrint (nearest-even, the default FP rounding mode), then encode.
// Every step is exact: |x| is a float, the scaling is a power of two, and the
// scaled value has at most 24 significant bits, so it is exact in double.
// ---------------------------------------------------------------------------
inline uint8_t e4m3_rne_satfinite_host(float v) {
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  const uint8_t sign = static_cast<uint8_t>((bits >> 24) & 0x80u);
  const uint32_t mag = bits & 0x7FFFFFFFu;
  if (mag > 0x7F800000u) return 0x7Fu;  // NaN -> canonical NaN, sign dropped
  if (mag == 0x7F800000u) return static_cast<uint8_t>(sign | 0x7Eu);  // inf
  if (mag == 0u) return sign;
  float a = 0.0f;
  std::memcpy(&a, &mag, sizeof(a));
  int e2 = 0;
  std::frexp(static_cast<double>(a), &e2);  // a = m * 2^e2, m in [0.5, 1)
  const int floor_log2 = e2 - 1;
  int shift = floor_log2 - 3;               // normal grid step 2^shift
  if (floor_log2 < -6) shift = -9;          // subnormal grid step 2^-9
  const long long q = std::llrint(std::ldexp(static_cast<double>(a), -shift));
  if (shift == -9 && q < 8) {
    // Subnormal encoding: exponent field 0, mantissa q (grid step 2^-9).
    return static_cast<uint8_t>(sign | static_cast<uint8_t>(q));
  }
  // Normal encoding. For x in [2^-6, 2^-5) the same 2^-9 grid already produces
  // q in [8, 16), which is the first normal binade (field 1, mantissa q-8).
  int exp_field = shift + 10;               // E = shift + 3, field = E + 7
  int mant = static_cast<int>(q) - 8;       // q in [8, 16]
  if (mant >= 8) {                          // rounding carried out of the mantissa
    mant = 0;
    ++exp_field;
  }
  if (exp_field > 15 || (exp_field == 15 && mant == 7)) {
    return static_cast<uint8_t>(sign | 0x7Eu);  // 0x7f is NaN, so saturate
  }
  return static_cast<uint8_t>(sign | (exp_field << 3) | mant);
}

P2M3_HD inline uint8_t e4m3_from_f32(float v) {
#if defined(__CUDA_ARCH__)
  return static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
#else
  return e4m3_rne_satfinite_host(v);
#endif
}

// One quantized value: x / scale, rounded and saturated by e4m3_from_f32.
// The division is exact scaling by a power of two (the same operation the
// engine kernel performs).
//
// Non-finite inputs are outside the quantizer's contract, but their handling
// still has to be *identical* on the host and on the device, so it is fixed
// here rather than inherited from the conversion routine: NaN maps to the
// canonical E4M3 NaN 0x7f (sign dropped), while +-Inf go through the satfinite
// rule (+-0x7e), which is the hardware's documented satfinite behaviour.
P2M3_HD inline uint8_t quantize_value(float x, float scale) {
  const float y = x / scale;
  if (y != y) return 0x7Fu;
  return e4m3_from_f32(y);
}

// E4M3 byte -> f32 (host only; the dequantisation bound in the self-check needs
// the decoded value, not the raw byte). 0x7f/0xff decode to NaN.
inline float e4m3_to_f32_host(uint8_t b) {
  const int sign = (b >> 7) & 1;
  const int exp = (b >> 3) & 0xF;
  const int mant = b & 0x7;
  float v;
  if (exp == 0) {
    v = std::ldexp(static_cast<float>(mant), -9);
  } else if (exp == 15 && mant == 7) {
    return std::nanf("");
  } else {
    v = std::ldexp(1.0f + mant * 0.125f, exp - 7);
  }
  return sign ? -v : v;
}

// Block amax accumulator: NaN-skipping maximum of two accumulators.
//
// This is not fmaxf, and the difference is load-bearing. Both the host compiler
// and the device lower fmaxf to a MAX instruction with implementation-defined
// NaN behaviour: x86 maxss returns its *second* operand when either input is
// NaN, so g++ -O2 turns fmaxf(acc, sNaN) into NaN and the running maximum is
// lost (bf16 0x7fae, a signalling NaN, does exactly that); the device's
// max.f32 instead returns the non-NaN operand. Comparing once is not enough
// either: `(x > acc) ? x : acc` keeps a NaN that arrives in `acc` (which is
// precisely what happens in a warp butterfly, where each lane's own magnitude
// is the first operand), so the comparison has to skip a NaN on both sides.
//
// The contract is therefore: block amax = maximum of the non-NaN magnitudes,
// 0 for an all-NaN block (which yields scale byte 127 and a canonical-NaN
// value). That is exact and order-independent for every finite input, and it is
// what the 608x2048 device-parity failure was about.
P2M3_HD inline float max_accum(float acc, float x) {
  if (x != x) return acc;
  if (acc != acc) return x;
  return (x > acc) ? x : acc;
}

// The block-32 quantizer step for one block of 32 values, in f32.
// Returns the E8M0 byte and fills `out` with 32 E4M3 bytes.
// The amax reduction is order-independent (max of exact f32 magnitudes over
// non-NaN values), so the device warp reduction and this sequential version
// agree bit for bit.
P2M3_HD inline int quantize_block32(const float* v, uint8_t* out) {
  float amax = 0.0f;
  for (int i = 0; i < kSfBlock; ++i) {
    amax = max_accum(amax, fabsf(v[i]));
  }
  const int byte = fp8_scale_byte(amax);
  const float scale = e8m0_byte_to_scale(byte);
  for (int i = 0; i < kSfBlock; ++i) out[i] = quantize_value(v[i], scale);
  return byte;
}

// ---------------------------------------------------------------------------
// Scale-factor layouts.
//
// `jblk` is a block index along the inner dim (element column jblk*b).
// `m` is the outer extent used for sizing; it may be padded to a multiple of 8
// (R8c4) or 128 (R128c4), in which case the padding cells are not written by
// the emitters and are not part of the round trip.
// ---------------------------------------------------------------------------
P2M3_HD inline int64_t ceil_div(int64_t a, int64_t b) { return (a + b - 1) / b; }

P2M3_HD inline int64_t sf_blocks_per_row(int64_t n, int b = kSfBlock) {
  return ceil_div(n, b);
}

P2M3_HD inline int64_t sf_block_groups(int64_t n, int b = kSfBlock) {
  return ceil_div(n, b * 4);
}

P2M3_HD inline int64_t sf_offset(SfLayout layout, int64_t i, int64_t jblk, int64_t m, int64_t n,
                                 int b = kSfBlock) {
  const int64_t nb = sf_blocks_per_row(n, b);
  const int64_t nb4 = sf_block_groups(n, b);
  (void)m;
  (void)nb;
  switch (layout) {
    case SfLayout::Linear:
      return i * nb + jblk;
    case SfLayout::R8c4:
      return (((i / 8) * nb4 + (jblk / 4)) * 8 + (i % 8)) * 4 + (jblk % 4);
    case SfLayout::R128c4:
      return ((((i / 128) * nb4 + (jblk / 4)) * 32 + (i % 32)) * 4 + ((i % 128) / 32)) * 4 +
             (jblk % 4);
  }
  return -1;
}

// Exact byte extent of the contract, including the swizzle padding rows/cols.
P2M3_HD inline int64_t sf_bytes(SfLayout layout, int64_t m, int64_t n, int b = kSfBlock) {
  const int64_t nb = sf_blocks_per_row(n, b);
  const int64_t nb4 = sf_block_groups(n, b);
  switch (layout) {
    case SfLayout::Linear:
      return m * nb;
    case SfLayout::R8c4:
      return ceil_div(m, 8) * nb4 * 32;
    case SfLayout::R128c4:
      return ceil_div(m, 128) * nb4 * 512;
  }
  return -1;
}

// Inverse of sf_offset: physical offset -> (i, jblk). Returns false for a
// padding cell (outside [0,m) x [0,nb)), which is what makes the production
// emitter a strict permutation of the logical cells.
P2M3_HD inline bool sf_decode_offset(SfLayout layout, int64_t off, int64_t m, int64_t n, int b,
                                     int64_t* i, int64_t* jblk) {
  const int64_t nb = sf_blocks_per_row(n, b);
  const int64_t nb4 = sf_block_groups(n, b);
  switch (layout) {
    case SfLayout::Linear:
      *i = off / nb;
      *jblk = off % nb;
      return *i < m;
    case SfLayout::R8c4: {
      int64_t r = off;
      const int64_t jg = r % 4;
      r /= 4;
      const int64_t i8 = r % 8;
      r /= 8;
      const int64_t j4 = r % nb4;
      r /= nb4;
      *i = r * 8 + i8;
      *jblk = j4 * 4 + jg;
      return *i < m && *jblk < nb;
    }
    case SfLayout::R128c4: {
      int64_t r = off;
      const int64_t jg = r % 4;
      r /= 4;
      const int64_t isub = r % 4;
      r /= 4;
      const int64_t i32 = r % 32;
      r /= 32;
      const int64_t j4 = r % nb4;
      r /= nb4;
      *i = r * 128 + isub * 32 + i32;
      *jblk = j4 * 4 + jg;
      return *i < m && *jblk < nb;
    }
  }
  return false;
}

// Host: production emitter. Walks the physical output order, inverts the
// formula, copies the logical byte. Every logical cell is visited exactly once
// (the round-trip test asserts the bijection); padding cells stay 0.
inline std::vector<uint8_t> sf_emit(SfLayout layout, const uint8_t* linear, int64_t m, int64_t n,
                                    int b = kSfBlock) {
  const int64_t size = sf_bytes(layout, m, n, b);
  const int64_t nb = sf_blocks_per_row(n, b);
  std::vector<uint8_t> out(static_cast<size_t>(size), 0);
  if (linear == nullptr || size <= 0) return out;
  for (int64_t off = 0; off < size; ++off) {
    int64_t i = 0, j = 0;
    if (!sf_decode_offset(layout, off, m, n, b, &i, &j)) continue;
    out[static_cast<size_t>(off)] = linear[i * nb + j];
  }
  return out;
}

// Host: reference emitter. Walks the logical order and applies the documented
// formula literally. Independent of sf_decode_offset, so comparing the two is a
// real test of the inverse, not a tautology.
inline std::vector<uint8_t> sf_emit_reference(SfLayout layout, const uint8_t* linear, int64_t m,
                                              int64_t n, int b = kSfBlock) {
  const int64_t size = sf_bytes(layout, m, n, b);
  const int64_t nb = sf_blocks_per_row(n, b);
  std::vector<uint8_t> out(static_cast<size_t>(size), 0);
  if (linear == nullptr || size <= 0) return out;
  for (int64_t i = 0; i < m; ++i) {
    for (int64_t j = 0; j < nb; ++j) {
      const int64_t off = sf_offset(layout, i, j, m, n, b);
      out[static_cast<size_t>(off)] = linear[i * nb + j];
    }
  }
  return out;
}

// Host: decode a swizzled buffer back to the linear [m, n/b] layout.
inline std::vector<uint8_t> sf_decode(SfLayout layout, const std::vector<uint8_t>& bytes, int64_t m,
                                      int64_t n, int b = kSfBlock) {
  const int64_t nb = sf_blocks_per_row(n, b);
  std::vector<uint8_t> out(static_cast<size_t>(m * nb), 0);
  for (long long i = 0; i < static_cast<long long>(m); ++i) {
    for (long long j = 0; j < static_cast<long long>(nb); ++j) {
      const int64_t off = sf_offset(layout, i, j, m, n, b);
      out[static_cast<size_t>(i * nb + j)] = bytes[static_cast<size_t>(off)];
    }
  }
  return out;
}

// Host: bijection check for an emitter. Returns the number of logical cells
// whose physical offset was written more than once or left outside the buffer.
inline int64_t sf_bijection_errors(SfLayout layout, int64_t m, int64_t n, int b = kSfBlock) {
  const int64_t size = sf_bytes(layout, m, n, b);
  const int64_t nb = sf_blocks_per_row(n, b);
  std::vector<uint8_t> hits(static_cast<size_t>(size), 0);
  int64_t bad = 0;
  for (int64_t i = 0; i < m; ++i) {
    for (int64_t j = 0; j < nb; ++j) {
      const int64_t off = sf_offset(layout, i, j, m, n, b);
      if (off < 0 || off >= size) {
        ++bad;
        continue;
      }
      if (hits[static_cast<size_t>(off)] != 0) ++bad;
      hits[static_cast<size_t>(off)] = 1;
    }
  }
  return bad;
}

// ---------------------------------------------------------------------------
// The engine's current activation-scale buffer, byte for byte.
//
// dg_expert_silu_mul_quant.cu writes one int32 per (token row, 128-K block):
// word (p * T + t) carries the four E8M0 bytes of the 32-blocks 4p..4p+3 of
// token row t, little-endian, and the same word is replicated into every row of
// the expert's 128-row tile (the DeepGEMM masked launcher reads the exponent at
// 128-row granularity). This emitter reproduces that layout so the contract
// test can point at the exact bytes the wiring step must replace.
//
// Size: rows * ceil(cols/128) * 4 = rows * cols / 32 for cols % 128 == 0, i.e.
// *the same numel as the linear [rows, cols/32] layout*. That is why the
// launcher's vec_size heuristic cannot reject it when rows is a multiple of 128;
// only the layout kind can. `check_activation_scale` below is written for that.
// ---------------------------------------------------------------------------
inline std::vector<uint8_t> engine_packed_words_emit(const uint8_t* linear, int64_t rows,
                                                     int64_t cols) {
  const int64_t nb = sf_blocks_per_row(cols);
  const int64_t groups = ceil_div(nb, 4);  // cols / 128
  std::vector<uint8_t> out(static_cast<size_t>(rows * groups * 4), 0);
  if (linear == nullptr) return out;
  for (int64_t p = 0; p < groups; ++p) {
    for (int64_t t = 0; t < rows; ++t) {
      uint32_t word = 0;
      for (int j = 0; j < 4; ++j) {
        const int64_t blk = p * 4 + j;
        const uint8_t byte = (blk < nb) ? linear[t * nb + blk] : 0u;
        word |= static_cast<uint32_t>(byte) << (8 * j);
      }
      const size_t off = static_cast<size_t>((p * rows + t) * 4);
      out[off + 0] = static_cast<uint8_t>(word & 0xFFu);
      out[off + 1] = static_cast<uint8_t>((word >> 8) & 0xFFu);
      out[off + 2] = static_cast<uint8_t>((word >> 16) & 0xFFu);
      out[off + 3] = static_cast<uint8_t>((word >> 24) & 0xFFu);
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// The linear [T, K/32] activation-scale contract.
//
// flashinfer derives vec_size from the buffer size and accepts only 32 for
// MxE4m3 hidden states:
//
//   csrc/trtllm_fused_moe_kernel_launcher.cu:2516-2518
//     hidden_states_scale_vec_size = (num_tokens * hidden_size) /
//                                    hidden_states_scale.value().numel();
//   :2568-2580
//     hidden_states.dtype() == dl_float8_e4m3fn && hidden_states_scale
//       vec_size == 32 -> Dtype::MxE4m3, else NotImplementedError
//
// The size heuristic is necessary but not sufficient, and the difference is
// exactly the buffer the engine has today:
//
//   * a linear [T, K/32] buffer has numel = T*K/32                   -> vec 32
//   * the engine's packed-word buffer over T rows has the SAME numel, -> vec 32
//     but its bytes are p-major words, not row-major block order;
//   * an R128c4 (or R8c4) swizzled buffer has numel = ceil(T/128)*128*K/32
//     (resp. ceil(T/8)*8*K/32), so vec only equals 32 when T is already a
//     multiple of 128 (resp. 8) -- in that case the heuristic silently accepts
//     a swizzled buffer.
//
// So the check below is (null, layout kind, numel, row stride), in that order,
// and it reports the launcher's vec_size value for the wiring log. The caller
// declares the kind; the emitters in this header are the only producers, so the
// declaration cannot drift from the bytes.
// ---------------------------------------------------------------------------
enum class SfBufferKind {
  Linear = 0,              // [T, K/32] row-major, one E8M0 byte per (row, block)
  R8c4 = 1,                // trtllm-gen SfLayout::R8c4
  R128c4 = 2,              // trtllm-gen SfLayout::R128c4
  EnginePackedWords128 = 3 // dg_expert_silu_mul_quant y_s (p-major words)
};

inline const char* sf_buffer_kind_name(SfBufferKind k) {
  switch (k) {
    case SfBufferKind::Linear: return "linear";
    case SfBufferKind::R8c4: return "r8c4";
    case SfBufferKind::R128c4: return "r128c4";
    case SfBufferKind::EnginePackedWords128: return "engine-packed-words-128";
  }
  return "?";
}

struct ActScaleBuffer {
  const void* data{nullptr};
  int64_t numel{0};    // bytes
  SfBufferKind kind{SfBufferKind::Linear};
  int64_t row_stride{0};  // bytes between consecutive token rows, as declared
};

enum class ActScaleVerdict {
  Accepted = 0,
  RejectNull,
  RejectKAlignment,
  RejectLayout,
  RejectSize,
  RejectStride,
};

inline const char* act_scale_verdict_name(ActScaleVerdict v) {
  switch (v) {
    case ActScaleVerdict::Accepted: return "accepted";
    case ActScaleVerdict::RejectNull: return "rejected:null";
    case ActScaleVerdict::RejectKAlignment: return "rejected:k-alignment";
    case ActScaleVerdict::RejectLayout: return "rejected:layout";
    case ActScaleVerdict::RejectSize: return "rejected:size";
    case ActScaleVerdict::RejectStride: return "rejected:stride";
  }
  return "?";
}

struct ActScaleCheck {
  ActScaleVerdict verdict{ActScaleVerdict::RejectNull};
  int64_t vec_size{0};  // the launcher's derivation, T*K/numel (integer division)
  int64_t expected_numel{0};
  std::string detail;

  bool accepted() const { return verdict == ActScaleVerdict::Accepted; }
};

inline ActScaleCheck check_activation_scale(int64_t num_tokens, int64_t hidden,
                                            ActScaleBuffer const& buf) {
  ActScaleCheck r;
  if (hidden <= 0 || num_tokens <= 0) {
    r.verdict = ActScaleVerdict::RejectSize;
    r.detail = "shape must be positive";
    return r;
  }
  const int64_t per_row = sf_blocks_per_row(hidden);
  r.expected_numel = num_tokens * per_row;
  r.vec_size = buf.numel > 0 ? (num_tokens * hidden) / buf.numel : 0;
  if (buf.data == nullptr) {
    r.verdict = ActScaleVerdict::RejectNull;
    r.detail = "hidden_states_scale pointer is null";
    return r;
  }
  // The TMA view of SfB pads K/32 to a multiple of 16 (KernelParams.h:668-673),
  // while the launcher's numel check uses the unpadded count. Both can only hold
  // together when K/32 is already a multiple of 16, i.e. K % 512 == 0.
  if ((hidden % (kSfBlock * 16)) != 0) {
    r.verdict = ActScaleVerdict::RejectKAlignment;
    r.detail = "hidden must be a multiple of 512 so K/32 is a multiple of 16 (TMA SF view)";
    return r;
  }
  // Size first, in the launcher's own order: this is the check flashinfer makes
  // (vec_size != 32 -> NotImplementedError), so a rejection here is exactly what
  // the real call site would do.
  if (buf.numel != r.expected_numel) {
    r.verdict = ActScaleVerdict::RejectSize;
    r.detail = "numel=" + std::to_string(buf.numel) + " gives vec_size=" +
               std::to_string(r.vec_size) + ", expected numel=" +
               std::to_string(r.expected_numel) + " (vec_size 32)";
    return r;
  }
  // Same numel, wrong bytes: the check the launcher does not make.
  if (buf.kind != SfBufferKind::Linear) {
    r.verdict = ActScaleVerdict::RejectLayout;
    r.detail = std::string("layout is ") + sf_buffer_kind_name(buf.kind) +
               "; the routed MxE4m3 activation scale must be linear [T, K/32]";
    return r;
  }
  if (buf.row_stride != per_row) {
    r.verdict = ActScaleVerdict::RejectStride;
    r.detail = "row_stride=" + std::to_string(buf.row_stride) + " expected " +
               std::to_string(per_row) + " (K/32, contiguous)";
    return r;
  }
  r.verdict = ActScaleVerdict::Accepted;
  r.detail = "linear [T, K/32], vec_size=32";
  return r;
}

// ---------------------------------------------------------------------------
// Host quantizer (the CPU twin). Layout-parameterized: writes the 32 E4M3 bytes
// per block and the E8M0 byte through sf_offset, i.e. the same index math the
// device kernel uses. `sf_rows` is the outer extent used for swizzle sizing
// (>= rows); cells outside [0, rows) are left untouched.
// ---------------------------------------------------------------------------
inline void quantize_act_cpu(const uint16_t* x_bf16, int64_t rows, int64_t cols, SfLayout layout,
                             int64_t sf_rows, std::vector<uint8_t>* q,
                             std::vector<uint8_t>* sf) {
  const int64_t nb = sf_blocks_per_row(cols);
  q->assign(static_cast<size_t>(rows * cols), 0);
  sf->assign(static_cast<size_t>(sf_bytes(layout, sf_rows > rows ? sf_rows : rows, cols)), 0);
  float block[kSfBlock];
  uint8_t out[kSfBlock];
  for (int64_t r = 0; r < rows; ++r) {
    for (int64_t b = 0; b < nb; ++b) {
      const uint16_t* src = x_bf16 + r * cols + b * kSfBlock;
      for (int i = 0; i < kSfBlock; ++i) block[i] = bf16_bits_to_f32(src[i]);
      const int byte = quantize_block32(block, out);
      std::memcpy(q->data() + r * cols + b * kSfBlock, out, kSfBlock);
      const int64_t off = sf_offset(layout, r, b, sf_rows > rows ? sf_rows : rows, cols);
      (*sf)[static_cast<size_t>(off)] = static_cast<uint8_t>(byte);
    }
  }
}

// ---------------------------------------------------------------------------
// F32 source variant of the same quantizer (P2-M4).
//
// The engine's decode receive buffer is f32 (`sc.normed`) and its DeepGEMM
// chain quantises that f32 directly, so the trtllm path must read f32 too: a
// bf16 round trip in front of the quantiser would add a rounding step the two
// arms of the A/B do not share. The arithmetic is the SAME shared functions
// (`quantize_block32` / `fp8_scale_byte` / `quantize_value`); only the load
// differs, which is what keeps this twin in lockstep with the bf16 pair above.
// ---------------------------------------------------------------------------
inline void quantize_act_f32_cpu(const float* x, int64_t rows, int64_t cols, SfLayout layout,
                                 int64_t sf_rows, std::vector<uint8_t>* q,
                                 std::vector<uint8_t>* sf) {
  const int64_t nb = sf_blocks_per_row(cols);
  const int64_t srows = sf_rows > rows ? sf_rows : rows;
  q->assign(static_cast<size_t>(rows * cols), 0);
  sf->assign(static_cast<size_t>(sf_bytes(layout, srows, cols)), 0);
  float block[kSfBlock];
  uint8_t out[kSfBlock];
  for (int64_t r = 0; r < rows; ++r) {
    for (int64_t b = 0; b < nb; ++b) {
      const float* src = x + r * cols + b * kSfBlock;
      for (int i = 0; i < kSfBlock; ++i) block[i] = src[i];
      const int byte = quantize_block32(block, out);
      std::memcpy(q->data() + r * cols + b * kSfBlock, out, kSfBlock);
      const int64_t off = sf_offset(layout, r, b, srows, cols);
      (*sf)[static_cast<size_t>(off)] = static_cast<uint8_t>(byte);
    }
  }
}

// ---------------------------------------------------------------------------
// Cheap self-check of everything above that does not need a GPU or CUDA
// headers: layout emitters vs the reference, round trip, bijection, the
// contract cases, and the quantizer's basic invariants. The prototype's
// --dry-run calls this, so the numeric layer is gated on every CPU-only run.
// The bitwise proof against CUDA's own conversions lives in
// p2-m3-mx-quant-selftest.cpp (it needs cuda_fp8.h).
// ---------------------------------------------------------------------------
namespace detail {
inline int sc_check(std::FILE* out, bool ok, const char* what,
                    const std::string& detail = std::string()) {
  std::fprintf(out, "  [%s] %s%s%s\n", ok ? " ok " : "FAIL", what, detail.empty() ? "" : " ",
               detail.c_str());
  return ok ? 0 : 1;
}
inline int sc_check(std::FILE* out, int* checks, bool ok, const char* what,
                    const std::string& detail = std::string()) {
  ++*checks;
  return sc_check(out, ok, what, detail);
}
}  // namespace detail

inline int selfcheck_numeric(std::FILE* out, int* checks_out = nullptr) {
  int fails = 0;
  int checks = 0;
  std::printf("== M3 numeric layer: layouts, contract, quantizer invariants ==\n");

  // --- layouts: production emitter vs reference, round trip, bijection ------
  struct Shape {
    int64_t m, n;
  } const shapes[] = {{130, 160}, {608, 4096}};
  for (auto const& s : shapes) {
    const int64_t nb = sf_blocks_per_row(s.n);
    std::vector<uint8_t> lin(static_cast<size_t>(s.m * nb));
    for (size_t i = 0; i < lin.size(); ++i) lin[i] = static_cast<uint8_t>(i * 37u + 11u);
    for (SfLayout l : {SfLayout::Linear, SfLayout::R8c4, SfLayout::R128c4}) {
      const std::vector<uint8_t> a = sf_emit(l, lin.data(), s.m, s.n);
      const std::vector<uint8_t> b = sf_emit_reference(l, lin.data(), s.m, s.n);
      const std::vector<uint8_t> d = sf_decode(l, a, s.m, s.n);
      const std::string tag = std::string(sf_layout_name(l)) + " " + std::to_string(s.m) + "x" +
                              std::to_string(s.n);
      fails += detail::sc_check(out, &checks, a == b, (tag + " emit == reference").c_str(),
                                "(" + std::to_string(a.size()) + " B)");
      fails += detail::sc_check(out, &checks, d == lin, (tag + " round trip").c_str());
      fails += detail::sc_check(out, &checks, sf_bijection_errors(l, s.m, s.n) == 0,
                                (tag + " offset map is a bijection").c_str());
      fails += detail::sc_check(out, &checks,
                                static_cast<int64_t>(a.size()) == sf_bytes(l, s.m, s.n),
                                (tag + " size is the contract extent").c_str());
    }
  }
  // Hand-computed R128c4 offsets (SfLayoutDecl.h:60-69). With n = 160 (5
  // blocks, 2 block groups of 4):
  //   (0,0)   -> 0
  //   (0,1)   -> 1                       (j%4)
  //   (0,4)   -> 512                     (next block group)
  //   (32,0)  -> 4                       ((i%128)/32)
  //   (128,0) -> 1024                    (next 128-row tile = 2*512)
  {
    const int64_t n = 160;
    const int64_t got[5] = {sf_offset(SfLayout::R128c4, 0, 0, 130, n),
                            sf_offset(SfLayout::R128c4, 0, 1, 130, n),
                            sf_offset(SfLayout::R128c4, 0, 4, 130, n),
                            sf_offset(SfLayout::R128c4, 32, 0, 130, n),
                            sf_offset(SfLayout::R128c4, 128, 0, 130, n)};
    const int64_t want[5] = {0, 1, 512, 4, 1024};
    bool ok = true;
    for (int i = 0; i < 5; ++i) ok = ok && got[i] == want[i];
    fails += detail::sc_check(out, &checks, ok, "R128c4 offsets match the hand computation",
                              "({0,1,512,4,1024})");
  }

  // --- contract -------------------------------------------------------------
  {
    const int64_t k = 4096, nb = k / kSfBlock;
    std::vector<uint8_t> linear64(static_cast<size_t>(64 * nb), 0x7F);
    std::vector<uint8_t> r128_64(static_cast<size_t>(sf_bytes(SfLayout::R128c4, 64, k)), 0);
    std::vector<uint8_t> r128_128(static_cast<size_t>(sf_bytes(SfLayout::R128c4, 128, k)), 0);
    std::vector<uint8_t> eng64(static_cast<size_t>(128 * nb), 0);  // 64 tokens, 128-row tile
    std::vector<uint8_t> eng128(static_cast<size_t>(128 * nb), 0);
    struct Case {
      char const* name;
      int64_t tokens;
      ActScaleBuffer buf;
      ActScaleVerdict want;
    } const cases[] = {
        {"linear [64, 4096]", 64, {linear64.data(), (int64_t)linear64.size(),
                                   SfBufferKind::Linear, 128}, ActScaleVerdict::Accepted},
        {"R128c4 of [64, 4096] (128-row padded, 2x numel)", 64,
         {r128_64.data(), (int64_t)r128_64.size(), SfBufferKind::R128c4, 128},
         ActScaleVerdict::RejectSize},
        {"R128c4 of [128, 4096] (same numel as linear!)", 128,
         {r128_128.data(), (int64_t)r128_128.size(), SfBufferKind::R128c4, 128},
         ActScaleVerdict::RejectLayout},
        {"engine packed words, 64 tokens over 128 rows", 64,
         {eng64.data(), (int64_t)eng64.size(), SfBufferKind::EnginePackedWords128, 128},
         ActScaleVerdict::RejectSize},
        {"engine packed words, 128 tokens", 128,
         {eng128.data(), (int64_t)eng128.size(), SfBufferKind::EnginePackedWords128, 128},
         ActScaleVerdict::RejectLayout},
        {"linear numel, lying row stride", 64,
         {linear64.data(), (int64_t)linear64.size(), SfBufferKind::Linear, 256},
         ActScaleVerdict::RejectStride},
        {"null buffer", 64, {nullptr, (int64_t)linear64.size(), SfBufferKind::Linear, 128},
         ActScaleVerdict::RejectNull},
    };
    for (auto const& c : cases) {
      const ActScaleCheck r = check_activation_scale(c.tokens, k, c.buf);
      fails += detail::sc_check(out, &checks, r.verdict == c.want, c.name,
                                std::string("-> ") + act_scale_verdict_name(r.verdict) +
                                    ", vec_size=" + std::to_string(r.vec_size) + " (" + r.detail +
                                    ")");
    }
    // The heuristic-only statement: at 128 tokens the swizzled buffer's numel
    // yields vec_size 32, i.e. the launcher's check alone would accept it.
    ActScaleCheck const heur = check_activation_scale(
        128, k, {r128_128.data(), (int64_t)r128_128.size(), SfBufferKind::R128c4, 128});
    fails += detail::sc_check(out, &checks, heur.vec_size == 32 && !heur.accepted(),
                              "numel heuristic alone gives vec_size 32 for a swizzled buffer",
                              "(rejected by the layout check instead)");
  }

  // --- quantizer invariants -------------------------------------------------
  {
    const int64_t rows = 8, cols = 512;
    std::vector<uint16_t> x(static_cast<size_t>(rows * cols), 0);
    // row 0: zeros; row 1: bf16 subnormals; row 2: +-max; row 3: alternating
    // signs; row 4: tiny block then huge block; rows 5..7: deterministic ramp.
    for (int64_t c = 0; c < cols; ++c) {
      x[1 * cols + c] = static_cast<uint16_t>(1 + (c % 64));
      x[2 * cols + c] = static_cast<uint16_t>((c & 1) ? 0xFF7Fu : 0x7F7Fu);
      x[3 * cols + c] = static_cast<uint16_t>(((c & 1) ? 0xBC00u : 0x3C00u) + (c % 5));
      x[4 * cols + c] = static_cast<uint16_t>(c < 32 ? 0x3600u : 0x4A80u);  // 2^-19 vs 2^22
      for (int64_t r = 5; r < rows; ++r)
        x[r * cols + c] = static_cast<uint16_t>(0x3800u + ((r * 131 + c * 17) % 0x400u));
    }
    std::vector<uint8_t> q, sf;
    quantize_act_cpu(x.data(), rows, cols, SfLayout::Linear, rows, &q, &sf);
    const int64_t nb = cols / kSfBlock;
    bool zero_ok = true, sub_ok = true, max_ok = true, iso_ok = true, bound_ok = true;
    for (int64_t b = 0; b < nb; ++b) {
      zero_ok = zero_ok && sf[0 * nb + b] == kEngineZeroScaleByte;
      // bf16 subnormal amax is below 448*2^-117, so the E8M0 clamp gives byte 0
      // (scale 2^-127); the values are still representable after scaling.
      sub_ok = sub_ok && sf[1 * nb + b] == 0;
      // |bf16 max| = 3.39e38, /448 = 2^119.2 -> scale 2^120 -> byte 247.
      max_ok = max_ok && sf[2 * nb + b] == 247;
    }
    for (int64_t c = 0; c < 32; ++c) zero_ok = zero_ok && q[c] == 0;
    // block isolation: block 0 of row 4 (2^-19) must not see block 1 (2^22).
    // 2^-19/448 = 2^-27.8 -> byte 100; 2^22/448 = 2^13.2 -> byte 141.
    iso_ok = sf[4 * nb + 0] == 100 && sf[4 * nb + 1] == 141;
    // dequantisation bound on the ramp rows: |dq - x| <= |x|/8 + scale/1024.
    for (int64_t r = 5; r < rows && bound_ok; ++r) {
      for (int64_t c = 0; c < cols; ++c) {
        const int64_t b = c / kSfBlock;
        const float scale = e8m0_byte_to_scale(sf[r * nb + b]);
        const float xv = bf16_bits_to_f32(x[r * cols + c]);
        const float dq = e4m3_to_f32_host(q[r * cols + c]) * scale;
        if (fabsf(dq - xv) > fabsf(xv) * 0.125f + scale * 9.765625e-4f) {
          bound_ok = false;
          break;
        }
      }
    }
    fails += detail::sc_check(out, &checks, zero_ok, "zero block -> scale byte 127 and q = 0");
    fails += detail::sc_check(out, &checks, sub_ok, "bf16 subnormal block -> scale byte 0 (E8M0 clamp)");
    fails += detail::sc_check(out, &checks, max_ok, "bf16 max block -> scale byte 247");
    fails += detail::sc_check(out, &checks, iso_ok, "quantiser is block-local (no cross-block amax)");
    fails += detail::sc_check(out, &checks, bound_ok, "dequantised values stay within the E4M3 grid bound");
  }
  if (checks_out != nullptr) *checks_out = checks;
  std::printf("-- M3 numeric layer: %s\n", fails == 0 ? "all checks passed" : "FAILURES");
  return fails;
}

// ---------------------------------------------------------------------------
// Device path (only under nvcc). One warp per 32-element block; lane 0 owns the
// E8M0 byte and the scale, the value step is the shared quantize_value().
// ---------------------------------------------------------------------------
#if defined(__CUDACC__) && !defined(P2M3_HOST_ONLY)
// P2M3_HOST_ONLY: a translation unit that only needs the host half (the library
// entry's host TU, which nvcc compiles with __CUDACC__ defined) defines this to
// keep the three kernels -- and their device code -- out of its object. The
// kernels themselves are `static`, so a TU that does include this section can
// never collide with another one that does (round-6 follow-up).
static __global__ void p2m3_quantize_act_kernel(const uint16_t* __restrict__ x, uint8_t* __restrict__ q,
                                         uint8_t* __restrict__ sf, int rows, int cols, int sf_rows,
                                         int layout) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= rows) return;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int warps = static_cast<int>(blockDim.x) >> 5;
  const int nb = cols >> 5;
  for (int b = warp; b < nb; b += warps) {
    const uint16_t* src = x + (static_cast<size_t>(row) * cols) + (b << 5);
    float v = bf16_bits_to_f32(src[lane]);
    float amax = fabsf(v);
    // Same max_accum as the CPU twin, so the reduction is identical by
    // construction (see its comment for why it is not fmaxf).
    for (int off = 16; off > 0; off >>= 1) {
      amax = max_accum(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    int byte = 0;
    float scale = 1.0f;
    if (lane == 0) {
      byte = fp8_scale_byte(amax);
      scale = e8m0_byte_to_scale(byte);
    }
    byte = __shfl_sync(0xFFFFFFFFu, byte, 0);
    scale = __shfl_sync(0xFFFFFFFFu, scale, 0);
    q[(static_cast<size_t>(row) * cols) + (b << 5) + lane] = quantize_value(v, scale);
    if (lane == 0) {
      int64_t i = 0, j = 0;
      const int64_t off = sf_offset(static_cast<SfLayout>(layout), row, b, sf_rows, cols);
      if (sf_decode_offset(static_cast<SfLayout>(layout), off, sf_rows, cols, kSfBlock, &i, &j)) {
        sf[off] = static_cast<uint8_t>(byte);
      }
    }
  }
}

static __global__ void p2m3_e4m3_probe_kernel(const float* __restrict__ in, uint8_t* __restrict__ out,
                                    int n) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < n) out[i] = e4m3_from_f32(in[i]);
}

// Launch wrapper. Returns cudaSuccess or the first failing call's error.
inline cudaError_t p2m3_launch_quantize_act(const uint16_t* d_x, uint8_t* d_q, uint8_t* d_sf,
                                            int rows, int cols, int sf_rows, SfLayout layout,
                                            cudaStream_t stream) {
  const int warps = 8;
  p2m3_quantize_act_kernel<<<rows, warps * 32, 0, stream>>>(d_x, d_q, d_sf, rows, cols, sf_rows,
                                                            static_cast<int>(layout));
  return cudaGetLastError();
}

// F32 source variant (P2-M4): same body as p2m3_quantize_act_kernel, reading
// float instead of bf16 bits. Kept a separate kernel rather than a template so
// the proven bf16 kernel's SASS cannot change, and both are compiled by the
// same nvcc invocation.
static __global__ void p2m3_quantize_act_f32_kernel(const float* __restrict__ x, uint8_t* __restrict__ q,
                                             uint8_t* __restrict__ sf, int rows, int cols,
                                             int sf_rows, int layout) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= rows) return;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int warps = static_cast<int>(blockDim.x) >> 5;
  const int nb = cols >> 5;
  for (int b = warp; b < nb; b += warps) {
    const float* src = x + (static_cast<size_t>(row) * cols) + (b << 5);
    float v = src[lane];
    float amax = fabsf(v);
    for (int off = 16; off > 0; off >>= 1) {
      amax = max_accum(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    int byte = 0;
    float scale = 1.0f;
    if (lane == 0) {
      byte = fp8_scale_byte(amax);
      scale = e8m0_byte_to_scale(byte);
    }
    byte = __shfl_sync(0xFFFFFFFFu, byte, 0);
    scale = __shfl_sync(0xFFFFFFFFu, scale, 0);
    q[(static_cast<size_t>(row) * cols) + (b << 5) + lane] = quantize_value(v, scale);
    if (lane == 0) {
      int64_t i = 0, j = 0;
      const int64_t off = sf_offset(static_cast<SfLayout>(layout), row, b, sf_rows, cols);
      if (sf_decode_offset(static_cast<SfLayout>(layout), off, sf_rows, cols, kSfBlock, &i, &j)) {
        sf[off] = static_cast<uint8_t>(byte);
      }
    }
  }
}

inline cudaError_t p2m3_launch_quantize_act_f32(const float* d_x, uint8_t* d_q, uint8_t* d_sf,
                                                int rows, int cols, int sf_rows, SfLayout layout,
                                                cudaStream_t stream) {
  const int warps = 8;
  p2m3_quantize_act_f32_kernel<<<rows, warps * 32, 0, stream>>>(d_x, d_q, d_sf, rows, cols,
                                                                sf_rows, static_cast<int>(layout));
  return cudaGetLastError();
}

// One mismatch sample, printed by the parity helpers below.
struct ParitySample {
  int64_t off{0};
  int64_t row{0};
  int64_t block{0};
  uint8_t want{0};
  uint8_t got{0};
  bool padding{false};
};

inline void print_parity_samples(const char* tag, const char* what, const ParitySample* s, int n,
                                 int64_t cols) {
  for (int i = 0; i < n; ++i) {
    std::printf("  PARITY %s %s[%lld]%s row=%lld block=%lld want=0x%02x got=0x%02x\n", tag, what,
                static_cast<long long>(s[i].off), s[i].padding ? "(padding cell)" : "",
                static_cast<long long>(s[i].row), static_cast<long long>(s[i].block), s[i].want,
                s[i].got);
    (void)cols;
  }
}

// Device-vs-CPU parity for one tensor, run in the current context. Allocates its
// own device buffers, uploads the host bf16 tensor, launches the kernel, copies q
// and sf back and compares them byte for byte against the CPU twin. The two
// buffers are reported separately, with the first mismatches located in
// (row, 32-element block) coordinates. `host_q`/`host_sf` are the CPU twin's
// output on return. Returns 0 on a bitwise match, otherwise a positive error
// count; `*detail` gets a one-line verdict.
inline int device_quantize_parity(const uint16_t* host_x, int rows, int cols, SfLayout layout,
                                  std::vector<uint8_t>* host_q, std::vector<uint8_t>* host_sf,
                                  std::string* detail) {
  quantize_act_cpu(host_x, rows, cols, layout, rows, host_q, host_sf);
  const size_t bytes_x = static_cast<size_t>(rows) * cols * sizeof(uint16_t);
  const size_t bytes_q = static_cast<size_t>(rows) * cols;
  const size_t bytes_sf = host_sf->size();
  uint16_t* d_x = nullptr;
  uint8_t* d_q = nullptr;
  uint8_t* d_sf = nullptr;
  cudaError_t rc = cudaMalloc(reinterpret_cast<void**>(&d_x), bytes_x);
  if (rc == cudaSuccess) rc = cudaMalloc(reinterpret_cast<void**>(&d_q), bytes_q);
  if (rc == cudaSuccess) rc = cudaMalloc(reinterpret_cast<void**>(&d_sf), bytes_sf);
  if (rc == cudaSuccess) rc = cudaMemcpy(d_x, host_x, bytes_x, cudaMemcpyHostToDevice);
  // Zero, not a sentinel: the twin leaves the swizzle padding cells at 0 and the
  // kernel does not write them, so zero is the only pre-fill that compares
  // padding consistently (a sentinel here was the first version's bug and it
  // reported padding cells as data mismatches).
  if (rc == cudaSuccess) rc = cudaMemset(d_sf, 0, bytes_sf);
  if (rc == cudaSuccess) rc = cudaMemset(d_q, 0, bytes_q);
  if (rc == cudaSuccess) rc = p2m3_launch_quantize_act(d_x, d_q, d_sf, rows, cols, rows, layout, 0);
  if (rc == cudaSuccess) rc = cudaDeviceSynchronize();
  std::vector<uint8_t> got_q(bytes_q, 0), got_sf(bytes_sf, 0);
  if (rc == cudaSuccess) rc = cudaMemcpy(got_q.data(), d_q, bytes_q, cudaMemcpyDeviceToHost);
  if (rc == cudaSuccess) rc = cudaMemcpy(got_sf.data(), d_sf, bytes_sf, cudaMemcpyDeviceToHost);
  cudaFree(d_x);
  cudaFree(d_q);
  cudaFree(d_sf);
  if (rc != cudaSuccess) {
    *detail = std::string("cuda error: ") + cudaGetErrorName(rc);
    return 1;
  }
  const int64_t nb = cols / kSfBlock;
  int64_t q_bad = 0, sf_bad = 0;
  ParitySample qs[8];
  ParitySample ss[8];
  int nq = 0, ns = 0;
  for (size_t i = 0; i < bytes_q; ++i) {
    if (got_q[i] == (*host_q)[i]) continue;
    ++q_bad;
    if (nq < 8) {
      ParitySample p;
      p.off = static_cast<int64_t>(i);
      p.row = p.off / cols;
      p.block = (p.off % cols) / kSfBlock;
      p.want = (*host_q)[i];
      p.got = got_q[i];
      qs[nq++] = p;
    }
  }
  for (size_t i = 0; i < bytes_sf; ++i) {
    if (got_sf[i] == (*host_sf)[i]) continue;
    ++sf_bad;
    if (ns < 8) {
      ParitySample p;
      p.off = static_cast<int64_t>(i);
      int64_t r = 0, b = 0;
      p.padding = !sf_decode_offset(layout, p.off, rows, cols, kSfBlock, &r, &b);
      p.row = r;
      p.block = b;
      p.want = (*host_sf)[i];
      p.got = got_sf[i];
      ss[ns++] = p;
    }
  }
  char buf[256];
  std::snprintf(buf, sizeof(buf), "%s %dx%d: q_bad=%lld/%zu sf_bad=%lld/%zu", sf_layout_name(layout),
                rows, cols, static_cast<long long>(q_bad), bytes_q,
                static_cast<long long>(sf_bad), bytes_sf);
  *detail = buf;
  if (q_bad != 0) print_parity_samples(sf_layout_name(layout), "q", qs, nq, cols);
  if (sf_bad != 0) print_parity_samples(sf_layout_name(layout), "sf", ss, ns, cols);
  return static_cast<int>(q_bad + sf_bad);
}

// Device E4M3 conversion probe: converts an array of f32 values with the device
// implementation of e4m3_from_f32 and compares it byte for byte with the host
// twin. This isolates "does the hardware conversion agree with CUDA's own host
// conversion" from every quantizer and layout question, which is what the
// 608x2048 failure turned out not to be about.
inline int device_e4m3_parity(const std::vector<float>& host_in, std::vector<uint8_t>* host_out,
                              std::vector<uint8_t>* dev_out, std::string* detail) {
  const int n = static_cast<int>(host_in.size());
  host_out->resize(host_in.size());
  for (int i = 0; i < n; ++i) (*host_out)[i] = e4m3_from_f32(host_in[i]);
  float* d_in = nullptr;
  uint8_t* d_out = nullptr;
  cudaError_t rc = cudaMalloc(reinterpret_cast<void**>(&d_in), sizeof(float) * n);
  if (rc == cudaSuccess) rc = cudaMalloc(reinterpret_cast<void**>(&d_out), sizeof(uint8_t) * n);
  if (rc == cudaSuccess)
    rc = cudaMemcpy(d_in, host_in.data(), sizeof(float) * n, cudaMemcpyHostToDevice);
  if (rc == cudaSuccess) {
    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;
    p2m3_e4m3_probe_kernel<<<blocks, threads>>>(d_in, d_out, n);
    rc = cudaGetLastError();
  }
  if (rc == cudaSuccess) rc = cudaDeviceSynchronize();
  dev_out->assign(host_in.size(), 0);
  if (rc == cudaSuccess)
    rc = cudaMemcpy(dev_out->data(), d_out, sizeof(uint8_t) * n, cudaMemcpyDeviceToHost);
  cudaFree(d_in);
  cudaFree(d_out);
  if (rc != cudaSuccess) {
    *detail = std::string("cuda error: ") + cudaGetErrorName(rc);
    return 1;
  }
  int bad = 0, shown = 0;
  for (int i = 0; i < n; ++i) {
    if ((*dev_out)[i] == (*host_out)[i]) continue;
    ++bad;
    if (shown < 8) {
      uint32_t bits = 0;
      std::memcpy(&bits, &host_in[i], sizeof(bits));
      std::printf("  PARITY e4m3 in[%d] bits=0x%08x value=%.9g host=0x%02x device=0x%02x\n", i, bits,
                  host_in[i], (*host_out)[i], (*dev_out)[i]);
      ++shown;
    }
  }
  *detail = "conversion: " + std::to_string(bad) + "/" + std::to_string(n) + " differ";
  return bad;
}
#endif  // __CUDACC__

}  // namespace p2m3

#endif  // P2_M3_MX_QUANT_H
