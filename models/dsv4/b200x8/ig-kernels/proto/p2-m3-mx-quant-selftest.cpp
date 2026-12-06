/* P2-M3 numeric-layer unit test (CPU-only by default).
 *
 * Proves, bit for bit, the three objects of p2-m3-mx-quant.h:
 *
 *   A. The E8M0 scale rule is the engine's rule and the flashinfer/trtllm-gen
 *      rule (two independent transcriptions, both compared):
 *        - vs models/dsv4/b200x8/ig-kernels/cuda/deepgemm/dg_expert_moe_common.h
 *          fp8_scale_byte (the engine's SSOT twin, included directly);
 *        - vs a host transcription of flashinfer's `float_to_ue8m0_fast` PTX
 *          asm (quantization_cute_dsl_utils.py:157-205), which its docstring
 *          pins to __nv_cvt_float_to_e8m0(..., __NV_SATFINITE, cudaRoundPosInf);
 *        - vs CUDA's own host `__nv_cvt_float_to_e8m0` on the exactly-bf16
 *          domain (the conversion step only: the host implementation of that
 *          function pre-rounds its input to bf16 (cuda_fp8.hpp:704-740), so it
 *          is only a reference for inputs that are already bf16).
 *   B. The E4M3 step (RNE + satfinite) is CUDA's, compared against
 *      `__nv_cvt_float_to_fp8` (host) over the whole bf16 domain and, with
 *      --exhaustive, over all 2^32 f32 bit patterns.
 *   C. The quantizer and the three scale layouts: an independent reference
 *      implementation (engine scale rule + CUDA conversion + local layout
 *      formula) vs the shared implementation, on adversarial and random
 *      tensors, plus the layout bijection/round-trip proofs.
 *   D. The linear [T, K/32] activation-scale contract, including the two
 *      buffers the launcher's size heuristic cannot reject.
 *
 * With --device (and a build via nvcc, see p2-m3-build.sh --device) it also
 * runs the device kernel and memcmp()s it against the CPU twin, which is the
 * bitwise device-vs-CPU proof. Without it, section C still proves the shared
 * arithmetic against CUDA's conversion bit for bit; the device kernel calls the
 * same p2m3 functions, and the device run closes the last gap.
 *
 * Build: ./p2-m3-build.sh          (g++, CPU only)
 *        ./p2-m3-build.sh --device (nvcc; adds the GPU parity run)
 *
 * English-only code (gate: scripts/check-code-english.sh).
 */
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "p2-m3-mx-quant.h"
#include "../cuda/deepgemm/dg_expert_moe_common.h"

#if defined(__has_include)
#if __has_include(<cuda_fp8.h>)
#define P2M3_HAVE_CUDA_FP8 1
#include <cuda_fp8.h>
#endif
#endif
#ifndef P2M3_HAVE_CUDA_FP8
#define P2M3_HAVE_CUDA_FP8 0
#endif

namespace {

int g_checks = 0;
int g_failures = 0;
bool g_exhaustive = false;

void check(bool ok, const std::string& what, const std::string& detail = std::string()) {
  ++g_checks;
  std::printf("  [%s] %s%s%s\n", ok ? " ok " : "FAIL", what.c_str(),
              detail.empty() ? "" : " ", detail.c_str());
  if (!ok) ++g_failures;
}

void skip(const std::string& what, const std::string& why) {
  std::printf("  [skip] %s (%s)\n", what.c_str(), why.c_str());
}

std::string fmt(const char* f, ...) {
  char buf[512];
  va_list ap;
  va_start(ap, f);
  std::vsnprintf(buf, sizeof(buf), f, ap);
  va_end(ap);
  return std::string(buf);
}

// flashinfer's float_to_ue8m0_fast, transcribed from the PTX asm in
// flashinfer/quantization/quantization_cute_dsl_utils.py:167-204:
//   setp.le p_zero, x, 0        -> x <= 0 gives 0
//   bump = (mantissa != 0)      -> round toward +inf
//   if (exp == 0 && mantissa <= 0x400000) bump = 0    (tiny subnormal)
//   result = clamp(exp + bump, 0, 254)
int flashinfer_ue8m0_slow(float v) {
  if (!(v > 0.0f)) return 0;
  uint32_t b = 0;
  std::memcpy(&b, &v, sizeof(b));
  const uint32_t exp = (b >> 23) & 0xFFu;
  const uint32_t mant = b & 0x7FFFFFu;
  uint32_t bump = (mant != 0u) ? 1u : 0u;
  if (exp == 0u && mant <= 0x400000u) bump = 0u;
  uint32_t res = exp + bump;
  if (res > 254u) res = 254u;
  return static_cast<int>(res);
}

// Local E8M0 decode (independent of p2m3::e8m0_byte_to_scale).
float local_e8m0_scale(int byte) { return std::ldexp(1.0f, byte - 127); }

uint32_t xorshift(uint32_t& s) {
  s ^= s << 13;
  s ^= s >> 17;
  s ^= s << 5;
  return s;
}

uint16_t rnd_bf16(uint32_t& s) {
  const uint32_t r = xorshift(s);
  const uint32_t exp = r & 0xFFu;
  const uint32_t mant = (r >> 8) & 0x7Fu;
  const uint32_t sign = (r >> 15) & 1u;
  return static_cast<uint16_t>((sign << 15) | (exp << 7) | mant);
}

std::vector<uint16_t> adversarial_tensor(int64_t rows, int64_t cols) {
  std::vector<uint16_t> x(static_cast<size_t>(rows * cols), 0);
  uint32_t seed = 0x9E3779B9u;
  for (int64_t c = 0; c < cols; ++c) {
    x[0 * cols + c] = 0;                                                 // zeros
    x[1 * cols + c] = static_cast<uint16_t>(1 + (c % 96));               // bf16 subnormals
    x[2 * cols + c] = static_cast<uint16_t>((c & 1) ? 0xFF7Fu : 0x7F7Fu);  // +-max
    x[3 * cols + c] = static_cast<uint16_t>(((c & 1) ? 0xBC00u : 0x3C00u) + (c % 7));
    x[4 * cols + c] = static_cast<uint16_t>(c < 32 ? 0x3600u : 0x4A80u);  // 2^-19 vs 2^22
    // exact E8M0 tie candidates: 448 * 2^k, 224 * 2^k, 896 * 2^k
    const uint16_t ties[6] = {0x43E0u, 0x4360u, 0x4460u, 0x42E0u, 0x4260u, 0x4360u};
    x[5 * cols + c] = ties[(c / 32) % 6];
    // NaN / +-Inf row (out of contract, but the behaviour must be defined)
    x[6 * cols + c] = static_cast<uint16_t>((c % 3 == 0) ? 0x7FC0u
                                                         : ((c % 3 == 1) ? 0x7F80u : 0xFF80u));
    for (int64_t r = 7; r < rows; ++r) x[r * cols + c] = rnd_bf16(seed);
  }
  return x;
}

// Independent reference quantizer: engine scale rule + CUDA (or p2m3 fallback)
// conversion + a locally written packing loop. Returns the linear [rows, K/32]
// scale bytes and fills `q`.
std::vector<uint8_t> reference_quantize(const std::vector<uint16_t>& x, int64_t rows, int64_t cols,
                                        std::vector<uint8_t>* q) {
  const int64_t nb = cols / p2m3::kSfBlock;
  std::vector<uint8_t> sf(static_cast<size_t>(rows * nb), 0);
  q->assign(static_cast<size_t>(rows * cols), 0);
  for (int64_t r = 0; r < rows; ++r) {
    for (int64_t b = 0; b < nb; ++b) {
      float amax = 0.0f;
      for (int i = 0; i < p2m3::kSfBlock; ++i) {
        const float v = p2m3::bf16_bits_to_f32(x[r * cols + b * p2m3::kSfBlock + i]);
        // Comparison, not std::fmax: fmaxf can be lowered to a MAX instruction
        // whose NaN behaviour is implementation-defined (x86 maxss returns its
        // second operand, so a signalling NaN poisons the accumulator). The
        // contract is "maximum of the non-NaN magnitudes", which is what `>`
        // implements on every host.
        const float a = std::fabs(v);
        if (a > amax) amax = a;
      }
      const int byte = dg_expert_moe::fp8_scale_byte(amax);
      const float scale = local_e8m0_scale(byte);
      for (int i = 0; i < p2m3::kSfBlock; ++i) {
        const float v = p2m3::bf16_bits_to_f32(x[r * cols + b * p2m3::kSfBlock + i]);
#if P2M3_HAVE_CUDA_FP8
        (*q)[r * cols + b * p2m3::kSfBlock + i] =
            static_cast<uint8_t>(__nv_cvt_float_to_fp8(v / scale, __NV_SATFINITE, __NV_E4M3));
#else
        (*q)[r * cols + b * p2m3::kSfBlock + i] = p2m3::e4m3_from_f32(v / scale);
#endif
      }
      sf[r * nb + b] = static_cast<uint8_t>(byte);
    }
  }
  return sf;
}

// --------------------------------------------------------------------------
// A. the E8M0 scale rule
// --------------------------------------------------------------------------
void check_scale_rule() {
  std::printf("== A. E8M0 scale rule ==\n");
  // A1: the engine's own rule, iteration for iteration, over the positive bf16
  // domain (the only domain the kernel ever sees: amax of bf16 activations).
  {
    long n = 0, bad = 0;
    for (uint32_t h = 0; h < 0x8000u; ++h) {
      const float amax = p2m3::bf16_bits_to_f32(static_cast<uint16_t>(h));
      ++n;
      if (p2m3::fp8_scale_byte(amax) != dg_expert_moe::fp8_scale_byte(amax)) ++bad;
    }
    for (uint32_t h = 0x8000u; h < 0x10000u; ++h) {
      const float amax = p2m3::bf16_bits_to_f32(static_cast<uint16_t>(h));
      ++n;
      if (p2m3::fp8_scale_byte(amax) != dg_expert_moe::fp8_scale_byte(amax)) ++bad;
    }
    check(bad == 0, "engine rule reused verbatim on all 65536 bf16 amax values",
          fmt("(%ld values, %ld mismatches)", n, bad));
  }
  // A2: flashinfer's kernel rule, independent transcription. The two forms
  // (divide by 448 vs multiply by 1/448) are compared separately, because
  // flashinfer's quantizer normalises with a reciprocal multiply.
  {
    long n = 0, bad_div = 0, bad_mul = 0;
    for (uint32_t h = 0; h < 0x8000u; ++h) {
      const float amax = p2m3::bf16_bits_to_f32(static_cast<uint16_t>(h));
      if (!(amax > 0.0f)) continue;
      ++n;
      if (p2m3::fp8_scale_byte(amax) != flashinfer_ue8m0_slow(amax / p2m3::kE4m3Max)) ++bad_div;
      if (p2m3::fp8_scale_byte(amax) != flashinfer_ue8m0_slow(amax * (1.0f / p2m3::kE4m3Max)))
        ++bad_mul;
    }
    check(bad_div == 0 && bad_mul == 0,
          "ours == flashinfer float_to_ue8m0_fast on the positive bf16 domain",
          fmt("(%ld values; div %ld, mul %ld mismatches)", n, bad_div, bad_mul));
  }
  // A3: the same comparison over the whole positive f32 domain, where the
  // divide form is defined. The exclusion is the corner where amax/448
  // underflows to zero (amax < 448*2^-149), unreachable from bf16 input: there
  // the engine's clamp gives byte 0 while flashinfer's asm would give 0 too
  // (both are byte 0 -- the difference is only our explicit guard). --exhaustive
  // runs all 2^31-1 patterns; the default samples every exponent with 1024
  // mantissa strata plus all tiny magnitudes.
  {
    long n = 0, bad = 0;
    const uint32_t lo = 0x00000001u;                 // smallest positive f32
    const uint32_t hi = 0x7F800000u;                 // first infinity
    if (g_exhaustive) {
      for (uint32_t b = lo; b < hi; ++b) {
        float x = 0.0f;
        std::memcpy(&x, &b, sizeof(x));
        if (!(x / p2m3::kE4m3Max > 0.0f)) continue;  // f32 quotient underflow corner
        ++n;
        if (p2m3::fp8_scale_byte(x) != flashinfer_ue8m0_slow(x / p2m3::kE4m3Max)) ++bad;
      }
    } else {
      for (uint32_t e = 1; e < 255; ++e) {
        for (uint32_t k = 0; k < 1024; ++k) {
          const uint32_t mant = (k * 0x9E3779B9u) & 0x7FFFFFu;
          const uint32_t b = (e << 23) | mant;
          float x = 0.0f;
          std::memcpy(&x, &b, sizeof(x));
          if (!(x / p2m3::kE4m3Max > 0.0f)) continue;
          ++n;
          if (p2m3::fp8_scale_byte(x) != flashinfer_ue8m0_slow(x / p2m3::kE4m3Max)) ++bad;
        }
      }
      for (uint32_t b = lo; b < 0x00800000u; b += 617) {  // all tiny magnitudes
        float x = 0.0f;
        std::memcpy(&x, &b, sizeof(x));
        if (!(x / p2m3::kE4m3Max > 0.0f)) continue;
        ++n;
        if (p2m3::fp8_scale_byte(x) != flashinfer_ue8m0_slow(x / p2m3::kE4m3Max)) ++bad;
      }
    }
    check(bad == 0, "ours == flashinfer rule on the positive f32 domain",
          fmt("(%ld values%s, %ld mismatches)", n, g_exhaustive ? ", exhaustive" : "", bad));
  }
  // A4: CUDA's own host conversion, on the exactly-bf16 domain. The conversion
  // step takes the already-normalised value, so this isolates the rounding
  // direction from the amax normalisation.
#if P2M3_HAVE_CUDA_FP8
  {
    long n = 0, bad = 0;
    for (uint32_t h = 1; h < 0x8000u; ++h) {
      const float t = p2m3::bf16_bits_to_f32(static_cast<uint16_t>(h));
      if (!(t > 0.0f)) continue;
      ++n;
      const int want =
          static_cast<int>(__nv_cvt_float_to_e8m0(t, __NV_SATFINITE, cudaRoundPosInf));
      if (p2m3::fp8_ceil_log2_byte(t) != want) ++bad;
    }
    check(bad == 0, "conversion step == CUDA __nv_cvt_float_to_e8m0(SATFINITE, PosInf)",
          fmt("(%ld bf16 values, %ld mismatches)", n, bad));
  }
#else
  skip("conversion step vs CUDA __nv_cvt_float_to_e8m0", "cuda_fp8.h not available");
#endif
}

// --------------------------------------------------------------------------
// B. the E4M3 value step
// --------------------------------------------------------------------------
void check_e4m3() {
  std::printf("== B. E4M3 RNE + satfinite ==\n");
#if P2M3_HAVE_CUDA_FP8
  {
    long bad = 0;
    uint32_t first = 0;
    for (uint32_t h = 0; h < 0x10000u; ++h) {
      const float x = p2m3::bf16_bits_to_f32(static_cast<uint16_t>(h));
      const unsigned a = p2m3::e4m3_rne_satfinite_host(x);
      const unsigned b =
          static_cast<unsigned>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3));
      if (a != b) {
        if (bad == 0) first = h;
        ++bad;
      }
    }
    check(bad == 0, "host twin == CUDA __nv_cvt_float_to_fp8 on all 65536 bf16 values",
          bad ? fmt("(first bf16 0x%04x)", first) : std::string());
  }
  {
    // Every f32 bit pattern when --exhaustive (about 65 s here); otherwise the
    // positive subnormals (where a hand-written encoder usually breaks) plus a
    // stratified sweep of every exponent.
    long n = 0, bad = 0;
    if (g_exhaustive) {
      for (uint64_t b = 0; b < 0x100000000ull; ++b) {
        const uint32_t bits = static_cast<uint32_t>(b);
        float x = 0.0f;
        std::memcpy(&x, &bits, sizeof(x));
        ++n;
        if (p2m3::e4m3_rne_satfinite_host(x) !=
            static_cast<unsigned>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3)))
          ++bad;
      }
      check(bad == 0, "host twin == CUDA conversion on all 2^32 f32 bit patterns",
            fmt("(%ld values, %ld mismatches)", n, bad));
    } else {
      for (uint64_t b = 0; b < 0x01000000ull; ++b) {  // positive subnormals in full
        const uint32_t bits = static_cast<uint32_t>(b);
        float x = 0.0f;
        std::memcpy(&x, &bits, sizeof(x));
        ++n;
        if (p2m3::e4m3_rne_satfinite_host(x) !=
            static_cast<unsigned>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3)))
          ++bad;
      }
      for (unsigned e = 1; e < 256; ++e) {
        for (unsigned k = 0; k < 512; ++k) {
          const uint32_t mant = (k * 0x9E3779B9u) & 0x7FFFFFu;
          for (unsigned sign = 0; sign < 2; ++sign) {
            const uint32_t bits = (sign << 31) | (e << 23) | mant;
            float x = 0.0f;
            std::memcpy(&x, &bits, sizeof(x));
            ++n;
            if (p2m3::e4m3_rne_satfinite_host(x) !=
                static_cast<unsigned>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3)))
              ++bad;
          }
        }
      }
      check(bad == 0,
            "host twin == CUDA conversion on all positive subnormals + stratified f32",
            fmt("(%ld values, %ld mismatches)", n, bad));
    }
  }
  {
    // Rounding ties: +-16 ulp around every E4M3 grid point.
    long n = 0, bad = 0;
    for (unsigned ef = 0; ef < 16; ++ef) {
      for (unsigned mf = 0; mf < 8; ++mf) {
        if (ef == 15 && mf == 7) continue;  // NaN encoding
        const uint32_t base = (ef << 23) | (mf << 20);
        for (int d = -16; d <= 16; ++d) {
          for (unsigned sign = 0; sign < 2; ++sign) {
            uint32_t bits = base + static_cast<uint32_t>(d);
            if (sign) bits |= 0x80000000u;
            float x = 0.0f;
            std::memcpy(&x, &bits, sizeof(x));
            ++n;
            if (p2m3::e4m3_rne_satfinite_host(x) !=
                static_cast<unsigned>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3)))
              ++bad;
          }
        }
      }
    }
    check(bad == 0, "host twin == CUDA conversion on every grid point +-16 ulp",
          fmt("(%ld values, %ld mismatches)", n, bad));
  }
  {
    // Saturation and NaN encodings explicitly.
    const float sat = 1.0e30f;
    check(p2m3::e4m3_rne_satfinite_host(sat) == 0x7E &&
              p2m3::e4m3_rne_satfinite_host(-sat) == 0xFE &&
              p2m3::e4m3_rne_satfinite_host(__builtin_nanf("")) == 0x7F &&
              p2m3::e4m3_rne_satfinite_host(480.0f) == 0x7E,
          "saturation is +-448 (0x7e/0xfe), NaN is 0x7f, 480 saturates");
  }
#else
  skip("E4M3 twin vs CUDA", "cuda_fp8.h not available");
#endif
}

// --------------------------------------------------------------------------
// C. the quantizer and the layouts, bitwise vs an independent reference
// --------------------------------------------------------------------------
void check_quantizer() {
  std::printf("== C. block-32 quantizer and scale layouts (bitwise) ==\n");
  struct Case {
    int64_t rows, cols;
    char const* name;
  } const cases[] = {{8, 512, "adversarial 8x512"},
                     {130, 512, "adversarial 130x512 (straddles 128 rows)"},
                     {64, 4096, "random 64x4096 (GEMM1 shape)"},
                     {608, 2048, "random 608x2048 (GEMM2 padded shape)"}};
  for (auto const& cs : cases) {
    std::vector<uint16_t> x;
    if (cs.rows == 8 || cs.rows == 130) {
      x = adversarial_tensor(cs.rows, cs.cols);
    } else {
      x.assign(static_cast<size_t>(cs.rows * cs.cols), 0);
      uint32_t seed = 0x1234567u + static_cast<uint32_t>(cs.rows);
      for (size_t i = 0; i < x.size(); ++i) x[i] = rnd_bf16(seed);
    }
    std::vector<uint8_t> ref_q;
    const std::vector<uint8_t> ref_sf = reference_quantize(x, cs.rows, cs.cols, &ref_q);
    std::vector<uint8_t> q, sf;
    p2m3::quantize_act_cpu(x.data(), cs.rows, cs.cols, p2m3::SfLayout::Linear, cs.rows, &q, &sf);
    long q_bad = 0, sf_bad = 0;
    for (size_t i = 0; i < ref_q.size(); ++i)
      if (q[i] != ref_q[i]) ++q_bad;
    for (size_t i = 0; i < ref_sf.size(); ++i)
      if (sf[i] != ref_sf[i]) ++sf_bad;
    check(q_bad == 0 && sf_bad == 0, std::string(cs.name) + ": q and linear sf bitwise vs reference",
          fmt("(%zu + %zu bytes; q %ld, sf %ld mismatches)", q.size(), sf.size(), q_bad, sf_bad));
    // The swizzled emitters are a pure permutation of the same bytes.
    for (p2m3::SfLayout l : {p2m3::SfLayout::R8c4, p2m3::SfLayout::R128c4}) {
      const std::vector<uint8_t> sw = p2m3::sf_emit(l, sf.data(), cs.rows, cs.cols);
      const std::vector<uint8_t> wr = p2m3::sf_emit_reference(l, sf.data(), cs.rows, cs.cols);
      long bad = 0;
      for (size_t i = 0; i < wr.size(); ++i)
        if (sw[i] != wr[i]) ++bad;
      const std::vector<uint8_t> back = p2m3::sf_decode(l, sw, cs.rows, cs.cols);
      long rt = 0;
      for (size_t i = 0; i < back.size(); ++i)
        if (back[i] != sf[i]) ++rt;
      check(bad == 0 && rt == 0,
            std::string(cs.name) + " " + p2m3::sf_layout_name(l) +
                ": emit == reference and round trip",
            fmt("(%zu B; emit %ld, round trip %ld mismatches)", sw.size(), bad, rt));
    }
  }
  // Hand-built R8c4 and R128c4 for a 4x128 tensor: only the first tile is
  // populated and the offsets are small enough to enumerate by hand.
  {
    std::vector<uint8_t> lin(4 * 4);
    for (int i = 0; i < 16; ++i) lin[i] = static_cast<uint8_t>(0x40 + i);
    const std::vector<uint8_t> r8 = p2m3::sf_emit(p2m3::SfLayout::R8c4, lin.data(), 4, 128);
    std::vector<uint8_t> want_r8(32, 0);
    for (int i = 0; i < 4; ++i)
      for (int j = 0; j < 4; ++j) want_r8[i * 4 + j] = lin[i * 4 + j];
    const std::vector<uint8_t> r128 = p2m3::sf_emit(p2m3::SfLayout::R128c4, lin.data(), 4, 128);
    std::vector<uint8_t> want_r128(512, 0);
    for (int i = 0; i < 4; ++i)
      for (int j = 0; j < 4; ++j) want_r128[i * 16 + j] = lin[i * 4 + j];
    check(r8 == want_r8, "R8c4 of a 4x128 tensor matches the hand-built 32-byte tile",
          fmt("(%zu B)", r8.size()));
    check(r128 == want_r128, "R128c4 of a 4x128 tensor matches the hand-built 512-byte tile",
          fmt("(%zu B)", r128.size()));
  }
  // The engine's current buffer: same numel as linear, different bytes.
  {
    const int64_t rows = 128, cols = 4096;
    std::vector<uint8_t> lin(static_cast<size_t>(rows * cols / 32));
    for (size_t i = 0; i < lin.size(); ++i) lin[i] = static_cast<uint8_t>(i * 13u + 1u);
    const std::vector<uint8_t> eng = p2m3::engine_packed_words_emit(lin.data(), rows, cols);
    check(eng.size() == lin.size(), "engine packed-word buffer has the linear numel",
          fmt("(%zu B both)", eng.size()));
    long diff = 0;
    for (size_t i = 0; i < eng.size(); ++i)
      if (eng[i] != lin[i]) ++diff;
    check(diff > 0, "engine packed-word bytes are not the linear bytes",
          fmt("(%ld of %zu bytes differ)", diff, eng.size()));
    // Word 0 is blocks 0..3 of row 0, little-endian; byte 4 starts row 1.
    check(eng[0] == lin[0] && eng[1] == lin[1] && eng[2] == lin[2] && eng[3] == lin[3] &&
              eng[4] == lin[cols / 32 + 0] && eng[7] == lin[cols / 32 + 3],
          "packed word p*T+t carries blocks 4p..4p+3 of row t");
  }
}

// --------------------------------------------------------------------------
// D. the contract
// --------------------------------------------------------------------------
void check_contract() {
  std::printf("== D. linear [T, K/32] activation-scale contract ==\n");
  for (int64_t k : {4096, 2048}) {
    const int64_t nb = k / 32;
    std::vector<uint8_t> linear(static_cast<size_t>(64 * nb), 0x7F);
    std::vector<uint8_t> r128(static_cast<size_t>(p2m3::sf_bytes(p2m3::SfLayout::R128c4, 128, k)), 0);
    std::vector<uint8_t> eng128(static_cast<size_t>(128 * nb), 0);
    const p2m3::ActScaleCheck ok = p2m3::check_activation_scale(
        64, k, {linear.data(), static_cast<int64_t>(linear.size()), p2m3::SfBufferKind::Linear, nb});
    check(ok.accepted() && ok.vec_size == 32,
          fmt("K=%lld: linear [64, %lld] accepted with vec_size 32", (long long)k, (long long)nb));
    const p2m3::ActScaleCheck sw = p2m3::check_activation_scale(
        128, k, {r128.data(), static_cast<int64_t>(r128.size()), p2m3::SfBufferKind::R128c4, nb});
    check(sw.verdict == p2m3::ActScaleVerdict::RejectLayout && sw.vec_size == 32,
          fmt("K=%lld: R128c4 over 128 rows passes the size heuristic, rejected on layout",
              (long long)k),
          sw.detail);
    const p2m3::ActScaleCheck eng = p2m3::check_activation_scale(
        128, k, {eng128.data(), static_cast<int64_t>(eng128.size()),
                 p2m3::SfBufferKind::EnginePackedWords128, nb});
    check(eng.verdict == p2m3::ActScaleVerdict::RejectLayout,
          fmt("K=%lld: the engine's packed-word buffer is rejected on layout", (long long)k),
          eng.detail);
  }
  // A short K is rejected on the alignment clause (TMA view pads K/32 to 16).
  {
    std::vector<uint8_t> b(64 * 125, 0);
    const p2m3::ActScaleCheck r = p2m3::check_activation_scale(
        64, 4000, {b.data(), static_cast<int64_t>(b.size()), p2m3::SfBufferKind::Linear, 125});
    check(r.verdict == p2m3::ActScaleVerdict::RejectKAlignment,
          "K=4000 (K/32 not a multiple of 16) rejected on the alignment clause", r.detail);
  }
}

// --------------------------------------------------------------------------
// D2. host emulation of the device kernel (CPU-only regression asset)
//
// The device quantizer was first gated only on a GPU, and it disagreed with the
// twin at 608x2048 because the twin's amax reduction used fmaxf (which x86
// maxss lowers to a NaN-poisoning MAX) while the device's max.f32 skips NaNs.
// This test replays the kernel's exact structure on the host - one warp per
// 32-element block, the same butterfly order through max_accum, lane 0 owning
// the byte/scale and the sf write - so that class of divergence is caught with
// no GPU. It runs on the adversarial tensor with an extra signalling-NaN row.
// --------------------------------------------------------------------------
std::vector<uint16_t> kernel_emulation_tensor(int64_t rows, int64_t cols) {
  std::vector<uint16_t> x = adversarial_tensor(rows, cols);
  // Signalling NaNs (quiet bit clear) at 1-in-3 positions of one row: these are
  // what poisoned the sequential fmaxf accumulator on x86.
  for (int64_t c = 0; c < cols; ++c) {
    x[6 * cols + c] = static_cast<uint16_t>((c % 3 == 0) ? 0x7FAEu : ((c % 3 == 1) ? 0x7F80u : 0xFFAEu));
  }
  return x;
}

void emulated_kernel(const uint16_t* x, int rows, int cols, p2m3::SfLayout layout,
                     std::vector<uint8_t>* q, std::vector<uint8_t>* sf) {
  const int warps = 8;
  const int nb = cols / p2m3::kSfBlock;
  q->assign(static_cast<size_t>(rows) * cols, 0);
  sf->assign(static_cast<size_t>(p2m3::sf_bytes(layout, rows, cols)), 0);
  for (int row = 0; row < rows; ++row) {
    for (int warp = 0; warp < warps; ++warp) {
      for (int b = warp; b < nb; b += warps) {
        float v[32];
        for (int lane = 0; lane < 32; ++lane) {
          v[lane] = p2m3::bf16_bits_to_f32(x[static_cast<size_t>(row) * cols + b * 32 + lane]);
        }
        float acc[32];
        for (int lane = 0; lane < 32; ++lane) acc[lane] = std::fabs(v[lane]);
        for (int off = 16; off > 0; off >>= 1) {
          float prev[32];
          std::memcpy(prev, acc, sizeof(prev));  // warp-synchronous: shuffle first, then update
          for (int lane = 0; lane < 32; ++lane) acc[lane] = p2m3::max_accum(prev[lane], prev[lane ^ off]);
        }
        // lane 0 computes the byte and the scale, then broadcasts both
        const int byte = p2m3::fp8_scale_byte(acc[0]);
        const float scale = p2m3::e8m0_byte_to_scale(byte);
        for (int lane = 0; lane < 32; ++lane) {
          (*q)[static_cast<size_t>(row) * cols + b * 32 + lane] = p2m3::quantize_value(v[lane], scale);
        }
        int64_t i = 0, j = 0;
        const int64_t off = p2m3::sf_offset(layout, row, b, rows, cols);
        if (p2m3::sf_decode_offset(layout, off, rows, cols, p2m3::kSfBlock, &i, &j)) {
          (*sf)[off] = static_cast<uint8_t>(byte);
        }
      }
    }
  }
}

void check_kernel_emulation() {
  std::printf("== D2. host emulation of the device kernel (no GPU needed) ==\n");
  struct Case {
    int64_t rows, cols;
    p2m3::SfLayout layout;
  } const cases[] = {{130, 512, p2m3::SfLayout::Linear},
                     {130, 512, p2m3::SfLayout::R8c4},
                     {130, 512, p2m3::SfLayout::R128c4},
                     {64, 4096, p2m3::SfLayout::Linear},
                     {608, 2048, p2m3::SfLayout::R8c4}};
  for (auto const& c : cases) {
    const std::vector<uint16_t> x = kernel_emulation_tensor(c.rows, c.cols);
    std::vector<uint8_t> q_twin, sf_twin, q_emu, sf_emu;
    p2m3::quantize_act_cpu(x.data(), c.rows, c.cols, c.layout, c.rows, &q_twin, &sf_twin);
    emulated_kernel(x.data(), static_cast<int>(c.rows), static_cast<int>(c.cols), c.layout, &q_emu,
                    &sf_emu);
    long q_bad = 0, sf_bad = 0;
    for (size_t i = 0; i < q_twin.size(); ++i)
      if (q_twin[i] != q_emu[i]) ++q_bad;
    for (size_t i = 0; i < sf_twin.size(); ++i)
      if (sf_twin[i] != sf_emu[i]) ++sf_bad;
    check(q_bad == 0 && sf_bad == 0,
          fmt("kernel emulation == twin, %lldx%lld %s (sNaN row included)",
              (long long)c.rows, (long long)c.cols, p2m3::sf_layout_name(c.layout)),
          fmt("(q %ld, sf %ld mismatches)", q_bad, sf_bad));
  }
}

#if defined(__CUDACC__)
// --------------------------------------------------------------------------
// E. device kernel vs CPU twin, bit for bit (needs a GPU)
// --------------------------------------------------------------------------
void check_device() {
  std::printf("== E. device quantizer vs CPU twin (bitwise) ==\n");
  int devices = 0;
  const cudaError_t rc = cudaGetDeviceCount(&devices);
  if (rc != cudaSuccess || devices == 0) {
    skip("device kernel parity", "no CUDA device in this process");
    return;
  }
  // E1: the device E4M3 conversion vs the host twin, on its own. Finite inputs
  // are the contract domain and are gated; the non-finite corners are printed
  // for the record (the quantizer canonicalises NaN before this step).
  {
    std::vector<float> finite_in, corner_in;
    for (uint32_t h = 0; h < 0x10000u; ++h) {
      const float v = p2m3::bf16_bits_to_f32(static_cast<uint16_t>(h));
      if (std::isfinite(v)) finite_in.push_back(v);
    }
    const float corners[] = {0.0f,          -0.0f,        448.0f,       464.0f,
                             480.0f,        1.0e30f,      -1.0e30f,     3.4028235e38f,
                             0.001953125f, 0.0029296875f, 1.4012984643e-45f,
                             INFINITY,      -INFINITY,    __builtin_nanf(""), -__builtin_nanf("")};
    for (float v : corners) corner_in.push_back(v);
    std::vector<uint8_t> host_out, dev_out;
    std::string detail;
    const int bad = p2m3::device_e4m3_parity(finite_in, &host_out, &dev_out, &detail);
    check(bad == 0, fmt("device E4M3 conversion == host twin on %zu finite bf16 values",
                        finite_in.size()),
          detail);
    const int cbad = p2m3::device_e4m3_parity(corner_in, &host_out, &dev_out, &detail);
    std::printf("  [info] non-finite/limit corners: %d of %zu differ (%s)\n", cbad,
                corner_in.size(), detail.c_str());
  }
  struct Case {
    int64_t rows, cols;
    p2m3::SfLayout layout;
  } const cases[] = {{130, 512, p2m3::SfLayout::Linear},
                     {130, 512, p2m3::SfLayout::R8c4},
                     {130, 512, p2m3::SfLayout::R128c4},
                     {64, 4096, p2m3::SfLayout::Linear},
                     {608, 2048, p2m3::SfLayout::R8c4}};
  for (auto const& c : cases) {
    const std::vector<uint16_t> x = kernel_emulation_tensor(c.rows, c.cols);
    std::vector<uint8_t> q, sf;
    std::string detail;
    const int bad = p2m3::device_quantize_parity(x.data(), static_cast<int>(c.rows),
                                                 static_cast<int>(c.cols), c.layout, &q, &sf,
                                                 &detail);
    check(bad == 0,
          fmt("device == CPU twin, %lldx%lld %s", (long long)c.rows, (long long)c.cols,
              p2m3::sf_layout_name(c.layout)),
          detail);
  }
}
#endif

}  // namespace

int main(int argc, char** argv) {
  bool device = false;
  for (int i = 1; i < argc; ++i) {
    const char* a = argv[i];
    if (std::strcmp(a, "--exhaustive") == 0) {
      g_exhaustive = true;
    } else if (std::strcmp(a, "--device") == 0) {
      device = true;
    } else if (std::strcmp(a, "--help") == 0 || std::strcmp(a, "-h") == 0) {
      std::printf(
          "usage: %s [--exhaustive] [--device]\n"
          "  --exhaustive  sweep all 2^31 positive f32 and all 2^32 f32 bit patterns\n"
          "  --device      also run the device kernel and memcmp it with the CPU twin\n",
          argv[0]);
      return 0;
    } else {
      std::printf("unknown argument: %s\n", a);
      return 2;
    }
  }
  std::printf("P2-M3 numeric layer unit test (exhaustive=%d, device=%d)\n\n", g_exhaustive ? 1 : 0,
              device ? 1 : 0);
  int numeric_checks = 0;
  const int numeric = p2m3::selfcheck_numeric(stdout, &numeric_checks);
  g_checks += numeric_checks;
  if (numeric != 0) g_failures += numeric;
  std::printf("\n");
  check_scale_rule();
  std::printf("\n");
  check_e4m3();
  std::printf("\n");
  check_quantizer();
  std::printf("\n");
  check_contract();
  std::printf("\n");
  check_kernel_emulation();
#if defined(__CUDACC__)
  std::printf("\n");
  if (device) check_device();
  else skip("device kernel parity", "pass --device to run it");
#else
  (void)device;
  std::printf("\n");
  skip("device kernel parity", "built without nvcc (p2-m3-build.sh --device)");
#endif
  std::printf("\nP2M3_SELFTEST checks=%d failures=%d exhaustive=%d device=%d\n", g_checks,
              g_failures, g_exhaustive ? 1 : 0, device ? 1 : 0);
  return g_failures == 0 ? 0 : 1;
}
