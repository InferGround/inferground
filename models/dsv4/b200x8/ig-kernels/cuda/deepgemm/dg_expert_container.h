/* ROUTE-E0: expert-shape plan + MXFP4/MXFP8 block-scale container codecs
 * for the DeepGEMM SM100 1D1D GEMM C ABI.
 *
 * Header-only and CUDA-free on purpose. The CPU-only build leg
 * (scripts/dsv4/deepgemm-build.sh) compiles dg_expert_plan_check.cpp with a
 * plain host compiler and runs the shape / alignment / container self-check
 * with no toolkit and no device. deep_gemm_cabi_expert.cpp includes this same
 * header, so the device gate and the CPU self-check share one definition of
 * the container layout.
 *
 * Layout authority (this file invents no format):
 *   - value codecs  : DeepGEMM 057ca596 deep_gemm/utils/math.py
 *                     (_quantize_to_fp4_e2m1, per_token_cast_to_fp4,
 *                      per_token_cast_to_fp8, ceil_to_ue8m0)
 *   - SF packing    : the W-B/W-D byte recipe already verified on device by
 *                     deep_gemm_cabi_selftest.cpp::pack_sf
 *   - granularity   : MXFP4 B forces kGranKA == kGranKB == 32
 *                     (sm100_fp8_fp4_gemm_1d1d.cuh:89)
 *
 * English-only code (gate: scripts/check-code-english.sh).
 */
#ifndef DG_EXPERT_CONTAINER_H
#define DG_EXPERT_CONTAINER_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace dg_expert {

/* SM100 contiguous/masked m-grouped M alignment (dg_mk_alignment()). */
constexpr int kMkAlign = 128;
/* Block-scale granularity along K. MXFP4 B pins A to 32 as well. */
constexpr int kGranK = 32;
/* Logical container cost: 4 bit value + 8 bit scale per 32 elements. */
constexpr int kMxFp4BytesPer32 = 16 + 1;   /* 17 B / 32 elems */
constexpr int kMxFp8BytesPer32 = 32 + 1;   /* 33 B / 32 elems */

/* ------------------------------------------------------------------ codecs */

inline float e2m1_code_to_f32(int code) {
    static const float table[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = table[code & 0x7];
    return (code & 0x8) ? -v : v;
}

/* Upstream midpoint rule (_quantize_to_fp4_e2m1): boundaries with a per
 * boundary round-up flag, so exact ties go to the even code. */
inline int f32_to_e2m1_code(float x) {
    const float ax = std::fabs(x);
    static const float boundary[7] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f};
    static const bool round_up[7] = {false, true, false, true, false, true, false};
    int code = 0;
    for (int i = 0; i < 7; ++i) {
        const bool hit = round_up[i] ? (ax >= boundary[i]) : (ax > boundary[i]);
        if (hit)
            code += 1;
    }
    const bool sign = (x < 0.0f) && (code != 0);
    return code | (sign ? 0x8 : 0x0);
}

inline float e4m3_bits_to_f32(uint8_t b) {
    const int sign = (b >> 7) & 1;
    const int exp = (b >> 3) & 0xF;
    const int man = b & 0x7;
    float value;
    if (exp == 0)
        value = std::ldexp(static_cast<float>(man) / 8.0f, -6);
    else
        value = std::ldexp(1.0f + static_cast<float>(man) / 8.0f, exp - 7);
    return sign ? -value : value;
}

/* Round-to-nearest-even to E4M3 with saturation at +-448 (the cast torch's
 * .to(torch.float8_e4m3fn) performs upstream). 0x7F/0xFF are NaN and are never
 * produced for finite input.
 *
 * The tie rule is EVEN, matching the device's
 * __nv_cvt_float_to_fp8(..., __NV_SATFINITE, __NV_E4M3) (cvt.rn.satfinite);
 * std::lround's ties-away-from-zero is a different quantizer. The distinction
 * matters exactly where this codec meets a bf16 value (the fused mid): bf16
 * keeps 8 significand bits and E4M3 keeps 4, so ~1/16 of the inputs sit on an
 * E4M3 midpoint and half of those round the other way. That made the device
 * gate's host dequant(container) reference disagree with the kernel by up to
 * 7% of amax on the masked chain (a measured run) even though the
 * kernel itself sat at the container floor against the unquantised truth. */
inline uint8_t f32_to_e4m3_bits(float x) {
    const uint32_t sign = (std::signbit(x) ? 1u : 0u) << 7;
    const float a = std::fabs(x);
    if (!(a > 0.0f))
        return static_cast<uint8_t>(sign);
    if (a >= 448.0f)
        return static_cast<uint8_t>(sign | 0x7E);   /* saturate to max normal */
    int exp = 0;
    const float f = std::frexp(a, &exp);            /* a = f * 2^exp, f in [0.5,1) */
    const int e = exp - 1;                          /* normalized exponent */
    if (e < -6) {
        /* Subnormal: step is 2^-6 / 8 = 2^-9. */
        int r = static_cast<int>(std::nearbyint(a * 512.0f));
        if (r > 7)
            r = 7;
        return static_cast<uint8_t>(sign | static_cast<uint32_t>(r));
    }
    int man = static_cast<int>(std::nearbyint((f * 2.0f - 1.0f) * 8.0f));
    int biased = e + 7;
    if (man == 8) {
        man = 0;
        biased += 1;
    }
    if (biased >= 16)
        return static_cast<uint8_t>(sign | 0x7E);
    return static_cast<uint8_t>(sign | (static_cast<uint32_t>(biased) << 3) |
                                static_cast<uint32_t>(man));
}

inline float ue8m0_exp_to_f32(uint8_t e) { return std::ldexp(1.0f, static_cast<int>(e) - 127); }

/* Upstream ceil_to_ue8m0: exponent of |x|, rounded up by one whenever the
 * mantissa is non-zero, clamped to [1, 254]; returned as the raw E8M0 byte. */
inline uint8_t ceil_to_ue8m0_exp(float x) {
    uint32_t bits = 0;
    const float a = std::fabs(x);
    std::memcpy(&bits, &a, sizeof(bits));
    int exp = static_cast<int>((bits >> 23) & 0xFFu) + (((bits & 0x7FFFFFu) != 0u) ? 1 : 0);
    if (exp < 1)
        exp = 1;
    if (exp > 254)
        exp = 254;
    return static_cast<uint8_t>(exp);
}

/* --------------------------------------------------------------- quantizers */

/* MXFP4 (E2M1) block quantiser over one 32-element K block.
 * x holds n values (n <= 32, padded with zero); out_packed receives n/2 bytes
 * (low nibble = even K index); returns the E8M0 scale byte. */
inline uint8_t quantize_mxfp4_block(const float* x, int n, uint8_t* out_packed) {
    float amax = 0.0f;
    for (int i = 0; i < n; ++i) {
        const float a = std::fabs(x[i]);
        if (a > amax)
            amax = a;
    }
    if (amax < 1e-4f)
        amax = 1e-4f;
    const uint8_t sf_exp = ceil_to_ue8m0_exp(amax / 6.0f);
    const float inv = 1.0f / ue8m0_exp_to_f32(sf_exp);
    for (int i = 0; i < n; i += 2) {
        const int lo = f32_to_e2m1_code(x[i] * inv) & 0xF;
        const int hi = (i + 1 < n) ? (f32_to_e2m1_code(x[i + 1] * inv) & 0xF) : 0;
        out_packed[i / 2] = static_cast<uint8_t>(lo | (hi << 4));
    }
    return sf_exp;
}

/* MXFP8 (E4M3) block quantiser over one 32-element K block. */
inline uint8_t quantize_mxfp8_block(const float* x, int n, uint8_t* out_fp8) {
    float amax = 0.0f;
    for (int i = 0; i < n; ++i) {
        const float a = std::fabs(x[i]);
        if (a > amax)
            amax = a;
    }
    if (amax < 1e-4f)
        amax = 1e-4f;
    const uint8_t sf_exp = ceil_to_ue8m0_exp(amax / 448.0f);
    const float inv = 1.0f / ue8m0_exp_to_f32(sf_exp);
    for (int i = 0; i < n; ++i)
        out_fp8[i] = f32_to_e4m3_bits(x[i] * inv);
    return sf_exp;
}

/* MXFP8 with a 128-element K block and a 128-row MN block: the W-D control
 * pairing (E4M3 A with gran_k_a = 128). One E8M0 scale is shared by a whole
 * 128x128 tile, so the tile amax spans every row of the block and the per-row
 * quantiser below stays a pure function of one row plus that scale. */
inline uint8_t mxfp8_sf_exp_for_tile_amax(float amax) {
    if (amax < 1e-4f)
        amax = 1e-4f;
    return ceil_to_ue8m0_exp(amax / 448.0f);
}

inline void quantize_mxfp8_row_with_sf(const float* x, int n, uint8_t sf_exp, uint8_t* out_fp8) {
    const float inv = 1.0f / ue8m0_exp_to_f32(sf_exp);
    for (int i = 0; i < n; ++i)
        out_fp8[i] = f32_to_e4m3_bits(x[i] * inv);
}

/* Dequantise one MXFP4 byte pair back to two fp32 values. */
inline void dequantize_mxfp4_pair(uint8_t packed, uint8_t sf_exp, float* out2) {
    const float s = ue8m0_exp_to_f32(sf_exp);
    out2[0] = e2m1_code_to_f32(packed & 0xF) * s;
    out2[1] = e2m1_code_to_f32((packed >> 4) & 0xF) * s;
}

/* ------------------------------------------------------- SF int32 packing */

/* W-B packed UE8M0 recipe (identical to deep_gemm_cabi_selftest.cpp::pack_sf):
 * align(mn,4) * ceil(sf_k/4) int32 words; word p*tma_mn + m holds the
 * little-endian K run 4p..4p+3 of block row m/gran_mn. */
inline std::vector<uint32_t> pack_sf(const std::vector<uint8_t>& sf, int mn, int sf_k, int gran_mn) {
    const int tma_mn = ((mn + 3) / 4) * 4;
    const int packed_sf_k = (sf_k + 3) / 4;
    std::vector<uint32_t> out(static_cast<size_t>(tma_mn) * packed_sf_k, 0u);
    for (int p = 0; p < packed_sf_k; ++p) {
        for (int m = 0; m < mn; ++m) {
            uint32_t word = 0;
            for (int j = 0; j < 4 && p * 4 + j < sf_k; ++j) {
                const size_t idx =
                    static_cast<size_t>(m / gran_mn) * static_cast<size_t>(sf_k) + p * 4 + j;
                word |= static_cast<uint32_t>(sf[idx]) << (8 * j);
            }
            out[static_cast<size_t>(p) * tma_mn + m] = word;
        }
    }
    return out;
}

/* ------------------------------------------------------------- expert plan */

/* EP geometry of the DSV4 routed-expert segment. Defaults are the model
 * constants: hidden 4096,
 * expert hidden 2048, n_routed_experts 256, top-k 8. world is the EP size; the
 * smoke lane uses 8, which fixes 32 local experts per rank. */
struct Plan {
    int n_embd = 4096;          /* hidden: K of gate/up, N of down            */
    int n_ff_exp = 2048;        /* expert intermediate: N of gate/up, K of down */
    int n_expert = 256;         /* routed experts, global                     */
    int n_expert_used = 8;      /* top-k                                      */
    int world = 8;              /* EP size                                    */
    int rows_per_expert = 8;    /* valid rows per local expert (decode-ish)    */

    int local_experts() const { return n_expert > 0 && world > 0 ? n_expert / world : 0; }
    /* Masked layout: A[G, m, K] with m padded to kMkAlign. */
    int masked_m() const {
        const int r = rows_per_expert;
        return ((r + kMkAlign - 1) / kMkAlign) * kMkAlign;
    }
    /* Contiguous layout: A[m_total, K], each group on a kMkAlign boundary. */
    int contiguous_m() const { return local_experts() * masked_m(); }
    bool exact_rows() const { return rows_per_expert % kMkAlign == 0; }
};

/* ---------------------------------------------------- ggml Q8_0 weight slab */

/* The second mmq arm consumes the ggml Q8_0 weight layout, whose byte semantics
 * are defined by our own kernel gate at ig_mmq.cu:605,626-636: 34 bytes per 32
 * elements, blk[0..1] the little-endian fp16 scale of amax/127, then 32 int8
 * values of lrintf(x / scale) clamped to +/-127. As with MXFP4, reusing this
 * layout keeps the paired A/B on one fp32 source without inventing a format. */
constexpr int kGgmlQ8_0BytesPer32 = 34;

/* Portable fp16 round-to-nearest-even, so this header needs no CUDA. */
inline uint16_t f32_to_f16_bits(float value) {
    uint32_t x = 0;
    std::memcpy(&x, &value, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    const uint32_t mant = x & 0x7FFFFFu;
    if (exp >= 0x1F)
        return static_cast<uint16_t>(sign | 0x7C00u);
    if (exp <= 0) {
        if (exp < -10)
            return static_cast<uint16_t>(sign);
        const uint32_t m = (mant | 0x800000u) >> static_cast<uint32_t>(1 - exp);
        const uint32_t rounded = m + ((m >> 13) & 1u);
        return static_cast<uint16_t>(sign | (rounded >> 13));
    }
    uint32_t half = (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1u) != 0))
        ++half;
    return static_cast<uint16_t>(sign | half);
}

inline float f16_bits_to_f32(uint16_t bits) {
    const uint32_t sign = static_cast<uint32_t>(bits & 0x8000u) << 16;
    const uint32_t exp = (bits >> 10) & 0x1Fu;
    const uint32_t mant = bits & 0x3FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            uint32_t e = 127 - 15 + 1;
            uint32_t m = mant;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                --e;
            }
            out = sign | (e << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (exp == 0x1Fu) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

inline void pack_q8_0_ggml_block(const float* x32, uint8_t* block34) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const float a = std::fabs(x32[i]);
        if (a > amax)
            amax = a;
    }
    const float scale = amax / 127.0f;
    const uint16_t s16 = f32_to_f16_bits(scale);
    block34[0] = static_cast<uint8_t>(s16 & 0xFFu);
    block34[1] = static_cast<uint8_t>(s16 >> 8);
    for (int i = 0; i < 32; ++i) {
        int qi = scale > 0.0f ? static_cast<int>(std::lrintf(x32[i] / scale)) : 0;
        if (qi > 127)
            qi = 127;
        if (qi < -127)
            qi = -127;
        block34[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(qi));
    }
}

inline void dequant_q8_0_ggml_block(const uint8_t* block34, float* x32) {
    const uint16_t s16 = static_cast<uint16_t>(block34[0] | (block34[1] << 8));
    const float scale = f16_bits_to_f32(s16);
    for (int i = 0; i < 32; ++i)
        x32[i] = static_cast<float>(static_cast<int8_t>(block34[2 + i])) * scale;
}

inline void pack_q8_0_ggml_slab(uint8_t* slab, const float* x, int rows, int cols) {
    const int blocks = cols / kGranK;
    for (int r = 0; r < rows; ++r)
        for (int b = 0; b < blocks; ++b)
            pack_q8_0_ggml_block(x + static_cast<size_t>(r) * cols + b * kGranK,
                                 slab + (static_cast<size_t>(r) * blocks + b) *
                                            kGgmlQ8_0BytesPer32);
}

/* One failed predicate. */
struct Violation {
    std::string what;
    std::string detail;
};

/* Shape / alignment predicates on explicit sizes. Returns every violation
 * (never short-circuits) so one CPU run reports the whole picture. Kept
 * separate from Plan so a caller-supplied (possibly padded by someone else)
 * row count can be checked directly -- that is what the negative controls
 * below exercise. */
inline std::vector<Violation> validate_shape(int local_experts, int n_expert, int world,
                                             int n_expert_used, int n_embd, int n_ff_exp,
                                             int masked_m, int contiguous_m) {
    std::vector<Violation> v;
    const auto fail = [&v](const char* what, const std::string& detail) {
        Violation x;
        x.what = what;
        x.detail = detail;
        v.push_back(x);
    };
    if (n_expert <= 0 || world <= 0 || n_expert % world != 0)
        fail("world_divisibility", "n_expert must be a positive multiple of world");
    if (local_experts < 1)
        fail("local_experts", "local expert count must be >= 1");
    if (n_expert_used <= 0 || n_expert_used > n_expert)
        fail("topk_range", "n_expert_used must be in 1..n_expert");
    if (n_embd % kGranK != 0)
        fail("k_gran_n_embd", "n_embd must be a multiple of 32");
    if (n_ff_exp % kGranK != 0)
        fail("k_gran_n_ff", "n_ff_exp must be a multiple of 32");
    if (masked_m <= 0 || masked_m % kMkAlign != 0)
        fail("masked_m_align", "masked m must be a positive multiple of 128");
    if (contiguous_m <= 0 || contiguous_m % kMkAlign != 0)
        fail("contiguous_m_align", "contiguous total m must be a positive multiple of 128");
    return v;
}

inline std::vector<Violation> validate_plan(const Plan& p) {
    return validate_shape(p.local_experts(), p.n_expert, p.world, p.n_expert_used, p.n_embd,
                          p.n_ff_exp, p.masked_m(), p.contiguous_m());
}

/* --------------------------------------------------- ggml MXFP4 weight slab */

/* The mmq expert arms consume the ggml MXFP4 weight layout, whose byte
 * semantics are defined by OUR OWN kernel gate: ig_mmq.cu:868-877 dequantises
 * a block as blk[0] = E8M0 exponent and blk[1+i] holding element i in the LOW
 * nibble and element 16+i in the HIGH nibble, with the E2M1 table
 * ig_mmq.cu:772-775 {0,.5,1,1.5,2,3,4,6, 0,-.5,-1,-1.5,-2,-3,-4,-6}.
 *
 * That nibble encoding is IDENTICAL to the DeepGEMM one used above (low three
 * bits magnitude, bit three sign); the two formats differ only in how the
 * nibbles are paired into bytes and where the scale byte lives. So packing the
 * mmq slab from the same fp32 source reuses the codecs in this header rather
 * than introducing any new format -- which is what makes the paired A/B share
 * one fp32 source.
 *
 * 17 bytes per 32-element K block, row-major over (expert, row, k-block). */
constexpr int kGgmlMxfp4BytesPer32 = 17;

inline void pack_mxfp4_ggml_block(const float* x32, uint8_t* block17) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const float a = std::fabs(x32[i]);
        if (a > amax)
            amax = a;
    }
    if (amax < 1e-4f)
        amax = 1e-4f;
    const uint8_t sf_exp = ceil_to_ue8m0_exp(amax / 6.0f);
    block17[0] = sf_exp;
    const float inv = 1.0f / ue8m0_exp_to_f32(sf_exp);
    for (int i = 0; i < 16; ++i) {
        const int lo = f32_to_e2m1_code(x32[i] * inv) & 0xF;
        const int hi = f32_to_e2m1_code(x32[i + 16] * inv) & 0xF;
        block17[1 + i] = static_cast<uint8_t>(lo | (hi << 4));
    }
}

/* Mirror of the reference dequant at ig_mmq.cu:868-877, used both by the paired
 * lane and by the self-proof below. */
inline void dequant_mxfp4_ggml_block(const uint8_t* block17, float* x32) {
    const float scale = block17[0] <= 0 ? 0.0f : ue8m0_exp_to_f32(block17[0]);
    for (int i = 0; i < 16; ++i) {
        x32[i] = e2m1_code_to_f32(block17[1 + i] & 0xF) * scale;
        x32[i + 16] = e2m1_code_to_f32(block17[1 + i] >> 4) * scale;
    }
}

/* Pack a whole row-major slab: rows x ceil(cols/32) blocks, 17 bytes each. */
inline void pack_mxfp4_ggml_slab(uint8_t* slab, const float* x, int rows, int cols) {
    const int blocks = cols / kGranK;
    for (int r = 0; r < rows; ++r)
        for (int b = 0; b < blocks; ++b)
            pack_mxfp4_ggml_block(x + static_cast<size_t>(r) * cols + b * kGranK,
                                  slab + (static_cast<size_t>(r) * blocks + b) * kGgmlMxfp4BytesPer32);
}

/* ------------------------------------------------------------ value source */

/* Counter-based value source, shared by the C++ gate and mirrored bit for bit
 * by the Rust lane's --paired mode: the same (seed, group, row, col) always
 * yields the same value, so a device-level A/B on "the same batch of tensors"
 * is checkable on the host instead of asserted. Any change here must be
 * mirrored in ig-expert-gemm-route.rs; dg_expert_plan_check --dump-values and
 * the Rust --paired-dump exist so a drift fails loudly. */
inline float value_at(uint64_t seed, uint64_t g, uint64_t row, uint64_t col) {
    uint64_t x = seed ^ (g * 0x9E3779B97F4A7C15ULL) ^ (row * 0xBF58476D1CE4E5B9ULL) ^
                 (col * 0x94D049BB133111EBULL);
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBULL;
    x ^= x >> 31;
    return static_cast<float>(static_cast<double>(x % 2000001ULL) / 1000000.0 - 1.0);
}

/* ------------------------------------------------------------------ stats */

struct Error {
    double linf_rel = 0.0;   /* max |got-ref| / max|ref|              */
    double p95_rel = 0.0;    /* 95th percentile of the same ratio     */
    double rel_rms = 0.0;    /* rms(got-ref) / rms(ref)               */
    double max_abs = 0.0;
    double amax = 0.0;
    long count = 0;
};

inline Error compare(const std::vector<float>& got, const std::vector<float>& ref) {
    Error s;
    const size_t n = ref.size();
    s.count = static_cast<long>(n);
    double amax = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double a = std::fabs(static_cast<double>(ref[i]));
        if (a > amax)
            amax = a;
    }
    const double den = amax > 0.0 ? amax : 1e-30;
    std::vector<double> rel;
    rel.reserve(n);
    double sq_err = 0.0;
    double sq_ref = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i]));
        const double r = static_cast<double>(ref[i]);
        sq_err += d * d;
        sq_ref += r * r;
        if (std::isnan(d) || std::isinf(d))
            s.linf_rel = std::numeric_limits<double>::infinity();
        else if (d / den > s.linf_rel)
            s.linf_rel = d / den;
        if (!std::isnan(d) && d > s.max_abs)
            s.max_abs = d;
        rel.push_back(std::isnan(d) ? std::numeric_limits<double>::infinity() : d / den);
    }
    if (n > 0 && sq_ref > 0.0)
        s.rel_rms = std::sqrt(sq_err / sq_ref);
    if (!rel.empty()) {
        const size_t idx = static_cast<size_t>((rel.size() - 1) * 0.95);
        std::nth_element(rel.begin(), rel.begin() + idx, rel.end());
        s.p95_rel = rel[idx];
    }
    s.amax = amax;
    return s;
}

/* Deterministic LCG so the self-check numbers are reproducible byte for byte. */
struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed) {}
    uint32_t next() {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<uint32_t>(state >> 33);
    }
    /* Uniform in [-1, 1). */
    float uniform() { return static_cast<float>(next() % 2000001) / 1000000.0f - 1.0f; }
};

}  // namespace dg_expert

#endif  /* DG_EXPERT_CONTAINER_H */
