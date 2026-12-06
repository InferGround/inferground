/* ROUTE-E0 stage-2 P2: host twins for the fused silu-mul-fp8-quant kernel.
 *
 * Header-only and CUDA-free. The CPU-only build leg
 * (scripts/dsv4/deepgemm-build.sh) runs dg_expert_moe_plan_check.cpp against
 * these twins, and the device gate (dg_expert_moe_gate.cpp) uses the same
 * twins as its reference, so the self-check and the gate share one definition
 * of the fused kernel's numeric contract.
 *
 * The device kernel (dg_expert_silu_mul_quant.cu) is written so the twins
 * here reproduce it bit for bit on finite inputs:
 *   - silu(gate) is evaluated in fp32 and rounded to bf16 (device: expf, host:
 *     std::exp; the two may differ by <= 2 ulp in fp32, which only changes a
 *     bf16 result when the value sits within ~2^-22 of a bf16 rounding
 *     boundary -- the unit check feeds values far from every boundary);
 *   - the silu-mul product is rounded to bf16 (bf16 x bf16 is exact in fp32);
 *   - the scale rule is ig_fp8_act_quant.cu fp8_scale_byte, bit-exact fp32
 *     integer math on both sides;
 *   - the E4M3 step is round-to-nearest-even with saturation at +-448
 *     (dg_expert::f32_to_e4m3_bits mirrors the device __NV_SATFINITE cast);
 *   - the packed UE8M0 words follow the pack_sf recipe (word p*T + t holds
 *     the K-run 4p..4p+3 of token row t, little-endian bytes), with the tile
 *     exponent replicated into every row of the expert's T-row tile.
 *
 * English-only code (gate: scripts/check-code-english.sh).
 */
#ifndef DG_EXPERT_MOE_COMMON_H
#define DG_EXPERT_MOE_COMMON_H

#include "dg_expert_container.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace dg_expert_moe {

constexpr int kGroup = 128;          /* fused kernel K grouping                */
constexpr float kE4m3Max = 448.0f;   /* ig_fp8_act_quant.cu kE4m3Max           */
/* ------------------------------------------------------------ bf16 codecs */

inline float bf16_bits_to_f32(uint16_t b) {
    const uint32_t x = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &x, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16_bits(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    if ((x & 0x7F800000u) == 0x7F800000u)
        return static_cast<uint16_t>((x >> 16) | ((x & 0xFFFFu) ? 1u : 0u));
    x = (x + 0x7FFFu + ((x >> 16) & 1u)) & 0xFFFF0000u;
    return static_cast<uint16_t>(x >> 16);
}

/* DSV4 clamped-silu bounds (ig_kernels.cu ig_glu op 3, DS4_SWIGLU_CLAMP_EXP):
 * gate one-sided to 10, up to +-10. */
constexpr float kActClamp = 10.0f;

/* Gated activation, the exact twin of the device dg_silu_mul: act_op 0 =
 * plain silu, 3 = deepseek4 clamped silu. Returns the bf16-rounded product
 * (silu is rounded to bf16 first, then multiplied by up and rounded again). */
inline float fused_glu(float g, float u, int act_op) {
    if (act_op == 3) {
        g = std::fmin(g, kActClamp);
        u = std::fmin(std::fmax(u, -kActClamp), kActClamp);
    }
    const float silu = bf16_bits_to_f32(f32_to_bf16_bits(g / (1.0f + std::exp(-g))));
    return bf16_bits_to_f32(f32_to_bf16_bits(silu * u));
}

/* Unquantised fp32 truth of the same activation (the gate's quality arm). */
inline float fused_glu_truth(float g, float u, int act_op) {
    if (act_op == 3) {
        g = std::fmin(g, kActClamp);
        u = std::fmin(std::fmax(u, -kActClamp), kActClamp);
    }
    return (g / (1.0f + std::exp(-g))) * u;
}

/* ------------------------------------------------------------ scale rule */

/* Bit-exact twin of ig_fp8_act_quant.cu fp8_scale_byte: smallest power-of-two
 * E8M0 exponent with scale >= amax / 448, clamped to [0, 254]; amax <= 0
 * yields 127 (scale 1.0), which is also what empty experts produce. */
inline int fp8_scale_byte(float amax) {
    if (!(amax > 0.0f))
        return 127;
    const float target = amax / kE4m3Max;
    uint32_t bits = 0;
    std::memcpy(&bits, &target, sizeof(bits));
    const int exp = static_cast<int>((bits >> 23) & 0xFFu);
    const uint32_t mant = bits & 0x7FFFFFu;
    int e;
    if (exp == 0) {
        const int p = 31 - __builtin_clz(mant);
        e = (mant == (1u << p)) ? (p - 149) : (p - 148);
    } else {
        e = (mant == 0u) ? (exp - 127) : (exp - 126);
    }
    e += 127;
    if (e < 0)
        e = 0;
    if (e > 254)
        e = 254;
    return e;
}

inline float e8m0_byte_to_f32(int byte) {
    const uint32_t x = byte == 0 ? 0x00400000u : (static_cast<uint32_t>(byte) << 23);
    float f = 0.0f;
    std::memcpy(&f, &x, sizeof(f));
    return f;
}

/* ------------------------------------------------- fused kernel host twin */

/* The fused silu-mul-fp8-quant contract, evaluated exactly the way the device
 * kernel computes it (see the header comment for the ulp caveat).
 *
 *   input  bf16 [E, T, 2H]: gate in [0, H), up in [H, 2H)
 *   counts int32 [E] per-expert valid token counts (masked_m)
 *   y_q    out, fp8 e4m3 [E, T, H] (all-zero for rows >= count and for empty
 *          experts)
 *   y_s    out, packed UE8M0 int32 [E, T, packed_sf_k] in the pack_sf word
 *          layout: the word for (expert g, K-run p) lives at
 *          g*T*packed_sf_k + p*T + t (p-major, the launcher's stride(-1)=T
 *          form); the tile exponent is replicated into every row of the
 *          expert's T-row tile
 * Returns false when a shape gate (T % 4 == 0, H % 128 == 0) or a count
 * bound (0 <= count <= T) fails. */
inline bool fused_twin(const std::vector<uint16_t>& input, const std::vector<int32_t>& counts,
                       int e, int t, int h, int act_op, std::vector<uint8_t>& y_q,
                       std::vector<uint32_t>& y_s) {
    if (e < 1 || t < 1 || t % 4 != 0 || h < kGroup || h % kGroup != 0)
        return false;
    if (act_op != 0 && act_op != 3)
        return false;
    for (int g = 0; g < e; ++g)
        if (counts[static_cast<size_t>(g)] < 0 || counts[static_cast<size_t>(g)] > t)
            return false;
    const int sf_k = h / kGroup;
    const int packed_sf_k = (sf_k + 3) / 4;
    y_q.assign(static_cast<size_t>(e) * t * h, 0);
    y_s.assign(static_cast<size_t>(e) * t * packed_sf_k, 0);
    for (int g = 0; g < e; ++g) {
        const int cnt = counts[static_cast<size_t>(g)];
        if (cnt <= 0) {
            /* Empty expert: amax <= 0, so the scale rule writes byte 127 into
             * every row of the tile and y_q stays all zero. */
            for (int kt = 0; kt < sf_k; ++kt)
                for (int r = 0; r < t; ++r)
                    y_s[static_cast<size_t>(g) * t * packed_sf_k +
                        (kt >> 2) * static_cast<size_t>(t) + r] |=
                        static_cast<uint32_t>(127) << ((kt & 3) * 8);
            continue;
        }
        for (int kt = 0; kt < sf_k; ++kt) {
            float amax = 0.0f;
            for (int r = 0; r < cnt; ++r) {
                const uint16_t* row = input.data() + (static_cast<size_t>(g) * t + r) * 2 * h;
                for (int c = 0; c < kGroup; ++c) {
                    const float gv = bf16_bits_to_f32(row[kt * kGroup + c]);
                    const float uv = bf16_bits_to_f32(row[h + kt * kGroup + c]);
                    const float res = fused_glu(gv, uv, act_op);
                    const float a = std::fabs(res);
                    if (a > amax)
                        amax = a;
                }
            }
            const int byte = fp8_scale_byte(amax);
            const float scale = e8m0_byte_to_f32(byte);
            for (int r = 0; r < t; ++r)
                y_s[static_cast<size_t>(g) * t * packed_sf_k +
                    (kt >> 2) * static_cast<size_t>(t) + r] |=
                    static_cast<uint32_t>(byte) << ((kt & 3) * 8);
            for (int r = 0; r < cnt; ++r) {
                const uint16_t* row = input.data() + (static_cast<size_t>(g) * t + r) * 2 * h;
                uint8_t* dst = y_q.data() + (static_cast<size_t>(g) * t + r) * h + kt * kGroup;
                for (int c = 0; c < kGroup; ++c) {
                    const float gv = bf16_bits_to_f32(row[kt * kGroup + c]);
                    const float uv = bf16_bits_to_f32(row[h + kt * kGroup + c]);
                    float res = fused_glu(gv, uv, act_op);
                    if (res > kE4m3Max)
                        res = kE4m3Max;
                    if (res < -kE4m3Max)
                        res = -kE4m3Max;
                    dst[c] = dg_expert::f32_to_e4m3_bits(res / scale);
                }
            }
        }
    }
    return true;
}

/* ------------------------------------------- fused-pass twins (stage-2 W2) */

/* Stage-2 W2 (`IG_EXPERT_FUSE_PASS=1`) host twin: the SINGLE-PASS real-row form
 * of the fused silu-mul-fp8-quant kernel.
 *
 * The contract is byte equality with `fused_twin` for every valid row's y_q
 * byte and every y_s word: the loop shape is the only difference, because the
 * activation, its bf16 rounding, the tile amax, the scale rule, the clip and
 * the E4M3 round are the same arithmetic on the same inputs, and the element is
 * only evaluated once (cached) instead of twice. Padded rows are not written
 * (the masked contract leaves them unconstrained); y_q is zero-filled here so
 * the twin comparison can still cover the whole buffer -- the device kernel
 * leaves those bytes untouched instead, which no consumer reads. */
inline bool fused_twin_real(const std::vector<uint16_t>& input,
                            const std::vector<int32_t>& counts, int e, int t, int h,
                            int act_op, std::vector<uint8_t>& y_q,
                            std::vector<uint32_t>& y_s) {
    if (e < 1 || t < 1 || t % 4 != 0 || h < kGroup || h % kGroup != 0)
        return false;
    if (act_op != 0 && act_op != 3)
        return false;
    for (int g = 0; g < e; ++g)
        if (counts[static_cast<size_t>(g)] < 0 || counts[static_cast<size_t>(g)] > t)
            return false;
    const int sf_k = h / kGroup;
    const int packed_sf_k = (sf_k + 3) / 4;
    y_q.assign(static_cast<size_t>(e) * t * h, 0);
    y_s.assign(static_cast<size_t>(e) * t * packed_sf_k, 0);
    for (int g = 0; g < e; ++g) {
        const int cnt = counts[static_cast<size_t>(g)];
        if (cnt <= 0) {
            for (int kt = 0; kt < sf_k; ++kt)
                for (int r = 0; r < t; ++r)
                    y_s[static_cast<size_t>(g) * t * packed_sf_k +
                        (kt >> 2) * static_cast<size_t>(t) + r] |=
                        static_cast<uint32_t>(127) << ((kt & 3) * 8);
            continue;
        }
        for (int kt = 0; kt < sf_k; ++kt) {
            /* The shared-memory tile of the device kernel: one bf16-rounded
             * activation per valid element, evaluated exactly once. */
            std::vector<float> tile(static_cast<size_t>(cnt) * kGroup, 0.0f);
            float amax = 0.0f;
            for (int r = 0; r < cnt; ++r) {
                const uint16_t* row = input.data() + (static_cast<size_t>(g) * t + r) * 2 * h;
                for (int c = 0; c < kGroup; ++c) {
                    const float gv = bf16_bits_to_f32(row[kt * kGroup + c]);
                    const float uv = bf16_bits_to_f32(row[h + kt * kGroup + c]);
                    const float res = fused_glu(gv, uv, act_op);
                    tile[static_cast<size_t>(r) * kGroup + c] = res;
                    const float a = std::fabs(res);
                    if (a > amax)
                        amax = a;
                }
            }
            const int byte = fp8_scale_byte(amax);
            const float scale = e8m0_byte_to_f32(byte);
            for (int r = 0; r < t; ++r)
                y_s[static_cast<size_t>(g) * t * packed_sf_k +
                    (kt >> 2) * static_cast<size_t>(t) + r] |=
                    static_cast<uint32_t>(byte) << ((kt & 3) * 8);
            for (int r = 0; r < cnt; ++r) {
                uint8_t* dst = y_q.data() + (static_cast<size_t>(g) * t + r) * h + kt * kGroup;
                for (int c = 0; c < kGroup; ++c) {
                    float res = tile[static_cast<size_t>(r) * kGroup + c];
                    if (res > kE4m3Max)
                        res = kE4m3Max;
                    if (res < -kE4m3Max)
                        res = -kE4m3Max;
                    dst[c] = dg_expert::f32_to_e4m3_bits(res / scale);
                }
            }
        }
    }
    return true;
}

/* Stage-2 W2 host twin of the masked activation quantiser, both loop shapes.
 *
 * `real_rows == false` is the padded kernel (fp8_quant_masked_kernel): every
 * row of the [G, T] masked tile is an elementwise slot, rows at or past the
 * count are written as E4M3 0, and the SF exponent is replicated into every
 * row. `real_rows == true` is the fused-pass kernel (fp8_quant_masked_real_kernel):
 * the (group, row tile) block is bounded by the count, so no padded row is read
 * or written. Gather through ids/bounds is the same in both, as is the 128x128
 * (row, K) tile scale and the packed UE8M0 word (the four k tiles of a word
 * OR-combine). Byte equality of the valid rows and of the whole SF buffer is
 * what the plan check asserts; the padded A rows are zero in the padded twin
 * and untouched in the fused one (the masked GEMM contract leaves them free). */
inline bool quant_masked_twin(const std::vector<float>& x, int cols,
                              const std::vector<int32_t>& bounds,
                              const std::vector<int32_t>& ids, int m, bool real_rows,
                              std::vector<uint8_t>& a, std::vector<uint32_t>& sfa) {
    const int groups = static_cast<int>(bounds.size()) - 1;
    if (groups < 1 || cols < kGroup || cols % kGroup != 0 || m <= 0)
        return false;
    const int sf_k = cols / kGroup;
    const int packed_sf_k = (sf_k + 3) / 4;
    const int tma_m = (m + 3) / 4 * 4;
    a.assign(static_cast<size_t>(groups) * m * cols, 0);
    sfa.assign(static_cast<size_t>(groups) * tma_m * packed_sf_k, 0);
    for (int g = 0; g < groups; ++g) {
        const int cnt = bounds[static_cast<size_t>(g) + 1] - bounds[static_cast<size_t>(g)];
        const int row_base = bounds[static_cast<size_t>(g)];
        for (int tr = 0; tr * kGroup < m; ++tr) {
            const int r0 = tr * kGroup;
            const int r1 = std::min(r0 + kGroup, m);
            /* Fused: the block covers only the real rows it has. */
            const int rows_end = real_rows ? std::min(cnt, r1) : r1;
            for (int tc = 0; tc < sf_k; ++tc) {
                const int c0 = tc * kGroup;
                const int c1 = std::min(c0 + kGroup, cols);
                float amax = 0.0f;
                for (int i = r0; i < rows_end; ++i) {
                    if (i >= cnt)
                        continue;
                    const int sr = ids[static_cast<size_t>(row_base) + i];
                    for (int c = c0; c < c1; ++c) {
                        const float v = x[static_cast<size_t>(sr) * cols + c];
                        const float a2 = std::fabs(v);
                        if (a2 > amax)
                            amax = a2;
                    }
                }
                const int byte = fp8_scale_byte(amax);
                const float scale = e8m0_byte_to_f32(byte);
                for (int i = r0; i < rows_end; ++i) {
                    if (i >= cnt)
                        continue;
                    const int sr = ids[static_cast<size_t>(row_base) + i];
                    uint8_t* dst = a.data() + (static_cast<size_t>(g) * m + i) * cols + c0;
                    for (int c = c0; c < c1; ++c)
                        dst[c - c0] = dg_expert::f32_to_e4m3_bits(x[
                            static_cast<size_t>(sr) * cols + c] / scale);
                }
                /* The padded twin zeroes the rows at or past the count (the
                 * device kernel writes an explicit 0 byte); the fused twin
                 * leaves them untouched. The SF byte goes into every row of
                 * the tile in BOTH shapes. */
                for (int i = r0; i < r1; ++i)
                    sfa[static_cast<size_t>(g) * tma_m * packed_sf_k +
                        static_cast<size_t>(tc >> 2) * tma_m + i] |=
                        static_cast<uint32_t>(byte) << ((tc & 3) * 8);
            }
        }
    }
    return true;
}

/* Shape gates shared by the plan check and the device gate. Returns every
 * violation (never short-circuits). */
inline std::vector<dg_expert::Violation> validate_moe_shape(int e, int t, int h, int k,
                                                            int h_ff) {    std::vector<dg_expert::Violation> v;
    const auto fail = [&v](const char* what, const std::string& detail) {
        dg_expert::Violation x;
        x.what = what;
        x.detail = detail;
        v.push_back(x);
    };
    if (e < 1)
        fail("expert_count", "E must be >= 1");
    if (t < 1 || t % dg_expert::kMkAlign != 0)
        fail("masked_capacity", "T must be a positive multiple of 128 (the masked launcher BLOCK_M)");
    if (t % 4 != 0)
        fail("tma_words", "T must be a multiple of 4 (packed SF TMA words)");
    if (h < kGroup || h % kGroup != 0)
        fail("mid_dim", "H (expert intermediate) must be a multiple of 128");
    if (k < dg_expert::kGranK || k % dg_expert::kGranK != 0)
        fail("embd_dim", "K (hidden) must be a multiple of 32");
    if (h_ff < dg_expert::kGranK || h_ff % dg_expert::kGranK != 0)
        fail("ff_dim", "2H (merged N) must be a multiple of 32");
    return v;
}

}  // namespace dg_expert_moe

#endif  /* DG_EXPERT_MOE_COMMON_H */
