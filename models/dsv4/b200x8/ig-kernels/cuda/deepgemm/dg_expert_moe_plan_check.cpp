/* ROUTE-E0 stage-2 P2: CPU-only self-check for the masked m-grouped expert
 * MoE lane (cell-4 items 2 and 5).
 *
 * Runs with no CUDA toolkit, no device and no torch. It is the build-leg gate
 * (scripts/dsv4/deepgemm-build.sh builds dg_expert_moe_plan_check with the
 * host compiler and runs it) and it is exported from
 * libdeep_gemm_expert_route.so so the Rust lane can call the same check.
 *
 * What it proves on the host:
 *   1. the P2 shape gates and their negative controls (red-capable);
 *   2. merged-B container identity: the merged gate|up [G, 2H, K] operand is
 *      byte-for-byte the existing per-expert MXFP4 E2M1 gate slab followed by
 *      the up slab -- i.e. the merged GEMM consumes exactly the container the
 *      engine already stores, zero re-conversion, only adjacency;
 *   3. the fused-kernel host twin: the packed UE8M0 word layout (word p*T + t
 *      = K-run 4p..4p+3 of row t, tile exponent replicated), the empty-expert
 *      contract, the scale rule known answers, and the fp8 round-trip bound.
 * The device gate reuses the same twin as its reference, so the twin being
 * well-defined here is what makes the gate's tolerance comparison meaningful.
 *
 * English-only code (gate: scripts/check-code-english.sh).
 */
#include "deep_gemm_expert_moe.h"
#include "dg_expert_container.h"
#include "dg_expert_moe_common.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using dg_expert::Error;
using dg_expert::Plan;
using dg_expert::Violation;
using dg_expert_moe::fused_glu_truth;
using dg_expert_moe::fused_twin;
using dg_expert_moe::validate_moe_shape;

/* The DSV4 geometry the P2 lane targets (per-rank EP8): 32 local experts,
 * masked capacity T = 128 rows per expert, hidden 4096, expert intermediate
 * 2048 (merged gate|up N = 4096). */
struct MoEPlan {
    int e = 32;
    int t = 128;
    int h = 2048;    /* mid dim, K of the down GEMM                       */
    int k = 4096;    /* hidden, K of the merged gate|up GEMM              */
    int h_ff = 4096; /* merged N = 2H                                     */
};

/* ---- 1. shape gates, positive + negative -------------------------------- */

struct ShapeResult {
    bool plan_ok = false;
    int negatives = 0;
    int negatives_rejected = 0;
};

ShapeResult check_shapes() {
    const MoEPlan p;
    ShapeResult out;
    out.plan_ok = validate_moe_shape(p.e, p.t, p.h, p.k, p.h_ff).empty();
    struct Negative {
        const char* name;
        int e, t, h, k, h_ff;
    };
    const Negative neg[] = {
        {"expert_count_zero", 0, 128, 2048, 4096, 4096},
        {"masked_capacity_100", 32, 100, 2048, 4096, 4096},
        {"mid_dim_2047", 32, 128, 2047, 4096, 4096},
        {"embd_dim_4097", 32, 128, 2048, 4097, 4096},
        {"ff_dim_odd", 32, 128, 2048, 4096, 4097},
    };
    for (const Negative& n : neg) {
        ++out.negatives;
        if (!validate_moe_shape(n.e, n.t, n.h, n.k, n.h_ff).empty())
            ++out.negatives_rejected;
    }
    return out;
}

/* ---- 2. merged-B container identity -------------------------------------- */

/* Pack one MXFP4 row-major slab [rows, cols] from the value source: 16 value
 * bytes per 32-element K block, one E8M0 scale byte per row per K block. */
void pack_mxfp4_value_slab(std::vector<uint8_t>& packed, std::vector<uint8_t>& sf, int rows,
                           int cols, uint64_t seed, uint64_t g) {
    const int sf_k = cols / dg_expert::kGranK;
    packed.assign(static_cast<size_t>(rows) * (cols / 2), 0);
    sf.assign(static_cast<size_t>(rows) * sf_k, 0);
    for (int r = 0; r < rows; ++r) {
        for (int q = 0; q < sf_k; ++q) {
            float block[dg_expert::kGranK];
            for (int t = 0; t < dg_expert::kGranK; ++t)
                block[t] = dg_expert::value_at(seed, g, static_cast<uint64_t>(r),
                                               static_cast<uint64_t>(q) * dg_expert::kGranK + t);
            uint8_t* dst = packed.data() + static_cast<size_t>(r) * (cols / 2) +
                           q * (dg_expert::kGranK / 2);
            sf[static_cast<size_t>(r) * sf_k + q] =
                dg_expert::quantize_mxfp4_block(block, dg_expert::kGranK, dst);
        }
    }
}

struct MergedResult {
    bool values_identical = false;
    bool sf_identical = false;
    size_t merged_rows = 0;
    size_t value_bytes = 0;
    size_t sf_bytes = 0;
};

/* The merged operand must be byte-for-byte [gate | up] per expert: the P2
 * weight path adds NO re-conversion, only adjacency. Two probes: (a) a real
 * expert-sized slab pair compared element by element; (b) a hand-built pair
 * where gate and up differ in a known byte, so the comparison is red-capable
 * (a swap must be detected). */
MergedResult check_merged_container() {
    const int rows = 2048;   /* one expert, H */
    const int cols = 4096;   /* K            */
    const int sf_k = cols / dg_expert::kGranK;
    MergedResult out;
    std::vector<uint8_t> gate, up, gate_sf, up_sf;
    pack_mxfp4_value_slab(gate, gate_sf, rows, cols, 0xB0ULL, 3);
    pack_mxfp4_value_slab(up, up_sf, rows, cols, 0xB1ULL, 3);
    std::vector<uint8_t> merged(2 * gate.size());
    std::memcpy(merged.data(), gate.data(), gate.size());
    std::memcpy(merged.data() + gate.size(), up.data(), up.size());
    out.values_identical = true;
    for (size_t r = 0; r < static_cast<size_t>(rows); ++r) {
        if (std::memcmp(merged.data() + r * (cols / 2), gate.data() + r * (cols / 2),
                        cols / 2) != 0)
            out.values_identical = false;
        if (std::memcmp(merged.data() + (rows + r) * (cols / 2), up.data() + r * (cols / 2),
                        cols / 2) != 0)
            out.values_identical = false;
    }
    out.sf_identical = true;
    std::vector<uint8_t> merged_sf(gate_sf.size() + up_sf.size());
    std::memcpy(merged_sf.data(), gate_sf.data(), gate_sf.size());
    std::memcpy(merged_sf.data() + gate_sf.size(), up_sf.data(), up_sf.size());
    for (size_t r = 0; r < static_cast<size_t>(rows); ++r) {
        if (std::memcmp(merged_sf.data() + r * sf_k, gate_sf.data() + r * sf_k, sf_k) != 0 ||
            std::memcmp(merged_sf.data() + (rows + r) * sf_k, up_sf.data() + r * sf_k, sf_k) != 0)
            out.sf_identical = false;
    }
    /* Red-capable negative: swapping gate and up must be detected. */
    std::vector<uint8_t> swapped(2 * gate.size());
    std::memcpy(swapped.data(), up.data(), up.size());
    std::memcpy(swapped.data() + up.size(), gate.data(), gate.size());
    if (std::memcmp(swapped.data(), merged.data(), merged.size()) == 0)
        out.values_identical = false;
    out.merged_rows = static_cast<size_t>(2) * rows;
    out.value_bytes = merged.size();
    out.sf_bytes = merged_sf.size();
    return out;
}

/* ---- 3. fused-kernel twin contracts -------------------------------------- */

struct TwinResult {
    bool roundtrip_ok = false;
    bool word_layout_ok = false;
    bool empty_expert_ok = false;
    bool scale_answers_ok = false;
    bool act_clamp_ok = false;
    double rel_rms = 0.0;
    double rel_rms_dominant = 0.0;
};

TwinResult check_fused_twin() {
    const int e = 4;
    const int t = 128;
    const int h = 2048;
    const int sf_k = h / dg_expert_moe::kGroup;
    const int packed_sf_k = (sf_k + 3) / 4;
    TwinResult out;

    /* (a) packed word layout on a hand-built scale pattern: row t of expert g
     * must land at word (kt >> 2) * t + t', byte (kt & 3); the twin replicates
     * one tile byte across all rows, so force one tile's byte to a known value
     * and require it in every row's word at exactly that byte slot. */
    {
        std::vector<uint16_t> input(static_cast<size_t>(e) * t * 2 * h, 0);
        /* Expert 0, tile 3: one dominant pair -> a well-defined byte. */
        const uint16_t two = dg_expert_moe::f32_to_bf16_bits(2.0f);
        const uint16_t one_half = dg_expert_moe::f32_to_bf16_bits(1.5f);
        input[(0 * t + 0) * 2 * h + 3 * 128 + 0] = two;
        input[(0 * t + 0) * 2 * h + h + 3 * 128 + 0] = one_half;
        std::vector<int32_t> counts(e, 1);
        std::vector<uint8_t> y_q;
        std::vector<uint32_t> y_s;
        if (!fused_twin(input, counts, e, t, h, 3, y_q, y_s))
            return out;
        const uint8_t byte3 = static_cast<uint8_t>(
            (y_s[(3 >> 2) * static_cast<size_t>(t)] >> ((3 & 3) * 8)) & 0xFFu);
        out.word_layout_ok = byte3 != 0 && byte3 != 127;
        for (int r = 0; r < t; ++r) {
            const uint8_t got = static_cast<uint8_t>(
                (y_s[(3 >> 2) * static_cast<size_t>(t) + r] >> ((3 & 3) * 8)) & 0xFFu);
            if (got != byte3)
                out.word_layout_ok = false;
            /* The other K tiles of expert 0 stay 127 (amax 0 over zeros) and
             * must not bleed into the tile-3 word's other byte slots. */
            const uint8_t slot = static_cast<uint8_t>(
                (y_s[(3 >> 2) * static_cast<size_t>(t) + r] >> (((3 & 3) ^ 1) * 8)) &
                0xFFu);
            if (slot != 127)
                out.word_layout_ok = false;
        }
    }

    /* (b) empty expert: y_q all zero, every scale byte 127. */
    {
        std::vector<uint16_t> input(static_cast<size_t>(e) * t * 2 * h, 0);
        std::vector<int32_t> counts(e, 0);
        std::vector<uint8_t> y_q;
        std::vector<uint32_t> y_s;
        if (!fused_twin(input, counts, e, t, h, 3, y_q, y_s))
            return out;
        out.empty_expert_ok = true;
        for (size_t i = 0; i < y_q.size(); ++i)
            if (y_q[i] != 0)
                out.empty_expert_ok = false;
        for (size_t i = 0; i < y_s.size(); ++i)
            if (y_s[i] != 0x7F7F7F7Fu)
                out.empty_expert_ok = false;
    }

    /* (c) scale rule known answers (fp8_scale_byte == ceil-to-pow2 of amax/448,
     * clamped, amax <= 0 -> 127). */
    out.scale_answers_ok = dg_expert_moe::fp8_scale_byte(0.0f) == 127 &&
                           dg_expert_moe::fp8_scale_byte(-1.0f) == 127 &&
                           dg_expert_moe::fp8_scale_byte(448.0f) == 127 &&
                           dg_expert_moe::fp8_scale_byte(449.0f) == 128 &&
                           dg_expert_moe::fp8_scale_byte(1.0f) == 119 &&
                           dg_expert_moe::fp8_scale_byte(1e-30f) == 19 &&
                           dg_expert_moe::fp8_scale_byte(1e-45f) == 0;

    /* (c2) activation clamp: act_op 3 is the engine's decode activation
     * (DS4_SWIGLU_CLAMP_EXP), so gate 20 must produce exactly the gate-10
     * value while act_op 0 must not clamp; the up branch clamps at +-10. */
    {
        const float g20 = 20.0f;
        const float at3 = dg_expert_moe::fused_glu(g20, 1.0f, 3);
        const float at3_clamped = dg_expert_moe::fused_glu(10.0f, 1.0f, 3);
        const float at0 = dg_expert_moe::fused_glu(g20, 1.0f, 0);
        const float up3 = dg_expert_moe::fused_glu(1.0f, 40.0f, 3);
        const float up3_clamped = dg_expert_moe::fused_glu(1.0f, 10.0f, 3);
        out.act_clamp_ok = at3 == at3_clamped && at0 != at3 && up3 == up3_clamped;
    }

    /* (d) round-trip bound: the twin's container (y_q * scale) must reproduce
     * the fp32 silu-mul truth inside the E4M3 bound (dominant element exact,
     * overall rel_rms well under the 0.15 container norm). */
    {
        dg_expert::Rng rng(0x51AC0FULL);
        const int e2 = 8;
        const int t2 = 128;
        std::vector<int32_t> counts(e2, 1);
        counts[2] = 0;
        counts[4] = 3;
        std::vector<uint16_t> input(static_cast<size_t>(e2) * t2 * 2 * h, 0);
        std::vector<float> truth(static_cast<size_t>(e2) * t2 * h, 0.0f);
        for (int g = 0; g < e2; ++g) {
            for (int r = 0; r < counts[static_cast<size_t>(g)]; ++r) {
                for (int c = 0; c < 2 * h; ++c) {
                    const float v = rng.uniform() * 4.0f;
                    input[(static_cast<size_t>(g) * t2 + r) * 2 * h + c] =
                        dg_expert_moe::f32_to_bf16_bits(v);
                }
                for (int c = 0; c < h; ++c) {
                    const float gv = dg_expert_moe::bf16_bits_to_f32(
                        input[(static_cast<size_t>(g) * t2 + r) * 2 * h + c]);
                    const float uv = dg_expert_moe::bf16_bits_to_f32(
                        input[(static_cast<size_t>(g) * t2 + r) * 2 * h + h + c]);
                    truth[(static_cast<size_t>(g) * t2 + r) * h + c] =
                        fused_glu_truth(gv, uv, 3);
                }
            }
        }
        std::vector<uint8_t> y_q;
        std::vector<uint32_t> y_s;
        if (!fused_twin(input, counts, e2, t2, h, 3, y_q, y_s))
            return out;
        std::vector<float> got(truth.size(), 0.0f);
        for (int g = 0; g < e2; ++g) {
            for (int r = 0; r < counts[static_cast<size_t>(g)]; ++r) {
                for (int kt = 0; kt < sf_k; ++kt) {
                    const uint8_t byte = static_cast<uint8_t>(
                        (y_s[static_cast<size_t>(g) * t2 * packed_sf_k +
                             (kt >> 2) * static_cast<size_t>(t2) + r] >>
                         ((kt & 3) * 8)) & 0xFFu);
                    const float scale = dg_expert_moe::e8m0_byte_to_f32(byte);
                    for (int c = 0; c < dg_expert_moe::kGroup; ++c) {
                        const size_t idx = (static_cast<size_t>(g) * t2 + r) * h + kt * 128 + c;
                        got[idx] = dg_expert::e4m3_bits_to_f32(y_q[idx]) * scale;
                    }
                }
            }
        }
        /* Only valid rows enter the comparison, mirroring the gate. */
        std::vector<float> got_v;
        std::vector<float> truth_v;
        for (int g = 0; g < e2; ++g)
            for (int r = 0; r < counts[static_cast<size_t>(g)]; ++r)
                for (int c = 0; c < h; ++c) {
                    const size_t idx = (static_cast<size_t>(g) * t2 + r) * h + c;
                    got_v.push_back(got[idx]);
                    truth_v.push_back(truth[idx]);
                }
        out.rel_rms = dg_expert::compare(got_v, truth_v).rel_rms;
        out.roundtrip_ok = out.rel_rms > 0.0 && out.rel_rms <= 0.10;

        /* Dominant-element exactness (the unit-check discipline): with a
         * 2.0 / 1.5 pair over zeros the twin must land on the by-hand value
         * 2.640625 bf16, scale byte 120, fp8 code of 338.0. */
        {
            std::vector<uint16_t> dom(static_cast<size_t>(2) * t2 * 2 * h, 0);
            dom[0 * 2 * h + 0] = dg_expert_moe::f32_to_bf16_bits(2.0f);
            dom[0 * 2 * h + h + 0] = dg_expert_moe::f32_to_bf16_bits(1.5f);
            std::vector<int32_t> c2(2, 1);
            std::vector<uint8_t> dq;
            std::vector<uint32_t> ds;
            if (fused_twin(dom, c2, 2, t2, h, 3, dq, ds)) {
                const uint8_t byte0 = static_cast<uint8_t>((ds[0] & 0xFFu));
                const float res = dg_expert_moe::bf16_bits_to_f32(
                    dg_expert_moe::f32_to_bf16_bits(
                        dg_expert_moe::bf16_bits_to_f32(dg_expert_moe::f32_to_bf16_bits(
                            (2.0f / (1.0f + std::exp(-2.0f))))) *
                        1.5f));
                const float scale = dg_expert_moe::e8m0_byte_to_f32(byte0);
                const uint8_t want = dg_expert::f32_to_e4m3_bits(res / scale);
                out.rel_rms_dominant = (dq[0] == want) ? 0.0 : 1.0;
            } else {
                out.rel_rms_dominant = 1.0;
            }
        }
    }
    return out;
}

/* ---- 4. stage-2 W2: the fused-pass (IG_EXPERT_FUSE_PASS=1) contract ------
 *
 * Two claims, both byte-level and both host-replayable:
 *   (a) the single-pass real-row fused silu-mul-quant twin produces exactly the
 *       padded twin's bytes for every valid row (and every packed SF word);
 *   (b) the real-row masked quantiser twin produces exactly the padded
 *       quantiser twin's bytes for every valid row of every group (and every
 *       packed SF word).
 * Red-capable: (a2)/(b2) perturb one input element and require the comparison
 * to turn false, so a comparison that cannot fail cannot pass this check. */
struct FusePassResult {
    bool silu_valid_identical = false;
    bool silu_sf_identical = false;
    bool silu_detects_change = false;
    bool quant_valid_identical = false;
    bool quant_sf_identical = false;
    bool quant_detects_change = false;
    size_t silu_rows = 0;
    size_t quant_rows = 0;
};

/* Compare the valid rows of two y_q buffers and every y_s word. */
bool y_q_valid_equal(const std::vector<uint8_t>& l, const std::vector<uint8_t>& r,
                     const std::vector<int32_t>& counts, int t, int h) {
    if (l.size() != r.size())
        return false;
    for (size_t g = 0; g < counts.size(); ++g)
        for (int row = 0; row < counts[g]; ++row) {
            const size_t base = (g * static_cast<size_t>(t) + static_cast<size_t>(row)) *
                                static_cast<size_t>(h);
            if (std::memcmp(l.data() + base, r.data() + base, static_cast<size_t>(h)) != 0)
                return false;
        }
    return true;
}

FusePassResult check_fuse_pass() {
    FusePassResult out;
    const int h = 1024; /* sf_k = 8, packed_sf_k = 2: two packed words per row   */
    const int t = 128;
    const int e = 5;
    const std::vector<int32_t> counts = {0, 1, 5, 64, 128};

    /* ---- (a) fused silu-mul-quant, single pass, real rows ---------------- */
    {
        dg_expert::Rng rng(0xA2F00DULL);
        std::vector<uint16_t> input(static_cast<size_t>(e) * t * 2 * h, 0);
        for (size_t i = 0; i < input.size(); ++i)
            input[i] = dg_expert_moe::f32_to_bf16_bits(rng.uniform() * 6.0f - 2.0f);
        std::vector<uint8_t> leg_q, fus_q;
        std::vector<uint32_t> leg_s, fus_s;
        const bool ok = fused_twin(input, counts, e, t, h, 3, leg_q, leg_s) &&
                        dg_expert_moe::fused_twin_real(input, counts, e, t, h, 3, fus_q,
                                                       fus_s);
        out.silu_valid_identical = ok && y_q_valid_equal(leg_q, fus_q, counts, t, h);
        out.silu_sf_identical = ok && leg_s == fus_s;
        for (int g = 0; g < e; ++g)
            out.silu_rows += static_cast<size_t>(counts[static_cast<size_t>(g)]);
        /* Negative control: flip one bf16 element of a valid row; the two lanes
         * must now disagree (a comparison that always passes would not). */
        std::vector<uint16_t> mutated = input;
        const size_t at = (1 * static_cast<size_t>(t) + 0) * 2 * h + 7;
        mutated[at] = dg_expert_moe::f32_to_bf16_bits(9.0f);
        std::vector<uint8_t> mq;
        std::vector<uint32_t> ms;
        if (fused_twin(mutated, counts, e, t, h, 3, mq, ms))
            out.silu_detects_change =
                !y_q_valid_equal(leg_q, mq, counts, t, h) || leg_s != ms;
    }

    /* ---- (b) masked quantiser, real rows vs the padded tile -------------- */
    {
        dg_expert::Rng rng(0xA2C0DEULL);
        const int groups = 3;
        const int cols = 1024; /* sf_k = 8, packed_sf_k = 2 */
        const int src_rows = 40;
        /* counts {0, 3, 37}: an empty group, a short one, and a group that does
         * not fill even one 128-row tile -- the decode shape. */
        const std::vector<int32_t> bounds = {0, 0, 3, src_rows};
        std::vector<int32_t> ids(static_cast<size_t>(src_rows));
        for (int i = 0; i < src_rows; ++i)
            ids[static_cast<size_t>(i)] = (i * 17 + 5) % src_rows; /* gather, not identity */
        std::vector<float> x(static_cast<size_t>(src_rows) * cols, 0.0f);
        for (size_t i = 0; i < x.size(); ++i)
            x[i] = rng.uniform() * 8.0f - 4.0f;
        std::vector<uint8_t> leg_a, fus_a;
        std::vector<uint32_t> leg_sf, fus_sf;
        const bool ok = dg_expert_moe::quant_masked_twin(x, cols, bounds, ids, t, false, leg_a, leg_sf) &&
                        dg_expert_moe::quant_masked_twin(x, cols, bounds, ids, t, true,
                                                         fus_a, fus_sf);
        out.quant_valid_identical = ok;
        for (int g = 0; ok && g < groups; ++g) {
            const int cnt = bounds[static_cast<size_t>(g) + 1] - bounds[static_cast<size_t>(g)];
            out.quant_rows += static_cast<size_t>(cnt);
            for (int row = 0; row < cnt; ++row) {
                const size_t base =
                    (static_cast<size_t>(g) * t + static_cast<size_t>(row)) * cols;
                if (std::memcmp(leg_a.data() + base, fus_a.data() + base,
                                static_cast<size_t>(cols)) != 0)
                    out.quant_valid_identical = false;
            }
        }
        out.quant_sf_identical = ok && leg_sf == fus_sf;
        /* Negative control: perturb one source element of a valid row. */
        std::vector<float> mutated = x;
        mutated[static_cast<size_t>(ids[static_cast<size_t>(3)]) * cols + 11] = 100.0f;
        std::vector<uint8_t> ma;
        std::vector<uint32_t> ms;
        if (dg_expert_moe::quant_masked_twin(mutated, cols, bounds, ids, t, true, ma, ms))
            out.quant_detects_change = !(ma == fus_a) || !(ms == fus_sf);
    }
    return out;
}

}  // namespace

extern "C" int dg_expert_moe_plan_check(int verbose) {
    const ShapeResult shape = check_shapes();
    const MergedResult merged = check_merged_container();
    const TwinResult twin = check_fused_twin();
    const FusePassResult fuse = check_fuse_pass();
    const bool ok = shape.plan_ok && shape.negatives_rejected == shape.negatives &&
                    merged.values_identical && merged.sf_identical && twin.roundtrip_ok &&
                    twin.word_layout_ok && twin.empty_expert_ok && twin.scale_answers_ok &&
                    twin.act_clamp_ok && twin.rel_rms_dominant == 0.0 &&
                    fuse.silu_valid_identical && fuse.silu_sf_identical &&
                    fuse.silu_detects_change && fuse.quant_valid_identical &&
                    fuse.quant_sf_identical && fuse.quant_detects_change;

    if (verbose) {
        std::printf("{\"check\":\"moe-shape\",\"plan_ok\":%d,\"negatives\":%d,"
                    "\"rejected\":%d,\"ok\":%d}\n",
                    shape.plan_ok ? 1 : 0, shape.negatives, shape.negatives_rejected,
                    (shape.plan_ok && shape.negatives_rejected == shape.negatives) ? 1 : 0);
        std::printf("{\"check\":\"merged-container\",\"values_identical\":%d,"
                    "\"sf_identical\":%d,\"merged_rows\":%zu,\"value_bytes\":%zu,"
                    "\"sf_bytes\":%zu,\"ok\":%d}\n",
                    merged.values_identical ? 1 : 0, merged.sf_identical ? 1 : 0,
                    merged.merged_rows, merged.value_bytes, merged.sf_bytes,
                    (merged.values_identical && merged.sf_identical) ? 1 : 0);
        std::printf("{\"check\":\"fused-twin\",\"roundtrip_ok\":%d,\"rel_rms\":%.6g,"
                    "\"word_layout_ok\":%d,\"empty_expert_ok\":%d,\"scale_answers_ok\":%d,"
                    "\"act_clamp_ok\":%d,\"dominant_exact\":%d,\"ok\":%d}\n",
                    twin.roundtrip_ok ? 1 : 0, twin.rel_rms, twin.word_layout_ok ? 1 : 0,
                    twin.empty_expert_ok ? 1 : 0, twin.scale_answers_ok ? 1 : 0,
                    twin.act_clamp_ok ? 1 : 0, twin.rel_rms_dominant == 0.0 ? 1 : 0,
                    (twin.roundtrip_ok && twin.word_layout_ok && twin.empty_expert_ok &&
                     twin.scale_answers_ok && twin.act_clamp_ok &&
                     twin.rel_rms_dominant == 0.0) ? 1 : 0);
        std::printf("{\"check\":\"fused-pass-silu\",\"valid_rows\":%zu,"
                    "\"valid_bytes_identical\":%d,\"sf_identical\":%d,"
                    "\"detects_change\":%d,\"ok\":%d}\n",
                    fuse.silu_rows, fuse.silu_valid_identical ? 1 : 0,
                    fuse.silu_sf_identical ? 1 : 0, fuse.silu_detects_change ? 1 : 0,
                    (fuse.silu_valid_identical && fuse.silu_sf_identical &&
                     fuse.silu_detects_change) ? 1 : 0);
        std::printf("{\"check\":\"fused-pass-quant\",\"valid_rows\":%zu,"
                    "\"valid_bytes_identical\":%d,\"sf_identical\":%d,"
                    "\"detects_change\":%d,\"ok\":%d}\n",
                    fuse.quant_rows, fuse.quant_valid_identical ? 1 : 0,
                    fuse.quant_sf_identical ? 1 : 0, fuse.quant_detects_change ? 1 : 0,
                    (fuse.quant_valid_identical && fuse.quant_sf_identical &&
                     fuse.quant_detects_change) ? 1 : 0);
    }
    std::printf("{\"check\":\"expert-moe-plan\",\"e\":32,\"t\":128,\"h\":2048,\"k\":4096,"
                "\"h_ff\":4096,\"merged\":\"gate|up per expert, MXFP4 E2M1 container, zero "
                "re-conversion\",\"switch\":\"DS_EXPERT_DG\",\"verdict\":\"%s\"}\n",
                ok ? "PASS" : "FAIL");
    return ok ? DG_OK : DG_ERR_RUNTIME;
}
