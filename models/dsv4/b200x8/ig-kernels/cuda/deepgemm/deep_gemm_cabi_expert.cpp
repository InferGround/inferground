/* ROUTE-E0: expert-shape device gate for the DeepGEMM SM100 1D1D C ABI.
 *
 * This is the "minimum first step" of the B-16.2 adoption route: it calls the
 * *existing* W-D C ABI launchers (dg_gemm_1d1d masked, dg_gemm_contiguous_1d1d)
 * with the DSV4 routed-expert geometry instead of the generic 128/256/256 grid,
 * with MXFP4 weights and MXFP8 activations.
 *
 * What it measures, in one process and on one card:
 *   1. capability  |kernel - dequant(container)| / amax        <= 1.5e-2
 *      (the same threshold the W-D device selftest already passes on B200)
 *   2. quality     rms(kernel - fp32 truth) / rms(dequant - fp32 truth) <= 1.5
 *      i.e. the GEMM adds no more than 50% on top of the container's own
 *      quantisation error. This is the S-T4 "numeric equivalence gate" shape:
 *      an error bound plus a head-to-head comparison, fail-loud.
 *   3. no NaN / Inf anywhere in D
 *   4. a canary band around D is untouched (the flattened 2D TMA store overrun
 *      of upstream issue #15 is the OOB failure mode this lane must exclude)
 *   5. per-case segment timing (cold launch incl. JIT, warm median) and the
 *      padded / useful TFLOP/s
 *
 * Only cuda_runtime.h is used, so this translation unit compiles with a plain
 * host compiler; the device kernel itself is JIT-built by DeepJIT through the
 * W-D launcher.
 *
 * English-only code (gate: scripts/check-code-english.sh).
 */
#include "deep_gemm_expert_route.h"
#include "dg_expert_container.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

namespace {

using dg_expert::Error;
using dg_expert::Plan;

constexpr size_t kGuardBytes = 4096;
constexpr uint8_t kGuardFill = 0xA5;
constexpr int kTimedRepeats = 3;

/* The value source lives in dg_expert_container.h: the host-only self-check
 * dumps it and the Rust --paired-dump is diffed against it, so "both sides see
 * the same batch of tensors" is checked rather than asserted. */
using dg_expert::value_at;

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

struct Case {
    const char* name = "";
    bool masked = false;
    int groups = 0;
    int n = 0;
    int k = 0;
    int gran_a = 32;
    int gran_b = 32;
    int rows_per_group = 0;   /* valid rows per group                 */
    int m = 0;                /* masked: per-group row capacity        */
    int m_total = 0;          /* contiguous: aligned total rows        */
    Error cap;                /* kernel vs dequant(container)          */
    Error truth;              /* kernel vs unquantised fp32 truth      */
    Error container;          /* dequant(container) vs fp32 truth      */
    double quality_ratio = 0.0;
    double cold_ms = 0.0;
    double warm_ms = 0.0;
    double padded_tflops = 0.0;
    double useful_tflops = 0.0;
    long nan_count = 0;
    bool guard_ok = false;
    bool rc_ok = false;
    bool ok = false;
};

/* Allocate with a canary band on both sides of the payload. */
void* device_alloc_guarded(size_t bytes, void** base_out) {
    const size_t total = bytes + 2 * kGuardBytes;
    void* base = nullptr;
    if (cudaMalloc(&base, total) != cudaSuccess)
        return nullptr;
    cudaMemset(base, kGuardFill, total);
    *base_out = base;
    return static_cast<uint8_t*>(base) + kGuardBytes;
}

bool guard_intact(void* base, size_t bytes) {
    std::vector<uint8_t> head(kGuardBytes, 0);
    std::vector<uint8_t> tail(kGuardBytes, 0);
    cudaMemcpy(head.data(), base, kGuardBytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(tail.data(), static_cast<uint8_t*>(base) + kGuardBytes + bytes, kGuardBytes,
               cudaMemcpyDeviceToHost);
    for (size_t i = 0; i < kGuardBytes; ++i) {
        if (head[i] != kGuardFill || tail[i] != kGuardFill)
            return false;
    }
    return true;
}

/* Build the MXFP8 activation blocks of one group into A and SFA.
 *
 * Two container granularities, matching what the kernel reads:
 *   gran_a == 32  : one E8M0 scale per row per 32-element K block (MXFP8).
 *   gran_a == 128 : one E8M0 scale per (128-row, 128-element) tile (the W-D
 *                   control pairing). The tile amax spans every row of the
 *                   block, so it is computed once per group and replicated into
 *                   every row, which is what the per-row SF arrays are read
 *                   with when gran_mn = 128.
 * The earlier single-granularity form is exactly what made the control arm red:
 * it wrote per-32 SF while declaring gran_a = 128. */
void fill_activation_group(std::vector<uint8_t>& ha, std::vector<uint8_t>& sfa, int k, int sf_k_a,
                           int gran_a, int group_m, int group, int rows_per_group,
                           uint64_t seed) {
    std::vector<uint8_t> tile_sf(static_cast<size_t>(sf_k_a), 1);
    if (gran_a != dg_expert::kGranK) {
        for (int q = 0; q < sf_k_a; ++q) {
            float amax = 0.0f;
            for (int i = 0; i < rows_per_group; ++i) {
                for (int j = 0; j < gran_a; ++j) {
                    const uint64_t col = static_cast<uint64_t>(q) * gran_a + j;
                    const float a = std::fabs(value_at(seed, static_cast<uint64_t>(group),
                                                       static_cast<uint64_t>(i), col));
                    if (a > amax)
                        amax = a;
                }
            }
            tile_sf[static_cast<size_t>(q)] = dg_expert::mxfp8_sf_exp_for_tile_amax(amax);
        }
    }
    /* With gran_a = 128 the A-SF is blocked: one E8M0 per (128-row, 128-column)
     * tile. Write that scale into EVERY row of the block, not only the valid
     * rows, so any legal read pattern -- the kernel's TMA read of the block and
     * the host reference's row-addressed read -- sees the same value. Writing
     * it only into the valid rows left the remaining rows at the vector's
     * initial 2^0, and the A8 run showed exactly what a wrong SF read costs
     * (container_rel_rms 0.866694 versus the normal 0.101615 while the kernel
     * stayed at the normal 0.101709). */
    if (gran_a != dg_expert::kGranK) {
        for (int i = 0; i < group_m; ++i) {
            const int a_row = group * group_m + i;
            for (int q = 0; q < sf_k_a; ++q)
                sfa[static_cast<size_t>(a_row) * sf_k_a + q] = tile_sf[static_cast<size_t>(q)];
        }
    }
    for (int i = 0; i < rows_per_group; ++i) {
        const int a_row = group * group_m + i;   /* both layouts place group g at g*m */
        for (int q = 0; q < sf_k_a; ++q) {
            float block[128];
            for (int j = 0; j < gran_a; ++j) {
                const uint64_t col = static_cast<uint64_t>(q) * gran_a + j;
                block[j] = value_at(seed, static_cast<uint64_t>(group), static_cast<uint64_t>(i), col);
            }
            uint8_t* dst = ha.data() + static_cast<size_t>(a_row) * k + q * gran_a;
            if (gran_a == dg_expert::kGranK) {
                sfa[static_cast<size_t>(a_row) * sf_k_a + q] =
                    dg_expert::quantize_mxfp8_block(block, gran_a, dst);
            } else {
                dg_expert::quantize_mxfp8_row_with_sf(block, gran_a, tile_sf[static_cast<size_t>(q)],
                                                      dst);
            }
        }
    }
}

bool run_case(Case& c, const Plan& p, int verbose) {
    const int gran_a = c.gran_a;
    const int gran_b = c.gran_b;
    const int sf_k_a = c.k / gran_a;
    const int sf_k_b = c.k / gran_b;
    const int packed_a = (sf_k_a + 3) / 4;
    const int packed_b = (sf_k_b + 3) / 4;
    const int tma_n = ((c.n + 3) / 4) * 4;
    const int kb = c.k / 2;
    /* Total A rows. The masked layout is A[G, m, K] and the contiguous layout is
     * A[m_total, K]; with a uniform per-group count both flatten to the same
     * index (g, i) -> g*m + i, so one row count serves both. The descriptor
     * rank and the SF memory blocking are what actually differ. */
    const int rows = c.masked ? (c.groups * c.m) : c.m_total;
    (void)p;

    /* ---- A: MXFP8 (E4M3 + E8M0 per 32), layout chosen by the case ---- */
    std::vector<uint8_t> ha(static_cast<size_t>(rows) * c.k, 0);
    std::vector<uint8_t> sfa(static_cast<size_t>(rows) * sf_k_a, 1);   /* padding SF = 2^0 */
    std::vector<int32_t> m_indices(static_cast<size_t>(rows), -1);
    std::vector<int32_t> masked_m(static_cast<size_t>(c.groups), 0);
    for (int g = 0; g < c.groups; ++g) {
        masked_m[static_cast<size_t>(g)] = c.rows_per_group;
        fill_activation_group(ha, sfa, c.k, sf_k_a, gran_a, c.m, g, c.rows_per_group, 0xA0ULL);
        for (int i = 0; i < c.rows_per_group; ++i)
            m_indices[static_cast<size_t>(g * c.m + i)] = g;
    }

    /* ---- B: MXFP4 (E2M1 + E8M0 per 32), per group ---- */
    std::vector<uint8_t> hb(static_cast<size_t>(c.groups) * c.n * kb, 0);
    std::vector<uint8_t> sfb(static_cast<size_t>(c.groups) * c.n * sf_k_b, 0);
    for (int g = 0; g < c.groups; ++g) {
        for (int j = 0; j < c.n; ++j) {
            for (int q = 0; q < sf_k_b; ++q) {
                float block[dg_expert::kGranK];
                for (int t = 0; t < dg_expert::kGranK; ++t) {
                    const uint64_t col = static_cast<uint64_t>(q) * dg_expert::kGranK + t;
                    block[t] = value_at(0xB0ULL, static_cast<uint64_t>(g), static_cast<uint64_t>(j), col);
                }
                uint8_t* dst = hb.data() + (static_cast<size_t>(g) * c.n + j) * kb +
                               q * (dg_expert::kGranK / 2);
                sfb[(static_cast<size_t>(g) * c.n + j) * sf_k_b + q] =
                    dg_expert::quantize_mxfp4_block(block, dg_expert::kGranK, dst);
            }
        }
    }

    /* ---- SF int32 words ----
     * Contiguous A-SF is one compact [m_total, ceil(k/(gran*4))] block with row
     * stride 1 and word stride m_total; the masked A-SF is blocked per group,
     * each block a [m, ceil(k/(gran*4))] pack. B-SF is per group in both. */
    std::vector<uint32_t> psfa;
    {
        std::vector<uint8_t> per_group(static_cast<size_t>(c.groups ? (c.masked ? c.m : rows) : 0) *
                                       sf_k_a, 0);
        if (!c.masked) {
            psfa = dg_expert::pack_sf(sfa, rows, sf_k_a, 1);
        } else {
            /* The masked A-SF is blocked per group. With gran_a = 32 the scale
             * varies per row (gran_mn = 1); with gran_a = 128 it is one scale
             * per 128-row tile, which is what the kernel indexes with
             * gran_mn = 128. */
            const int gran_mn_a = (gran_a == dg_expert::kGranK) ? 1 : gran_a;
            for (int g = 0; g < c.groups; ++g) {
                std::memcpy(per_group.data(), sfa.data() + static_cast<size_t>(g) * c.m * sf_k_a,
                            per_group.size());
                const std::vector<uint32_t> w =
                    dg_expert::pack_sf(per_group, c.m, sf_k_a, gran_mn_a);
                psfa.insert(psfa.end(), w.begin(), w.end());
            }
        }
    }
    std::vector<uint32_t> psfb;
    {
        std::vector<uint8_t> per_group(static_cast<size_t>(c.n) * sf_k_b, 0);
        for (int g = 0; g < c.groups; ++g) {
            std::memcpy(per_group.data(), sfb.data() + static_cast<size_t>(g) * c.n * sf_k_b,
                        per_group.size());
            const std::vector<uint32_t> w = dg_expert::pack_sf(per_group, c.n, sf_k_b, 1);
            psfb.insert(psfb.end(), w.begin(), w.end());
        }
    }

    /* ---- device buffers ---- */
    const size_t a_bytes = ha.size();
    const size_t b_bytes = hb.size();
    const size_t d_bytes = static_cast<size_t>(rows) * c.n * 2;
    void* a_base = nullptr;
    void* b_base = nullptr;
    void* d_base = nullptr;
    void* da = device_alloc_guarded(a_bytes, &a_base);
    void* db = device_alloc_guarded(b_bytes, &b_base);
    void* dd = device_alloc_guarded(d_bytes, &d_base);
    if (da == nullptr || db == nullptr || dd == nullptr) {
        if (verbose)
            std::printf("{\"case\":\"%s\",\"stage\":\"alloc\",\"cuda\":\"%s\"}\n", c.name,
                        cudaGetErrorString(cudaGetLastError()));
        if (a_base) cudaFree(a_base);
        if (b_base) cudaFree(b_base);
        if (d_base) cudaFree(d_base);
        return false;
    }
    void* dsfa = nullptr;
    void* dsfb = nullptr;
    void* dm_field = nullptr;    /* masked_m[G] (masked) or m_indices[rows] (contiguous) */
    cudaMalloc(&dsfa, psfa.size() * 4);
    cudaMalloc(&dsfb, psfb.size() * 4);
    const size_t field_elems = c.masked ? static_cast<size_t>(c.groups) : static_cast<size_t>(rows);
    cudaMalloc(&dm_field, field_elems * 4);
    cudaMemcpy(da, ha.data(), a_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(db, hb.data(), b_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dsfa, psfa.data(), psfa.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dsfb, psfb.data(), psfb.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dm_field, c.masked ? static_cast<const void*>(masked_m.data())
                                  : static_cast<const void*>(m_indices.data()),
               field_elems * 4, cudaMemcpyHostToDevice);
    cudaMemset(dd, 0, d_bytes);

    const dg_tensor ta =
        c.masked
            ? dg_tensor{da, {c.groups, c.m, c.k},
                        {static_cast<int64_t>(c.m) * c.k, static_cast<int64_t>(c.k), 1}, 3,
                        DG_DTYPE_F8_E4M3}
            : dg_tensor{da, {rows, c.k, 1}, {static_cast<int64_t>(c.k), 1, 1}, 2,
                        DG_DTYPE_F8_E4M3};
    const dg_tensor tb{db, {c.groups, c.n, c.k}, {static_cast<int64_t>(c.n) * kb, kb, 1}, 3,
                       DG_DTYPE_FP4};
    const dg_tensor td =
        c.masked
            ? dg_tensor{dd, {c.groups, c.m, c.n},
                        {static_cast<int64_t>(c.m) * c.n, static_cast<int64_t>(c.n), 1}, 3,
                        DG_DTYPE_BF16}
            : dg_tensor{dd, {rows, c.n, 1}, {static_cast<int64_t>(c.n), 1, 1}, 2, DG_DTYPE_BF16};
    dg_tensor tfield =
        c.masked
            ? dg_tensor{dm_field, {c.groups, 1, 1}, {1, 1, 1}, 1, DG_DTYPE_INT32}
            : dg_tensor{dm_field, {rows, 1, 1}, {1, 1, 1}, 1, DG_DTYPE_INT32};
    const dg_tensor tsfa =
        c.masked
            ? dg_tensor{dsfa, {c.groups, c.m, packed_a},
                        {static_cast<int64_t>(c.m) * packed_a, 1, static_cast<int64_t>(c.m)}, 3,
                        DG_DTYPE_INT32}
            : dg_tensor{dsfa, {rows, packed_a, 1}, {1, static_cast<int64_t>(rows), 1}, 2,
                        DG_DTYPE_INT32};
    const dg_tensor tsfb{dsfb, {c.groups, c.n, packed_b},
                         {static_cast<int64_t>(tma_n) * packed_b, 1, static_cast<int64_t>(tma_n)}, 3,
                         DG_DTYPE_INT32};

    /* ---- launches ---- */
    int last_rc = DG_OK;
    const auto launch = [&]() -> int {
        if (c.masked)
            last_rc = dg_gemm_1d1d(&ta, &tsfa, &tb, &tsfb, &td, &tfield, c.groups, c.m, c.n, c.k,
                                   c.m, gran_a, gran_b, 1, nullptr);
        else
            last_rc = dg_gemm_contiguous_1d1d(&ta, &tsfa, &tb, &tsfb, &td, &tfield, c.groups,
                                              c.m_total, c.n, c.k, gran_a, gran_b, nullptr);
        return last_rc;
    };

    cudaEvent_t e0 = nullptr;
    cudaEvent_t e1 = nullptr;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    float ms = 0.0f;
    cudaEventRecord(e0);
    cudaDeviceSynchronize();
    c.rc_ok = (launch() == DG_OK);
    cudaEventRecord(e1);
    cudaDeviceSynchronize();
    cudaEventElapsedTime(&ms, e0, e1);
    c.cold_ms = ms;
    if (!c.rc_ok) {
        if (verbose)
            std::printf("{\"case\":\"%s\",\"stage\":\"launch\",\"rc\":%d,\"error\":\"%s\"}\n", c.name,
                        last_rc, dg_last_error());
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        cudaFree(a_base); cudaFree(b_base); cudaFree(d_base);
        cudaFree(dsfa); cudaFree(dsfb); cudaFree(dm_field);
        return false;
    }
    std::vector<double> times;
    for (int it = 0; it < kTimedRepeats; ++it) {
        cudaEventRecord(e0);
        const int rc2 = launch();
        cudaEventRecord(e1);
        cudaDeviceSynchronize();
        cudaEventElapsedTime(&ms, e0, e1);
        if (rc2 != DG_OK) {
            c.rc_ok = false;
            break;
        }
        times.push_back(ms);
    }
    if (!times.empty()) {
        std::sort(times.begin(), times.end());
        c.warm_ms = times[times.size() / 2];
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    c.guard_ok = guard_intact(d_base, d_bytes);

    /* ---- host readback and reference ---- */
    std::vector<uint16_t> out(static_cast<size_t>(rows) * c.n);
    cudaMemcpy(out.data(), dd, d_bytes, cudaMemcpyDeviceToHost);
    for (size_t i = 0; i < out.size(); ++i) {
        const float v = bf16_bits_to_f32(out[i]);
        if (std::isnan(v) || std::isinf(v))
            ++c.nan_count;
    }

    std::vector<float> got;
    std::vector<float> ref_dequant;
    std::vector<float> ref_truth;
    const size_t total = static_cast<size_t>(c.groups) * c.rows_per_group * c.n;
    got.reserve(total);
    ref_dequant.reserve(total);
    ref_truth.reserve(total);

    for (int g = 0; g < c.groups; ++g) {
        std::vector<float> b_dec(static_cast<size_t>(c.n) * c.k, 0.0f);
        std::vector<float> b_truth(static_cast<size_t>(c.n) * c.k, 0.0f);
        for (int j = 0; j < c.n; ++j) {
            for (int q = 0; q < sf_k_b; ++q) {
                float block[dg_expert::kGranK];
                for (int t = 0; t < dg_expert::kGranK; ++t) {
                    const uint64_t col = static_cast<uint64_t>(q) * dg_expert::kGranK + t;
                    block[t] = value_at(0xB0ULL, static_cast<uint64_t>(g), static_cast<uint64_t>(j), col);
                }
                const uint8_t* src =
                    hb.data() + (static_cast<size_t>(g) * c.n + j) * kb + q * (dg_expert::kGranK / 2);
                const uint8_t s = sfb[(static_cast<size_t>(g) * c.n + j) * sf_k_b + q];
                float* dst_dec = b_dec.data() + static_cast<size_t>(j) * c.k + q * dg_expert::kGranK;
                float* dst_truth = b_truth.data() + static_cast<size_t>(j) * c.k + q * dg_expert::kGranK;
                for (int t = 0; t < dg_expert::kGranK / 2; ++t) {
                    float pair[2];
                    dg_expert::dequantize_mxfp4_pair(src[t], s, pair);
                    dst_dec[t * 2] = pair[0];
                    dst_dec[t * 2 + 1] = pair[1];
                    dst_truth[t * 2] = block[t * 2];
                    dst_truth[t * 2 + 1] = block[t * 2 + 1];
                }
            }
        }
        for (int i = 0; i < c.rows_per_group; ++i) {
            const int r = g * c.m + i;
            std::vector<float> a_dec(c.k, 0.0f);
            std::vector<float> a_truth_row(c.k, 0.0f);
            /* Read A-SF the way the kernel does for this granularity. For
             * gran_a = 128 the scale lives at the block's FIRST row in the
             * global per-row SF array, i.e. row (r / 128) * 128 -- not row
             * r / 128, which addresses a different group's block. The A8 run
             * pinned this: the kernel (block-addressed) was accurate at the
             * normal 0.101709 while this reference (block-index-addressed) read
             * 0.866694. */
            const int sf_row = (gran_a == dg_expert::kGranK) ? r : ((r / gran_a) * gran_a);
            for (int q = 0; q < sf_k_a; ++q) {
                float block[128];
                for (int j = 0; j < gran_a; ++j) {
                    const uint64_t col = static_cast<uint64_t>(q) * gran_a + j;
                    block[j] = value_at(0xA0ULL, static_cast<uint64_t>(g), static_cast<uint64_t>(i), col);
                }
                const uint8_t s = sfa[static_cast<size_t>(sf_row) * sf_k_a + q];
                for (int j = 0; j < gran_a; ++j) {
                    const uint64_t col = static_cast<uint64_t>(q) * gran_a + j;
                    a_dec[col] =
                        dg_expert::e4m3_bits_to_f32(ha[static_cast<size_t>(r) * c.k + col]) *
                        dg_expert::ue8m0_exp_to_f32(s);
                    a_truth_row[col] = block[j];
                }
            }
            for (int j = 0; j < c.n; ++j) {
                double acc_dec = 0.0;
                double acc_truth = 0.0;
                const float* bd = b_dec.data() + static_cast<size_t>(j) * c.k;
                const float* bt = b_truth.data() + static_cast<size_t>(j) * c.k;
                for (int t = 0; t < c.k; ++t) {
                    acc_dec += static_cast<double>(a_dec[t]) * static_cast<double>(bd[t]);
                    acc_truth += static_cast<double>(a_truth_row[t]) * static_cast<double>(bt[t]);
                }
                ref_dequant.push_back(static_cast<float>(acc_dec));
                ref_truth.push_back(static_cast<float>(acc_truth));
            }
        }
    }
    for (int g = 0; g < c.groups; ++g) {
        for (int i = 0; i < c.rows_per_group; ++i) {
            const int r = g * c.m + i;
            for (int j = 0; j < c.n; ++j)
                got.push_back(bf16_bits_to_f32(out[static_cast<size_t>(r) * c.n + j]));
        }
    }

    /* The kernel output is bf16, so the references are bf16-rounded too, the
     * same way the W-D selftest compares (__float2bfloat16_rn(ref)). */
    std::vector<float> rd(total, 0.0f);
    std::vector<float> rt(total, 0.0f);
    for (size_t i = 0; i < total; ++i) {
        rd[i] = bf16_bits_to_f32(f32_to_bf16_bits(ref_dequant[i]));
        rt[i] = bf16_bits_to_f32(f32_to_bf16_bits(ref_truth[i]));
    }
    c.cap = dg_expert::compare(got, rd);
    c.truth = dg_expert::compare(got, rt);
    c.container = dg_expert::compare(rd, rt);
    c.quality_ratio = c.container.rel_rms > 0.0 ? c.truth.rel_rms / c.container.rel_rms : 0.0;

    const double padded_rows = c.masked ? static_cast<double>(c.groups) * c.m
                                        : static_cast<double>(c.m_total);
    const double padded_flops = 2.0 * padded_rows * c.n * c.k;
    const double useful_flops =
        2.0 * c.groups * c.rows_per_group * static_cast<double>(c.n) * c.k;
    c.padded_tflops = c.warm_ms > 0.0 ? padded_flops / (c.warm_ms * 1e9) : 0.0;
    c.useful_tflops = c.warm_ms > 0.0 ? useful_flops / (c.warm_ms * 1e9) : 0.0;

    c.ok = c.rc_ok && c.guard_ok && c.nan_count == 0 && c.cap.linf_rel <= 1.5e-2 &&
           c.quality_ratio > 0.0 && c.quality_ratio <= 1.5;
    if (verbose)
        std::printf("{\"case\":\"%s\",\"layout\":\"%s\",\"groups\":%d,\"m\":%d,\"m_total\":%d,"
                    "\"valid\":%d,\"n\":%d,\"k\":%d,\"gran_a\":%d,\"gran_b\":%d,"
                    "\"cold_ms\":%.4f,\"warm_ms\":%.4f,\"padded_tflops\":%.2f,\"useful_tflops\":%.2f,"
                    "\"cap_linf_rel\":%.6g,\"cap_p95_rel\":%.6g,"
                    "\"truth_rel_rms\":%.6g,\"container_rel_rms\":%.6g,\"quality_ratio\":%.4f,"
                    "\"nan\":%ld,\"guard_ok\":%d,\"rc_ok\":%d,\"ok\":%d}\n",
                    c.name, c.masked ? "masked" : "contiguous", c.groups,
                    c.masked ? c.m : c.m_total, c.m_total, c.groups * c.rows_per_group, c.n, c.k,
                    gran_a, gran_b, c.cold_ms, c.warm_ms, c.padded_tflops, c.useful_tflops,
                    c.cap.linf_rel, c.cap.p95_rel, c.truth.rel_rms, c.container.rel_rms,
                    c.quality_ratio, c.nan_count, c.guard_ok ? 1 : 0, c.rc_ok ? 1 : 0, c.ok ? 1 : 0);

    cudaFree(a_base); cudaFree(b_base); cudaFree(d_base);
    cudaFree(dsfa); cudaFree(dsfb); cudaFree(dm_field);
    return c.ok;
}

Case make_case(const char* name, bool masked, const Plan& p, int n, int k, int gran_a, int gran_b) {
    Case c;
    c.name = name;
    c.masked = masked;
    c.groups = p.local_experts();
    c.n = n;
    c.k = k;
    c.gran_a = gran_a;
    c.gran_b = gran_b;
    c.rows_per_group = p.rows_per_expert;
    c.m = p.masked_m();
    c.m_total = p.contiguous_m();
    return c;
}

}  // namespace

extern "C" int dg_expert_gate(const char* package_root, int32_t verbose) {
    const char* sw = std::getenv("DS_GEMM_EXPERT_ROUTE");
    if (sw == nullptr || std::strcmp(sw, "1") != 0) {
        if (verbose)
            std::printf("{\"gate\":\"expert-route\",\"enabled\":0,\"verdict\":\"SKIP\","
                        "\"reason\":\"DS_GEMM_EXPERT_ROUTE unset or != 1\"}\n");
        return DG_ERR_DISABLED;
    }
    if (cudaFree(nullptr) != cudaSuccess) {
        std::printf("{\"gate\":\"expert-route\",\"verdict\":\"SKIP\",\"reason\":\"no cuda device\"}\n");
        return DG_ERR_RUNTIME;
    }
    if (dg_expert_plan_check(0) != DG_OK) {
        std::printf("{\"gate\":\"expert-route\",\"verdict\":\"FAIL\",\"stage\":\"plan-check\"}\n");
        return DG_ERR_RUNTIME;
    }
    if (package_root != nullptr && *package_root != 0) {
        const int irc = dg_init(package_root);
        if (irc != DG_OK) {
            std::printf("{\"gate\":\"expert-route\",\"verdict\":\"FAIL\",\"stage\":\"init\","
                        "\"error\":\"%s\"}\n", dg_last_error());
            return DG_ERR_RUNTIME;
        }
    }
    /* Discipline: a JIT/compile call site must print
     * the include/library paths it is actually using, and their origin, before
     * the first compile. DG_JIT_INFO=0 silences it. */
    {
        const char* show = std::getenv("DG_JIT_INFO");
        if (verbose && (show == nullptr || std::strcmp(show, "0") != 0)) {
            const char* info = dg_jit_info_json();
            std::printf("{\"gate\":\"expert-route\",\"package_root_arg\":\"%s\","
                        "\"mk_alignment\":%d}\n", package_root == nullptr ? "" : package_root,
                        dg_mk_alignment());
            std::printf("%s\n", info == nullptr ? "{\"jit_info\":0,\"reason\":\"jit not constructed\"}" : info);
        }
    }

    const Plan p;
    std::vector<Case> cases;
    cases.push_back(make_case("gate_up_masked_mxfp8", true, p, p.n_ff_exp, p.n_embd,
                              dg_expert::kGranK, dg_expert::kGranK));
    cases.push_back(make_case("down_masked_mxfp8", true, p, p.n_embd, p.n_ff_exp,
                              dg_expert::kGranK, dg_expert::kGranK));
    cases.push_back(make_case("gate_up_contiguous_mxfp8", false, p, p.n_ff_exp, p.n_embd,
                              dg_expert::kGranK, dg_expert::kGranK));
    cases.push_back(make_case("down_contiguous_mxfp8", false, p, p.n_embd, p.n_ff_exp,
                              dg_expert::kGranK, dg_expert::kGranK));
    /* Control: the pairing the W-D device selftest already passes (E4M3 A with
     * gran_k 128 against MXFP4 B). Registered so a gran-32 A failure can be
     * attributed to the MXFP8 activation container rather than to the expert
     * shape or to the launcher. */
    cases.push_back(make_case("gate_up_masked_ctrl_fp8_128", true, p, p.n_ff_exp, p.n_embd, 128,
                              dg_expert::kGranK));

    int passed = 0;
    for (Case& c : cases) {
        if (run_case(c, p, verbose))
            ++passed;
    }
    const bool ok = passed == static_cast<int>(cases.size());
    std::printf("{\"gate\":\"expert-route\",\"enabled\":1,\"plan\":{\"world\":%d,\"local_experts\":%d,"
                "\"masked_m\":%d,\"contiguous_m\":%d,\"n_embd\":%d,\"n_ff_exp\":%d},"
                "\"cases\":%d,\"passed\":%d,\"verdict\":\"%s\"}\n",
                p.world, p.local_experts(), p.masked_m(), p.contiguous_m(), p.n_embd, p.n_ff_exp,
                static_cast<int>(cases.size()), passed, ok ? "PASS" : "FAIL");
    return ok ? DG_OK : DG_ERR_RUNTIME;
}

/* Paired A/B wiring rehearsal. The 5-minute lease is
 * allowed to prove only that the timing plumbing exists and works: events are
 * created, recorded around real stream work, and read back, and the paired_delta
 * document is written by the caller. It must NOT produce a performance claim, so
 * the reply is labelled a rehearsal and carries performance_claim false; the two
 * arms still report ratio_withheld. Runs on the default stream on purpose: this
 * checks plumbing, not scheduling. */
extern "C" int dg_expert_event_rehearsal(int iters, char* out, int out_cap) {
    if (out == nullptr || out_cap < 160 || iters <= 0)
        return 1;
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    if (cudaEventCreate(&start) != cudaSuccess)
        return 2;
    if (cudaEventCreate(&stop) != cudaSuccess) {
        cudaEventDestroy(start);
        return 3;
    }
    const size_t bytes = 1u << 20;
    void* buf = nullptr;
    if (cudaMalloc(&buf, bytes) != cudaSuccess) {
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        return 4;
    }
    double first_ms = -1.0;
    double last_ms = -1.0;
    int recorded = 0;
    for (int i = 0; i < iters; ++i) {
        cudaEventRecord(start, nullptr);
        cudaMemsetAsync(buf, i & 0xFF, bytes, nullptr);
        cudaEventRecord(stop, nullptr);
        if (cudaEventSynchronize(stop) != cudaSuccess) {
            cudaFree(buf);
            cudaEventDestroy(start);
            cudaEventDestroy(stop);
            return 5;
        }
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, start, stop) != cudaSuccess) {
            cudaFree(buf);
            cudaEventDestroy(start);
            cudaEventDestroy(stop);
            return 6;
        }
        if (i == 0)
            first_ms = static_cast<double>(ms);
        last_ms = static_cast<double>(ms);
        ++recorded;
    }
    cudaFree(buf);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    std::snprintf(out, static_cast<size_t>(out_cap),
                  "{\"rehearsal\":\"events\",\"created\":1,\"recorded\":%d,\"first_ms\":%.6g,"
                  "\"last_ms\":%.6g,\"device_measured\":true,\"performance_claim\":false}",
                  recorded, first_ms, last_ms);
    return 0;
}
