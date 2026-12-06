/* ROUTE-E0 stage-2 P2: device gate for the masked m-grouped expert MoE chain
 * (cell-4 items 2 and 5).
 *
 * What it runs, one process on one card, default OFF behind DS_EXPERT_DG=1:
 *   1. fused unit: the item-5 kernel alone (silu-mul-fp8-quant) against the
 *      host twin, byte-exact on both y_q and the packed UE8M0 y_s words;
 *   2. chain cases: the full per-rank chain -- one MERGED gate|up masked
 *      m-grouped GEMM (N = 2H, E4M3 x MXFP4), the fused kernel, one down
 *      masked m-grouped GEMM -- against a host fp32 dequant reference.
 *      capability  |kernel - dequant(container)| / amax      <= 1.5e-2
 *      quality     rms(kernel - fp32 truth) / rms(dequant(container) - fp32
 *                  truth)                                    <= 1.5
 *      plus NaN/Inf checks, canary bands around every output buffer, and
 *      per-case segment timings (cold incl. JIT, warm median, TFLOP/s).
 *
 * truth_rel_rms / container_rel_rms are printed for diagnosis, not gated: this
 * synthetic chain is deliberately quantised twice (MXFP8/MXFP4 up GEMM, fp8
 * mid, MXFP4 down GEMM), so its absolute error against the unquantised truth
 * is ~0.23 by construction. Host decomposition on these seeds: up GEMM 0.102,
 * fp8 mid 0.037, down MXFP4 0.099, and the silu-mul turns the up-GEMM error
 * into a 0.205 mid error before the down GEMM, for a 0.228 chain floor. The
 * two pass bars are the capability cap and the head-to-head quality ratio; the
 * device-vs-reference comparison is only meaningful if both sides use the same
 * E4M3 codec, so the host twin uses RN-even ties (see
 * dg_expert::f32_to_e4m3_bits).
 *
 * Only cuda_runtime.h is used here; the GEMM device kernels are JIT-built by
 * DeepJIT through the W-D launcher, the fused kernel is AOT-compiled by nvcc
 * into the same route library.
 *
 * Stage-2 W2a (G2 gate): DS_EXPERT_T selects the masked tile capacity of every
 * case (unset/0 = 128, the historical chain; {16,32,64,128} are the G2 arms;
 * any other value is refused before device work). Because the pinned DeepGEMM
 * derives the masked BLOCK_M from the runtime mk alignment and ignores
 * expected_m, the gate first calls dg_set_mk_alignment(tile) and then proves
 * with dg_expert_moe_block_m(kE, tile, kH, kK) that the planner really returns
 * tile for both the merged gate|up (N = 2H) and the down (N = K) GEMM. It
 * prints one {"stage":"g2_block_m"} line with the planner's answer and FAILs on
 * a mismatch, so a DS_EXPERT_T arm can never silently measure a 128-row tile.
 * Every case then runs the chain at that tile and reports warm_ms + the numeric
 * verdict, which is exactly the evidence the G2 lease needs.
 *
 * Third-round R3-D3 (SO-1', additive and default OFF): DS_EXPERT_CONTIG_M=128,384
 * adds a "contiguous_chain" case per row count -- ONE m-grouped contiguous
 * gate|up GEMM (E4M3 A x MXFP4 B, N = 2H, K = K), the same fused
 * silu-mul-fp8-quant, then ONE contiguous down GEMM (N = K, K = H) over all
 * token-expert rows at once instead of the masked chain's expert-capacity
 * tiles. With the variable unset the gate runs exactly the three masked cases
 * it ran before (same bars, same pass count).
 *
 * English-only code (gate: scripts/check-code-english.sh).
 */
#include "deep_gemm_expert_moe.h"
#include "dg_expert_container.h"
#include "dg_expert_moe_common.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include <cuda_runtime.h>

namespace {

using dg_expert::Error;
using dg_expert_moe::bf16_bits_to_f32;
using dg_expert_moe::f32_to_bf16_bits;
using dg_expert_moe::fused_twin;

constexpr size_t kGuardBytes = 4096;
constexpr uint8_t kGuardFill = 0x5A;
constexpr int kTimedRepeats = 3;
/* R3-D3: the contiguous chain is the decisive timing, so it takes a median of a
 * real warm run (>= 20 calls after the JIT cold call) instead of the three
 * repeats the masked cases use. */
constexpr int kContigWarmCalls = 25;
/* The short-lane workload this case is projected onto: top-6 of 64 rows = 384
 * token-expert pairs per layer, 43 layers per decode step (DSV4 EP8). */
constexpr int kWorkloadPairs = 6 * 64;
constexpr int kLayerCount = 43;
/* Effective copy bandwidth used only for the gather/scatter projection. */
constexpr double kCopyBandwidthBytesPerS = 6.0e12;

/* DSV4 EP8 per-rank geometry: 32 local experts, hidden 4096, expert
 * intermediate 2048 (merged N = 4096). The masked capacity is Stage-2 W2a's
 * DS_EXPERT_T (default 128; the G2 arms are 16/32/64/128) and is passed to
 * every case explicitly -- see read_expert_t(). */
/* The engine's decode activation (ig_kernels.cu act_op 3, DSV4 clamped silu);
 * the gate exercises the same op the wired decode chain uses. */
constexpr int kActOp = 3;

constexpr int kE = 32;
constexpr int kH = 2048;
constexpr int kK = 4096;

struct Case {
    const char* name = "";
    int e = 0;
    int t = 0;
    int h = 0;
    int k = 0;
    int valid_rows = 0;
    bool yq_exact = false;
    bool ys_exact = false;
    Error cap;
    Error truth;
    Error container;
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
    for (size_t i = 0; i < kGuardBytes; ++i)
        if (head[i] != kGuardFill || tail[i] != kGuardFill)
            return false;
    return true;
}

/* ------------------------------------------------------------------- case 1:
 * fused silu-mul-fp8-quant unit check. One dominant (gate=2.0, up=1.5) pair
 * per expert over an otherwise zero input, counts [1,2,0,3]: the dominant
 * element sits far from every bf16 rounding boundary and every power-of-two
 * scale boundary, so device and twin must agree byte for byte on both y_q
 * and y_s (the plan check pins the twin itself). */

bool run_fused_unit(Case& c, int tile, int verbose) {
    c.name = "fused_unit";
    c.e = 4;
    c.t = tile;
    c.h = kH;
    c.k = 0;
    const std::vector<int32_t> counts = {1, 2, 0, 3};
    c.valid_rows = 6;

    std::vector<uint16_t> input(static_cast<size_t>(c.e) * c.t * 2 * c.h, 0);
    for (int g = 0; g < c.e; ++g) {
        input[(static_cast<size_t>(g) * c.t + 0) * 2 * c.h + 0] = f32_to_bf16_bits(2.0f);
        input[(static_cast<size_t>(g) * c.t + 0) * 2 * c.h + c.h + 0] = f32_to_bf16_bits(1.5f);
    }
    std::vector<uint8_t> y_q_ref;
    std::vector<uint32_t> y_s_ref;
    if (!fused_twin(input, counts, c.e, c.t, c.h, kActOp, y_q_ref, y_s_ref)) {
        if (verbose)
            std::printf("{\"case\":\"%s\",\"stage\":\"twin\",\"verdict\":\"FAIL\"}\n", c.name);
        return false;
    }

    const size_t q_bytes = y_q_ref.size();
    const size_t s_bytes = y_s_ref.size() * 4;
    void *ib = nullptr, *cb = nullptr, *qb = nullptr, *sb = nullptr;
    void* di = device_alloc_guarded(input.size() * 2, &ib);
    void* dc = device_alloc_guarded(counts.size() * 4, &cb);
    void* dq = device_alloc_guarded(q_bytes, &qb);
    void* ds = device_alloc_guarded(s_bytes, &sb);
    if (di == nullptr || dc == nullptr || dq == nullptr || ds == nullptr) {
        if (verbose)
            std::printf("{\"case\":\"%s\",\"stage\":\"alloc\",\"cuda\":\"%s\"}\n", c.name,
                        cudaGetErrorString(cudaGetLastError()));
        if (ib) cudaFree(ib);
        if (cb) cudaFree(cb);
        if (qb) cudaFree(qb);
        if (sb) cudaFree(sb);
        return false;
    }
    cudaMemcpy(di, input.data(), input.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dc, counts.data(), counts.size() * 4, cudaMemcpyHostToDevice);

    cudaEvent_t e0 = nullptr;
    cudaEvent_t e1 = nullptr;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    float ms = 0.0f;
    cudaEventRecord(e0);
    cudaDeviceSynchronize();
    c.rc_ok = dg_expert_fused_silu_mul_quant(di, dc, dq, ds, c.e, c.t, c.h, kActOp, nullptr) == DG_OK;
    cudaEventRecord(e1);
    cudaDeviceSynchronize();
    cudaEventElapsedTime(&ms, e0, e1);
    c.cold_ms = ms;
    if (!c.rc_ok) {
        if (verbose)
            std::printf("{\"case\":\"%s\",\"stage\":\"launch\",\"verdict\":\"FAIL\"}\n", c.name);
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        cudaFree(ib); cudaFree(cb); cudaFree(qb); cudaFree(sb);
        return false;
    }
    std::vector<double> times;
    for (int it = 0; it < kTimedRepeats; ++it) {
        cudaEventRecord(e0);
        const int rc2 = dg_expert_fused_silu_mul_quant(di, dc, dq, ds, c.e, c.t, c.h, kActOp, nullptr);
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
    c.guard_ok = guard_intact(qb, q_bytes) && guard_intact(sb, s_bytes);

    std::vector<uint8_t> y_q_got(q_bytes, 0);
    std::vector<uint32_t> y_s_got(y_s_ref.size(), 0);
    cudaMemcpy(y_q_got.data(), dq, q_bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(y_s_got.data(), ds, s_bytes, cudaMemcpyDeviceToHost);
    c.yq_exact = (y_q_got == y_q_ref);
    c.ys_exact = (y_s_got == y_s_ref);
    c.ok = c.rc_ok && c.guard_ok && c.yq_exact && c.ys_exact;

    if (verbose)
        std::printf("{\"case\":\"%s\",\"e\":%d,\"t\":%d,\"h\":%d,\"valid_rows\":%d,"
                    "\"yq_exact\":%d,\"ys_exact\":%d,\"cold_ms\":%.4f,\"warm_ms\":%.4f,"
                    "\"guard_ok\":%d,\"rc_ok\":%d,\"ok\":%d}\n",
                    c.name, c.e, c.t, c.h, c.valid_rows, c.yq_exact ? 1 : 0, c.ys_exact ? 1 : 0,
                    c.cold_ms, c.warm_ms, c.guard_ok ? 1 : 0, c.rc_ok ? 1 : 0, c.ok ? 1 : 0);

    cudaFree(ib); cudaFree(cb); cudaFree(qb); cudaFree(sb);
    return c.ok;
}

/* ------------------------------------------------------------------- case 2:
 * the full chain. Containers follow the ROUTE-E0/engine conventions:
 *   A  MXFP8, gran_k_a = 128: one E8M0 per (128-row tile, 128-K-block),
 *      replicated into every row of the group (the pinned launcher reads the
 *      SF at 128-row tiles for gran_k_a = 128);
 *   B  MXFP4 per-row per-32-K-block, gran_k_b = 32;
 *   the merged gate|up B is [G, 2H, K] = gate rows 0..H (seed 0xB0) followed
 *   by up rows H..2H (seed 0xB1), the down B is [G, K, H] (seed 0xB2). */

/* A container: [G, T, K] fp8 bytes + per-row SF bytes (tile-replicated). */
void build_activation(std::vector<uint8_t>& ha, std::vector<uint8_t>& sfa, int t, int k,
                      int rows_per_group, uint64_t seed) {
    const int sf_k = k / 128;
    ha.assign(static_cast<size_t>(kE) * t * k, 0);
    sfa.assign(static_cast<size_t>(kE) * t * sf_k, 1);
    for (int g = 0; g < kE; ++g) {
        std::vector<uint8_t> tile_sf(static_cast<size_t>(sf_k), 1);
        for (int q = 0; q < sf_k; ++q) {
            float amax = 0.0f;
            for (int i = 0; i < rows_per_group; ++i)
                for (int j = 0; j < 128; ++j) {
                    const float a = std::fabs(dg_expert::value_at(
                        seed, static_cast<uint64_t>(g), static_cast<uint64_t>(i),
                        static_cast<uint64_t>(q) * 128 + j));
                    if (a > amax)
                        amax = a;
                }
            tile_sf[static_cast<size_t>(q)] = dg_expert::mxfp8_sf_exp_for_tile_amax(amax);
        }
        for (int i = 0; i < t; ++i) {
            const int a_row = g * t + i;
            for (int q = 0; q < sf_k; ++q)
                sfa[static_cast<size_t>(a_row) * sf_k + q] = tile_sf[static_cast<size_t>(q)];
        }
        for (int i = 0; i < rows_per_group; ++i) {
            const int a_row = g * t + i;
            for (int q = 0; q < sf_k; ++q) {
                float block[128];
                for (int j = 0; j < 128; ++j) {
                    const uint64_t col = static_cast<uint64_t>(q) * 128 + j;
                    block[j] = dg_expert::value_at(seed, static_cast<uint64_t>(g),
                                                   static_cast<uint64_t>(i), col);
                }
                dg_expert::quantize_mxfp8_row_with_sf(
                    block, 128, tile_sf[static_cast<size_t>(q)],
                    ha.data() + static_cast<size_t>(a_row) * k + q * 128);
            }
        }
    }
}

/* MXFP4 B container for one role: [G, rows, k] with per-row per-32 SF. */
void build_weight(std::vector<uint8_t>& hb, std::vector<uint8_t>& sfb, int rows, int k,
                  uint64_t seed) {
    const int sf_k = k / dg_expert::kGranK;
    hb.assign(static_cast<size_t>(kE) * rows * (k / 2), 0);
    sfb.assign(static_cast<size_t>(kE) * rows * sf_k, 0);
    for (int g = 0; g < kE; ++g) {
        for (int j = 0; j < rows; ++j) {
            for (int q = 0; q < sf_k; ++q) {
                float block[dg_expert::kGranK];
                for (int t = 0; t < dg_expert::kGranK; ++t) {
                    const uint64_t col = static_cast<uint64_t>(q) * dg_expert::kGranK + t;
                    block[t] = dg_expert::value_at(seed, static_cast<uint64_t>(g),
                                                   static_cast<uint64_t>(j), col);
                }
                uint8_t* dst = hb.data() + (static_cast<size_t>(g) * rows + j) * (k / 2) +
                               q * (dg_expert::kGranK / 2);
                sfb[(static_cast<size_t>(g) * rows + j) * sf_k + q] =
                    dg_expert::quantize_mxfp4_block(block, dg_expert::kGranK, dst);
            }
        }
    }
}

/* SF int32 packing. A (gran 128) packs with gran_mn = 128 (tile scale); B
 * packs per row (gran_mn = 1), exactly the ROUTE-E0 recipe. */
std::vector<uint32_t> pack_sf_groups(const std::vector<uint8_t>& sf, int groups, int mn,
                                     int sf_k, int gran_mn) {
    std::vector<uint32_t> out;
    out.reserve(static_cast<size_t>(groups) * ((mn + 3) / 4) * ((sf_k + 3) / 4));
    std::vector<uint8_t> per_group(static_cast<size_t>(mn) * sf_k, 0);
    for (int g = 0; g < groups; ++g) {
        std::memcpy(per_group.data(), sf.data() + static_cast<size_t>(g) * mn * sf_k,
                    per_group.size());
        const std::vector<uint32_t> w = dg_expert::pack_sf(per_group, mn, sf_k, gran_mn);
        out.insert(out.end(), w.begin(), w.end());
    }
    return out;
}

bool run_chain(const char* name, int tile, const std::vector<int32_t>& counts, int verbose) {
    Case local;
    local.name = name;
    local.e = kE;
    local.t = tile;
    local.h = kH;
    local.k = kK;
    local.valid_rows = 0;
    for (int g = 0; g < kE; ++g)
        local.valid_rows += counts[static_cast<size_t>(g)];

    const int rows_per_group_max =
        *std::max_element(counts.begin(), counts.end());
    /* ---- host containers ---- */
    std::vector<uint8_t> ha, sfa;
    build_activation(ha, sfa, tile, kK, rows_per_group_max, 0xA0ULL);
    std::vector<uint8_t> hb_m, sfb_m;   /* merged gate|up [G, 2H, K] */
    std::vector<uint8_t> hb_g, sfb_g, hb_u, sfb_u;
    build_weight(hb_g, sfb_g, kH, kK, 0xB0ULL);
    build_weight(hb_u, sfb_u, kH, kK, 0xB1ULL);
    hb_m.resize(hb_g.size() * 2);
    sfb_m.resize(sfb_g.size() * 2);
    for (int g = 0; g < kE; ++g) {
        const size_t rows = static_cast<size_t>(kH) * (kK / 2);
        std::memcpy(hb_m.data() + static_cast<size_t>(g) * 2 * rows,
                    hb_g.data() + static_cast<size_t>(g) * rows, rows);
        std::memcpy(hb_m.data() + static_cast<size_t>(g) * 2 * rows + rows,
                    hb_u.data() + static_cast<size_t>(g) * rows, rows);
        const size_t sfrows = static_cast<size_t>(kH) * (kK / dg_expert::kGranK);
        std::memcpy(sfb_m.data() + static_cast<size_t>(g) * 2 * sfrows,
                    sfb_g.data() + static_cast<size_t>(g) * sfrows, sfrows);
        std::memcpy(sfb_m.data() + static_cast<size_t>(g) * 2 * sfrows + sfrows,
                    sfb_u.data() + static_cast<size_t>(g) * sfrows, sfrows);
    }
    std::vector<uint8_t> hb_d, sfb_d;   /* down [G, K, H] */
    build_weight(hb_d, sfb_d, kK, kH, 0xB2ULL);

    /* ---- host reference ---- */
    const int sf_k_a = kK / 128;
    const int sf_k_bm = kK / dg_expert::kGranK;
    const int sf_k_bd = kH / dg_expert::kGranK;
    std::vector<uint16_t> d1_bf16(static_cast<size_t>(kE) * tile * 2 * kH, 0);
    std::vector<float> d1_truth(static_cast<size_t>(kE) * tile * 2 * kH, 0.0f);
    std::vector<float> mid_truth(static_cast<size_t>(kE) * tile * kH, 0.0f);

    std::vector<float> b_dec(static_cast<size_t>(2 * kH) * kK);
    std::vector<float> b_truth(static_cast<size_t>(2 * kH) * kK);
    for (int g = 0; g < kE; ++g) {
        for (int j = 0; j < 2 * kH; ++j) {
            for (int q = 0; q < sf_k_bm; ++q) {
                const uint8_t* src =
                    hb_m.data() + (static_cast<size_t>(g) * 2 * kH + j) * (kK / 2) +
                    q * (dg_expert::kGranK / 2);
                const uint8_t s =
                    sfb_m[(static_cast<size_t>(g) * 2 * kH + j) * sf_k_bm + q];
                for (int t = 0; t < dg_expert::kGranK / 2; ++t) {
                    float pair[2];
                    dg_expert::dequantize_mxfp4_pair(src[t], s, pair);
                    b_dec[static_cast<size_t>(j) * kK + q * dg_expert::kGranK + t * 2] = pair[0];
                    b_dec[static_cast<size_t>(j) * kK + q * dg_expert::kGranK + t * 2 + 1] = pair[1];
                }
                for (int t = 0; t < dg_expert::kGranK; ++t) {
                    const uint64_t col = static_cast<uint64_t>(q) * dg_expert::kGranK + t;
                    b_truth[static_cast<size_t>(j) * kK + col] =
                        dg_expert::value_at(j < kH ? 0xB0ULL : 0xB1ULL,
                                            static_cast<uint64_t>(g),
                                            static_cast<uint64_t>(j < kH ? j : j - kH), col);
                }
            }
        }
        const int cnt = counts[static_cast<size_t>(g)];
        for (int i = 0; i < cnt; ++i) {
            std::vector<float> a_dec(kK, 0.0f);
            std::vector<float> a_truth(kK, 0.0f);
            for (int q = 0; q < sf_k_a; ++q) {
                const uint8_t s = sfa[(static_cast<size_t>(g) * tile + i) * sf_k_a + q];
                for (int t = 0; t < 128; ++t) {
                    const uint64_t col = static_cast<uint64_t>(q) * 128 + t;
                    const size_t idx = (static_cast<size_t>(g) * tile + i) * kK + col;
                    a_dec[col] = dg_expert::e4m3_bits_to_f32(ha[idx]) *
                                 dg_expert::ue8m0_exp_to_f32(s);
                    a_truth[col] = dg_expert::value_at(0xA0ULL, static_cast<uint64_t>(g),
                                                       static_cast<uint64_t>(i), col);
                }
            }
            for (int j = 0; j < 2 * kH; ++j) {
                double acc_dec = 0.0;
                double acc_truth = 0.0;
                const float* bd = b_dec.data() + static_cast<size_t>(j) * kK;
                const float* bt = b_truth.data() + static_cast<size_t>(j) * kK;
                for (int t = 0; t < kK; ++t) {
                    acc_dec += static_cast<double>(a_dec[t]) * static_cast<double>(bd[t]);
                    acc_truth += static_cast<double>(a_truth[t]) * static_cast<double>(bt[t]);
                }
                const size_t out_idx = (static_cast<size_t>(g) * tile + i) * 2 * kH + j;
                d1_bf16[out_idx] = f32_to_bf16_bits(static_cast<float>(acc_dec));
                d1_truth[out_idx] = static_cast<float>(acc_truth);
            }
        }
    }
    for (int g = 0; g < kE; ++g) {
        const int cnt = counts[static_cast<size_t>(g)];
        for (int i = 0; i < cnt; ++i) {
            for (int hh = 0; hh < kH; ++hh) {
                const size_t base = (static_cast<size_t>(g) * tile + i) * 2 * kH;
                const float gate_t = d1_truth[base + hh];
                const float up_t = d1_truth[base + kH + hh];
                mid_truth[(static_cast<size_t>(g) * tile + i) * kH + hh] =
                    dg_expert_moe::fused_glu_truth(gate_t, up_t, kActOp);
            }
        }
    }

    /* Fused twin over the merged GEMM output (bf16). */
    std::vector<uint8_t> y_q_ref;
    std::vector<uint32_t> y_s_ref;
    if (!fused_twin(d1_bf16, counts, kE, tile, kH, kActOp, y_q_ref, y_s_ref))
        return false;
    std::vector<float> mid_dec(static_cast<size_t>(kE) * tile * kH, 0.0f);
    for (int g = 0; g < kE; ++g)
        for (int i = 0; i < counts[static_cast<size_t>(g)]; ++i)
            for (int q = 0; q < kH / 128; ++q) {
                const int packed_sf_k = (kH / 128 + 3) / 4;
                const uint8_t s = static_cast<uint8_t>(
                    (y_s_ref[static_cast<size_t>(g) * tile * packed_sf_k +
                             (q >> 2) * static_cast<size_t>(tile) + i] >>
                     ((q & 3) * 8)) & 0xFFu);
                for (int t = 0; t < 128; ++t) {
                    const size_t idx = (static_cast<size_t>(g) * tile + i) * kH + q * 128 + t;
                    mid_dec[idx] = dg_expert::e4m3_bits_to_f32(y_q_ref[idx]) *
                                   dg_expert_moe::e8m0_byte_to_f32(s);
                }
            }

    /* Down reference. */
    std::vector<float> down_dec(static_cast<size_t>(kK) * kH);
    std::vector<float> down_truth(static_cast<size_t>(kK) * kH);
    std::vector<float> d2_container(static_cast<size_t>(kE) * tile * kK, 0.0f);
    std::vector<float> d2_truth(static_cast<size_t>(kE) * tile * kK, 0.0f);
    for (int g = 0; g < kE; ++g) {
        for (int j = 0; j < kK; ++j) {
            for (int q = 0; q < sf_k_bd; ++q) {
                const uint8_t* src =
                    hb_d.data() + (static_cast<size_t>(g) * kK + j) * (kH / 2) +
                    q * (dg_expert::kGranK / 2);
                const uint8_t s = sfb_d[(static_cast<size_t>(g) * kK + j) * sf_k_bd + q];
                for (int t = 0; t < dg_expert::kGranK / 2; ++t) {
                    float pair[2];
                    dg_expert::dequantize_mxfp4_pair(src[t], s, pair);
                    down_dec[static_cast<size_t>(j) * kH + q * dg_expert::kGranK + t * 2] = pair[0];
                    down_dec[static_cast<size_t>(j) * kH + q * dg_expert::kGranK + t * 2 + 1] = pair[1];
                }
                for (int t = 0; t < dg_expert::kGranK; ++t) {
                    const uint64_t col = static_cast<uint64_t>(q) * dg_expert::kGranK + t;
                    down_truth[static_cast<size_t>(j) * kH + col] =
                        dg_expert::value_at(0xB2ULL, static_cast<uint64_t>(g),
                                            static_cast<uint64_t>(j), col);
                }
            }
        }
        const int cnt = counts[static_cast<size_t>(g)];
        for (int i = 0; i < cnt; ++i) {
            for (int j = 0; j < kK; ++j) {
                double acc_c = 0.0;
                double acc_t = 0.0;
                for (int t = 0; t < kH; ++t) {
                    const size_t mid_idx = (static_cast<size_t>(g) * tile + i) * kH + t;
                    acc_c += static_cast<double>(mid_dec[mid_idx]) *
                             static_cast<double>(down_dec[static_cast<size_t>(j) * kH + t]);
                    acc_t += static_cast<double>(mid_truth[mid_idx]) *
                             static_cast<double>(down_truth[static_cast<size_t>(j) * kH + t]);
                }
                const size_t out_idx = (static_cast<size_t>(g) * tile + i) * kK + j;
                d2_container[out_idx] = static_cast<float>(acc_c);
                d2_truth[out_idx] = static_cast<float>(acc_t);
            }
        }
    }

    /* ---- SF int32 packs ---- */
    const std::vector<uint32_t> psfa = pack_sf_groups(sfa, kE, tile, sf_k_a, 128);
    const std::vector<uint32_t> psfb_m = pack_sf_groups(sfb_m, kE, 2 * kH, sf_k_bm, 1);
    const std::vector<uint32_t> psfb_d = pack_sf_groups(sfb_d, kE, kK, sf_k_bd, 1);

    /* ---- device buffers ---- */
    const size_t a_bytes = ha.size();
    const size_t bm_bytes = hb_m.size();
    const size_t bd_bytes = hb_d.size();
    const size_t d1_bytes = d1_bf16.size() * 2;
    const size_t q_bytes = y_q_ref.size();
    const size_t s_bytes = y_s_ref.size() * 4;
    const size_t d2_bytes = static_cast<size_t>(kE) * tile * kK * 2;

    void *ab = nullptr, *bm_base = nullptr, *bd_base = nullptr, *d1_base = nullptr;
    void *qb = nullptr, *sb = nullptr, *d2_base = nullptr;
    void* da = device_alloc_guarded(a_bytes, &ab);
    void* dbm = device_alloc_guarded(bm_bytes, &bm_base);
    void* dbd = device_alloc_guarded(bd_bytes, &bd_base);
    void* dd1 = device_alloc_guarded(d1_bytes, &d1_base);
    void* dq = device_alloc_guarded(q_bytes, &qb);
    void* ds = device_alloc_guarded(s_bytes, &sb);
    void* dd2 = device_alloc_guarded(d2_bytes, &d2_base);
    if (da == nullptr || dbm == nullptr || dbd == nullptr || dd1 == nullptr || dq == nullptr ||
        ds == nullptr || dd2 == nullptr) {
        if (verbose)
            std::printf("{\"case\":\"%s\",\"stage\":\"alloc\",\"cuda\":\"%s\"}\n", name,
                        cudaGetErrorString(cudaGetLastError()));
        if (ab) cudaFree(ab);
        if (bm_base) cudaFree(bm_base);
        if (bd_base) cudaFree(bd_base);
        if (d1_base) cudaFree(d1_base);
        if (qb) cudaFree(qb);
        if (sb) cudaFree(sb);
        if (d2_base) cudaFree(d2_base);
        return false;
    }
    void* dsfa = nullptr;
    void* dsfbm = nullptr;
    void* dsfbd = nullptr;
    void* dm = nullptr;
    cudaMalloc(&dsfa, psfa.size() * 4);
    cudaMalloc(&dsfbm, psfb_m.size() * 4);
    cudaMalloc(&dsfbd, psfb_d.size() * 4);
    cudaMalloc(&dm, counts.size() * 4);
    cudaMemcpy(da, ha.data(), a_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dbm, hb_m.data(), bm_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dbd, hb_d.data(), bd_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dsfa, psfa.data(), psfa.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dsfbm, psfb_m.data(), psfb_m.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dsfbd, psfb_d.data(), psfb_d.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dm, counts.data(), counts.size() * 4, cudaMemcpyHostToDevice);
    cudaMemset(dd1, 0, d1_bytes);
    cudaMemset(dd2, 0, d2_bytes);

    /* ---- tensor descriptors (ROUTE-E0/engine conventions) ---- */
    const int tma_n_m = ((2 * kH + 3) / 4) * 4;
    const int tma_n_d = ((kK + 3) / 4) * 4;
    const int packed_a = (sf_k_a + 3) / 4;
    const int packed_bm = (sf_k_bm + 3) / 4;
    const int packed_bd = (sf_k_bd + 3) / 4;
    const int packed_q = (kH / 128 + 3) / 4;

    const dg_tensor ta{da, {kE, tile, kK}, {static_cast<int64_t>(tile) * kK, kK, 1}, 3,
                       DG_DTYPE_F8_E4M3};
    const dg_tensor tsfa{dsfa, {kE, tile, packed_a}, {static_cast<int64_t>(tile) * packed_a, 1, tile},
                         3, DG_DTYPE_INT32};
    const dg_tensor tb_m{dbm, {kE, 2 * kH, kK}, {static_cast<int64_t>(2 * kH) * (kK / 2), kK / 2, 1},
                         3, DG_DTYPE_FP4};
    const dg_tensor tsfb_m{dsfbm, {kE, 2 * kH, packed_bm},
                           {static_cast<int64_t>(tma_n_m) * packed_bm, 1, tma_n_m}, 3,
                           DG_DTYPE_INT32};
    const dg_tensor td1{dd1, {kE, tile, 2 * kH}, {static_cast<int64_t>(tile) * 2 * kH, 2 * kH, 1}, 3,
                        DG_DTYPE_BF16};
    const dg_tensor tm{dm, {kE, 1, 1}, {1, 1, 1}, 1, DG_DTYPE_INT32};
    const dg_tensor tq{dq, {kE, tile, kH}, {static_cast<int64_t>(tile) * kH, kH, 1}, 3,
                       DG_DTYPE_F8_E4M3};
    const dg_tensor tsq{ds, {kE, tile, packed_q}, {static_cast<int64_t>(tile) * packed_q, 1, tile}, 3,
                        DG_DTYPE_INT32};
    const dg_tensor tb_d{dbd, {kE, kK, kH}, {static_cast<int64_t>(kK) * (kH / 2), kH / 2, 1}, 3,
                         DG_DTYPE_FP4};
    const dg_tensor tsfb_d{dsfbd, {kE, kK, packed_bd},
                           {static_cast<int64_t>(tma_n_d) * packed_bd, 1, tma_n_d}, 3,
                           DG_DTYPE_INT32};
    const dg_tensor td2{dd2, {kE, tile, kK}, {static_cast<int64_t>(tile) * kK, kK, 1}, 3,
                        DG_DTYPE_BF16};

    /* ---- launches: merged gate|up GEMM -> fused -> down GEMM ---- */
    int last_rc = DG_OK;
    const auto launch = [&]() -> int {
        last_rc = dg_gemm_1d1d(&ta, &tsfa, &tb_m, &tsfb_m, &td1, &tm, kE, tile, 2 * kH, kK, tile,
                               128, 32, 1, nullptr);
        if (last_rc != DG_OK)
            return last_rc;
        last_rc = dg_expert_fused_silu_mul_quant(dd1, dm, dq, ds, kE, tile, kH, kActOp, nullptr);
        if (last_rc != DG_OK)
            return last_rc;
        last_rc = dg_gemm_1d1d(&tq, &tsq, &tb_d, &tsfb_d, &td2, &tm, kE, tile, kK, kH, tile,
                               128, 32, 1, nullptr);
        return last_rc;
    };

    cudaEvent_t e0 = nullptr;
    cudaEvent_t e1 = nullptr;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    float ms = 0.0f;
    cudaEventRecord(e0);
    cudaDeviceSynchronize();
    local.rc_ok = (launch() == DG_OK);
    cudaEventRecord(e1);
    cudaDeviceSynchronize();
    cudaEventElapsedTime(&ms, e0, e1);
    local.cold_ms = ms;
    if (!local.rc_ok) {
        if (verbose)
            std::printf("{\"case\":\"%s\",\"stage\":\"launch\",\"rc\":%d,\"error\":\"%s\"}\n",
                        name, last_rc, dg_last_error());
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        cudaFree(ab); cudaFree(bm_base); cudaFree(bd_base); cudaFree(d1_base);
        cudaFree(qb); cudaFree(sb); cudaFree(d2_base);
        cudaFree(dsfa); cudaFree(dsfbm); cudaFree(dsfbd); cudaFree(dm);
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
            local.rc_ok = false;
            break;
        }
        times.push_back(ms);
    }
    if (!times.empty()) {
        std::sort(times.begin(), times.end());
        local.warm_ms = times[times.size() / 2];
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    local.guard_ok = guard_intact(d1_base, d1_bytes) && guard_intact(d2_base, d2_bytes) &&
                     guard_intact(qb, q_bytes) && guard_intact(sb, s_bytes);

    std::vector<uint16_t> d1_out(d1_bf16.size(), 0);
    std::vector<uint16_t> d2_out(static_cast<size_t>(kE) * tile * kK, 0);
    cudaMemcpy(d1_out.data(), dd1, d1_bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(d2_out.data(), dd2, d2_bytes, cudaMemcpyDeviceToHost);
    for (size_t i = 0; i < d1_out.size(); ++i) {
        const float v = bf16_bits_to_f32(d1_out[i]);
        if (std::isnan(v) || std::isinf(v))
            ++local.nan_count;
    }
    for (size_t i = 0; i < d2_out.size(); ++i) {
        const float v = bf16_bits_to_f32(d2_out[i]);
        if (std::isnan(v) || std::isinf(v))
            ++local.nan_count;
    }

    std::vector<float> got;
    std::vector<float> ref_c;
    std::vector<float> ref_t;
    const size_t total = static_cast<size_t>(local.valid_rows) * kK;
    got.reserve(total);
    ref_c.reserve(total);
    ref_t.reserve(total);
    for (int g = 0; g < kE; ++g) {
        for (int i = 0; i < counts[static_cast<size_t>(g)]; ++i) {
            const int r = g * tile + i;
            for (int j = 0; j < kK; ++j) {
                got.push_back(bf16_bits_to_f32(d2_out[static_cast<size_t>(r) * kK + j]));
                ref_c.push_back(bf16_bits_to_f32(
                    f32_to_bf16_bits(d2_container[static_cast<size_t>(r) * kK + j])));
                ref_t.push_back(bf16_bits_to_f32(
                    f32_to_bf16_bits(d2_truth[static_cast<size_t>(r) * kK + j])));
            }
        }
    }
    local.cap = dg_expert::compare(got, ref_c);
    local.truth = dg_expert::compare(got, ref_t);
    local.container = dg_expert::compare(ref_c, ref_t);
    local.quality_ratio =
        local.container.rel_rms > 0.0 ? local.truth.rel_rms / local.container.rel_rms : 0.0;

    const double padded_flops =
        2.0 * (static_cast<double>(kE) * tile * 2 * kH * kK + static_cast<double>(kE) * tile * kK * kH);
    const double useful_flops =
        2.0 * local.valid_rows * (2.0 * kH * kK + static_cast<double>(kK) * kH);
    local.padded_tflops = local.warm_ms > 0.0 ? padded_flops / (local.warm_ms * 1e9) : 0.0;
    local.useful_tflops = local.warm_ms > 0.0 ? useful_flops / (local.warm_ms * 1e9) : 0.0;

    local.ok = local.rc_ok && local.guard_ok && local.nan_count == 0 &&
               local.cap.linf_rel <= 1.5e-2 && local.quality_ratio > 0.0 &&
               local.quality_ratio <= 1.5;
    if (verbose)
        std::printf("{\"case\":\"%s\",\"e\":%d,\"t\":%d,\"h\":%d,\"k\":%d,\"valid_rows\":%d,"
                    "\"gran_a\":128,\"gran_b\":32,\"cold_ms\":%.4f,\"warm_ms\":%.4f,"
                    "\"padded_tflops\":%.2f,\"useful_tflops\":%.2f,"
                    "\"cap_linf_rel\":%.6g,\"cap_p95_rel\":%.6g,"
                    "\"truth_rel_rms\":%.6g,\"container_rel_rms\":%.6g,\"quality_ratio\":%.4f,"
                    "\"nan\":%ld,\"guard_ok\":%d,\"rc_ok\":%d,\"ok\":%d}\n",
                    name, kE, tile, kH, kK, local.valid_rows, local.cold_ms, local.warm_ms,
                    local.padded_tflops, local.useful_tflops, local.cap.linf_rel,
                    local.cap.p95_rel, local.truth.rel_rms, local.container.rel_rms,
                    local.quality_ratio, local.nan_count, local.guard_ok ? 1 : 0,
                    local.rc_ok ? 1 : 0, local.ok ? 1 : 0);

    cudaFree(ab); cudaFree(bm_base); cudaFree(bd_base); cudaFree(d1_base);
    cudaFree(qb); cudaFree(sb); cudaFree(d2_base);
    cudaFree(dsfa); cudaFree(dsfbm); cudaFree(dsfbd); cudaFree(dm);
    return local.ok;
}

/* --------------------------------------------------------- R3-D3: contiguous
 * grouped chain (third-round SO-1' route).
 *
 * Missing-entry check, done before writing this case: both device entries the
 * route needs already exist in this tree and are used unmodified --
 *   dg_gemm_contiguous_1d1d         deep_gemm_cabi.h (W-D, hash-pinned TU)
 *   dg_expert_fused_silu_mul_quant  deep_gemm_expert_moe.h (AOT nvcc kernel)
 * so this case substitutes nothing. Only the row gather/scatter has no ABI
 * entry (see the case body).
 *
 * Contiguous layout (pinned DeepGEMM 057ca596,
 * csrc/jit_kernels/impls/sm100_fp8_fp4_gemm_1d1d.hpp and
 * deep_gemm/include/deep_gemm/scheduler/gemm.cuh): A[m, K] E4M3, SFA
 * [m, packed] int32 with row stride 1 and word stride m, B[groups, N, K] MXFP4,
 * D[m, N] bf16, m_indices[m] int32. The scheduler derives a block's group from
 * m_indices[m_block * BLOCK_M], i.e. every group owns whole BLOCK_M row blocks,
 * and the C ABI requires m % dg_mk_alignment() == 0. Therefore the contiguous
 * row count is quantised in units of the alignment: groups = m / align and row r
 * belongs to group r / align. That arithmetic is printed per arm, next to the
 * 384 real token-expert pairs of the short-lane workload, because it is the
 * whole question this microbenchmark has to answer (a per-rank chain that keeps
 * all 32 local experts needs m = 32 * align rows, not 384).
 *
 * The fused quant is called in its contiguous form (groups = 1, t = m): its
 * packed SF word is p*t + row, so t == m is exactly the [m, packed] contiguous
 * A-SF the down GEMM reads. Consequence, stated rather than hidden: the mid
 * tile exponent then spans all m rows instead of one 128-row block (the masked
 * chain's convention), a coarser but valid container; the host twin uses the
 * same scope, so the capability bar still compares two implementations of one
 * container, not two different quantisers. The kernel's grid is
 * (packed_sf_k, groups), so groups = 1 is also the *least* parallel form of
 * that kernel -- the timing therefore includes a conservative quant cost.
 *
 * Not in the timed chain: the row gather (pair <- token row) and the output
 * scatter, because the ABI has no such entry and this case deliberately adds no
 * device TU (the CPU-only build leg has to stay runnable). Their cost is
 * projected from bytes moved and printed as gather_scatter_ms_est, never folded
 * into warm_ms. */

/* Row-parallel host loop. The contiguous arms run the reference over every row
 * (128 to 4096 rows of O(N*K) dot products), which would dominate the gate's
 * wall time serially. Threads are joined before the function returns, and the
 * loop runs after all device timing, so it cannot perturb a measurement. */
template <typename Fn>
void parallel_rows(int rows, Fn fn) {
    const unsigned hw = std::thread::hardware_concurrency();
    int threads = hw == 0 ? 1 : static_cast<int>(hw);
    if (threads > 8)
        threads = 8;
    if (threads > rows)
        threads = rows;
    if (threads <= 1) {
        for (int r = 0; r < rows; ++r)
            fn(r);
        return;
    }
    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(threads));
    for (int t = 0; t < threads; ++t) {
        const int lo = rows * t / threads;
        const int hi = rows * (t + 1) / threads;
        pool.emplace_back([&fn, lo, hi]() {
            for (int r = lo; r < hi; ++r)
                fn(r);
        });
    }
    for (std::thread& worker : pool)
        worker.join();
}

/* A container of the contiguous case: [m, K] fp8 with one E8M0 scale per
 * (align-row block, 128-K block), replicated into every row of the block -- the
 * same tile convention the masked chain uses, only the word layout differs. */
void build_activation_contig(std::vector<uint8_t>& ha, std::vector<uint8_t>& sfa, int m, int k,
                             int align, uint64_t seed) {
    const int sf_k = k / 128;
    ha.assign(static_cast<size_t>(m) * k, 0);
    sfa.assign(static_cast<size_t>(m) * sf_k, 1);
    const int groups = m / align;
    for (int g = 0; g < groups; ++g) {
        std::vector<uint8_t> tile_sf(static_cast<size_t>(sf_k), 1);
        for (int q = 0; q < sf_k; ++q) {
            float amax = 0.0f;
            for (int i = 0; i < align; ++i)
                for (int j = 0; j < 128; ++j)
                    amax = std::max(amax, std::fabs(dg_expert::value_at(
                                              seed, static_cast<uint64_t>(g),
                                              static_cast<uint64_t>(i),
                                              static_cast<uint64_t>(q) * 128 + j)));
            tile_sf[static_cast<size_t>(q)] = dg_expert::mxfp8_sf_exp_for_tile_amax(amax);
        }
        for (int i = 0; i < align; ++i) {
            const int r = g * align + i;
            for (int q = 0; q < sf_k; ++q) {
                sfa[static_cast<size_t>(r) * sf_k + q] = tile_sf[static_cast<size_t>(q)];
                float block[128];
                for (int j = 0; j < 128; ++j)
                    block[j] = dg_expert::value_at(seed, static_cast<uint64_t>(g),
                                                   static_cast<uint64_t>(i),
                                                   static_cast<uint64_t>(q) * 128 + j);
                dg_expert::quantize_mxfp8_row_with_sf(
                    block, 128, tile_sf[static_cast<size_t>(q)],
                    ha.data() + static_cast<size_t>(r) * k + q * 128);
            }
        }
    }
}

/* MXFP4 B container for the contiguous case: [groups, n, k] with per-row per-32
 * SF. Rows below gate_rows take seed_gate and row index j (the merged gate|up
 * container: gate rows [0, H), up rows [H, 2H)); rows from gate_rows on take
 * seed_up and row index j - gate_rows. Passing gate_rows = n gives the plain
 * single-seed container (the down GEMM). Each group uses its own expert index,
 * so a wrong m_indices / group offset cannot pass the numeric check. */
void build_weight_contig(std::vector<uint8_t>& hb, std::vector<uint8_t>& sfb, int groups, int n,
                         int k, uint64_t seed_gate, uint64_t seed_up, int gate_rows) {
    const int sf_k = k / dg_expert::kGranK;
    hb.assign(static_cast<size_t>(groups) * n * (k / 2), 0);
    sfb.assign(static_cast<size_t>(groups) * n * sf_k, 0);
    for (int g = 0; g < groups; ++g) {
        for (int j = 0; j < n; ++j) {
            const bool is_gate = j < gate_rows;
            const uint64_t seed = is_gate ? seed_gate : seed_up;
            const int jj = is_gate ? j : j - gate_rows;
            for (int q = 0; q < sf_k; ++q) {
                float block[dg_expert::kGranK];
                for (int t = 0; t < dg_expert::kGranK; ++t) {
                    const uint64_t col = static_cast<uint64_t>(q) * dg_expert::kGranK + t;
                    block[t] = dg_expert::value_at(seed, static_cast<uint64_t>(g),
                                                   static_cast<uint64_t>(jj), col);
                }
                uint8_t* dst = hb.data() + (static_cast<size_t>(g) * n + j) * (k / 2) +
                               q * (dg_expert::kGranK / 2);
                sfb[(static_cast<size_t>(g) * n + j) * sf_k + q] =
                    dg_expert::quantize_mxfp4_block(block, dg_expert::kGranK, dst);
            }
        }
    }
}

bool run_contiguous_chain(int m, int align, int verbose) {
    Case local;
    local.name = "contiguous_chain";
    local.e = m / align;
    local.t = align;
    local.h = kH;
    local.k = kK;
    local.valid_rows = m;
    const int groups = m / align;
    if (align < 1 || groups < 1 || m % align != 0) {
        if (verbose)
            std::printf("{\"case\":\"%s\",\"stage\":\"shape\",\"m\":%d,\"align\":%d,"
                        "\"verdict\":\"FAIL\"}\n", local.name, m, align);
        return false;
    }

    const int sf_k_a = kK / 128;
    const int sf_k_bm = kK / dg_expert::kGranK;
    const int sf_k_bd = kH / dg_expert::kGranK;
    const int packed_a = (sf_k_a + 3) / 4;
    const int packed_bm = (sf_k_bm + 3) / 4;
    const int packed_bd = (sf_k_bd + 3) / 4;
    const int packed_q = (kH / 128 + 3) / 4;
    const int tma_n_up = ((2 * kH + 3) / 4) * 4;
    const int tma_n_dn = ((kK + 3) / 4) * 4;

    /* ---- host containers ---- */
    std::vector<uint8_t> ha, sfa;
    build_activation_contig(ha, sfa, m, kK, align, 0xA0ULL);
    std::vector<uint8_t> hb_up, sfb_up;   /* merged gate|up [groups, 2H, K] */
    build_weight_contig(hb_up, sfb_up, groups, 2 * kH, kK, 0xB0ULL, 0xB1ULL, kH);
    std::vector<uint8_t> hb_dn, sfb_dn;   /* down [groups, K, H] */
    build_weight_contig(hb_dn, sfb_dn, groups, kK, kH, 0xB2ULL, 0xB2ULL, kK);

    const std::vector<uint32_t> psfa = dg_expert::pack_sf(sfa, m, sf_k_a, 1);
    std::vector<uint32_t> psfb_up;
    std::vector<uint32_t> psfb_dn;
    {
        std::vector<uint8_t> per_group(static_cast<size_t>(2 * kH) * sf_k_bm, 0);
        for (int g = 0; g < groups; ++g) {
            std::memcpy(per_group.data(),
                        sfb_up.data() + static_cast<size_t>(g) * 2 * kH * sf_k_bm,
                        per_group.size());
            const std::vector<uint32_t> words = dg_expert::pack_sf(per_group, 2 * kH, sf_k_bm, 1);
            psfb_up.insert(psfb_up.end(), words.begin(), words.end());
        }
    }
    {
        std::vector<uint8_t> per_group(static_cast<size_t>(kK) * sf_k_bd, 0);
        for (int g = 0; g < groups; ++g) {
            std::memcpy(per_group.data(),
                        sfb_dn.data() + static_cast<size_t>(g) * kK * sf_k_bd,
                        per_group.size());
            const std::vector<uint32_t> words = dg_expert::pack_sf(per_group, kK, sf_k_bd, 1);
            psfb_dn.insert(psfb_dn.end(), words.begin(), words.end());
        }
    }

    /* ---- host fp32 reference of the whole chain, every row ----
     * Pass 1: dequantise one group's merged gate|up B (dec = the container, truth
     * = the unquantised source), run that group's rows in double, keep the bf16
     * gate|up result the device also writes, plus the truth mid row. Pass 2:
     * quantise every row with the fused twin in the contiguous scope, then the
     * down GEMM for the group. Per-group B slices keep peak host memory at two
     * expert slices instead of 2 * groups. */
    std::vector<uint16_t> d1_ref(static_cast<size_t>(m) * 2 * kH, 0);
    std::vector<float> mid_truth(static_cast<size_t>(m) * kH, 0.0f);
    for (int g = 0; g < groups; ++g) {
        std::vector<float> b_dec(static_cast<size_t>(2 * kH) * kK, 0.0f);
        std::vector<float> b_truth(static_cast<size_t>(2 * kH) * kK, 0.0f);
        for (int j = 0; j < 2 * kH; ++j) {
            const uint64_t seed = j < kH ? 0xB0ULL : 0xB1ULL;
            const int jj = j < kH ? j : j - kH;
            for (int q = 0; q < sf_k_bm; ++q) {
                const uint8_t* src = hb_up.data() +
                                     (static_cast<size_t>(g) * 2 * kH + j) * (kK / 2) +
                                     q * (dg_expert::kGranK / 2);
                const uint8_t s = sfb_up[(static_cast<size_t>(g) * 2 * kH + j) * sf_k_bm + q];
                for (int t = 0; t < dg_expert::kGranK / 2; ++t) {
                    float pair[2];
                    dg_expert::dequantize_mxfp4_pair(src[t], s, pair);
                    b_dec[static_cast<size_t>(j) * kK + q * dg_expert::kGranK + t * 2] = pair[0];
                    b_dec[static_cast<size_t>(j) * kK + q * dg_expert::kGranK + t * 2 + 1] = pair[1];
                }
                for (int t = 0; t < dg_expert::kGranK; ++t) {
                    const uint64_t col = static_cast<uint64_t>(q) * dg_expert::kGranK + t;
                    b_truth[static_cast<size_t>(j) * kK + col] =
                        dg_expert::value_at(seed, static_cast<uint64_t>(g),
                                            static_cast<uint64_t>(jj), col);
                }
            }
        }
        parallel_rows(align, [&](int i) {
            const int r = g * align + i;
            std::vector<float> a_dec(static_cast<size_t>(kK), 0.0f);
            std::vector<float> a_truth(static_cast<size_t>(kK), 0.0f);
            for (int q = 0; q < sf_k_a; ++q) {
                const uint8_t s = sfa[static_cast<size_t>(r) * sf_k_a + q];
                for (int t = 0; t < 128; ++t) {
                    const uint64_t col = static_cast<uint64_t>(q) * 128 + t;
                    const size_t idx = static_cast<size_t>(r) * kK + col;
                    a_dec[col] =
                        dg_expert::e4m3_bits_to_f32(ha[idx]) * dg_expert::ue8m0_exp_to_f32(s);
                    a_truth[col] = dg_expert::value_at(0xA0ULL, static_cast<uint64_t>(g),
                                                       static_cast<uint64_t>(i), col);
                }
            }
            std::vector<double> acc_truth(static_cast<size_t>(2 * kH), 0.0);
            for (int j = 0; j < 2 * kH; ++j) {
                double acc_dec = 0.0;
                double acc_t = 0.0;
                const float* bd = b_dec.data() + static_cast<size_t>(j) * kK;
                const float* bt = b_truth.data() + static_cast<size_t>(j) * kK;
                for (int t = 0; t < kK; ++t) {
                    acc_dec += static_cast<double>(a_dec[t]) * static_cast<double>(bd[t]);
                    acc_t += static_cast<double>(a_truth[t]) * static_cast<double>(bt[t]);
                }
                d1_ref[static_cast<size_t>(r) * 2 * kH + j] =
                    f32_to_bf16_bits(static_cast<float>(acc_dec));
                acc_truth[static_cast<size_t>(j)] = acc_t;
            }
            for (int hh = 0; hh < kH; ++hh)
                mid_truth[static_cast<size_t>(r) * kH + hh] = dg_expert_moe::fused_glu_truth(
                    static_cast<float>(acc_truth[static_cast<size_t>(hh)]),
                    static_cast<float>(acc_truth[static_cast<size_t>(kH + hh)]), kActOp);
        });
    }

    /* Fused twin in the contiguous scope (groups = 1, t = m): same recipe the
     * device kernel runs, so y_q/y_s define the container the down GEMM sees. */
    std::vector<uint8_t> y_q_ref;
    std::vector<uint32_t> y_s_ref;
    const std::vector<int32_t> contig_counts(1, m);
    if (!fused_twin(d1_ref, contig_counts, 1, m, kH, kActOp, y_q_ref, y_s_ref))
        return false;
    std::vector<float> mid_dec(static_cast<size_t>(m) * kH, 0.0f);
    for (int r = 0; r < m; ++r)
        for (int q = 0; q < kH / 128; ++q) {
            const uint8_t s = static_cast<uint8_t>(
                (y_s_ref[static_cast<size_t>(q >> 2) * m + static_cast<size_t>(r)] >>
                 ((q & 3) * 8)) & 0xFFu);
            for (int t = 0; t < 128; ++t) {
                const size_t idx = static_cast<size_t>(r) * kH + q * 128 + t;
                mid_dec[idx] = dg_expert::e4m3_bits_to_f32(y_q_ref[idx]) *
                               dg_expert_moe::e8m0_byte_to_f32(s);
            }
        }

    /* Pass 2: down GEMM reference per group, bf16-rounded like the device D. */
    std::vector<float> ref_c;
    std::vector<float> ref_t;
    ref_c.reserve(static_cast<size_t>(m) * kK);
    ref_t.reserve(static_cast<size_t>(m) * kK);
    for (int g = 0; g < groups; ++g) {
        std::vector<float> b_dec(static_cast<size_t>(kK) * kH, 0.0f);
        std::vector<float> b_truth(static_cast<size_t>(kK) * kH, 0.0f);
        for (int j = 0; j < kK; ++j) {
            for (int q = 0; q < sf_k_bd; ++q) {
                const uint8_t* src = hb_dn.data() + (static_cast<size_t>(g) * kK + j) * (kH / 2) +
                                     q * (dg_expert::kGranK / 2);
                const uint8_t s = sfb_dn[(static_cast<size_t>(g) * kK + j) * sf_k_bd + q];
                for (int t = 0; t < dg_expert::kGranK / 2; ++t) {
                    float pair[2];
                    dg_expert::dequantize_mxfp4_pair(src[t], s, pair);
                    b_dec[static_cast<size_t>(j) * kH + q * dg_expert::kGranK + t * 2] = pair[0];
                    b_dec[static_cast<size_t>(j) * kH + q * dg_expert::kGranK + t * 2 + 1] = pair[1];
                }
                for (int t = 0; t < dg_expert::kGranK; ++t) {
                    const uint64_t col = static_cast<uint64_t>(q) * dg_expert::kGranK + t;
                    b_truth[static_cast<size_t>(j) * kH + col] =
                        dg_expert::value_at(0xB2ULL, static_cast<uint64_t>(g),
                                            static_cast<uint64_t>(j), col);
                }
            }
        }
        std::vector<std::vector<float>> row_c(static_cast<size_t>(align));
        std::vector<std::vector<float>> row_t(static_cast<size_t>(align));
        parallel_rows(align, [&](int i) {
            const int r = g * align + i;
            row_c[static_cast<size_t>(i)].assign(static_cast<size_t>(kK), 0.0f);
            row_t[static_cast<size_t>(i)].assign(static_cast<size_t>(kK), 0.0f);
            const float* md = mid_dec.data() + static_cast<size_t>(r) * kH;
            const float* mt = mid_truth.data() + static_cast<size_t>(r) * kH;
            for (int j = 0; j < kK; ++j) {
                double acc_c = 0.0;
                double acc_t = 0.0;
                const float* bd = b_dec.data() + static_cast<size_t>(j) * kH;
                const float* bt = b_truth.data() + static_cast<size_t>(j) * kH;
                for (int t = 0; t < kH; ++t) {
                    acc_c += static_cast<double>(md[t]) * static_cast<double>(bd[t]);
                    acc_t += static_cast<double>(mt[t]) * static_cast<double>(bt[t]);
                }
                row_c[static_cast<size_t>(i)][static_cast<size_t>(j)] = static_cast<float>(acc_c);
                row_t[static_cast<size_t>(i)][static_cast<size_t>(j)] = static_cast<float>(acc_t);
            }
        });
        for (int i = 0; i < align; ++i) {
            for (int j = 0; j < kK; ++j) {
                ref_c.push_back(bf16_bits_to_f32(f32_to_bf16_bits(
                    row_c[static_cast<size_t>(i)][static_cast<size_t>(j)])));
                ref_t.push_back(bf16_bits_to_f32(f32_to_bf16_bits(
                    row_t[static_cast<size_t>(i)][static_cast<size_t>(j)])));
            }
        }
    }

    /* ---- device buffers ---- */
    const size_t a_bytes = ha.size();
    const size_t bm_bytes = hb_up.size();
    const size_t bd_bytes = hb_dn.size();
    const size_t d1_bytes = static_cast<size_t>(m) * 2 * kH * 2;
    const size_t q_bytes = static_cast<size_t>(m) * kH;
    const size_t s_bytes = static_cast<size_t>(m) * packed_q * 4;
    const size_t d2_bytes = static_cast<size_t>(m) * kK * 2;

    void *ab = nullptr, *bm_base = nullptr, *bd_base = nullptr, *d1_base = nullptr;
    void *qb = nullptr, *sb = nullptr, *d2_base = nullptr;
    void* da = device_alloc_guarded(a_bytes, &ab);
    void* dbm = device_alloc_guarded(bm_bytes, &bm_base);
    void* dbd = device_alloc_guarded(bd_bytes, &bd_base);
    void* dd1 = device_alloc_guarded(d1_bytes, &d1_base);
    void* dq = device_alloc_guarded(q_bytes, &qb);
    void* ds = device_alloc_guarded(s_bytes, &sb);
    void* dd2 = device_alloc_guarded(d2_bytes, &d2_base);
    if (da == nullptr || dbm == nullptr || dbd == nullptr || dd1 == nullptr || dq == nullptr ||
        ds == nullptr || dd2 == nullptr) {
        if (verbose)
            std::printf("{\"case\":\"%s\",\"stage\":\"alloc\",\"cuda\":\"%s\"}\n", local.name,
                        cudaGetErrorString(cudaGetLastError()));
        if (ab) cudaFree(ab);
        if (bm_base) cudaFree(bm_base);
        if (bd_base) cudaFree(bd_base);
        if (d1_base) cudaFree(d1_base);
        if (qb) cudaFree(qb);
        if (sb) cudaFree(sb);
        if (d2_base) cudaFree(d2_base);
        return false;
    }
    void* dsfa = nullptr;
    void* dsfb_up = nullptr;
    void* dsfb_dn = nullptr;
    void* dmidx = nullptr;
    void* dcount = nullptr;
    cudaMalloc(&dsfa, psfa.size() * 4);
    cudaMalloc(&dsfb_up, psfb_up.size() * 4);
    cudaMalloc(&dsfb_dn, psfb_dn.size() * 4);
    cudaMalloc(&dmidx, static_cast<size_t>(m) * 4);
    cudaMalloc(&dcount, sizeof(int32_t));
    std::vector<int32_t> m_indices(static_cast<size_t>(m), 0);
    for (int r = 0; r < m; ++r)
        m_indices[static_cast<size_t>(r)] = r / align;
    cudaMemcpy(da, ha.data(), a_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dbm, hb_up.data(), bm_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dbd, hb_dn.data(), bd_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dsfa, psfa.data(), psfa.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dsfb_up, psfb_up.data(), psfb_up.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dsfb_dn, psfb_dn.data(), psfb_dn.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dmidx, m_indices.data(), static_cast<size_t>(m) * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dcount, &m, sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemset(dd1, 0, d1_bytes);
    cudaMemset(dd2, 0, d2_bytes);
    cudaMemset(dq, 0, q_bytes);
    cudaMemset(ds, 0, s_bytes);

    /* ---- tensor descriptors (identical field-for-field to the contiguous case
     * the W-D device selftest already passes: E4M3 A with gran_k_a = 128 against
     * MXFP4 B with gran_k_b = 32) ---- */
    const dg_tensor ta{da, {m, kK, 1}, {kK, 1, 1}, 2, DG_DTYPE_F8_E4M3};
    const dg_tensor tsfa{dsfa, {m, packed_a, 1}, {1, m, 1}, 2, DG_DTYPE_INT32};
    const dg_tensor tb_up{dbm, {groups, 2 * kH, kK},
                          {static_cast<int64_t>(2 * kH) * (kK / 2), kK / 2, 1}, 3, DG_DTYPE_FP4};
    const dg_tensor tsfb_up{dsfb_up, {groups, 2 * kH, packed_bm},
                            {static_cast<int64_t>(tma_n_up) * packed_bm, 1, tma_n_up}, 3,
                            DG_DTYPE_INT32};
    const dg_tensor td1{dd1, {m, 2 * kH, 1}, {2 * kH, 1, 1}, 2, DG_DTYPE_BF16};
    const dg_tensor tmidx{dmidx, {m, 1, 1}, {1, 1, 1}, 1, DG_DTYPE_INT32};
    const dg_tensor tq{dq, {m, kH, 1}, {kH, 1, 1}, 2, DG_DTYPE_F8_E4M3};
    const dg_tensor tsq{ds, {m, packed_q, 1}, {1, m, 1}, 2, DG_DTYPE_INT32};
    const dg_tensor tb_dn{dbd, {groups, kK, kH},
                          {static_cast<int64_t>(kK) * (kH / 2), kH / 2, 1}, 3, DG_DTYPE_FP4};
    const dg_tensor tsfb_dn{dsfb_dn, {groups, kK, packed_bd},
                            {static_cast<int64_t>(tma_n_dn) * packed_bd, 1, tma_n_dn}, 3,
                            DG_DTYPE_INT32};
    const dg_tensor td2{dd2, {m, kK, 1}, {kK, 1, 1}, 2, DG_DTYPE_BF16};

    /* ---- launches: contiguous gate|up -> fused quant -> contiguous down ---- */
    int last_rc = DG_OK;
    const auto launch = [&]() -> int {
        last_rc = dg_gemm_contiguous_1d1d(&ta, &tsfa, &tb_up, &tsfb_up, &td1, &tmidx, groups, m,
                                          2 * kH, kK, 128, 32, nullptr);
        if (last_rc != DG_OK)
            return last_rc;
        last_rc = dg_expert_fused_silu_mul_quant(dd1, dcount, dq, ds, 1, m, kH, kActOp, nullptr);
        if (last_rc != DG_OK)
            return last_rc;
        last_rc = dg_gemm_contiguous_1d1d(&tq, &tsq, &tb_dn, &tsfb_dn, &td2, &tmidx, groups, m,
                                          kK, kH, 128, 32, nullptr);
        return last_rc;
    };

    cudaEvent_t e0 = nullptr;
    cudaEvent_t e1 = nullptr;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    float ms = 0.0f;
    cudaEventRecord(e0);
    cudaDeviceSynchronize();
    local.rc_ok = (launch() == DG_OK);
    cudaEventRecord(e1);
    cudaDeviceSynchronize();
    cudaEventElapsedTime(&ms, e0, e1);
    local.cold_ms = ms;
    if (!local.rc_ok) {
        if (verbose)
            std::printf("{\"case\":\"%s\",\"stage\":\"launch\",\"rc\":%d,\"error\":\"%s\","
                        "\"m\":%d,\"groups\":%d,\"align\":%d}\n",
                        local.name, last_rc, dg_last_error(), m, groups, align);
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        cudaFree(ab); cudaFree(bm_base); cudaFree(bd_base); cudaFree(d1_base);
        cudaFree(qb); cudaFree(sb); cudaFree(d2_base);
        cudaFree(dsfa); cudaFree(dsfb_up); cudaFree(dsfb_dn); cudaFree(dmidx); cudaFree(dcount);
        return false;
    }
    std::vector<double> times;
    times.reserve(static_cast<size_t>(kContigWarmCalls));
    double warm_min = 0.0;
    for (int it = 0; it < kContigWarmCalls; ++it) {
        cudaEventRecord(e0);
        const int rc2 = launch();
        cudaEventRecord(e1);
        cudaDeviceSynchronize();
        cudaEventElapsedTime(&ms, e0, e1);
        if (rc2 != DG_OK) {
            local.rc_ok = false;
            break;
        }
        times.push_back(ms);
    }
    if (!times.empty()) {
        std::sort(times.begin(), times.end());
        local.warm_ms = times[times.size() / 2];
        warm_min = times.front();
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    local.guard_ok = guard_intact(d1_base, d1_bytes) && guard_intact(d2_base, d2_bytes) &&
                     guard_intact(qb, q_bytes) && guard_intact(sb, s_bytes);

    std::vector<uint16_t> d1_out(static_cast<size_t>(m) * 2 * kH, 0);
    std::vector<uint16_t> d2_out(static_cast<size_t>(m) * kK, 0);
    cudaMemcpy(d1_out.data(), dd1, d1_bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(d2_out.data(), dd2, d2_bytes, cudaMemcpyDeviceToHost);
    for (size_t i = 0; i < d1_out.size(); ++i) {
        const float v = bf16_bits_to_f32(d1_out[i]);
        if (std::isnan(v) || std::isinf(v))
            ++local.nan_count;
    }
    for (size_t i = 0; i < d2_out.size(); ++i) {
        const float v = bf16_bits_to_f32(d2_out[i]);
        if (std::isnan(v) || std::isinf(v))
            ++local.nan_count;
    }

    std::vector<float> got;
    got.reserve(static_cast<size_t>(m) * kK);
    for (size_t i = 0; i < d2_out.size(); ++i)
        got.push_back(bf16_bits_to_f32(d2_out[i]));
    local.cap = dg_expert::compare(got, ref_c);
    local.truth = dg_expert::compare(got, ref_t);
    local.container = dg_expert::compare(ref_c, ref_t);
    local.quality_ratio =
        local.container.rel_rms > 0.0 ? local.truth.rel_rms / local.container.rel_rms : 0.0;

    /* ---- projections and verdict ---- */
    const double flops_full = 2.0 * m * (2.0 * kH * kK + static_cast<double>(kK) * kH);
    const int useful_rows = m < kWorkloadPairs ? m : kWorkloadPairs;
    const double flops_useful =
        2.0 * useful_rows * (2.0 * kH * kK + static_cast<double>(kK) * kH);
    local.padded_tflops = local.warm_ms > 0.0 ? flops_full / (local.warm_ms * 1e9) : 0.0;
    local.useful_tflops = local.warm_ms > 0.0 ? flops_useful / (local.warm_ms * 1e9) : 0.0;
    /* Gather (pair <- token, m*K fp8 read + write) and scatter (m*K bf16 read +
     * write) are projected from bytes, never timed -- see the case comment. */
    const double gs_bytes = 6.0 * m * kK;
    const double gs_ms = gs_bytes / kCopyBandwidthBytesPerS * 1e3;
    const double expert_ms = local.warm_ms * kLayerCount;
    const double expert_ms_gs = (local.warm_ms + gs_ms) * kLayerCount;

    local.ok = local.rc_ok && local.guard_ok && local.nan_count == 0 &&
               local.cap.linf_rel <= 1.5e-2 && local.quality_ratio > 0.0 &&
               local.quality_ratio <= 1.5;
    if (verbose)
        std::printf("{\"case\":\"%s\",\"mode\":\"contiguous_m_grouped\",\"e\":%d,\"t\":%d,"
                    "\"h\":%d,\"k\":%d,\"n_gate_up\":%d,\"n_down\":%d,\"m\":%d,\"groups\":%d,"
                    "\"align\":%d,\"valid_rows\":%d,\"per_rank_experts\":%d,"
                    "\"per_rank_aligned_m\":%d,\"workload_pairs\":%d,\"rows_vs_pairs\":%.3f,"
                    "\"gran_a\":128,\"gran_b\":32,\"mid_sf_scope\":\"m\","
                    "\"cold_ms\":%.4f,\"warm_ms\":%.4f,\"warm_min_ms\":%.4f,\"warm_n\":%d,"
                    "\"padded_tflops\":%.2f,\"useful_tflops\":%.2f,"
                    "\"cap_linf_rel\":%.6g,\"cap_p95_rel\":%.6g,"
                    "\"truth_rel_rms\":%.6g,\"container_rel_rms\":%.6g,\"quality_ratio\":%.4f,"
                    "\"gather_scatter_ms_est\":%.6f,\"gather_scatter_in_warm_ms\":0,"
                    "\"layers\":%d,\"expert_ms_per_step\":%.4f,"
                    "\"expert_ms_per_step_with_gs\":%.4f,"
                    "\"nan\":%ld,\"guard_ok\":%d,\"rc_ok\":%d,\"ok\":%d}\n",
                    local.name, groups, align, kH, kK, 2 * kH, kK, m, groups, align, m, kE,
                    kE * align, kWorkloadPairs,
                    static_cast<double>(m) / static_cast<double>(kWorkloadPairs), local.cold_ms,
                    local.warm_ms, warm_min, static_cast<int>(times.size()), local.padded_tflops,
                    local.useful_tflops, local.cap.linf_rel, local.cap.p95_rel,
                    local.truth.rel_rms, local.container.rel_rms, local.quality_ratio, gs_ms,
                    kLayerCount, expert_ms, expert_ms_gs, local.nan_count,
                    local.guard_ok ? 1 : 0, local.rc_ok ? 1 : 0, local.ok ? 1 : 0);

    cudaFree(ab); cudaFree(bm_base); cudaFree(bd_base); cudaFree(d1_base);
    cudaFree(qb); cudaFree(sb); cudaFree(d2_base);
    cudaFree(dsfa); cudaFree(dsfb_up); cudaFree(dsfb_dn); cudaFree(dmidx); cudaFree(dcount);
    return local.ok;
}

}  // namespace

/* Stage-2 W2a (G2 gate): DS_EXPERT_T is the masked tile capacity the gate
 * sweeps. Same value contract as the engine's real::dsv4::expert_t_parse:
 * unset/empty/"0" -> 128 keeps the historical 128-row chain; {16,32,64,128}
 * arm that capacity; anything else is refused loudly. Returns -1 after
 * printing the refusal, so the caller exits without touching the device. */
static int read_expert_t() {
    const char* raw = std::getenv("DS_EXPERT_T");
    std::string value = raw == nullptr ? std::string() : std::string(raw);
    const auto not_space = [](unsigned char c) { return std::isspace(c) == 0; };
    value.erase(value.begin(), std::find_if(value.begin(), value.end(), not_space));
    value.erase(std::find_if(value.rbegin(), value.rend(), not_space).base(), value.end());
    if (value.empty() || value == "0")
        return 128;
    if (value == "16")
        return 16;
    if (value == "32")
        return 32;
    if (value == "64")
        return 64;
    if (value == "128")
        return 128;
    std::printf("{\"gate\":\"expert-moe\",\"enabled\":1,\"verdict\":\"FAIL\","
                "\"stage\":\"expert_t\",\"error\":\"DS_EXPERT_T=%s is not in "
                "{0,16,32,64,128}\"}\n",
                value.c_str());
    return -1;
}

/* Third-round R3-D3: DS_EXPERT_CONTIG_M arms the contiguous grouped-chain case
 * with one or more total row counts, comma separated (for example "128,384").
 * Unset/empty leaves the case off, so the default gate runs exactly the three
 * masked cases it ran before. Every item must parse as a positive row count in
 * [128, 16384]; membership in the armed alignment is checked by the caller,
 * which knows dg_mk_alignment(). Returns false after printing the refusal. */
static bool read_contig_m(std::vector<int>& out) {
    out.clear();
    const char* raw = std::getenv("DS_EXPERT_CONTIG_M");
    std::string value = raw == nullptr ? std::string() : std::string(raw);
    const auto not_space = [](unsigned char c) { return std::isspace(c) == 0; };
    value.erase(value.begin(), std::find_if(value.begin(), value.end(), not_space));
    value.erase(std::find_if(value.rbegin(), value.rend(), not_space).base(), value.end());
    if (value.empty())
        return true;
    size_t pos = 0;
    while (pos <= value.size()) {
        const size_t comma = value.find(',', pos);
        std::string item = comma == std::string::npos ? value.substr(pos) : value.substr(pos, comma - pos);
        item.erase(item.begin(), std::find_if(item.begin(), item.end(), not_space));
        item.erase(std::find_if(item.rbegin(), item.rend(), not_space).base(), item.end());
        if (!item.empty()) {
            char* end = nullptr;
            const long parsed = std::strtol(item.c_str(), &end, 10);
            if (end == nullptr || *end != 0 || parsed < 128 || parsed > 16384) {
                std::printf("{\"gate\":\"expert-moe\",\"enabled\":1,\"verdict\":\"FAIL\","
                            "\"stage\":\"contiguous_m\",\"error\":\"DS_EXPERT_CONTIG_M=%s has "
                            "an item outside [128, 16384]\"}\n",
                            item.c_str());
                return false;
            }
            out.push_back(static_cast<int>(parsed));
        }
        if (comma == std::string::npos)
            break;
        pos = comma + 1;
    }
    if (out.empty()) {
        std::printf("{\"gate\":\"expert-moe\",\"enabled\":1,\"verdict\":\"FAIL\","
                    "\"stage\":\"contiguous_m\",\"error\":\"DS_EXPERT_CONTIG_M has no row "
                    "count\"}\n");
        return false;
    }
    return true;
}

extern "C" int dg_expert_moe_gate(const char* package_root, int32_t verbose) {
    const char* sw = std::getenv("DS_EXPERT_DG");
    if (sw == nullptr || std::strcmp(sw, "1") != 0) {
        if (verbose)
            std::printf("{\"gate\":\"expert-moe\",\"enabled\":0,\"verdict\":\"SKIP\","
                        "\"reason\":\"DS_EXPERT_DG unset or != 1\"}\n");
        return DG_ERR_EXPERT_DG_DISABLED;
    }
    const int tile = read_expert_t();
    if (tile < 0)
        return DG_ERR_ARG;
    if (cudaFree(nullptr) != cudaSuccess) {
        std::printf("{\"gate\":\"expert-moe\",\"verdict\":\"SKIP\",\"reason\":\"no cuda device\"}\n");
        return DG_ERR_RUNTIME;
    }
    if (dg_expert_moe_plan_check(0) != DG_OK) {
        std::printf("{\"gate\":\"expert-moe\",\"verdict\":\"FAIL\",\"stage\":\"plan-check\"}\n");
        return DG_ERR_RUNTIME;
    }
    if (package_root != nullptr && *package_root != 0) {
        const int irc = dg_init(package_root);
        if (irc != DG_OK) {
            std::printf("{\"gate\":\"expert-moe\",\"verdict\":\"FAIL\",\"stage\":\"init\","
                        "\"error\":\"%s\"}\n", dg_last_error());
            return DG_ERR_RUNTIME;
        }
    }
    /* Stage-2 W2a: move the masked launcher BLOCK_M to the G2 arm, then prove
     * with the planner probe that the launcher will actually use it. */
    if (tile != 128) {
        const int arc = dg_set_mk_alignment(tile);
        if (arc != DG_OK) {
            std::printf("{\"gate\":\"expert-moe\",\"enabled\":1,\"verdict\":\"FAIL\","
                        "\"stage\":\"set_mk_alignment\",\"error\":\"%s\"}\n",
                        dg_expert_moe_planner_error());
            return DG_ERR_RUNTIME;
        }
    }
    const int align = dg_mk_alignment();
    if (align != tile) {
        std::printf("{\"gate\":\"expert-moe\",\"enabled\":1,\"verdict\":\"FAIL\","
                    "\"stage\":\"mk_alignment\",\"t\":%d,\"mk_alignment\":%d}\n",
                    tile, align);
        return DG_ERR_RUNTIME;
    }
    {
        const int block_m_up = dg_expert_moe_block_m(kE, tile, kH, kK);
        const int block_m_down = block_m_up > 0 ? dg_expert_moe_block_m(kE, tile, kK, kH) : -1;
        if (block_m_up <= 0 || block_m_down <= 0) {
            std::printf("{\"gate\":\"expert-moe\",\"enabled\":1,\"verdict\":\"FAIL\","
                        "\"stage\":\"block_m\",\"t\":%d,\"error\":\"%s\"}\n",
                        tile, dg_expert_moe_planner_error());
            return DG_ERR_RUNTIME;
        }
        if (verbose)
            std::printf("{\"gate\":\"expert-moe\",\"stage\":\"g2_block_m\","
                        "\"shape\":{\"e\":%d,\"t\":%d,\"h\":%d,\"k\":%d},"
                        "\"block_m_gate_up\":%d,\"block_m_down\":%d,"
                        "\"expected_m\":%d,\"mk_alignment\":%d}\n",
                        kE, tile, kH, kK, block_m_up, block_m_down, tile, align);
        if (block_m_up != tile || block_m_down != tile) {
            std::printf("{\"gate\":\"expert-moe\",\"enabled\":1,\"verdict\":\"FAIL\","
                        "\"stage\":\"block_m_mismatch\",\"t\":%d,"
                        "\"block_m_gate_up\":%d,\"block_m_down\":%d}\n",
                        tile, block_m_up, block_m_down);
            return DG_ERR_RUNTIME;
        }
    }
    /* Discipline: a JIT/compile call site must print
     * the include/library paths it is actually using before the first compile. */
    {
        const char* show = std::getenv("DG_JIT_INFO");
        if (verbose && (show == nullptr || std::strcmp(show, "0") != 0)) {
            const char* info = dg_jit_info_json();
            std::printf("{\"gate\":\"expert-moe\",\"package_root_arg\":\"%s\","
                        "\"mk_alignment\":%d}\n",
                        package_root == nullptr ? "" : package_root, dg_mk_alignment());
            std::printf("%s\n",
                        info == nullptr ? "{\"jit_info\":0,\"reason\":\"jit not constructed\"}" : info);
        }
    }

    /* Third-round R3-D3: the contiguous grouped chain, one arm per row count in
     * DS_EXPERT_CONTIG_M. Unset keeps the case off, so the default gate is the
     * same three masked cases with the same bars. Parsed and validated before
     * any device case runs, so a bad arm costs nothing. */
    int total = 3;
    std::vector<int> contig_m;
    if (!read_contig_m(contig_m))
        return DG_ERR_ARG;
    if (contig_m.empty()) {
        if (verbose)
            std::printf("{\"case\":\"contiguous_chain\",\"enabled\":0,"
                        "\"reason\":\"DS_EXPERT_CONTIG_M unset or empty\"}\n");
    }
    for (int m : contig_m) {
        if (m % align != 0) {
            std::printf("{\"gate\":\"expert-moe\",\"enabled\":1,\"verdict\":\"FAIL\","
                        "\"stage\":\"contiguous_m\",\"m\":%d,\"mk_alignment\":%d,"
                        "\"error\":\"DS_EXPERT_CONTIG_M must be a multiple of the armed "
                        "mk alignment\"}\n",
                        m, align);
            return DG_ERR_ARG;
        }
        ++total;
    }

    int passed = 0;
    Case unit;
    if (run_fused_unit(unit, tile, verbose))
        ++passed;
    /* Long-lane form: one token per local expert (R=1 decode). */
    {
        std::vector<int32_t> counts(static_cast<size_t>(kE), 1);
        if (run_chain("chain_long_masked", tile, counts, verbose))
            ++passed;
    }
    /* Short-lane form: non-uniform per-rank token x expert counts including
     * empty experts (the masked grouping must skip them). */
    {
        std::vector<int32_t> counts(static_cast<size_t>(kE), 0);
        const int cycle[8] = {2, 0, 1, 3, 0, 2, 1, 0};
        for (int g = 0; g < kE; ++g)
            counts[static_cast<size_t>(g)] = cycle[g & 7];
        if (run_chain("chain_short_masked", tile, counts, verbose))
            ++passed;
    }
    for (int m : contig_m) {
        if (run_contiguous_chain(m, align, verbose))
            ++passed;
    }
    const bool ok = passed == total;
    std::printf("{\"gate\":\"expert-moe\",\"enabled\":1,\"plan\":{\"e\":%d,\"t\":%d,\"h\":%d,"
                "\"k\":%d},\"switch\":\"DS_EXPERT_DG\",\"cases\":%d,\"passed\":%d,"
                "\"verdict\":\"%s\"}\n",
                kE, tile, kH, kK, total, passed, ok ? "PASS" : "FAIL");
    return ok ? DG_OK : DG_ERR_RUNTIME;
}
