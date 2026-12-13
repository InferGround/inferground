// SPDX-License-Identifier: Apache-2.0
// Faster in-place weight layout switches between the Pro decode and full-prefill layouts.
// Same permutations as the bridge's ds_mm_convert_routed_l1 (routed gate/up, W4A8 <-> W4A4)
// and as cuda/pro_r3_mega_layout.cu (attention WQ_B rows and WoA columns); only the data
// movement differs:
//
// - Routed gate/up weights: one thread per (32-row window, 16-byte column). It loads its
//   column of all 32 rows into registers and stores them permuted, so the permutation stays
//   in place with no shared memory or barrier, and 32 loads per thread are in flight.
// - Routed gate/up scales: one warp per 128-word window, 16-byte loads and stores, two windows
//   per warp in flight.
// - WQ_B rows: the segment permutation is a 128 x 32 transpose, applied in place by following
//   its cycles (no scratch copy). One CTA per cycle, led by the cycle's smallest segment; each
//   thread follows the cycle for its own 16-byte positions.
// - WoA columns: four rows per CTA, so every thread has four loads in flight.
#include "pro_r1/native-megamoe-weights-layout.h"
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

using namespace ig_mm_weight;

constexpr int kWindowRows = 32;
constexpr int kRowVectors = gate_cols_fp4 / 16;  // 224
constexpr int kScaleWindow = 128;
constexpr uint64_t kScaleWindows = uint64_t{gate_rows} * gate_pack / kScaleWindow;  // per expert
static_assert(gate_rows % kWindowRows == 0 && gate_rows % kScaleWindow == 0 && gate_cols_fp4 % 16 == 0);

struct WeightMap {
    uint8_t src[kWindowRows];
};
struct ScaleMap {
    uint8_t src[kScaleWindow];
};

// Destination row r of a 32-row window in `to` mode takes source row src[r] of the other mode
// (the bridge's l1_maps).
__host__ __device__ constexpr WeightMap weight_map(int to) {
    WeightMap map{};
    const int from = to == w4a4 ? w4a8 : w4a4;
    for (int r = 0; r < kWindowRows; ++r) {
        const int canonical = gate_up_source(r, intermediate, to);
        for (int p = 0; p < kWindowRows; ++p)
            if (gate_up_source(p, intermediate, from) == canonical) map.src[r] = static_cast<uint8_t>(p);
    }
    return map;
}

__host__ __device__ constexpr ScaleMap scale_map(int to) {
    ScaleMap map{};
    const int from = to == w4a4 ? w4a8 : w4a4;
    for (int j = 0; j < kScaleWindow; ++j) {
        const int canonical = gate_up_source(utccp_source(j), intermediate, to);
        for (int q = 0; q < kScaleWindow; ++q)
            if (gate_up_source(utccp_source(q), intermediate, from) == canonical) map.src[j] = static_cast<uint8_t>(q);
    }
    return map;
}

constexpr bool is_permutation(const uint8_t* src, int n) {
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j)
            if (src[i] == src[j]) return false;
    return true;
}
static_assert(is_permutation(weight_map(w4a4).src, kWindowRows) && is_permutation(weight_map(w4a8).src, kWindowRows));
static_assert(is_permutation(scale_map(w4a4).src, kScaleWindow) && is_permutation(scale_map(w4a8).src, kScaleWindow));

__constant__ ScaleMap c_scale_map[2] = {scale_map(w4a8), scale_map(w4a4)};

template <int To>
__global__ void __launch_bounds__(kRowVectors, 2) l1_weights_kernel(uint4* __restrict__ gate) {
    constexpr WeightMap map = weight_map(To);
    uint4* column = gate + static_cast<uint64_t>(blockIdx.x) * kWindowRows * kRowVectors + threadIdx.x;
    uint4 rows[kWindowRows];
#pragma unroll
    for (int r = 0; r < kWindowRows; ++r) rows[r] = column[r * kRowVectors];
#pragma unroll
    for (int r = 0; r < kWindowRows; ++r) column[r * kRowVectors] = rows[map.src[r]];
}

constexpr int kScaleWarps = 8;
constexpr int kScaleWindowsPerWarp = 2;

__global__ void __launch_bounds__(32 * kScaleWarps) l1_scales_kernel(uint32_t* __restrict__ words, int to,
                                                                     uint64_t windows) {
    __shared__ uint32_t stage[kScaleWarps][kScaleWindowsPerWarp][kScaleWindow];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const uint64_t first = (static_cast<uint64_t>(blockIdx.x) * kScaleWarps + warp) * kScaleWindowsPerWarp;
    uint4 value[kScaleWindowsPerWarp];
#pragma unroll
    for (int w = 0; w < kScaleWindowsPerWarp; ++w)
        if (first + w < windows)
            value[w] = reinterpret_cast<const uint4*>(words + (first + w) * kScaleWindow)[lane];
#pragma unroll
    for (int w = 0; w < kScaleWindowsPerWarp; ++w)
        reinterpret_cast<uint4*>(stage[warp][w])[lane] = value[w];
    __syncwarp();
    const uint8_t* src = c_scale_map[to].src + 4 * lane;
#pragma unroll
    for (int w = 0; w < kScaleWindowsPerWarp; ++w) {
        if (first + w >= windows) continue;
        const uint32_t* window = stage[warp][w];
        reinterpret_cast<uint4*>(words + (first + w) * kScaleWindow)[lane] =
            make_uint4(window[src[0]], window[src[1]], window[src[2]], window[src[3]]);
    }
}

constexpr uint32_t kHeads = 128;
constexpr uint32_t kSegments = 32;  // 512 / 16
constexpr uint32_t kQSegments = kHeads * kSegments;

// Source segment of destination segment `out` (cuda/pro_r3_mega_layout.cu q_b_rows_kernel).
__device__ __forceinline__ uint32_t q_b_source(uint32_t out, int inverse) {
    if (!inverse) return (out % kHeads) * kSegments + out / kHeads;  // out c*128+h <- in h*32+c
    return (out % kSegments) * kHeads + out / kSegments;            // out h*32+c <- in c*128+h
}

constexpr int kQThreads = 256;
constexpr int kQPerThread = 6;

__global__ void __launch_bounds__(kQThreads) q_b_cycles_kernel(uint4* __restrict__ data, uint32_t segment_vectors,
                                                              uint64_t plane_vectors, int inverse) {
    const uint32_t leader = blockIdx.x;
    // Lead only from the smallest segment of a cycle of length > 1 (cycles are at most 12 long).
    uint32_t s = q_b_source(leader, inverse);
    if (s == leader) return;
    for (; s != leader; s = q_b_source(s, inverse))
        if (s < leader) return;
    uint4* plane = data + static_cast<uint64_t>(blockIdx.y) * plane_vectors;
    for (uint32_t base = threadIdx.x; base < segment_vectors; base += kQThreads * kQPerThread) {
        uint4 held[kQPerThread];
#pragma unroll
        for (int k = 0; k < kQPerThread; ++k) {
            const uint32_t p = base + k * kQThreads;
            if (p < segment_vectors) held[k] = plane[static_cast<uint64_t>(leader) * segment_vectors + p];
        }
        // Pull along the cycle: data[cur] = data[source(cur)], closing with the leader's value.
        uint32_t cur = leader;
        for (;;) {
            const uint32_t src = q_b_source(cur, inverse);
            uint4 next[kQPerThread];
            if (src != leader) {
#pragma unroll
                for (int k = 0; k < kQPerThread; ++k) {
                    const uint32_t p = base + k * kQThreads;
                    if (p < segment_vectors) next[k] = plane[static_cast<uint64_t>(src) * segment_vectors + p];
                }
            }
#pragma unroll
            for (int k = 0; k < kQPerThread; ++k) {
                const uint32_t p = base + k * kQThreads;
                if (p < segment_vectors)
                    plane[static_cast<uint64_t>(cur) * segment_vectors + p] = src == leader ? held[k] : next[k];
            }
            if (src == leader) break;
            cur = src;
        }
    }
}

constexpr int kWoaRowsPerBlock = 4;

__global__ void __launch_bounds__(256) woa_columns_x4_kernel(uint4* __restrict__ weight, uint32_t rows, int inverse) {
    const uint32_t t = threadIdx.x;
    const uint32_t piece = t / 2, half = t % 2;
    const uint32_t out_piece = !inverse ? (piece % 16) * 8 + piece / 16 : (piece % 8) * 16 + piece / 8;
    const uint32_t first = blockIdx.x * kWoaRowsPerBlock;
    uint4 value[kWoaRowsPerBlock];
#pragma unroll
    for (int r = 0; r < kWoaRowsPerBlock; ++r)
        if (first + r < rows) value[r] = weight[static_cast<uint64_t>(first + r) * 256 + t];
    __syncthreads();
#pragma unroll
    for (int r = 0; r < kWoaRowsPerBlock; ++r)
        if (first + r < rows) weight[static_cast<uint64_t>(first + r) * 256 + out_piece * 2 + half] = value[r];
}

bool aligned16(const void* p) { return reinterpret_cast<uintptr_t>(p) % 16 == 0; }

}  // namespace

// Routed gate/up of `experts` consecutive experts (bridge layout: [experts][gate_rows][gate_cols_fp4]
// weights, [experts][gate_pack][gate_rows] u32 scales) to `to_mode` (0 W4A8, 1 W4A4).
extern "C" int ig_pro_l1_layout_switch(void* gate_up, uint64_t gate_up_bytes, void* gate_up_scale,
                                       uint64_t gate_up_scale_bytes, uint32_t experts, int to_mode, void* stream) {
    if (!gate_up || !gate_up_scale || experts == 0 || (to_mode != w4a8 && to_mode != w4a4)
        || gate_up_bytes != gate_w_bytes * experts || gate_up_scale_bytes != gate_sf_bytes * experts
        || !aligned16(gate_up) || !aligned16(gate_up_scale)) {
        return (int)cudaErrorInvalidValue;
    }
    auto s = static_cast<cudaStream_t>(stream);
    const uint32_t windows = experts * (gate_rows / kWindowRows);
    if (to_mode == w4a4) l1_weights_kernel<w4a4><<<windows, kRowVectors, 0, s>>>(static_cast<uint4*>(gate_up));
    else l1_weights_kernel<w4a8><<<windows, kRowVectors, 0, s>>>(static_cast<uint4*>(gate_up));
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) return (int)status;
    const uint64_t scale_windows = kScaleWindows * experts;
    constexpr uint64_t per_block = kScaleWarps * kScaleWindowsPerWarp;
    l1_scales_kernel<<<(unsigned)((scale_windows + per_block - 1) / per_block), 32 * kScaleWarps, 0, s>>>(
        static_cast<uint32_t*>(gate_up_scale), to_mode, scale_windows);
    return (int)cudaGetLastError();
}

// In-place WQ_B row permutation of `planes` planes (same arguments as ig_pro_r3_q_b_rows minus
// the source).
extern "C" int ig_pro_r3_q_b_rows_in_place(void* data, uint32_t row_bytes, uint32_t planes, uint64_t plane_bytes,
                                           int inverse, void* stream) {
    const uint64_t segment_bytes = 16ull * row_bytes;
    if (!data || row_bytes == 0 || planes == 0 || segment_bytes % 16 || plane_bytes < (uint64_t)kQSegments * segment_bytes
        || plane_bytes % 16 || !aligned16(data)) {
        return (int)cudaErrorInvalidValue;
    }
    q_b_cycles_kernel<<<dim3(kQSegments, planes), kQThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<uint4*>(data), (uint32_t)(segment_bytes / 16), plane_bytes / 16, inverse);
    return (int)cudaGetLastError();
}

extern "C" int ig_pro_r3_woa_columns_x4(void* weight, uint32_t rows, int inverse, void* stream) {
    if (!weight || rows == 0 || !aligned16(weight)) return (int)cudaErrorInvalidValue;
    woa_columns_x4_kernel<<<(rows + kWoaRowsPerBlock - 1) / kWoaRowsPerBlock, 256, 0,
                            static_cast<cudaStream_t>(stream)>>>(static_cast<uint4*>(weight), rows, inverse);
    return (int)cudaGetLastError();
}
