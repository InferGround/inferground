// SPDX-License-Identifier: Apache-2.0
// R3 9.25: weight layouts of the FlashMLA fused prefill attention
// (fused_norm_rope_attn_rope_cast_fwd), switched in place.
//
// WQ_B rows: the fused kernel reads each token's Q as [32 segments][128 heads]
// [16 dims] instead of [128 heads][512 dims], so the 65536 output rows of WQ_B
// are permuted in 16-row segments: natural segment h*32+c <-> mega segment
// c*128+h (FlashMLA permute_q_b_proj). Data are [planes][65536 rows][row bytes]
// (weight: 1 plane of 1536 B rows; DeepGEMM MN-major packed scales: 3 planes
// of one u32 per row), copied from a scratch copy of the source.
//
// WoA columns: the fused kernel writes each WoA group's 4096 columns as
// [16 chunks][8 heads][32] instead of [8 heads][512] (FlashMLA permute_wv_proj),
// so every 4096-byte FP8 weight row is permuted in 32-byte pieces in place.
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

constexpr uint32_t kHeads = 128;
constexpr uint32_t kSegments = 32;  // 512 / 16
constexpr uint32_t kQRows = kHeads * kSegments * 16;

__global__ void __launch_bounds__(256) q_b_rows_kernel(const uint4* __restrict__ src, uint4* __restrict__ dst,
                                                       uint32_t segment_vectors, uint64_t plane_vectors,
                                                       int inverse) {
    const uint32_t out_segment = blockIdx.x;
    uint32_t in_segment;
    if (!inverse) {  // natural -> mega: out c*128+h <- in h*32+c
        const uint32_t c = out_segment / kHeads, h = out_segment % kHeads;
        in_segment = h * kSegments + c;
    } else {  // mega -> natural: out h*32+c <- in c*128+h
        const uint32_t h = out_segment / kSegments, c = out_segment % kSegments;
        in_segment = c * kHeads + h;
    }
    const uint64_t plane = (uint64_t)blockIdx.y * plane_vectors;
    const uint4* s = src + plane + (uint64_t)in_segment * segment_vectors;
    uint4* d = dst + plane + (uint64_t)out_segment * segment_vectors;
    for (uint32_t i = threadIdx.x; i < segment_vectors; i += blockDim.x) d[i] = s[i];
}

// One CTA per 4096-byte row, one 16-byte vector per thread.
__global__ void __launch_bounds__(256) woa_columns_kernel(uint4* __restrict__ weight, int inverse) {
    uint4* row = weight + (uint64_t)blockIdx.x * 256;
    const uint32_t t = threadIdx.x;
    const uint4 value = row[t];
    const uint32_t piece = t / 2, half = t % 2;
    uint32_t out_piece;
    if (!inverse) {  // natural head*16+chunk -> mega chunk*8+head
        out_piece = (piece % 16) * 8 + piece / 16;
    } else {  // mega chunk*8+head -> natural head*16+chunk
        out_piece = (piece % 8) * 16 + piece / 8;
    }
    __syncthreads();
    row[out_piece * 2 + half] = value;
}

}  // namespace

extern "C" int ig_pro_r3_q_b_rows(const void* src, void* dst, uint32_t row_bytes, uint32_t planes,
                                  uint64_t plane_bytes, int inverse, void* stream) {
    const uint64_t segment_bytes = 16ull * row_bytes;
    if (!src || !dst || src == dst || row_bytes == 0 || planes == 0 || segment_bytes % 16
        || plane_bytes < (uint64_t)kQRows * row_bytes || plane_bytes % 16
        || (reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) % 16) {
        return (int)cudaErrorInvalidValue;
    }
    q_b_rows_kernel<<<dim3(kHeads * kSegments, planes), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint4*>(src), static_cast<uint4*>(dst), (uint32_t)(segment_bytes / 16),
        plane_bytes / 16, inverse);
    return (int)cudaGetLastError();
}

extern "C" int ig_pro_r3_woa_columns(void* weight, uint32_t rows, int inverse, void* stream) {
    if (!weight || rows == 0 || reinterpret_cast<uintptr_t>(weight) % 16) return (int)cudaErrorInvalidValue;
    woa_columns_kernel<<<rows, 256, 0, static_cast<cudaStream_t>(stream)>>>(static_cast<uint4*>(weight), inverse);
    return (int)cudaGetLastError();
}
