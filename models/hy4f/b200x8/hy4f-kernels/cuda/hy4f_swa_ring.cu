// SPDX-License-Identifier: Apache-2.0
// Hy4f Sliding-Window Attention (SWA, 30 layers, 64H, window=512) 576-slot circular ring
// buffer slot & index generator for FlashInfer trtllm-gen DenseStaticTokenSparseP1 (topk=512).
//
// Each request owns 9 x 64-token pages = 576 ring slots per SWA layer (512 active window + 64
// rollback guard margin for DFly2 block-6 draft/verify). Physical slot of logical token p:
//   ring_pos = p % 576
//   slot     = ring_pages[req * 9 + (ring_pos / 64)] * 64 + (ring_pos % 64)

#include <cuda_runtime.h>
#include <stdint.h>

namespace {

constexpr int kSwaWindow = 512;
constexpr int kSwaRingSlots = 576;
constexpr int kSwaRingPages = 9;
constexpr int kPageTokens = 64;

__device__ __forceinline__ int32_t ring_physical_slot(
    const int32_t* __restrict__ ring_pages, int32_t req, int32_t logical_pos) {
    const int32_t r = logical_pos % kSwaRingSlots;
    const int32_t page_idx = r / kPageTokens;
    const int32_t page_off = r - page_idx * kPageTokens;
    return ring_pages[static_cast<size_t>(req) * kSwaRingPages + page_idx] * kPageTokens + page_off;
}

__global__ void swa_ring_write_slots_kernel(
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ req_indices,
    const int32_t* __restrict__ ring_pages,
    int32_t* __restrict__ out_write_slots,
    int num_tokens) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_tokens) return;
    const int32_t pos = positions[i];
    const int32_t req = req_indices[i];
    out_write_slots[i] = (pos >= 0 && req >= 0) ? ring_physical_slot(ring_pages, req, pos) : -1;
}

// One block of 512 threads per query token -> writes 512 physical ring slot indices.
__global__ void swa_ring_window_indices_kernel(
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ req_indices,
    const int32_t* __restrict__ ring_pages,
    int32_t* __restrict__ out_indices,
    int num_tokens) {
    const int tok = blockIdx.x;
    if (tok >= num_tokens) return;
    const int tid = threadIdx.x;  // 0..511
    const int32_t pos = positions[tok];
    const int32_t req = req_indices[tok];
    int32_t* dst = out_indices + static_cast<size_t>(tok) * kSwaWindow;
    if (pos < 0 || req < 0) {
        dst[tid] = -1;
        return;
    }
    const int32_t lo = (pos >= kSwaWindow - 1) ? (pos - (kSwaWindow - 1)) : 0;
    const int32_t len = (pos - lo) + 1;  // 1..512
    dst[tid] = (tid < len) ? ring_physical_slot(ring_pages, req, lo + tid) : -1;
}

}  // namespace

extern "C" int hy4f_swa_ring_write_slots(
    const int32_t* positions,
    const int32_t* req_indices,
    const int32_t* ring_pages,
    int32_t* out_write_slots,
    int num_tokens,
    cudaStream_t stream) {
    if (num_tokens <= 0) return 0;
    constexpr int kThreads = 256;
    const int blocks = (num_tokens + kThreads - 1) / kThreads;
    swa_ring_write_slots_kernel<<<blocks, kThreads, 0, stream>>>(
        positions, req_indices, ring_pages, out_write_slots, num_tokens);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int hy4f_swa_ring_window_indices(
    const int32_t* positions,
    const int32_t* req_indices,
    const int32_t* ring_pages,
    int32_t* out_indices,
    int num_tokens,
    cudaStream_t stream) {
    if (num_tokens <= 0) return 0;
    swa_ring_window_indices_kernel<<<num_tokens, kSwaWindow, 0, stream>>>(
        positions, req_indices, ring_pages, out_indices, num_tokens);
    return static_cast<int>(cudaGetLastError());
}
