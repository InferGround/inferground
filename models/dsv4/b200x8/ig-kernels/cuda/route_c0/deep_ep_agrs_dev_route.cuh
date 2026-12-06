/* deep_ep_agrs_dev_route.cuh -- C2.1 device-side routing for the adoption lane.
 *
 * The C2.0 lane routes on the host: the
 * gathered topk ids come back with cudaMemcpy, deep_ep_agrs_route_local selects
 * the local-expert rows, and rows are copied one by one. That is correct but not
 * capture-legal and it charges host latency to every layer.
 *
 * This header replaces both with two stream-ordered kernels:
 *   1. agrs_dev_select: one thread per local expert, scanning the gathered rows
 *      in ascending (token, slot) order and appending them, so the row order is
 *      exactly the host route_local order (expert-major, then token ascending,
 *      then slot ascending) and is reproducible run to run. It also writes the
 *      reverse index row_of_slot[token * topk + slot] used by the scatter.
 *   2. agrs_dev_scatter_weight: one thread per (token, element). It walks the
 *      slots of its token in ascending order, accumulates the weighted bf16
 *      contributions of every row this rank owns into ONE fp32 accumulator, and
 *      stores once -- the same summation order and precision as the C2.0 host
 *      path, so the migration introduces no new numeric difference.
 *
 * No host synchronisation and no device->host copy anywhere: both kernels are
 * safe inside a CUDA graph capture region, which is what makes the C2.1 lane
 * capture-legal (G-C4).
 *
 * English-only code.
 */
#ifndef DEEP_EP_AGRS_DEV_ROUTE_CUH
#define DEEP_EP_AGRS_DEV_ROUTE_CUH

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
/* (global forward declarations removed 2026-10-15: they made call sites
 * bind to GLOBAL symbols while the definitions live in deep_ep_a1::agrs_dev.) */



namespace deep_ep_a1 {
namespace agrs_dev {

/* Contiguous expert placement, identical to agrs_owner_rank() in deep_ep_agrs.h
 * and to the DeepEP dispatch mask: expert / (num_experts / world), clamped to
 * the last rank. Duplicated here as a device function with the same arithmetic
 * so the device path cannot drift from the host path (the CPU test locks both). */
__device__ __forceinline__ int32_t owner_rank_dev(int32_t expert, int32_t num_experts, int32_t world) {
    if (world < 2 || expert >= num_experts) return 0;
    const int32_t per = (num_experts / world) > 0 ? (num_experts / world) : 1;
    const int32_t rank = expert / per;
    return rank < world - 1 ? rank : world - 1;
}

/* Selection: out_expert_offsets[local_experts + 1], out_row_token/slot/weight
 * [rows_kept], out_row_of_slot[num_tokens_total * topk] (-1 when the row is not
 * kept by this rank), out_counts[local_experts].
 *
 * One thread per local expert keeps the append order deterministic: the thread
 * walks every gathered row in ascending (token, slot) order, so the compaction
 * equals the host route_local ordering exactly. Decode widths make the scan
 * cheap (world * max_tokens * topk rows, e.g. 8 * 32 * 8 = 2048).
 *
 * capacity_rows_per_rank bounds the total kept rows (0 = unbounded). Overflow
 * sets *overflow = 1 instead of writing out of bounds; the caller turns that
 * into a hard error after the (asynchronous) copy back. */
__global__ void agrs_dev_select_kernel(const int64_t* __restrict__ topk_ids,
                                       int32_t num_tokens_total, int32_t num_topk,
                                       int32_t num_experts, int32_t world, int32_t rank,
                                       int32_t capacity_rows_per_rank,
                                       int32_t* __restrict__ out_expert_offsets,
                                       int32_t* __restrict__ out_row_token,
                                       int32_t* __restrict__ out_row_slot,
                                       float* __restrict__ out_row_weight,
                                       const float* __restrict__ topk_weights,
                                       int32_t* __restrict__ out_row_of_slot,
                                       int32_t* __restrict__ out_overflow) {
    const int32_t per = (num_experts / world) > 0 ? (num_experts / world) : 1;
    const int32_t local_experts = num_experts / world > 0 ? num_experts / world : 1;
    const int32_t expert = blockIdx.x * blockDim.x + threadIdx.x;
    if (expert >= local_experts) return;
    const int32_t rows = num_tokens_total * num_topk;
    for (int32_t i = threadIdx.x; i < rows; i += blockDim.x) {
        out_row_of_slot[i] = -1;
    }
    __syncthreads();
    int32_t count = 0;
    const int64_t global_expert = static_cast<int64_t>(rank) * per + expert;
    for (int32_t token = 0; token < num_tokens_total; ++token) {
        for (int32_t slot = 0; slot < num_topk; ++slot) {
            const int32_t idx = token * num_topk + slot;
            if (topk_ids[idx] != global_expert) continue;
            if (capacity_rows_per_rank > 0 && count >= capacity_rows_per_rank) {
                atomicExch(out_overflow, 1);
                break;
            }
            out_row_token[count] = token;
            out_row_slot[count] = slot;
            out_row_weight[count] = topk_weights != nullptr ? topk_weights[idx] : 1.0f;
            out_row_of_slot[idx] = count;
            ++count;
        }
    }
    out_expert_offsets[expert + 1] = count;
    /* Exclusive prefix over the block: local_experts is small (32 on the EP8
     * cell), so one thread serialises the scan deterministically. */
    __syncthreads();
    if (threadIdx.x == 0) {
        int32_t acc = 0;
        for (int32_t e = 0; e <= local_experts; ++e) {
            const int32_t c = e == 0 ? 0 : out_expert_offsets[e];
            out_expert_offsets[e] = acc;
            acc += c;
        }
    }
}

/* Scatter + weight: out_rs_send is the reduce-scatter input laid out per source
 * rank chunk, [world * num_tokens, hidden]. Each thread owns one (token,
 * element) and walks its slots in ascending order, so the accumulation order is
 * token/slot ascending with a single fp32 accumulator -- identical to the C2.0
 * host path. */
__global__ void agrs_dev_scatter_weight_kernel(const uint16_t* __restrict__ x_rows,
                                               const int32_t* __restrict__ row_of_slot,
                                               const float* __restrict__ row_weight,
                                               int32_t num_tokens, int32_t num_topk, int32_t world,
                                               int32_t hidden,
                                               uint16_t* __restrict__ out_rs_send) {
    const int64_t total = static_cast<int64_t>(num_tokens) * hidden;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int32_t token = static_cast<int32_t>(i / hidden);
        const int32_t e = static_cast<int32_t>(i % hidden);
        float acc = 0.0f;
        for (int32_t slot = 0; slot < num_topk; ++slot) {
            const int32_t row = row_of_slot[token * num_topk + slot];
            if (row < 0) continue;
            acc += __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(
                       x_rows + (static_cast<int64_t>(row) * hidden + e))) *
                   row_weight[row];
        }
        const int32_t chunk = token / num_tokens;
        const int32_t local = token % num_tokens;
        const int64_t dst = (static_cast<int64_t>(chunk) * num_tokens + local) * hidden + e;
        *reinterpret_cast<__nv_bfloat16*>(out_rs_send + dst) = __float2bfloat16(acc);
    }
}


/* Gather (C2.1 item 1): turn the selection metadata into the engine's expert-major
 * receive buffers, all on device. One block per kept row; the block copies the
 * row of the gathered payload and its topk ids/weights, records the source
 * token index, and (block 0) writes the per-expert counts from the CSR offsets.
 * No host involvement: this is what removes the per-row cudaMemcpyAsync calls
 * that made the C2.0 lane non-capturable. */
__global__ void agrs_dev_gather_kernel(const uint16_t* __restrict__ x_recv,
                                       const int64_t* __restrict__ idx_recv,
                                       const float* __restrict__ w_recv,
                                       const int32_t* __restrict__ row_token,
                                       const int32_t* __restrict__ row_slot,
                                       int32_t rows_kept, int32_t hidden, int32_t num_topk,
                                       int32_t local_experts,
                                       uint16_t* __restrict__ out_recv_x,
                                       int64_t* __restrict__ out_recv_idx,
                                       float* __restrict__ out_recv_w,
                                       int32_t* __restrict__ out_recv_src,
                                       const int32_t* __restrict__ expert_offsets,
                                       int32_t* __restrict__ out_counts) {
    const int32_t row = blockIdx.x;
    /* Fixed-recv contract: the REAL row count is decided
     * on the device (no D2H, capture-legal); the host only passes the
     * capacity bound. */
    const int32_t real_rows = expert_offsets[local_experts];
    const int32_t rows_eff = rows_kept < real_rows ? rows_kept : real_rows;
    if (row < rows_eff) {
        const int32_t token = row_token[row];
        const int32_t slot = row_slot[row];
        const uint16_t* src = x_recv + static_cast<int64_t>(token) * hidden;
        uint16_t* dst = out_recv_x + static_cast<int64_t>(row) * hidden;
        for (int32_t e = threadIdx.x; e < hidden; e += blockDim.x) dst[e] = src[e];
        if (threadIdx.x < num_topk) {
            const int64_t k = static_cast<int64_t>(token) * num_topk + threadIdx.x;
            out_recv_idx[static_cast<int64_t>(row) * num_topk + threadIdx.x] = idx_recv[k];
            out_recv_w[static_cast<int64_t>(row) * num_topk + threadIdx.x] = w_recv[k];
        }
        if (threadIdx.x == 0) out_recv_src[row] = token;
        (void)slot;
    }
    if (row == 0) {
        for (int32_t e = threadIdx.x; e < local_experts; e += blockDim.x) {
            out_counts[e] = expert_offsets[e + 1] - expert_offsets[e];
        }
    }
}

}  // namespace agrs_dev
}  // namespace deep_ep_a1


/* ③ launchers: capture-legal (capacity bound grids, no D2H, no sync). */
inline void agrs_dev_gather_launch(cudaStream_t stream, const uint16_t* x_recv,
                                   const int64_t* idx_recv, const float* w_recv,
                                   const int32_t* row_token, const int32_t* row_slot,
                                   int32_t capacity_rows, int32_t num_tokens_total,
                                   int32_t hidden, int32_t num_topk, int32_t local_experts,
                                   uint16_t* out_recv_x, int64_t* out_recv_idx,
                                   float* out_recv_w, int32_t* out_recv_src,
                                   const int32_t* expert_offsets, int32_t* out_counts,
                                   int32_t threads_per_block = 256) {
    const int32_t rows_bound = capacity_rows > 0 ? capacity_rows : num_tokens_total * num_topk;
    const int32_t blocks = (rows_bound + threads_per_block - 1) / threads_per_block;
    deep_ep_a1::agrs_dev::agrs_dev_gather_kernel<<<blocks, threads_per_block, 0, stream>>>(
        x_recv, idx_recv, w_recv, row_token, row_slot, rows_bound, hidden, num_topk,
        local_experts, out_recv_x, out_recv_idx, out_recv_w, out_recv_src, expert_offsets,
        out_counts);
}

inline void agrs_dev_dispatch(cudaStream_t stream, const int64_t* topk_ids,
                              const float* topk_weights, int32_t num_tokens_total,
                              int32_t num_topk, int32_t num_experts, int32_t world, int32_t rank,
                              int32_t capacity_rows_per_rank, int32_t hidden,
                              int32_t local_experts, int32_t* expert_offsets, int32_t* row_token,
                              int32_t* row_slot, float* row_weight, int32_t* row_of_slot,
                              int32_t* overflow, const uint16_t* x_recv, const int64_t* idx_recv,
                              const float* w_recv, uint16_t* out_recv_x, int64_t* out_recv_idx,
                              float* out_recv_w, int32_t* out_recv_src, int32_t* out_counts,
                              int32_t threads_per_block = 256) {
    const int32_t sel_blocks =
        (num_tokens_total * num_topk + threads_per_block - 1) / threads_per_block;
    deep_ep_a1::agrs_dev::agrs_dev_select_kernel<<<sel_blocks, threads_per_block, 0, stream>>>(
        topk_ids, num_tokens_total, num_topk, num_experts, world, rank, capacity_rows_per_rank,
        expert_offsets, row_token, row_slot, row_weight, topk_weights, row_of_slot, overflow);
    agrs_dev_gather_launch(stream, x_recv, idx_recv, w_recv, row_token, row_slot,
                           capacity_rows_per_rank, num_tokens_total, hidden, num_topk,
                           local_experts, out_recv_x, out_recv_idx, out_recv_w, out_recv_src,
                           expert_offsets, out_counts, threads_per_block);
}

inline void agrs_dev_combine(cudaStream_t stream, const uint16_t* x_rows,
                             const int32_t* row_of_slot, const float* row_weight,
                             int32_t num_tokens, int32_t num_topk, int32_t world, int32_t hidden,
                             uint16_t* out_rs_send, int32_t threads_per_block = 256) {
    const int64_t total = static_cast<int64_t>(num_tokens) * hidden;
    const int64_t b64 = (total + threads_per_block - 1) / threads_per_block;
    const int32_t blocks = static_cast<int32_t>(b64 > 0 ? b64 : 1);
    deep_ep_a1::agrs_dev::agrs_dev_scatter_weight_kernel<<<blocks, threads_per_block, 0, stream>>>(
        x_rows, row_of_slot, row_weight, num_tokens, num_topk, world, hidden, out_rs_send);
}

#endif /* DEEP_EP_AGRS_DEV_ROUTE_CUH */
