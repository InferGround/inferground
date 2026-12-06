/* deep_ep_agrs_dev_route_launch.cu -- host-callable wrappers for the device
 * routing kernels (C2.1 items 3/4/5).
 *
 * WHY THIS FILE EXISTS (lessons 12.21/12.22): a header that DEFINES __global__
 * kernels does not deliver device code to a TU that is not compiled as CUDA.
 * deep_ep_cabi.cpp is only CUDA because the build special-cases it (-x cu,
 * deepep-a1-build.sh:193/196); the kernels' device symbols were not part of the
 * same device link, so the real build failed with undefined references to
 * agrs_dev_*_kernel and hidden-symbol-is-not-defined. This .cu IS a CUDA TU.
 *
 * The .cuh keeps only declarations plus these two host entry points, so the cabi
 * TU never sees a __global__ definition again.
 */
#include "deep_ep_agrs_dev_route.cuh"

extern "C" void deep_ep_agrs_dev_dispatch_host(
    cudaStream_t stream, const int64_t* topk_ids, const float* topk_weights,
    int32_t num_tokens_total, int32_t num_topk, int32_t num_experts, int32_t world,
    int32_t rank, int32_t capacity_rows_per_rank, int32_t hidden, int32_t local_experts,
    int32_t* expert_offsets, int32_t* row_token, int32_t* row_slot, float* row_weight,
    int32_t* row_of_slot, int32_t* overflow, const uint16_t* x_recv,
    const int64_t* idx_recv, const float* w_recv, uint16_t* out_recv_x,
    int64_t* out_recv_idx, float* out_recv_w, int32_t* out_recv_src, int32_t* out_counts,
    int32_t threads_per_block) {
    agrs_dev_dispatch(stream, topk_ids, topk_weights, num_tokens_total, num_topk,
                      num_experts, world, rank, capacity_rows_per_rank, hidden,
                      local_experts, expert_offsets, row_token, row_slot, row_weight,
                      row_of_slot, overflow, x_recv, idx_recv, w_recv, out_recv_x,
                      out_recv_idx, out_recv_w, out_recv_src, out_counts,
                      threads_per_block > 0 ? threads_per_block : 256);
}

extern "C" void deep_ep_agrs_dev_combine_host(
    cudaStream_t stream, const uint16_t* x_rows, const int32_t* row_of_slot,
    const float* row_weight, int32_t num_tokens, int32_t num_topk, int32_t world,
    int32_t hidden, uint16_t* out_rs_send, int32_t threads_per_block) {
    agrs_dev_combine(stream, x_rows, row_of_slot, row_weight, num_tokens, num_topk,
                     world, hidden, out_rs_send,
                     threads_per_block > 0 ? threads_per_block : 256);
}
