/* deep_ep_agrs_dev_route_api.h -- the ONLY header a non-CUDA TU may include for
 * the device routing path (C2.1 items 3/4/5).
 *
 * It carries no __global__ declaration and no kernel body: the kernels live in
 * deep_ep_agrs_dev_route.cuh, which is compiled by exactly one CUDA TU
 * (deep_ep_agrs_dev_route_launch.cu). Including the .cuh from a host-path TU
 * (the cabi source) used to produce undefined kernel references at link time
 * because that TU's device code is not part of the same device link
 * (deepep-a1-build.sh:193/196 special-cases the cabi TU with -x cu).
 */
#ifndef DEEP_EP_AGRS_DEV_ROUTE_API_H
#define DEEP_EP_AGRS_DEV_ROUTE_API_H

#include <cuda_runtime.h>
#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

void deep_ep_agrs_dev_dispatch_host(
    cudaStream_t stream, const int64_t* topk_ids, const float* topk_weights,
    int32_t num_tokens_total, int32_t num_topk, int32_t num_experts, int32_t world,
    int32_t rank, int32_t capacity_rows_per_rank, int32_t hidden, int32_t local_experts,
    int32_t* expert_offsets, int32_t* row_token, int32_t* row_slot, float* row_weight,
    int32_t* row_of_slot, int32_t* overflow, const uint16_t* x_recv,
    const int64_t* idx_recv, const float* w_recv, uint16_t* out_recv_x,
    int64_t* out_recv_idx, float* out_recv_w, int32_t* out_recv_src, int32_t* out_counts,
    int32_t threads_per_block);

void deep_ep_agrs_dev_combine_host(
    cudaStream_t stream, const uint16_t* x_rows, const int32_t* row_of_slot,
    const float* row_weight, int32_t num_tokens, int32_t num_topk, int32_t world,
    int32_t hidden, uint16_t* out_rs_send, int32_t threads_per_block);

#ifdef __cplusplus
}
#endif

#endif /* DEEP_EP_AGRS_DEV_ROUTE_API_H */
