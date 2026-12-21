#ifndef IG_MIMO26F_CAPACITY_INPUT_TOKENS
#define IG_MIMO26F_CAPACITY_INPUT_TOKENS 128
#endif
#include <cuda.h>
#include <stdint.h>
#include "../r5_deepep/transport.h"

/* IG_MIMO26F_CAPACITY_GROUPED_ROWS sets the expert-aligned rows of the workspace apart
 * from the input rows. Without it the bound is the worst case, every row of every rank routed
 * to this rank; real routing stays far below that, and the layer runs a round above the bound
 * in a workspace it allocates for that round (prefill_layer.c). */
enum { width = 6144, topk = 8, local_experts = 32, max_recv = 8 * IG_MIMO26F_CAPACITY_INPUT_TOKENS,
#ifdef IG_MIMO26F_CAPACITY_GROUPED_ROWS
       max_grouped = IG_MIMO26F_CAPACITY_GROUPED_ROWS
#else
       max_grouped = ((max_recv * topk + 127 * local_experts + 127) / 128) * 128
#endif
};
/* The most expert-aligned rows a round can have: every row of every rank routed here. */
enum { worst_grouped = ((max_recv * topk + 127 * local_experts + 127) / 128) * 128 };
_Static_assert(max_grouped > 0 && max_grouped % 128 == 0 && (int)max_grouped <= (int)worst_grouped,
               "The grouped bound is expert-aligned and at most the worst case");

static CUdeviceptr pointer(void *value) {
    return (CUdeviceptr)(uintptr_t)value;
}

static unsigned specialization(int64_t value) {
    if (value == 1) return 1;
    return value % 16 == 0 ? 0 : 2;
}

static int matrix(const struct r5_ep_matrix *view, int64_t rows, int64_t columns,
                  int64_t row_stride, int64_t column_stride, uint64_t element_bytes) {
    if (view->rows != rows || view->columns != columns || view->row_stride != row_stride
        || view->column_stride != column_stride) return 0;
    if (!rows) return 1;
    uint64_t bytes = (uint64_t)((rows - 1) * row_stride + (columns - 1) * column_stride + 1);
    return view->data && view->bytes == bytes * element_bytes;
}

CUresult r5_moe_prefill_scatter(const CUfunction init[2], const CUfunction kernels[9], CUstream stream,
                                const struct r5_ep_prefill_result *received, int64_t total,
                                void *grouped, void *scales, void *starts, void *groups, void *restore) {
    /* `grouped`, `scales` and `groups` hold `total` rows: the caller's workspace of
     * r5_prefill_group_capacity() rows, or a larger one it allocated for this round. */
    if (!init || !kernels || !stream || !received || total < 0 || total > worst_grouped || total % 128)
        return CUDA_ERROR_INVALID_VALUE;
    const struct r5_ep_dispatch_result *r = &received->tensors;
    const int64_t rows = r->activations.rows;
    const int64_t pitch = r->scales.column_stride;
    if (rows < 0 || rows > max_recv || (rows == 0) != (total == 0))
        return CUDA_ERROR_INVALID_VALUE;
    if (!rows) return CUDA_SUCCESS;
    if (pitch < rows || pitch > max_recv || !grouped || !scales || !starts || !groups || !restore
        || !matrix(&r->activations, rows, width, width, 1, 1)
        || !matrix(&r->scales, rows, width / 512, 1, pitch, 4)
        || !matrix(&received->local_expert_ids, rows, topk, topk, 1, 8)
        || !matrix(&r->expert_prefix, local_experts, 1, 1, 1, 4))
        return CUDA_ERROR_INVALID_VALUE;
    CUdeviceptr prefix = pointer(r->expert_prefix.data);
    const CUfunction initialize = init[prefix % 16 != 0];
    const CUfunction scatter = kernels[3 * specialization(rows) + specialization(pitch)];
    if (!initialize || !scatter) return CUDA_ERROR_INVALID_VALUE;
    CUdeviceptr global_scratch = 0, profile_scratch = 0;
    CUdeviceptr expert_starts = pointer(starts), expert_ids = pointer(groups);
    void *initialize_args[] = {&prefix, &expert_starts, &expert_ids, &global_scratch, &profile_scratch};
    CUresult status = cuMemsetD32Async(pointer(scales), 0, (size_t)total * (width / 512), stream);
    if (status != CUDA_SUCCESS) return status;
    status = cuLaunchKernel(initialize, local_experts, 1, 1, 256, 1, 1, 0, stream, initialize_args, 0);
    if (status != CUDA_SUCCESS) return status;
    int32_t count = (int32_t)rows, input_width = width, input_pitch = (int32_t)pitch;
    int32_t ids_stride = topk, output_width = width, output_pitch = (int32_t)total, restore_stride = topk;
    int32_t expert_start = 0, experts = local_experts;
    CUdeviceptr input = pointer(r->activations.data), input_scales = pointer(r->scales.data);
    CUdeviceptr local_ids = pointer(received->local_expert_ids.data);
    CUdeviceptr output = pointer(grouped), output_scales = pointer(scales), restore_index = pointer(restore);
    void *params[19];
    unsigned i = 0;
    if (rows != 1) params[i++] = &count;
    params[i++] = &expert_starts;
    params[i++] = &input;
    params[i++] = &input_width;
    params[i++] = &input_scales;
    if (pitch != 1) params[i++] = &input_pitch;
    params[i++] = &local_ids;
    params[i++] = &ids_stride;
    params[i++] = &output;
    params[i++] = &output_width;
    params[i++] = &output_scales;
    params[i++] = &output_pitch;
    params[i++] = &restore_index;
    params[i++] = &restore_stride;
    params[i++] = &expert_start;
    params[i++] = &experts;
    params[i++] = &global_scratch;
    params[i++] = &profile_scratch;
    return cuLaunchKernel(scatter, (unsigned)rows, 1, 1, 256, 1, 1, 132, stream, params, 0);
}

CUresult r5_moe_prefill_gather(const CUfunction kernels[3], CUstream stream,
                               const struct r5_ep_prefill_result *received, void *down,
                               void *restore, void *out) {
    if (!kernels || !stream || !received) return CUDA_ERROR_INVALID_VALUE;
    const int64_t rows = received->tensors.activations.rows;
    if (rows < 0 || rows > max_recv) return CUDA_ERROR_INVALID_VALUE;
    if (!rows) return CUDA_SUCCESS;
    const CUfunction gather = kernels[specialization(rows)];
    if (!gather || !down || !restore || !out
        || !matrix(&received->local_expert_ids, rows, topk, topk, 1, 8)
        || !matrix(&received->tensors.weights, rows, topk, topk, 1, 4))
        return CUDA_ERROR_INVALID_VALUE;
    int32_t count = (int32_t)rows, input_width = width, ids_stride = topk;
    int32_t weights_stride = topk, restore_stride = topk, output_width = width;
    CUdeviceptr input = pointer(down), local_ids = pointer(received->local_expert_ids.data);
    CUdeviceptr weights = pointer(received->tensors.weights.data), indices = pointer(restore), output = pointer(out);
    CUdeviceptr global_scratch = 0, profile_scratch = 0;
    void *params[13];
    unsigned i = 0;
    if (rows != 1) params[i++] = &count;
    params[i++] = &input;
    params[i++] = &input_width;
    params[i++] = &local_ids;
    params[i++] = &ids_stride;
    params[i++] = &weights;
    params[i++] = &weights_stride;
    params[i++] = &indices;
    params[i++] = &restore_stride;
    params[i++] = &output;
    params[i++] = &output_width;
    params[i++] = &global_scratch;
    params[i++] = &profile_scratch;
    return cuLaunchKernel(gather, width / 1024, (unsigned)rows, 1, 64, 1, 1, 0, stream, params, 0);
}

int r5_prefill_group_capacity(void) { return max_grouped; }
