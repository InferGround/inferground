#include <cuda.h>
#include <stdint.h>

#ifndef IG_MIMO26F_CAPACITY_INPUT_TOKENS
#define IG_MIMO26F_CAPACITY_INPUT_TOKENS 128
#endif
/* Expanded DeepEP rows of one session: the worst case of every rank sending its full
 * input capacity to top-8 experts, each of the 32 local expert segments aligned to 128
 * rows. Same formula as expanded_capacity in r5_deepep/transport.cc. */
#define R5_MOE_EXPANDED_ROWS \
    (((8 * IG_MIMO26F_CAPACITY_INPUT_TOKENS * 8 + 127 * 32 + 127) / 128) * 128)
enum { groups = 32, workers = 64, block = 128, hidden = 6144,
       expanded_rows = R5_MOE_EXPANDED_ROWS };

CUresult r5_moe_expand(CUfunction kernel, CUstream stream, CUdeviceptr prefix, CUdeviceptr rows,
                       CUdeviceptr scales, CUdeviceptr slab, CUdeviceptr slab_scales,
                       CUdeviceptr mask, CUdeviceptr overflow, int check_overflow) {
    if (!kernel || !stream || !prefix || !rows || !scales || !slab || !slab_scales ||
        !mask || !overflow || (check_overflow != 0 && check_overflow != 1)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    if (check_overflow) {
        const CUresult status = cuMemsetD32Async(overflow, 0, 1, stream);
        if (status != CUDA_SUCCESS) return status;
    }
    int32_t in_stride = hidden;
    int32_t scale_column_stride = expanded_rows;
    int32_t slab_stride = hidden;
    CUdeviceptr global_scratch = 0, profile_scratch = 0;
    void *params[] = {
        &prefix, &rows, &in_stride, &scales, &scale_column_stride, &slab, &slab_stride,
        &slab_scales, &mask, &overflow, &global_scratch, &profile_scratch,
    };
    return cuLaunchKernel(kernel, groups, workers, 1, block, 1, 1, 0, stream, params, 0);
}

CUresult r5_moe_compact(CUfunction kernel, CUstream stream, CUdeviceptr prefix, CUdeviceptr slab,
                        CUdeviceptr rows, CUdeviceptr weights) {
    if (!kernel || !stream || !prefix || !slab || !rows || !weights) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    int32_t slab_stride = hidden, out_stride = hidden;
    CUdeviceptr global_scratch = 0, profile_scratch = 0;
    void *params[] = {
        &prefix, &slab, &slab_stride, &rows, &out_stride, &weights, &global_scratch, &profile_scratch,
    };
    return cuLaunchKernel(kernel, groups, workers, 1, block, 1, 1, 0, stream, params, 0);
}

// A rank's retained CUmodule and function belong to its existing owner thread.
static _Thread_local CUfunction r7_status_reset_kernel;

CUresult r7_moe_bind_status_reset(CUfunction kernel) {
    r7_status_reset_kernel = NULL;
    if (!kernel) return CUDA_ERROR_INVALID_VALUE;
    const CUresult status = cuFuncLoad(kernel);
    if (status != CUDA_SUCCESS) return status;
    r7_status_reset_kernel = kernel;
    return CUDA_SUCCESS;
}

CUresult r7_moe_expand(CUfunction kernel, CUstream stream, CUdeviceptr prefix, CUdeviceptr rows,
                       CUdeviceptr scales, CUdeviceptr slab, CUdeviceptr slab_scales,
                       CUdeviceptr mask, CUdeviceptr overflow, int check_overflow) {
    if (!kernel || !stream || !prefix || !rows || !scales || !slab || !slab_scales ||
        !mask || !overflow || (check_overflow != 0 && check_overflow != 1)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    if (check_overflow) {
        if (!r7_status_reset_kernel) return CUDA_ERROR_NOT_INITIALIZED;
        void *params[] = { &overflow };
        const CUresult status = cuLaunchKernel(
            r7_status_reset_kernel, 1, 1, 1, 32, 1, 1, 0, stream, params, NULL);
        if (status != CUDA_SUCCESS) return status;
    }
    // This argument skips the old wrapper's fill, not the frozen cubin's checks.
    return r5_moe_expand(kernel, stream, prefix, rows, scales, slab, slab_scales,
                         mask, overflow, 0);
}
