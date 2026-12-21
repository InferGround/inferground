#ifndef IG_MIMO26F_CAPACITY_ROWS
#define IG_MIMO26F_CAPACITY_ROWS 128
#endif
#include <cuda.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

enum { VARIANTS = 8, EXPERTS = 256, TOP_K = 8, SHARED_BYTES = 32 };

struct router_topk {
    CUmodule module[VARIANTS];
    CUfunction kernel[VARIANTS];
};

static void release(struct router_topk *owner, int count) {
    for (int i = count; i > 0; --i) {
        if (cuModuleUnload(owner->module[i - 1]) != CUDA_SUCCESS) abort();
    }
    free(owner);
}

int r5_router_topk_open(int rank, const void *const images[VARIANTS], struct router_topk **out) {
    if (rank < 0 || rank >= 8 || !images || !out) return CUDA_ERROR_INVALID_VALUE;
    *out = NULL;
    for (int i = 0; i < VARIANTS; ++i) {
        if (!images[i]) return CUDA_ERROR_INVALID_VALUE;
    }
    CUdevice device;
    CUresult rc = cuCtxGetDevice(&device);
    if (rc != CUDA_SUCCESS) return rc;
    if (device != rank) return CUDA_ERROR_INVALID_DEVICE;
    struct router_topk *owner = calloc(1, sizeof(*owner));
    if (!owner) return CUDA_ERROR_OUT_OF_MEMORY;
    for (int i = 0; i < VARIANTS; ++i) {
        rc = cuModuleLoadData(&owner->module[i], images[i]);
        if (rc != CUDA_SUCCESS) {
            release(owner, i);
            return rc;
        }
        rc = cuModuleGetFunction(&owner->kernel[i], owner->module[i], "_router_triton_kernel");
        if (rc == CUDA_SUCCESS) rc = cuFuncLoad(owner->kernel[i]);
        if (rc != CUDA_SUCCESS) {
            release(owner, i + 1);
            return rc;
        }
    }
    *out = owner;
    return CUDA_SUCCESS;
}

int r5_router_topk_run(const struct router_topk *owner, CUstream stream, const void *logits,
                      const void *bias, const void *valid_rows, void *weights, void *ids,
                      int rows, int scale_in_topk, float scale) {
    if (!owner || !stream || !logits || !bias || !weights || !ids || rows <= 0 ||
        rows > IG_MIMO26F_CAPACITY_ROWS || (scale_in_topk != 0 && scale_in_topk != 1) || !(scale > 0.0f))
        return CUDA_ERROR_INVALID_VALUE;
    if (((uintptr_t)logits | (uintptr_t)bias | (uintptr_t)weights | (uintptr_t)ids) % 16 ||
        (uintptr_t)valid_rows % 16)
        return CUDA_ERROR_INVALID_VALUE;
    const int padded = valid_rows != NULL;
    const int variant = (rows == 1) * 4 + padded * 2 + scale_in_topk;
    int zero = 0, stride_scores = EXPERTS, stride_out = TOP_K;
    float softcap = 0.0f;
    void *unused = NULL;
    void *args[18];
    unsigned n = 0;
    args[n++] = &logits;
    args[n++] = &bias;
    if (padded) args[n++] = &valid_rows;
    args[n++] = &weights;
    args[n++] = &ids;
    args[n++] = &unused;
    if (rows != 1) args[n++] = &rows;
    args[n++] = &scale;
    args[n++] = &softcap;
    args[n++] = &zero;
    args[n++] = &zero;
    args[n++] = &stride_scores;
    args[n++] = &stride_out;
    args[n++] = &stride_out;
    args[n++] = &zero;
    args[n++] = &zero;
    args[n++] = &unused;
    args[n++] = &unused;

    CUlaunchAttribute pdl = {0};
    pdl.id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
    pdl.value.programmaticStreamSerializationAllowed = 1;
    CUlaunchConfig config = {
        .gridDimX = (unsigned)rows, .gridDimY = 1, .gridDimZ = 1,
        .blockDimX = 32, .blockDimY = 1, .blockDimZ = 1,
        .sharedMemBytes = SHARED_BYTES,
        .hStream = stream, .attrs = &pdl, .numAttrs = 1,
    };
    return cuLaunchKernelEx(&config, owner->kernel[variant], args, NULL);
}

void r5_router_topk_close(struct router_topk *owner) {
    if (owner) release(owner, VARIANTS);
}

int r5_topk_capacity_rows(void) { return IG_MIMO26F_CAPACITY_ROWS; }
