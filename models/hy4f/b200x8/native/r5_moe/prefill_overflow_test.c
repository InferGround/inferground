// SPDX-License-Identifier: Apache-2.0
// Host test of prefill_layer.c's overflow round (no GPU: a stand-in CUDA driver API and stand-in
// transport, GEMM, scatter, gather and clamp entries). A round with more expert-aligned rows than
// the workspace allocates a block of exactly the round's rows (28,740 B per row). When that
// allocation fails the layer prints one HY4F_PREFILL_GROUPED_OVERFLOW_FAILED line (rank, ticket,
// rows, workspace, bytes asked, free and total device memory, or -1 when the driver cannot say,
// and the driver's status) and fails with stage 10 and that status, without running the round.
// When it succeeds the round runs in the block, which is freed after the stream sync.
#include <assert.h>
#include <stdio.h>
#include <string.h>

#include "prefill_layer.c"

enum { workspace = 69632, round_rows = workspace + 128, rows = 4 };
#define BLOCK ((CUdeviceptr)0x10000000)

static CUresult alloc_status = CUDA_SUCCESS, info_status = CUDA_SUCCESS;
static size_t alloc_bytes;
static int allocs, frees, syncs, gemms, scatters, gathers, clamps, combines;
static CUdeviceptr freed;

CUresult cuMemAlloc(CUdeviceptr *pointer, size_t bytes) {
    ++allocs;
    alloc_bytes = bytes;
    if (alloc_status != CUDA_SUCCESS) return alloc_status;
    *pointer = BLOCK;
    return CUDA_SUCCESS;
}
CUresult cuMemFree(CUdeviceptr pointer) {
    ++frees;
    freed = pointer;
    return CUDA_SUCCESS;
}
CUresult cuMemGetInfo(size_t *free_bytes, size_t *total_bytes) {
    if (info_status != CUDA_SUCCESS) return info_status;
    *free_bytes = 1234567;
    *total_bytes = (size_t)191503007744ULL;
    return CUDA_SUCCESS;
}
CUresult cuStreamSynchronize(CUstream stream) {
    (void)stream;
    ++syncs;
    return CUDA_SUCCESS;
}
CUresult cuMemcpyDtoDAsync(CUdeviceptr destination, CUdeviceptr source, size_t bytes, CUstream stream) {
    (void)destination; (void)source; (void)bytes; (void)stream;
    return CUDA_SUCCESS;
}
CUresult cuDeviceGet(CUdevice *device, int ordinal) {
    *device = ordinal;
    return CUDA_SUCCESS;
}
CUresult cuDeviceGetAttribute(int *value, CUdevice_attribute attribute, CUdevice device) {
    (void)attribute; (void)device;
    *value = 148;
    return CUDA_SUCCESS;
}

int r5_prefill_group_capacity(void) { return workspace; }

int r5_deepgemm_contiguous(TVMFFISafeCallType entry, void *const pointers[6], int device, int64_t m,
                           int64_t n, int64_t k) {
    (void)entry; (void)n; (void)k;
    // Every piece of the round lies in the allocated block, at most a workspace of rows.
    assert(device == 3 && m > 0 && m <= workspace);
    assert((CUdeviceptr)(uintptr_t)pointers[0] >= BLOCK);
    ++gemms;
    return 0;
}
CUresult r5_moe_prefill_scatter(const CUfunction init[2], const CUfunction kernels[9], CUstream stream,
                                const struct r5_ep_prefill_result *received, int64_t total,
                                void *grouped, void *scales, void *starts, void *groups, void *restore) {
    (void)init; (void)kernels; (void)stream; (void)scales; (void)starts; (void)groups; (void)restore;
    assert(total == round_rows && received->contiguous_rows == round_rows);
    assert((CUdeviceptr)(uintptr_t)grouped == BLOCK);
    ++scatters;
    return CUDA_SUCCESS;
}
CUresult r5_moe_prefill_gather(const CUfunction kernels[3], CUstream stream,
                               const struct r5_ep_prefill_result *received, void *down, void *restore,
                               void *out) {
    (void)kernels; (void)stream; (void)received; (void)restore; (void)out;
    assert((CUdeviceptr)(uintptr_t)down > BLOCK);
    ++gathers;
    return CUDA_SUCCESS;
}
int hy4f_moe_clamp_contig(TVMFFISafeCallType run, hy4f_clamp_set_stream set_stream, void *stream, int device,
                         const void *input, void *output, void *scales, int64_t count, int64_t width) {
    (void)run; (void)set_stream; (void)stream; (void)input; (void)output; (void)scales;
    assert(device == 3 && count == round_rows && width == intermediate);
    ++clamps;
    return 0;
}

static int dispatch(struct r5_ep_session *session, void *stream, uint64_t ticket,
                    const struct r5_ep_matrix *x, const struct r5_ep_matrix *scales,
                    const struct r5_ep_matrix *ids, const struct r5_ep_matrix *weights,
                    struct r5_ep_prefill_result *out) {
    (void)session; (void)stream; (void)ticket; (void)scales; (void)ids; (void)weights;
    assert(x->rows == rows);
    *out = (struct r5_ep_prefill_result){0};
    out->tensors.activations.rows = 1;
    out->contiguous_rows = round_rows;
    return 0;
}
static int combine(struct r5_ep_session *session, void *stream, uint64_t ticket,
                   const struct r5_ep_matrix *weighted, struct r5_ep_matrix *out) {
    (void)session; (void)stream; (void)ticket; (void)weighted;
    ++combines;
    *out = (struct r5_ep_matrix){0};
    return 0;
}
static int set_stream(int32_t type, int32_t device, void *stream, void **previous) {
    (void)type; (void)device; (void)stream;
    if (previous) *previous = NULL;
    return 0;
}
static int call(void *self, const TVMFFIAny *args, int32_t n, TVMFFIAny *result) {
    (void)self; (void)args; (void)n; (void)result;
    return 0;
}

static int run(const struct r5_moe_prefill_ops *ops, uint64_t ticket, struct r5_moe_prefill_error *error) {
    void *const fake = (void *)(uintptr_t)0x40;
    void *bank[4] = {fake, fake, fake, fake};
    void *scratch[15];
    for (int i = 0; i < 15; ++i) scratch[i] = (void *)(uintptr_t)(0x1000 * (i + 1));
    const struct r5_ep_matrix ids = {fake, rows * topk * 8, rows, topk, topk, 1};
    const struct r5_ep_matrix weights = {fake, rows * topk * 4, rows, topk, topk, 1};
    struct r5_ep_matrix out;
    *error = (struct r5_moe_prefill_error){0};
    return r10_moe_prefill_quantized(ops, (struct r5_ep_session *)fake, 3, fake, ticket, rows, &ids, &weights,
                                     bank, scratch, &out, error);
}

int main(void) {
    struct r5_moe_prefill_ops ops;
    memset(&ops, 0, sizeof ops);
    ops.dispatch = dispatch;
    ops.combine = combine;
    ops.set_stream = set_stream;
    ops.quant = call;
    ops.grouped = call;
    ops.silu = call;
    const size_t asked = (size_t)round_rows * 28740;
    struct r5_moe_prefill_error error;

    // The allocation fails; the driver reports the free memory.
    alloc_status = CUDA_ERROR_OUT_OF_MEMORY;
    int rc = run(&ops, 77, &error);
    assert(rc == 1 && error.stage == 10 && error.status == CUDA_ERROR_OUT_OF_MEMORY);
    assert(allocs == 1 && alloc_bytes == asked && frees == 0 && syncs == 0);
    assert(scatters == 0 && gemms == 0 && clamps == 0 && gathers == 0 && combines == 0);

    // The allocation fails and the driver cannot say how much is free.
    info_status = CUDA_ERROR_INVALID_VALUE;
    rc = run(&ops, 78, &error);
    assert(rc == 1 && error.stage == 10 && error.status == CUDA_ERROR_OUT_OF_MEMORY && allocs == 2);

    // The allocation succeeds: the round runs in the block (each GEMM in two pieces of at most
    // the workspace), then the block is freed after the stream sync; no failure line.
    alloc_status = CUDA_SUCCESS;
    info_status = CUDA_SUCCESS;
    rc = run(&ops, 79, &error);
    assert(rc == 0 && error.stage == 0 && allocs == 3 && alloc_bytes == asked);
    assert(scatters == 1 && gemms == 4 && clamps == 1 && gathers == 1 && combines == 1);
    assert(syncs == 1 && frees == 1 && freed == BLOCK);

    printf("HY4F_PREFILL_OVERFLOW_TEST PASS bytes=%zu\n", asked);
    return 0;
}
