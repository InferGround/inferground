#include <assert.h>
#include <stdio.h>
#include "decode_layer.c"

static void *const fake = (void *)(uintptr_t)16;
static int steps;
static int fail_compact;
static int64_t source_rows;
static int expected_reset = 1;

static int call(void *self, const TVMFFIAny *args, int32_t n, TVMFFIAny *result) {
    (void)self; (void)args; (void)n; (void)result;
    return 0;
}
static int set_stream(int32_t type, int32_t rank, void *stream, void **old) {
    (void)type; (void)rank; (void)stream; (void)old;
    return 0;
}
static int quant(TVMFFISafeCallType entry, r5_moe_set_stream setter, void *stream,
                 DLTensor *src, DLTensor *dst, DLTensor *scale, DLTensor *mask, int64_t hint) {
    assert(entry == call && setter == set_stream && stream == fake && hint == -1);
    if (mask) {
        assert(steps == 4 && src->ndim == 3 && src->shape[2] == 4096);
        assert(dst->shape[2] == 2048 && scale->strides[2] == 1024 && mask->shape[0] == 32);
    } else {
        assert(steps == 0 && source_rows == 1 && src->ndim == 2 && src->shape[0] == 1);
        assert(dst->shape[1] == 6144 && scale->shape[1] == 12 && scale->strides[1] == 4);
    }
    ++steps;
    return 0;
}
static int dispatch(struct r5_ep_session *session, void *stream, uint64_t sequence,
                    const struct r5_ep_matrix *x, const struct r5_ep_matrix *sf,
                    const struct r5_ep_matrix *ids, const struct r5_ep_matrix *routing,
                    struct r5_ep_dispatch_result *out) {
    assert(steps == 1 && session == fake && stream == fake && sequence == 9);
    assert(x->rows == source_rows && x->columns == 6144 && x->bytes == (uint64_t)source_rows * 6144);
    assert(sf->columns == 12 && sf->column_stride == (source_rows ? 4 : 0));
    assert(sf->bytes == (source_rows ? 180 : 0) && ids && routing);
    out->activations = (struct r5_ep_matrix){fake, 0, 12288, 6144, 6144, 1};
    out->scales = (struct r5_ep_matrix){fake, 0, 12288, 12, 1, 12288};
    out->weights = (struct r5_ep_matrix){fake, 0, 12288, 1, 1, 1};
    out->expert_prefix = (struct r5_ep_matrix){fake, 0, 32, 1, 1, 1};
    ++steps;
    return 0;
}
static CUresult expand_fn(CUfunction kernel, CUstream stream, CUdeviceptr prefix, CUdeviceptr x,
                          CUdeviceptr sf, CUdeviceptr slab, CUdeviceptr slab_scale,
                          CUdeviceptr mask, CUdeviceptr overflow, int checking) {
    assert(steps == 2 && kernel == fake && stream == fake && checking == expected_reset);
    assert(prefix == 16 && x == 16 && sf == 16 && slab == 16 && slab_scale == 16 &&
           mask == 16 && overflow == 16);
    ++steps;
    return CUDA_SUCCESS;
}
static int gemm(TVMFFISafeCallType entry, void *const *args, int rank, int64_t m, int64_t n,
                int64_t k, int64_t expected, void *stream) {
    assert(entry == call && stream == fake && rank == 7 && m == 1024 && expected == 1);
    for (int i = 0; i < 6; ++i) assert(args[i] == fake);
    if (steps == 3) assert(n == 4096 && k == 6144);
    else assert(steps == 5 && n == 6144 && k == 2048);
    ++steps;
    return 0;
}
static CUresult compact_fn(CUfunction kernel, CUstream stream, CUdeviceptr prefix,
                           CUdeviceptr input, CUdeviceptr output, CUdeviceptr weights) {
    assert(steps == 6 && kernel == fake && stream == fake && prefix == 16 && input == 16 &&
           output == 16 && weights == 16);
    ++steps;
    return fail_compact ? CUDA_ERROR_INVALID_VALUE : CUDA_SUCCESS;
}
static int combine(struct r5_ep_session *session, void *stream, uint64_t sequence,
                   const struct r5_ep_matrix *weighted, struct r5_ep_matrix *out) {
    assert(steps == 7 && session == fake && stream == fake && sequence == 9);
    assert(weighted->rows == 12288 && weighted->bytes == 12288u * 6144 * 2);
    *out = (struct r5_ep_matrix){fake, (uint64_t)source_rows * 12288, source_rows, 6144, 6144, 1};
    ++steps;
    return 0;
}

int main(void) {
    const struct r5_moe_layer_ops ops = {dispatch, combine, quant, expand_fn, compact_fn, gemm,
        call, call, call, set_stream, fake, fake};
    const struct r5_moe_layer_workspace scratch = {
        fake, fake, fake, fake, fake, fake, fake, fake, fake, fake, fake};
    const struct r5_moe_layer_weights weights = {fake, fake, fake, fake};
    struct r5_ep_matrix route = {0}, out = {0};
    struct r5_moe_layer_error error = {0};
    source_rows = 1;
    assert(r5_moe_decode_eager(&ops, fake, 7, fake, 9, source_rows, fake,
                               &route, &route, &weights, &scratch, &out, &error) == 0);
    assert(steps == 8 && out.bytes == 12288);
    source_rows = 0;
    steps = 1;
    assert(r5_moe_decode_eager(&ops, fake, 7, fake, 9, source_rows, NULL,
                               &route, &route, &weights, &scratch, &out, &error) == 0);
    assert(steps == 8 && out.bytes == 0);
    steps = 1;
    fail_compact = 1;
    assert(r5_moe_decode_eager(&ops, fake, 7, fake, 9, source_rows, NULL,
                               &route, &route, &weights, &scratch, &out, &error) == 1);
    assert(steps == 7 && !out.data && error.stage == R5_MOE_COMPACT &&
           error.status == CUDA_ERROR_INVALID_VALUE);
    fail_compact = 0;
    source_rows = 1;
    expected_reset = 0;
    steps = 0;
    assert(r7_moe_decode_route_status(&ops, fake, 7, fake, 9, 1, fake,
        &route, &route, &weights, &scratch, &out, &error) == 0);
    assert(steps == 8 && out.bytes == 12288);
    source_rows = 0;
    expected_reset = 1;
    steps = 1;
    assert(r7_moe_decode_route_status(&ops, fake, 7, fake, 9, 0, NULL,
        &route, &route, &weights, &scratch, &out, &error) == 0);
    assert(steps == 8 && out.bytes == 0);
    steps = 0;
    assert(r7_moe_decode_route_status(&ops, fake, 7, fake, 9, 129, fake,
        &route, &route, &weights, &scratch, &out, &error) == 1);
    assert(!steps && error.stage == R5_MOE_INPUT);
    puts("R7_ROUTE_STATUS_ACTUAL_HOST_ABI_PASS active_reset=0 idle_reset=1 legacy=1 failures_preserved=1");
}
