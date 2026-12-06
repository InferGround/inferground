#include <assert.h>
#include "norm.c"

static void *active = (void *)128;
static int calls, launched, failed_launch, failed_restore, fused;
static int64_t width, rows;
static const int64_t strides[] = {2624, 2048};

static int set_stream(int32_t type, int32_t rank, void *stream, void **old) {
    assert(type == kDLCUDA && rank == 3);
    ++calls;
    if (old) *old = active;
    active = stream;
    return failed_restore && !old;
}

static int call(void *object, const TVMFFIAny *args, int32_t count, TVMFFIAny *result) {
    assert(!object && count == 5 && result->type_index == kTVMFFINone);
    assert(active == (void *)256);
    ++launched;
    for (int i = 0; i < 3; ++i) {
        assert(args[i].type_index == kTVMFFIDLTensorPtr);
        const DLTensor *t = args[i].v_ptr;
        assert(t->device.device_type == kDLCUDA && t->device.device_id == 3);
        assert(t->dtype.code == kDLBfloat && t->dtype.bits == 16 && t->dtype.lanes == 1);
        assert(t->data == (void *)(uintptr_t)(1024 + i * 128));
        assert(t->ndim == (i == (fused ? 2 : 1) ? 1 : 2));
        assert(t->shape[t->ndim - 1] == width && t->strides[t->ndim - 1] == 1);
        if (t->ndim == 2) {
            assert(t->shape[0] == rows);
            assert(t->strides[0] == (fused ? 6144 : strides[i != 0]));
        }
    }
    assert(args[3].type_index == kTVMFFIInt && args[3].v_int64 == rows);
    assert(args[4].type_index == kTVMFFIFloat && args[4].v_float64 == 1e-5);
    return failed_launch ? -27 : 0;
}

int main(void) {
    void *const ptrs[] = {(void *)1024, (void *)1152, (void *)1280};
    const int64_t compact[] = {6144, 6144};
    rows = 32;
    width = 2048;
    assert(!r5_cute_bf16_norm(call, set_stream, (void *)256, ptrs, 3, rows, width, strides, 1e-5, 0));
    assert(calls == 2 && launched == 1 && active == (void *)128);
    fused = 1;
    width = 6144;
    failed_launch = 1;
    assert(r5_cute_bf16_norm(call, set_stream, (void *)256, ptrs, 3, rows, width, compact, 1e-5, 1) == -27);
    assert(calls == 4 && launched == 2 && active == (void *)128);
    failed_restore = 1;
    assert(r5_cute_bf16_norm(call, set_stream, (void *)256, ptrs, 3, rows, width, compact, 1e-5, 1) == -1003);
    assert(calls == 6 && launched == 3);
    assert(r5_cute_bf16_norm(call, set_stream, (void *)256, ptrs, 3, 65, width, compact, 1e-5, 1) == -1001);
    assert(r5_cute_bf16_norm(call, set_stream, (void *)256, ptrs, 3, rows, width, compact, NAN, 1) == -1001);
    assert(calls == 6 && launched == 3);
}
