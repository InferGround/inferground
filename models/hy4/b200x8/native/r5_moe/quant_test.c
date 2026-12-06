#include <assert.h>
#include <stdio.h>
#include "quant.c"

static void *active;
static void *const selected = (void *)(uintptr_t)16;
static void *const initial = (void *)(uintptr_t)32;
static int calls;
static int arg_count;

static int set_stream(int32_t kind, int32_t device, void *stream, void **previous) {
    assert(kind == kDLCUDA && device == 5);
    if (previous) *previous = active;
    active = stream;
    return 0;
}

static int quant(void *unused, const TVMFFIAny *args, int32_t n, TVMFFIAny *result) {
    assert(!unused && result->type_index == kTVMFFINone && active == selected && n == arg_count);
    for (int i = 0; i < (n == 5 ? 4 : 3); ++i) assert(args[i].type_index == kTVMFFIDLTensorPtr && args[i].v_ptr);
    if (n == 5) assert(args[4].type_index == kTVMFFIInt && args[4].v_int64 == -1);
    ++calls;
    return 4;
}

static DLTensor view(int ndim, int code, int bits, int64_t *shape) {
    return (DLTensor){.data = selected, .device = {kDLCUDA, 5}, .ndim = ndim,
                      .dtype = {code, bits, 1}, .shape = shape};
}

int main(void) {
    int64_t flat[] = {1, 6144}, flat_scale[] = {1, 12};
    DLTensor input = view(2, kDLBfloat, 16, flat);
    DLTensor q = view(2, kDLFloat8_e4m3fn, 8, flat);
    DLTensor sf = view(2, kDLInt, 32, flat_scale);
    active = initial;
    arg_count = 3;
    assert(r5_moe_quantize(quant, set_stream, selected, &input, &q, &sf, NULL, -1) == 4);
    assert(calls == 1 && active == initial);
    int64_t w13[] = {32, 1024, 4096}, down[] = {32, 1024, 2048}, down_scale[] = {32, 1024, 4};
    int64_t counts[] = {32};
    input = view(3, kDLBfloat, 16, w13);
    q = view(3, kDLFloat8_e4m3fn, 8, down);
    sf = view(3, kDLInt, 32, down_scale);
    DLTensor mask = view(1, kDLInt, 32, counts);
    arg_count = 5;
    assert(r5_moe_quantize(quant, set_stream, selected, &input, &q, &sf, &mask, -1) == 4);
    --q.device.device_id;
    assert(r5_moe_quantize(quant, set_stream, selected, &input, &q, &sf, &mask, -1) == -1001);
    assert(calls == 2 && active == initial);
    puts("R5_NATIVE_MOE_QUANT_ABI PASS");
}
