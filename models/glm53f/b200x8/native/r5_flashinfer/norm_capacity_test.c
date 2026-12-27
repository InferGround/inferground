#define GLM53F_CAPACITY_ROWS 1024
#include <assert.h>
#include "norm.c"

static int calls, launches;
static void *active = (void *)128;
static int stream(int32_t type, int32_t rank, void *next, void **old) {
    assert(type == kDLCUDA && rank == 3);
    if (old) *old = active;
    active = next; ++calls;
    return 0;
}
static int fixture(void *object, const TVMFFIAny *args, int32_t count, TVMFFIAny *out) {
    assert(!object && count == 5 && out->type_index == kTVMFFINone && active == (void *)256);
    const DLTensor *x = args[0].v_ptr, *y = args[2].v_ptr;
    assert(x->shape[0] == y->shape[0] && x->shape[0] >= 65 && x->shape[0] <= 1024);
    assert(x->shape[1] == 2048 && y->shape[1] == 2048);
    assert(x->strides[0] == 2624 && y->strides[0] == 2048);
    assert(args[3].v_int64 == x->shape[0]);
    ++launches;
    return 0;
}
int main(void) {
    void *p[] = {(void *)1024, (void *)1152, (void *)1280};
    const int64_t strides[] = {2624, 2048};
    const int rows[] = {65, 127, 128, 511, 1024};
    assert(r5_norm_capacity_rows() == 1024);
    for (unsigned i = 0; i < sizeof(rows)/sizeof(rows[0]); ++i)
        assert(!r5_cute_bf16_norm(fixture, stream, (void *)256, p, 3, rows[i], 2048, strides, 1e-5, 0));
    assert(r5_cute_bf16_norm(fixture, stream, (void *)256, p, 3, 1025, 2048, strides, 1e-5, 0) == -1001);
    assert(calls == 10 && launches == 5 && active == (void *)128);
}
