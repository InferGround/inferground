#define IG_MIMO26F_CAPACITY_ROWS 1024
#include <assert.h>
#include "dense.c"

static int calls;
static int fixture(void *handle, const TVMFFIAny *args, int32_t count, TVMFFIAny *out) {
    assert(!handle && count == 12 && out->type_index == kTVMFFINone);
    const DLTensor *x = args[0].v_ptr, *s = args[1].v_ptr, *y = args[4].v_ptr;
    assert(x->shape[0] == y->shape[0] && x->shape[0] >= 65 && x->shape[0] <= 1024);
    assert(x->shape[1] == 6144 && y->shape[1] == 2624);
    assert(s->shape[0] == x->shape[0] && s->strides[1] == ((x->shape[0] + 3) & ~INT64_C(3)));
    ++calls;
    return 91;
}
int main(void) {
    char storage[5];
    void *p[] = {storage, storage+1, storage+2, storage+3, storage+4};
    const int rows[] = {65, 127, 128, 511, 1024};
    assert(r5_deepgemm_capacity_rows() == 1024);
    for (unsigned i = 0; i < sizeof(rows)/sizeof(rows[0]); ++i)
        assert(r5_deepgemm_dense(fixture, p, 7, rows[i], 2624, 6144) == 91);
    assert(r5_deepgemm_dense(fixture, p, 7, 1025, 2624, 6144) == -1001);
    assert(r5_deepgemm_dense(fixture, p, 7, 0, 2624, 6144) == -1001);
    assert(calls == 5);
}
