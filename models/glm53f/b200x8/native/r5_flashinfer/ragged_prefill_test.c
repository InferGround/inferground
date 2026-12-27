#include <assert.h>
#include <stdio.h>
#include "sparse_mla.c"

static void *const original = (void *)(uintptr_t)16;
static void *const requested = (void *)(uintptr_t)32;
static void *current;
static int calls;
static const struct r5_ragged_prefill *fixture;

static int stream(int32_t kind, int32_t device, void *next, void **old) {
    assert(kind == kDLCUDA && device == 3);
    if (old) *old = current;
    current = next;
    return 0;
}

static int prefill(void *self, const TVMFFIAny *a, int32_t n, TVMFFIAny *result) {
    const int32_t kinds[] = {7, 7, 7, 7, 7, 7, 1, 1, 3, 3, 3, 1, 1, 7, 7, 1,
                             2, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1};
    assert(!self && current == requested && n == 32 && result->type_index == kTVMFFINone);
    for (int i = 0; i < n; ++i) assert(a[i].type_index == kinds[i]);
    const DLTensor *const tensors[] = {fixture->out, fixture->query, fixture->key,
        fixture->value, fixture->workspace, fixture->seq_lens};
    for (size_t i = 0; i < sizeof(tensors) / sizeof(tensors[0]); ++i) assert(a[i].v_ptr == tensors[i]);
    assert(a[6].v_int64 == 32 && a[7].v_int64 == 64 && a[8].v_float64 == 0.0625);
    assert(a[9].v_float64 == 1.0 && a[10].v_float64 == 1.0);
    assert(a[11].v_int64 == 2 && a[12].v_int64 == -1);
    assert(a[13].v_ptr == fixture->cu_query && a[14].v_ptr == fixture->cu_kv);
    assert(a[15].v_int64 == 148 && a[16].v_int64 == 0 && a[17].v_int64 == 1 &&
           a[18].v_int64 == 4096);
    for (int i = 28; i < n; ++i) assert(a[i].v_int64 == 0);
    ++calls;
    return 73;
}

static DLTensor view(int64_t *shape, int rank, uint8_t code, uint8_t bits) {
    return (DLTensor){.data = requested, .device = {kDLCUDA, 3}, .ndim = rank,
                      .dtype = {code, bits, 1}, .shape = shape};
}

int main(void) {
    int64_t q[] = {35, 64, 256}, kv[] = {67, 64, 256};
    int64_t scratch[] = {4096}, seq[] = {2}, offsets[] = {3};
    DLTensor a = view(q, 3, kDLBfloat, 16), o = a, k = view(kv, 3, kDLBfloat, 16), v = k;
    DLTensor w = view(scratch, 1, kDLUInt, 8), s = view(seq, 1, kDLInt, 32);
    DLTensor cq = view(offsets, 1, kDLInt, 32), ck = cq;
    const struct r5_ragged_prefill f = {&o, &a, &k, &v, &w, &s, &cq, &ck, 32, 64, 148, 0.0625};
    fixture = &f;
    current = original;
    assert(r5_flashinfer_ragged_prefill(prefill, stream, requested, &f) == 73);
    assert(current == original && calls == 1);
    --offsets[0];
    assert(r5_flashinfer_ragged_prefill(prefill, stream, requested, &f) == -1001);
    assert(current == original && calls == 1);
    puts("R5_FLASHINFER_RAGGED_PREFILL_ABI PASS");
}
