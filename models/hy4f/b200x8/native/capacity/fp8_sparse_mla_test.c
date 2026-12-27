#include <assert.h>
#include <stdio.h>
#include "fp8_sparse_mla.c"

/* The engine's #[repr(C)] Decode (hy4f-engine r5_native_mla.rs) pins the same layout. */
_Static_assert(sizeof(struct r5_mla_decode) == 96, "the decode argument struct is 96 bytes");
_Static_assert(offsetof(struct r5_mla_decode, sinks) == 88, "the sinks pointer follows the BF16 layout");

static void *const first = (void *)(uintptr_t)16;
static void *const work = (void *)(uintptr_t)32;
static void *current;
static const struct r5_mla_decode *fixture;
static int entry_calls;
static int set_calls;
static int restore_fails;

static int fake_stream(int32_t type, int32_t device, void *stream, void **previous) {
    assert(type == kDLCUDA && device == 3);
    ++set_calls;
    if (previous) *previous = current;
    if (restore_fails && stream == first) return 1;
    current = stream;
    return 0;
}

static int fake_decode(void *self, const TVMFFIAny *a, int32_t n, TVMFFIAny *result) {
    const int32_t kinds[] = {
        7, 0, 7, 7, 7, 7, 7, 7, 7, 1, 1, 3, 3, 3, 1, 1, 1, 1,
        1, 1, 2, 1, 7, 0, 0, 0, 0, 2, 0, 3, 1, 1, 2, 0, 1, 0,
    };
    assert(!self && current == work && n == 36 && result->type_index == kTVMFFINone);
    for (int i = 0; i < n; ++i) assert(a[i].type_index == kinds[i]);
    assert(a[0].v_ptr == fixture->out && a[2].v_ptr == fixture->query);
    assert(a[3].v_ptr == fixture->kv && a[4].v_ptr == fixture->kv);
    assert(a[5].v_ptr == fixture->workspace && a[6].v_ptr == fixture->counter);
    assert(a[7].v_ptr == fixture->tables && a[8].v_ptr == fixture->seq_lens);
    assert(a[22].v_ptr == fixture->sinks);
    assert(a[9].v_int64 == 1 && a[10].v_int64 == 64);
    assert(a[11].v_float64 == 0.0625 && a[12].v_float64 == 1.0 && a[13].v_float64 == -1.0);
    assert(a[14].v_int64 == -1 && a[15].v_int64 == 0 && a[16].v_int64 == 2 && a[17].v_int64 == -1);
    assert(a[18].v_int64 == 64 && a[19].v_int64 == 148 && a[20].v_int64 == 1);
    assert(a[21].v_int64 == 32768 && a[27].v_int64 == 1 && a[29].v_float64 == 1.0);
    assert(a[30].v_int64 == 0 && a[31].v_int64 == 0 && a[32].v_int64 == 0 && a[34].v_int64 == 0);
    ++entry_calls;
    return 19;
}

static DLTensor view(int64_t *shape, int rank, uint8_t code, uint8_t bits) {
    return (DLTensor){.data = (void *)(uintptr_t)64, .device = {kDLCUDA, 3}, .ndim = rank,
                      .dtype = {code, bits, 1}, .shape = shape};
}

int main(void) {
    int64_t o[] = {2, 1, 64, 512};
    int64_t q[] = {2, 64, 576};
    int64_t kv[] = {2, 1, 64, 576};
    int64_t tables[] = {2, 1, 64};
    int64_t workspace[] = {32768};
    int64_t counters[] = {1024};
    int64_t seq_lens[] = {2};
    int64_t sinks[] = {64};
    DLTensor t[] = {
        view(o, 4, kDLBfloat, 16), view(q, 3, kDLFloat8_e4m3fn, 8), view(kv, 4, kDLFloat8_e4m3fn, 8),
        view(workspace, 1, kDLUInt, 8), view(counters, 1, kDLUInt, 8),
        view(tables, 3, kDLInt, 32), view(seq_lens, 1, kDLInt, 32), view(sinks, 1, kDLFloat, 32),
    };
    struct r5_mla_decode p = {&t[0], &t[1], &t[2], &t[3], &t[4], &t[5], &t[6], 64, 148, 0.0625, 1, &t[7]};
    fixture = &p;
    current = first;
    assert(hy4f_capacity_sparse_mla_fp8(fake_decode, fake_stream, work, &p) == 19);
    assert(set_calls == 2 && entry_calls == 1 && current == first);
    ++t[6].device.device_id;
    assert(hy4f_capacity_sparse_mla_fp8(fake_decode, fake_stream, work, &p) == -1001);
    --t[6].device.device_id;
    --tables[2];
    assert(hy4f_capacity_sparse_mla_fp8(fake_decode, fake_stream, work, &p) == -1001);
    ++tables[2];
    assert(set_calls == 2 && entry_calls == 1 && current == first);
    t[1].dtype.code=kDLBfloat;t[1].dtype.bits=16;
    assert(hy4f_capacity_sparse_mla_fp8(fake_decode,fake_stream,work,&p)==-1001);
    t[1].dtype.code=kDLFloat8_e4m3fn;t[1].dtype.bits=8;
    t[1].dtype.code=kDLFloat8_e4m3;
    assert(hy4f_capacity_sparse_mla_fp8(fake_decode,fake_stream,work,&p)==-1001);
    t[1].dtype.code=kDLFloat8_e4m3fn;
    t[2].dtype.code=kDLBfloat;t[2].dtype.bits=16;
    assert(hy4f_capacity_sparse_mla_fp8(fake_decode,fake_stream,work,&p)==-1001);
    t[2].dtype.code=kDLFloat8_e4m3fn;t[2].dtype.bits=8;
    t[0].dtype.code=kDLFloat8_e4m3fn;t[0].dtype.bits=8;
    assert(hy4f_capacity_sparse_mla_fp8(fake_decode,fake_stream,work,&p)==-1001);
    t[0].dtype.code=kDLBfloat;t[0].dtype.bits=16;
    assert(set_calls==2 && entry_calls==1 && current==first);
    // The sinks are required: none, another dtype, another length or another rank is refused.
    p.sinks = NULL;
    assert(hy4f_capacity_sparse_mla_fp8(fake_decode, fake_stream, work, &p) == -1001);
    p.sinks = &t[7];
    t[7].dtype.code = kDLBfloat; t[7].dtype.bits = 16;
    assert(hy4f_capacity_sparse_mla_fp8(fake_decode, fake_stream, work, &p) == -1001);
    t[7].dtype.code = kDLFloat; t[7].dtype.bits = 32;
    sinks[0] = 63;
    assert(hy4f_capacity_sparse_mla_fp8(fake_decode, fake_stream, work, &p) == -1001);
    sinks[0] = 64;
    int64_t sinks2[] = {1, 64};
    t[7].shape = sinks2; t[7].ndim = 2;
    assert(hy4f_capacity_sparse_mla_fp8(fake_decode, fake_stream, work, &p) == -1001);
    t[7].shape = sinks; t[7].ndim = 1;
    ++t[7].device.device_id;
    assert(hy4f_capacity_sparse_mla_fp8(fake_decode, fake_stream, work, &p) == -1001);
    --t[7].device.device_id;
    assert(set_calls == 2 && entry_calls == 1 && current == first);
    kv[2] = 1;
    assert(hy4f_capacity_sparse_mla_fp8(fake_decode, fake_stream, work, &p) == -1001);
    kv[2] = 32;
    restore_fails = 1;
    assert(hy4f_capacity_sparse_mla_fp8(fake_decode, fake_stream, work, &p) == -1003);
    assert(set_calls == 4 && entry_calls == 2);
    puts("CAPACITY_FP8_MLA_36_ARGUMENT_ABI_WITH_SINKS PASS");
}
