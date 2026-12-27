// CPU-only full-row admission gates. No accepted nonempty GPU operation.
#include "absorbed_bmm.h"
/* The build's row bound (the library is built with -DHY4_CAPACITY_ROWS; qualified value 4,096). */
#ifndef HY4F_CAPACITY_ROWS
#define HY4F_CAPACITY_ROWS 1024
#endif
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
static unsigned gates;
static void check(int actual, int expected) {
    ++gates;
    if (actual != expected) {
        fprintf(stderr, "absorbed BMM gate %u: expected %d got %d\n", gates, expected, actual);
        exit(1);
    }
}
static Hy4fDsaBuffer buffer(uintptr_t p, uint64_t n) {
    return (Hy4fDsaBuffer){(void*)p, n};
}
static Hy4fCapacityBmm sample(unsigned rows, unsigned value) {
    uint64_t source = value ? 512 : 256, inner = value ? 512 : 192;
    uint64_t outer = value ? 256 : 512;
    return (Hy4fCapacityBmm){(void*)16, 0, rows, value, 0,
        buffer(0x10000000, rows * 64ull * source * 2),
        buffer(0x30000000, 64ull * inner * outer * 2),
        buffer(0x50000000, rows * 64ull * outer * 2)};
}
int main(void) {
    _Static_assert(sizeof(Hy4fCapacityBmm) == 72, "full-row BMM ABI");
    _Static_assert(offsetof(Hy4fCapacityBmm, input) == 24, "full-row BMM input offset");
    check(hy4f_capacity_absorb_bmm(NULL), HY4F_BMM_GEOMETRY);
    Hy4fCapacityBmm a = {0};
    check(hy4f_capacity_absorb_bmm(&a), 0);
    const unsigned rows[] = {1, 2, 3, 16, 64, 128, 1024};
    for (unsigned v = 0; v < 2; ++v) {
        for (unsigned i = 0; i < sizeof(rows)/sizeof(rows[0]); ++i) {
            a = sample(rows[i], v);
            check(hy4f_capacity_absorb_bmm(&a), HY4F_BMM_NOT_READY);
        }
#define BAD(field, value, code) do { a = sample(16, v); a.field = value;     check(hy4f_capacity_absorb_bmm(&a), code); } while (0)
        BAD(stream, NULL, HY4F_BMM_GEOMETRY);
        BAD(rank, 8, HY4F_BMM_GEOMETRY);
        BAD(rows, HY4F_CAPACITY_ROWS + 1, HY4F_BMM_GEOMETRY);
        BAD(value_path, 2, HY4F_BMM_GEOMETRY);
        BAD(reserved, 1, HY4F_BMM_GEOMETRY);
        BAD(input.bytes, 1, HY4F_BMM_EXTENT);
        BAD(weight.bytes, 1, HY4F_BMM_EXTENT);
        BAD(output.bytes, 1, HY4F_BMM_EXTENT);
        BAD(input.data, NULL, HY4F_BMM_EXTENT);
        BAD(output.data, (void*)8, HY4F_BMM_EXTENT);
        BAD(weight.data, (void*)(UINTPTR_MAX-15), HY4F_BMM_EXTENT);
        BAD(output.data, (void*)0x10000000, HY4F_BMM_ALIAS);
        BAD(output.data, (void*)0x30000000, HY4F_BMM_ALIAS);
        BAD(weight.data, (void*)0x10000000, HY4F_BMM_ALIAS);
#undef BAD
    }
    /* The BF16 bank preparation refuses before any CUDA call: null buffers, a rank outside 0..7, no
     * stream (the stream is checked before its device is queried). */
    {
        void *const w = (void *)0x10000000, *const k = (void *)0x30000000, *const s = (void *)16;
        void *const v = (void *)0x50000000;
        check(hy4f_mla_prepare_absorb_bf16(0, s, NULL, k, v), 1);
        check(hy4f_mla_prepare_absorb_bf16(0, s, w, NULL, v), 1);
        check(hy4f_mla_prepare_absorb_bf16(0, s, w, k, NULL), 1);
        check(hy4f_mla_prepare_absorb_bf16(8, s, w, k, v), 1);
        check(hy4f_mla_prepare_absorb_bf16(-1, s, w, k, v), 1);
        check(hy4f_mla_prepare_absorb_bf16(0, NULL, w, k, v), 1);
    }
    printf("{\"verdict\":\"PASS_ABSORBED_BMM_HOST_ABI\",\"gates\":%u,\"nonempty_gpu_calls\":0}\n", gates);
    return 0;
}
