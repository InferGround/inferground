// CPU-only negative ABI checks. No accepted nonempty call is submitted.
#include "packed_dsa.h"
#include <stdio.h>
#include <stdlib.h>

static unsigned gates;
static void check(int actual, int expected) {
    ++gates;
    if (actual != expected) {
        fprintf(stderr, "ABI gate %u: expected %d, got %d\n", gates, expected, actual);
        exit(1);
    }
}
static Mimo26fDsaBuffer buffer(uintptr_t address, uint64_t bytes) {
    return (Mimo26fDsaBuffer){(void*)address, bytes};
}
static Mimo26fDsaK key_args(void) {
    return (Mimo26fDsaK){.stream=(void*)16, .rows=16, .model_context=1048576, .cache_tokens=128,
        .projection=buffer(0x10000000,16*160*2), .cache=buffer(0x20000000,128*132),
        .locations=buffer(0x30000000,16*8), .positions=buffer(0x40000000,16*8),
        .gamma=buffer(0x50000000,512), .beta=buffer(0x60000000,512),
        .rope=buffer(0x100000000,UINT64_C(1048576)*64*4)};
}
static Mimo26fDsaQ query_args(void) {
    return (Mimo26fDsaQ){.stream=(void*)16, .rows=16, .model_context=1048576,
        .query=buffer(0x10000000,16*32*128*2), .gates=buffer(0x20000000,16*160*2),
        .positions=buffer(0x30000000,16*8), .rope=buffer(0x100000000,UINT64_C(1048576)*64*4),
        .query_fp8=buffer(0x40000000,16*32*128), .weights_f32=buffer(0x50000000,16*32*4)};
}
int main(void) {
    _Static_assert(sizeof(void*) == 8, "The ABI requires 64-bit pointers");
    _Static_assert(sizeof(Mimo26fDsaBuffer) == 16, "Incorrect buffer ABI");
    _Static_assert(sizeof(Mimo26fDsaK) == 136, "Incorrect K ABI");
    _Static_assert(sizeof(Mimo26fDsaQ) == 112, "Incorrect Q ABI");
    _Static_assert(offsetof(Mimo26fDsaK, projection) == 24, "Incorrect K argument offset");
    check(mimo26f_capacity_dsa_k(NULL),IG_MIMO26F_DSA_GEOMETRY);
    check(mimo26f_capacity_dsa_q(NULL),IG_MIMO26F_DSA_GEOMETRY);
    check(mimo26f_capacity_dsa_k_preload(-1),IG_MIMO26F_DSA_GEOMETRY);
    check(mimo26f_capacity_dsa_q_preload(8),IG_MIMO26F_DSA_GEOMETRY);
    Mimo26fDsaK k = {0}; Mimo26fDsaQ q = {0};
    check(mimo26f_capacity_dsa_k(&k),0); check(mimo26f_capacity_dsa_q(&q),0);
#define K_BAD(field,value,status) do { k=key_args(); k.field=value; check(mimo26f_capacity_dsa_k(&k),status); } while (0)
#define Q_BAD(field,value,status) do { q=query_args(); q.field=value; check(mimo26f_capacity_dsa_q(&q),status); } while (0)
    K_BAD(stream,NULL,IG_MIMO26F_DSA_GEOMETRY);
    K_BAD(rows,1025,IG_MIMO26F_DSA_GEOMETRY);
    K_BAD(model_context,0,IG_MIMO26F_DSA_GEOMETRY);
    K_BAD(model_context,1048577,IG_MIMO26F_DSA_GEOMETRY);
    K_BAD(cache_tokens,0,IG_MIMO26F_DSA_GEOMETRY);
    K_BAD(cache_tokens,127,IG_MIMO26F_DSA_GEOMETRY);
    K_BAD(cache_tokens,16*1048576+64,IG_MIMO26F_DSA_GEOMETRY);
    K_BAD(rows,129,IG_MIMO26F_DSA_GEOMETRY);
    K_BAD(reserved,1,IG_MIMO26F_DSA_GEOMETRY);
    K_BAD(cache.bytes,1,IG_MIMO26F_DSA_EXTENT);
    K_BAD(projection.bytes,1,IG_MIMO26F_DSA_EXTENT);
    K_BAD(locations.data,(void*)1,IG_MIMO26F_DSA_EXTENT);
    K_BAD(positions.bytes,0,IG_MIMO26F_DSA_EXTENT);
    K_BAD(rope.bytes,64,IG_MIMO26F_DSA_EXTENT);
    K_BAD(gamma.data,(void*)0x20000000,IG_MIMO26F_DSA_ALIAS);
    K_BAD(beta.data,(void*)(UINTPTR_MAX-15),IG_MIMO26F_DSA_EXTENT);
    Q_BAD(stream,NULL,IG_MIMO26F_DSA_GEOMETRY);
    Q_BAD(rows,1025,IG_MIMO26F_DSA_GEOMETRY);
    Q_BAD(model_context,1048577,IG_MIMO26F_DSA_GEOMETRY);
    Q_BAD(query.bytes,1,IG_MIMO26F_DSA_EXTENT);
    Q_BAD(gates.bytes,1,IG_MIMO26F_DSA_EXTENT);
    Q_BAD(positions.data,NULL,IG_MIMO26F_DSA_EXTENT);
    Q_BAD(rope.bytes,1,IG_MIMO26F_DSA_EXTENT);
    Q_BAD(query_fp8.bytes,1,IG_MIMO26F_DSA_EXTENT);
    Q_BAD(weights_f32.data,(void*)0x40000000,IG_MIMO26F_DSA_ALIAS);
    Q_BAD(query_fp8.data,(void*)0x10000000,IG_MIMO26F_DSA_ALIAS);
    Q_BAD(weights_f32.data,(void*)(UINTPTR_MAX-3),IG_MIMO26F_DSA_EXTENT);
    printf("{\"verdict\":\"PASS_HOST_ABI\",\"gates\":%u,\"nonempty_gpu_calls\":0}\n",gates);
    return 0;
}
