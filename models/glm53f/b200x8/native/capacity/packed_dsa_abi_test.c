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
static Glm53fDsaBuffer buffer(uintptr_t address, uint64_t bytes) {
    return (Glm53fDsaBuffer){(void*)address, bytes};
}
static Glm53fDsaK key_args(void) {
    return (Glm53fDsaK){.stream=(void*)16, .rows=16, .model_context=1048576, .cache_tokens=128,
        .projection=buffer(0x10000000,16*160*2), .cache=buffer(0x20000000,128*132),
        .locations=buffer(0x30000000,16*8), .positions=buffer(0x40000000,16*8),
        .gamma=buffer(0x50000000,512), .beta=buffer(0x60000000,512),
        .rope=buffer(0x100000000,UINT64_C(1048576)*64*4)};
}
static Glm53fDsaQ query_args(void) {
    return (Glm53fDsaQ){.stream=(void*)16, .rows=16, .model_context=1048576,
        .query=buffer(0x10000000,16*32*128*2), .gates=buffer(0x20000000,16*160*2),
        .positions=buffer(0x30000000,16*8), .rope=buffer(0x100000000,UINT64_C(1048576)*64*4),
        .query_fp8=buffer(0x40000000,16*32*128), .weights_f32=buffer(0x50000000,16*32*4)};
}
int main(void) {
    _Static_assert(sizeof(void*) == 8, "The ABI requires 64-bit pointers");
    _Static_assert(sizeof(Glm53fDsaBuffer) == 16, "Incorrect buffer ABI");
    _Static_assert(sizeof(Glm53fDsaK) == 136, "Incorrect K ABI");
    _Static_assert(sizeof(Glm53fDsaQ) == 112, "Incorrect Q ABI");
    _Static_assert(offsetof(Glm53fDsaK, projection) == 24, "Incorrect K argument offset");
    check(glm53f_capacity_dsa_k(NULL),GLM53F_DSA_GEOMETRY);
    check(glm53f_capacity_dsa_q(NULL),GLM53F_DSA_GEOMETRY);
    check(glm53f_capacity_dsa_k_preload(-1),GLM53F_DSA_GEOMETRY);
    check(glm53f_capacity_dsa_q_preload(8),GLM53F_DSA_GEOMETRY);
    Glm53fDsaK k = {0}; Glm53fDsaQ q = {0};
    check(glm53f_capacity_dsa_k(&k),0); check(glm53f_capacity_dsa_q(&q),0);
#define K_BAD(field,value,status) do { k=key_args(); k.field=value; check(glm53f_capacity_dsa_k(&k),status); } while (0)
#define Q_BAD(field,value,status) do { q=query_args(); q.field=value; check(glm53f_capacity_dsa_q(&q),status); } while (0)
    K_BAD(stream,NULL,GLM53F_DSA_GEOMETRY);
    K_BAD(rows,1025,GLM53F_DSA_GEOMETRY);
    K_BAD(model_context,0,GLM53F_DSA_GEOMETRY);
    K_BAD(model_context,1048577,GLM53F_DSA_GEOMETRY);
    K_BAD(cache_tokens,0,GLM53F_DSA_GEOMETRY);
    K_BAD(cache_tokens,127,GLM53F_DSA_GEOMETRY);
    K_BAD(cache_tokens,16*1048576+64,GLM53F_DSA_GEOMETRY);
    K_BAD(rows,129,GLM53F_DSA_GEOMETRY);
    K_BAD(reserved,1,GLM53F_DSA_GEOMETRY);
    K_BAD(cache.bytes,1,GLM53F_DSA_EXTENT);
    K_BAD(projection.bytes,1,GLM53F_DSA_EXTENT);
    K_BAD(locations.data,(void*)1,GLM53F_DSA_EXTENT);
    K_BAD(positions.bytes,0,GLM53F_DSA_EXTENT);
    K_BAD(rope.bytes,64,GLM53F_DSA_EXTENT);
    K_BAD(gamma.data,(void*)0x20000000,GLM53F_DSA_ALIAS);
    K_BAD(beta.data,(void*)(UINTPTR_MAX-15),GLM53F_DSA_EXTENT);
    Q_BAD(stream,NULL,GLM53F_DSA_GEOMETRY);
    Q_BAD(rows,1025,GLM53F_DSA_GEOMETRY);
    Q_BAD(model_context,1048577,GLM53F_DSA_GEOMETRY);
    Q_BAD(query.bytes,1,GLM53F_DSA_EXTENT);
    Q_BAD(gates.bytes,1,GLM53F_DSA_EXTENT);
    Q_BAD(positions.data,NULL,GLM53F_DSA_EXTENT);
    Q_BAD(rope.bytes,1,GLM53F_DSA_EXTENT);
    Q_BAD(query_fp8.bytes,1,GLM53F_DSA_EXTENT);
    Q_BAD(weights_f32.data,(void*)0x40000000,GLM53F_DSA_ALIAS);
    Q_BAD(query_fp8.data,(void*)0x10000000,GLM53F_DSA_ALIAS);
    Q_BAD(weights_f32.data,(void*)(UINTPTR_MAX-3),GLM53F_DSA_EXTENT);
    printf("{\"verdict\":\"PASS_HOST_ABI\",\"gates\":%u,\"nonempty_gpu_calls\":0}\n",gates);
    return 0;
}
