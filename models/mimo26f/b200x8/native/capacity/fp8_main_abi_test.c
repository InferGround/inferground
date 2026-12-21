// CPU-only invalid ABI checks: no accepted nonempty CUDA call.
#include "fp8_main.h"
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
static unsigned gates;
static void check(int actual,int expected) {
    ++gates;if(actual!=expected) {
        fprintf(stderr,"FP8 ABI gate %u: expected %d got %d\n",gates,expected,actual);exit(1);
    }
}
static Mimo26fDsaBuffer b(uintptr_t p,uint64_t n) {
    return (Mimo26fDsaBuffer){(void*)p,n};
}
static Mimo26fFp8Main valid(void) {
    return (Mimo26fFp8Main){(void*)16,16,1048576,
        b(0x10000000,16*64*256*2),b(0x20000000,16*576*2),
        b(0x30000000,16*512*2),b(0x40000000,16*64*512*2),
        b(0x50000000,16*8),b(0x100000000,1048576ull*64*4),
        b(0x60000000,16*64*576),b(0x70000000,16*576)};
}
int main(void) {
    _Static_assert(sizeof(Mimo26fFp8Main)==144,"FP8 main ABI");
    _Static_assert(offsetof(Mimo26fFp8Main,query)==16,"FP8 main buffer offset");
    check(mimo26f_capacity_fp8_main(NULL),IG_MIMO26F_FP8_GEOMETRY);
    check(mimo26f_capacity_fp8_main_preload(-1),IG_MIMO26F_FP8_GEOMETRY);
    check(mimo26f_capacity_fp8_main_preload(8),IG_MIMO26F_FP8_GEOMETRY);
    check(mimo26f_capacity_fp8_main_interleave(),1);
    Mimo26fFp8Main a={0};check(mimo26f_capacity_fp8_main(&a),0);
#define BAD(field,value,expected) do {a=valid();a.field=value;check(mimo26f_capacity_fp8_main(&a),expected);} while(0)
    BAD(stream,NULL,IG_MIMO26F_FP8_GEOMETRY);BAD(rows,1025,IG_MIMO26F_FP8_GEOMETRY);
    BAD(model_context,0,IG_MIMO26F_FP8_GEOMETRY);BAD(model_context,1048577,IG_MIMO26F_FP8_GEOMETRY);
#define BUFFER(field) BAD(field.bytes,1,IG_MIMO26F_FP8_EXTENT);BAD(field.data,NULL,IG_MIMO26F_FP8_EXTENT);BAD(field.data,(void*)1,IG_MIMO26F_FP8_EXTENT);BAD(field.data,(void*)(UINTPTR_MAX-15),IG_MIMO26F_FP8_EXTENT)
    BUFFER(query);BUFFER(kv_projection);BUFFER(latent);BUFFER(absorbed);
    BUFFER(positions);BUFFER(rope);BUFFER(query_output);BUFFER(kv_output);
#define ALIAS(field) BAD(field.data,(void*)0x10000000,IG_MIMO26F_FP8_ALIAS)
    ALIAS(kv_projection);ALIAS(latent);ALIAS(absorbed);ALIAS(positions);
    ALIAS(rope);ALIAS(query_output);ALIAS(kv_output);
    a=valid();check(mimo26f_capacity_fp8_main(&a),IG_MIMO26F_FP8_NOT_READY);
    printf("{\"verdict\":\"PASS_FP8_HOST_ABI\",\"gates\":%u,\"nonempty_gpu_calls\":0}\n",gates);
    return 0;
}
