// CPU-only negative ABI checks; no accepted nonempty GPU call.
#include "main_mla.h"
#include <stdio.h>
#include <stdlib.h>
static unsigned gates;
static void check(int actual,int expected){++gates;if(actual!=expected){fprintf(stderr,"main ABI gate %u: expected %d got %d\n",gates,expected,actual);exit(1);}}
static Glm53fDsaBuffer b(uintptr_t p,uint64_t n){return (Glm53fDsaBuffer){(void*)p,n};}
static Glm53fMainRope rope(void){return (Glm53fMainRope){(void*)16,16,1048576,
    b(0x10000000,16*64*256*2),b(0x20000000,16*576*2),b(0x30000000,16*8),b(0x100000000,1048576ull*64*4)};}
static Glm53fMainConcat concat(void){return (Glm53fMainConcat){(void*)16,16,0,
    b(0x10000000,16*64*512*2),b(0x20000000,16*64*256*2),b(0x30000000,16*64*576*2)};}
static Glm53fMainStore store(void){return (Glm53fMainStore){(void*)16,16,8192,2,0,512,576,
    b(0x10000000,16*512*2),b(0x20000000,16*576*2),b(0x30000000,16*8),b(0x40000000,8192*576*2),b(0x50000000,4)};}
static Glm53fMainGather gather(void){return (Glm53fMainGather){(void*)16,16,8192,2,0,
    b(0x10000000,16*8),b(0x20000000,8192*576*2),b(0x30000000,16*576*2),b(0x40000000,4)};}
int main(void){
    _Static_assert(sizeof(Glm53fMainRope)==80,"main rope ABI");
    _Static_assert(sizeof(Glm53fMainConcat)==64,"main concat ABI");
    _Static_assert(sizeof(Glm53fMainStore)==120,"main store ABI");
    _Static_assert(sizeof(Glm53fMainGather)==88,"main gather ABI");
    check(glm53f_capacity_main_rope(NULL),GLM53F_MAIN_GEOMETRY);
    check(glm53f_capacity_main_concat(NULL),GLM53F_MAIN_GEOMETRY);
    check(glm53f_capacity_main_store(NULL),GLM53F_MAIN_GEOMETRY);
    check(glm53f_capacity_main_gather(NULL),GLM53F_MAIN_GEOMETRY);
    check(glm53f_capacity_main_preload(-1),GLM53F_MAIN_GEOMETRY);
    Glm53fMainRope q={0};Glm53fMainConcat c={0};Glm53fMainStore s={0};Glm53fMainGather g={0};
    check(glm53f_capacity_main_rope(&q),0);check(glm53f_capacity_main_concat(&c),0);
    check(glm53f_capacity_main_store(&s),0);check(glm53f_capacity_main_gather(&g),0);
#define BAD(v,init,call,field,value,status) do{v=init();v.field=value;check(call(&v),status);}while(0)
#define Q(f,v,s) BAD(q,rope,glm53f_capacity_main_rope,f,v,s)
#define C(f,v,s) BAD(c,concat,glm53f_capacity_main_concat,f,v,s)
#define S(f,v,e) BAD(s,store,glm53f_capacity_main_store,f,v,e)
#define G(f,v,s) BAD(g,gather,glm53f_capacity_main_gather,f,v,s)
    Q(stream,NULL,GLM53F_MAIN_GEOMETRY);Q(rows,1025,GLM53F_MAIN_GEOMETRY);
    Q(model_context,0,GLM53F_MAIN_GEOMETRY);Q(model_context,1048577,GLM53F_MAIN_GEOMETRY);
    Q(query.bytes,1,GLM53F_MAIN_EXTENT);Q(kv_projection.bytes,1,GLM53F_MAIN_EXTENT);
    Q(rope.bytes,1,GLM53F_MAIN_EXTENT);Q(positions.data,(void*)1,GLM53F_MAIN_EXTENT);
    Q(kv_projection.data,(void*)0x10000000,GLM53F_MAIN_ALIAS);
    Q(rope.data,(void*)(UINTPTR_MAX-15),GLM53F_MAIN_EXTENT);
    C(rows,1025,GLM53F_MAIN_GEOMETRY);C(reserved,1,GLM53F_MAIN_GEOMETRY);
    C(absorbed.bytes,1,GLM53F_MAIN_EXTENT);C(query.bytes,1,GLM53F_MAIN_EXTENT);
    C(output.bytes,1,GLM53F_MAIN_EXTENT);C(output.data,(void*)0x10000000,GLM53F_MAIN_ALIAS);
    S(latent_stride,511,GLM53F_MAIN_GEOMETRY);S(rope_stride,63,GLM53F_MAIN_GEOMETRY);
    S(rope_stride,1048577,GLM53F_MAIN_GEOMETRY);S(cache_tokens,1048577,GLM53F_MAIN_GEOMETRY);
    S(element_bytes,4,GLM53F_MAIN_GEOMETRY);S(reserved,1,GLM53F_MAIN_GEOMETRY);
    S(cache.bytes,1,GLM53F_MAIN_EXTENT);S(locations.bytes,1,GLM53F_MAIN_EXTENT);
    S(status.bytes,1,GLM53F_MAIN_EXTENT);S(cache.data,(void*)0x10000000,GLM53F_MAIN_ALIAS);
    S(status.data,(void*)0x20000000,GLM53F_MAIN_ALIAS);
    G(element_bytes,0,GLM53F_MAIN_GEOMETRY);G(cache_tokens,0,GLM53F_MAIN_GEOMETRY);
    G(rows,1025,GLM53F_MAIN_GEOMETRY);G(reserved,1,GLM53F_MAIN_GEOMETRY);
    G(output.bytes,1,GLM53F_MAIN_EXTENT);G(locations.data,NULL,GLM53F_MAIN_EXTENT);
    G(status.bytes,0,GLM53F_MAIN_EXTENT);G(output.data,(void*)0x20000000,GLM53F_MAIN_ALIAS);
    printf("{\"verdict\":\"PASS_HOST_ABI\",\"gates\":%u,\"nonempty_gpu_calls\":0}\n",gates);return 0;
}
