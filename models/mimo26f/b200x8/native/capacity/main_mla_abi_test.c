// CPU-only negative ABI checks; no accepted nonempty GPU call.
#include "main_mla.h"
#include <stdio.h>
#include <stdlib.h>
static unsigned gates;
static void check(int actual,int expected){++gates;if(actual!=expected){fprintf(stderr,"main ABI gate %u: expected %d got %d\n",gates,expected,actual);exit(1);}}
static Mimo26fDsaBuffer b(uintptr_t p,uint64_t n){return (Mimo26fDsaBuffer){(void*)p,n};}
static Mimo26fMainRope rope(void){return (Mimo26fMainRope){(void*)16,16,1048576,
    b(0x10000000,16*64*256*2),b(0x20000000,16*576*2),b(0x30000000,16*8),b(0x100000000,1048576ull*64*4)};}
static Mimo26fMainConcat concat(void){return (Mimo26fMainConcat){(void*)16,16,0,
    b(0x10000000,16*64*512*2),b(0x20000000,16*64*256*2),b(0x30000000,16*64*576*2)};}
static Mimo26fMainStore store(void){return (Mimo26fMainStore){(void*)16,16,8192,2,0,512,576,
    b(0x10000000,16*512*2),b(0x20000000,16*576*2),b(0x30000000,16*8),b(0x40000000,8192*576*2),b(0x50000000,4)};}
static Mimo26fMainGather gather(void){return (Mimo26fMainGather){(void*)16,16,8192,2,0,
    b(0x10000000,16*8),b(0x20000000,8192*576*2),b(0x30000000,16*576*2),b(0x40000000,4)};}
int main(void){
    _Static_assert(sizeof(Mimo26fMainRope)==80,"main rope ABI");
    _Static_assert(sizeof(Mimo26fMainConcat)==64,"main concat ABI");
    _Static_assert(sizeof(Mimo26fMainStore)==120,"main store ABI");
    _Static_assert(sizeof(Mimo26fMainGather)==88,"main gather ABI");
    check(mimo26f_capacity_main_rope(NULL),IG_MIMO26F_MAIN_GEOMETRY);
    check(mimo26f_capacity_main_concat(NULL),IG_MIMO26F_MAIN_GEOMETRY);
    check(mimo26f_capacity_main_store(NULL),IG_MIMO26F_MAIN_GEOMETRY);
    check(mimo26f_capacity_main_gather(NULL),IG_MIMO26F_MAIN_GEOMETRY);
    check(mimo26f_capacity_main_preload(-1),IG_MIMO26F_MAIN_GEOMETRY);
    Mimo26fMainRope q={0};Mimo26fMainConcat c={0};Mimo26fMainStore s={0};Mimo26fMainGather g={0};
    check(mimo26f_capacity_main_rope(&q),0);check(mimo26f_capacity_main_concat(&c),0);
    check(mimo26f_capacity_main_store(&s),0);check(mimo26f_capacity_main_gather(&g),0);
#define BAD(v,init,call,field,value,status) do{v=init();v.field=value;check(call(&v),status);}while(0)
#define Q(f,v,s) BAD(q,rope,mimo26f_capacity_main_rope,f,v,s)
#define C(f,v,s) BAD(c,concat,mimo26f_capacity_main_concat,f,v,s)
#define S(f,v,e) BAD(s,store,mimo26f_capacity_main_store,f,v,e)
#define G(f,v,s) BAD(g,gather,mimo26f_capacity_main_gather,f,v,s)
    Q(stream,NULL,IG_MIMO26F_MAIN_GEOMETRY);Q(rows,1025,IG_MIMO26F_MAIN_GEOMETRY);
    Q(model_context,0,IG_MIMO26F_MAIN_GEOMETRY);Q(model_context,1048577,IG_MIMO26F_MAIN_GEOMETRY);
    Q(query.bytes,1,IG_MIMO26F_MAIN_EXTENT);Q(kv_projection.bytes,1,IG_MIMO26F_MAIN_EXTENT);
    Q(rope.bytes,1,IG_MIMO26F_MAIN_EXTENT);Q(positions.data,(void*)1,IG_MIMO26F_MAIN_EXTENT);
    Q(kv_projection.data,(void*)0x10000000,IG_MIMO26F_MAIN_ALIAS);
    Q(rope.data,(void*)(UINTPTR_MAX-15),IG_MIMO26F_MAIN_EXTENT);
    C(rows,1025,IG_MIMO26F_MAIN_GEOMETRY);C(reserved,1,IG_MIMO26F_MAIN_GEOMETRY);
    C(absorbed.bytes,1,IG_MIMO26F_MAIN_EXTENT);C(query.bytes,1,IG_MIMO26F_MAIN_EXTENT);
    C(output.bytes,1,IG_MIMO26F_MAIN_EXTENT);C(output.data,(void*)0x10000000,IG_MIMO26F_MAIN_ALIAS);
    S(latent_stride,511,IG_MIMO26F_MAIN_GEOMETRY);S(rope_stride,63,IG_MIMO26F_MAIN_GEOMETRY);
    S(rope_stride,1048577,IG_MIMO26F_MAIN_GEOMETRY);S(cache_tokens,1048577,IG_MIMO26F_MAIN_GEOMETRY);
    S(element_bytes,4,IG_MIMO26F_MAIN_GEOMETRY);S(reserved,1,IG_MIMO26F_MAIN_GEOMETRY);
    S(cache.bytes,1,IG_MIMO26F_MAIN_EXTENT);S(locations.bytes,1,IG_MIMO26F_MAIN_EXTENT);
    S(status.bytes,1,IG_MIMO26F_MAIN_EXTENT);S(cache.data,(void*)0x10000000,IG_MIMO26F_MAIN_ALIAS);
    S(status.data,(void*)0x20000000,IG_MIMO26F_MAIN_ALIAS);
    G(element_bytes,0,IG_MIMO26F_MAIN_GEOMETRY);G(cache_tokens,0,IG_MIMO26F_MAIN_GEOMETRY);
    G(rows,1025,IG_MIMO26F_MAIN_GEOMETRY);G(reserved,1,IG_MIMO26F_MAIN_GEOMETRY);
    G(output.bytes,1,IG_MIMO26F_MAIN_EXTENT);G(locations.data,NULL,IG_MIMO26F_MAIN_EXTENT);
    G(status.bytes,0,IG_MIMO26F_MAIN_EXTENT);G(output.data,(void*)0x20000000,IG_MIMO26F_MAIN_ALIAS);
    printf("{\"verdict\":\"PASS_HOST_ABI\",\"gates\":%u,\"nonempty_gpu_calls\":0}\n",gates);return 0;
}
