// CPU ABI checks for the paged decode scorer: only invalid calls or the cold-state refusal.
#include "mqa_paged.h"
#include "mqa_score.h"
#include <stdio.h>
#include <stdlib.h>
static unsigned gates;
static void check(int value,int expected){++gates;if(value!=expected){fprintf(stderr,"MQA_PAGED_ABI_FAIL gate=%u got=%d expected=%d\n",gates,value,expected);exit(1);}}
static Hy4fDsaBuffer buffer(uintptr_t p,uint64_t n){return (Hy4fDsaBuffer){(void*)p,n};}
static Hy4fMqaPaged valid(void){
    return (Hy4fMqaPaged){.stream=(void*)16,.rows=2,.max_context=9000,.page_stride=141,.cache_pages=300,
        .logits_budget_bytes=hy4f_capacity_mqa_paged_logits_bytes(2,9000),
        .query_fp8=buffer(0x10000000,2*32*128),.head_weights_f32=buffer(0x20000000,2*32*4),
        .context_lens_i32=buffer(0x30000000,8),.page_table_i32=buffer(0x40000000,2*141*4),
        .cache=buffer(0x50000000,300*8448),.schedule_i32=buffer(0x70000000,hy4f_capacity_mqa_paged_schedule_bytes()),
        .logits_f32=buffer(0x80000000,hy4f_capacity_mqa_paged_logits_bytes(2,9000))};
}
int main(void){
    _Static_assert(sizeof(Hy4fMqaPaged)==144,"Incorrect paged score ABI");
    _Static_assert(offsetof(Hy4fMqaPaged,query_fp8)==32,"Incorrect paged score buffer offset");
    check(hy4f_capacity_mqa_paged_preload(-1),HY4F_DSA_GEOMETRY);
    check(hy4f_capacity_mqa_paged_preload(8),HY4F_DSA_GEOMETRY);
    check(hy4f_capacity_mqa_paged(NULL),HY4F_DSA_GEOMETRY);
    Hy4fMqaPaged a={0};check(hy4f_capacity_mqa_paged(&a),0);
    a=valid();check(hy4f_capacity_mqa_paged(&a),HY4F_MQA_NOT_PRELOADED);
    check(hy4f_capacity_mqa_paged_logits_stride(0),0);
    check(hy4f_capacity_mqa_paged_logits_stride(1),256);
    check(hy4f_capacity_mqa_paged_logits_stride(256),256);
    check(hy4f_capacity_mqa_paged_logits_stride(257),512);
    check(hy4f_capacity_mqa_paged_logits_stride(9000),9216);
    check(hy4f_capacity_mqa_paged_logits_stride(1048576),1048576);
    check(hy4f_capacity_mqa_paged_logits_stride(1048577),0);
    check((int)hy4f_capacity_mqa_paged_logits_bytes(32,9000),32*9216*4);
    check((int)hy4f_capacity_mqa_paged_logits_bytes(149,1),0);
    check((int)hy4f_capacity_mqa_paged_schedule_bytes(),1192);
    check(hy4f_capacity_mqa_paged_shared_bytes()==220160,1);
#define BAD(field,value,want) do{a=valid();a.field=value;check(hy4f_capacity_mqa_paged(&a),want);}while(0)
    BAD(stream,NULL,HY4F_DSA_GEOMETRY);
    BAD(rows,149,HY4F_DSA_GEOMETRY);
    BAD(max_context,0,HY4F_DSA_GEOMETRY);
    BAD(max_context,1048577,HY4F_DSA_GEOMETRY);
    BAD(page_stride,140,HY4F_DSA_GEOMETRY);
    BAD(page_stride,16385,HY4F_DSA_GEOMETRY);
    BAD(cache_pages,0,HY4F_DSA_GEOMETRY);
    BAD(logits_budget_bytes,0,HY4F_DSA_EXTENT);
    BAD(logits_f32.bytes,2*9216*4-1,HY4F_DSA_EXTENT);
    BAD(schedule_i32.bytes,1191,HY4F_DSA_EXTENT);
    BAD(schedule_i32.data,(void*)0x80000000,HY4F_DSA_ALIAS);
    BAD(query_fp8.bytes,2*32*128-1,HY4F_DSA_EXTENT);
    BAD(query_fp8.data,(void*)0x10000008,HY4F_DSA_EXTENT);
    BAD(head_weights_f32.bytes,1,HY4F_DSA_EXTENT);
    BAD(context_lens_i32.data,(void*)0x30000002,HY4F_DSA_EXTENT);
    BAD(page_table_i32.bytes,2*141*4-1,HY4F_DSA_EXTENT);
    BAD(cache.bytes,300*8448-1,HY4F_DSA_EXTENT);
    BAD(cache.data,(void*)(UINTPTR_MAX-15),HY4F_DSA_EXTENT);
    BAD(logits_f32.data,(void*)0x50000000,HY4F_DSA_ALIAS);
    printf("{\"verdict\":\"PASS_MQA_PAGED_HOST_ABI\",\"gates\":%u,\"gpu_qualified\":false,\"cold_valid_call_refused\":true}\n",gates);
    return 0;
}
