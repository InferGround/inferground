// CPU ABI checks for the paged decode scorer: only invalid calls or the cold-state refusal.
#include "mqa_paged.h"
#include "mqa_score.h"
#include <stdio.h>
#include <stdlib.h>
static unsigned gates;
static void check(int value,int expected){++gates;if(value!=expected){fprintf(stderr,"MQA_PAGED_ABI_FAIL gate=%u got=%d expected=%d\n",gates,value,expected);exit(1);}}
static Glm53DsaBuffer buffer(uintptr_t p,uint64_t n){return (Glm53DsaBuffer){(void*)p,n};}
static Glm53MqaPaged valid(void){
    return (Glm53MqaPaged){.stream=(void*)16,.rows=2,.max_context=9000,.page_stride=141,.cache_pages=300,.scan_rows=1,
        .logits_budget_bytes=glm53_capacity_mqa_paged_logits_bytes(2,9000),
        .query_fp8=buffer(0x10000000,2*32*128),.head_weights_f32=buffer(0x20000000,2*32*4),
        .context_lens_i32=buffer(0x30000000,8),.page_table_i32=buffer(0x40000000,2*141*4),
        .cache=buffer(0x50000000,300*8448),.schedule_i32=buffer(0x70000000,glm53_capacity_mqa_paged_schedule_bytes()),
        .logits_f32=buffer(0x80000000,glm53_capacity_mqa_paged_logits_bytes(2,9000))};
}
int main(void){
    _Static_assert(sizeof(Glm53MqaPaged)==152,"Incorrect paged score ABI");
    _Static_assert(offsetof(Glm53MqaPaged,query_fp8)==40,"Incorrect paged score buffer offset");
    check(glm53_capacity_mqa_paged_preload(-1),GLM53_DSA_GEOMETRY);
    check(glm53_capacity_mqa_paged_preload(8),GLM53_DSA_GEOMETRY);
    check(glm53_capacity_mqa_paged(NULL),GLM53_DSA_GEOMETRY);
    Glm53MqaPaged a={0};check(glm53_capacity_mqa_paged(&a),0);
    a=valid();check(glm53_capacity_mqa_paged(&a),GLM53_MQA_NOT_PRELOADED);
    check(glm53_capacity_mqa_paged_logits_stride(0),0);
    check(glm53_capacity_mqa_paged_logits_stride(1),256);
    check(glm53_capacity_mqa_paged_logits_stride(256),256);
    check(glm53_capacity_mqa_paged_logits_stride(257),512);
    check(glm53_capacity_mqa_paged_logits_stride(9000),9216);
    check(glm53_capacity_mqa_paged_logits_stride(1048576),1048576);
    check(glm53_capacity_mqa_paged_logits_stride(1048577),0);
    check((int)glm53_capacity_mqa_paged_logits_bytes(32,9000),32*9216*4);
    check((int)glm53_capacity_mqa_paged_logits_bytes(149,1),0);
    check((int)glm53_capacity_mqa_paged_schedule_bytes(),1192);
    check(glm53_capacity_mqa_paged_shared_bytes()==220160,1);
#define BAD(field,value,want) do{a=valid();a.field=value;check(glm53_capacity_mqa_paged(&a),want);}while(0)
    BAD(stream,NULL,GLM53_DSA_GEOMETRY);
    BAD(rows,149,GLM53_DSA_GEOMETRY);
    BAD(max_context,0,GLM53_DSA_GEOMETRY);
    BAD(max_context,1048577,GLM53_DSA_GEOMETRY);
    BAD(page_stride,140,GLM53_DSA_GEOMETRY);
    BAD(page_stride,16385,GLM53_DSA_GEOMETRY);
    BAD(cache_pages,0,GLM53_DSA_GEOMETRY);
    BAD(scan_rows,0,GLM53_DSA_GEOMETRY);
    BAD(scan_rows,3,GLM53_DSA_GEOMETRY);
    BAD(scan_rows,9,GLM53_DSA_GEOMETRY);
    a=valid();a.scan_rows=2;a.page_table_i32.bytes=141*4;check(glm53_capacity_mqa_paged(&a),GLM53_MQA_NOT_PRELOADED);
    a.page_table_i32.bytes=141*4-1;check(glm53_capacity_mqa_paged(&a),GLM53_DSA_EXTENT);
    BAD(logits_budget_bytes,0,GLM53_DSA_EXTENT);
    BAD(logits_f32.bytes,2*9216*4-1,GLM53_DSA_EXTENT);
    BAD(schedule_i32.bytes,1191,GLM53_DSA_EXTENT);
    BAD(schedule_i32.data,(void*)0x80000000,GLM53_DSA_ALIAS);
    BAD(query_fp8.bytes,2*32*128-1,GLM53_DSA_EXTENT);
    BAD(query_fp8.data,(void*)0x10000008,GLM53_DSA_EXTENT);
    BAD(head_weights_f32.bytes,1,GLM53_DSA_EXTENT);
    BAD(context_lens_i32.data,(void*)0x30000002,GLM53_DSA_EXTENT);
    BAD(page_table_i32.bytes,2*141*4-1,GLM53_DSA_EXTENT);
    BAD(cache.bytes,300*8448-1,GLM53_DSA_EXTENT);
    BAD(cache.data,(void*)(UINTPTR_MAX-15),GLM53_DSA_EXTENT);
    BAD(logits_f32.data,(void*)0x50000000,GLM53_DSA_ALIAS);
    printf("{\"verdict\":\"PASS_MQA_PAGED_HOST_ABI\",\"gates\":%u,\"gpu_qualified\":false,\"cold_valid_call_refused\":true}\n",gates);
    return 0;
}
