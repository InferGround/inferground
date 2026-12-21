// CPU ABI checks use only invalid calls or the cold-state refusal path.
#include "mqa_score.h"
#include <stdio.h>
#include <stdlib.h>
static unsigned gates;
static void check(int value,int expected){++gates;if(value!=expected){fprintf(stderr,"MQA_ABI_FAIL gate=%u got=%d expected=%d\n",gates,value,expected);exit(1);}}
static Mimo26fDsaBuffer buffer(uintptr_t p,uint64_t n){return (Mimo26fDsaBuffer){(void*)p,n};}
static Mimo26fMqaScore valid(void){
    return (Mimo26fMqaScore){.stream=(void*)16,.rows=1,.key_tokens=2049,.logits_budget_bytes=65536,
        .query_fp8=buffer(0x10000000,4096),.keys_fp8=buffer(0x20000000,2049*128),
        .key_scales_f32=buffer(0x30000000,2049*4),.head_weights_f32=buffer(0x40000000,128),
        .row_starts_i32=buffer(0x50000000,4),.row_ends_i32=buffer(0x60000000,4),
        .schedule_i32=buffer(0x70000000,mimo26f_capacity_mqa_schedule_bytes(1)),
        .logits_f32=buffer(0x80000000,mimo26f_capacity_mqa_logits_bytes(1,2049))};
}
int main(void){
    _Static_assert(sizeof(Mimo26fMqaScore)==152,"Incorrect score ABI");
    _Static_assert(offsetof(Mimo26fMqaScore,query_fp8)==24,"Incorrect score buffer offset");
    check(mimo26f_capacity_mqa_preload(-1),IG_MIMO26F_DSA_GEOMETRY);
    check(mimo26f_capacity_mqa_score(NULL),IG_MIMO26F_DSA_GEOMETRY);
    Mimo26fMqaScore a={0};check(mimo26f_capacity_mqa_score(&a),0);
    a=valid();check(mimo26f_capacity_mqa_score(&a),IG_MIMO26F_MQA_NOT_PRELOADED);
    check(mimo26f_capacity_mqa_logits_stride(1),256);
    check(mimo26f_capacity_mqa_logits_stride(128),256);
    check(mimo26f_capacity_mqa_logits_stride(129),384);
    check(mimo26f_capacity_mqa_logits_stride(1048576),1048704);
    check((int)mimo26f_capacity_mqa_logits_bytes(1,1),4096);
    check((int)mimo26f_capacity_mqa_schedule_bytes(1),1784);
    check((int)mimo26f_capacity_mqa_schedule_bytes(1024),3824);
    check(mimo26f_capacity_mqa_logits_bytes(28,1048576)<=134217728,1);
    check(mimo26f_capacity_mqa_logits_bytes(32,1048576)>134217728,1);
    check(mimo26f_capacity_mqa_logits_stride(16*1048576+1),0);
    check(mimo26f_capacity_mqa_shared_bytes()>49152&&mimo26f_capacity_mqa_shared_bytes()<228*1024,1);
#define BAD(field,value,want) do{a=valid();a.field=value;check(mimo26f_capacity_mqa_score(&a),want);}while(0)
    BAD(stream,NULL,IG_MIMO26F_DSA_GEOMETRY);
    BAD(rows,1025,IG_MIMO26F_DSA_GEOMETRY);
    BAD(key_tokens,0,IG_MIMO26F_DSA_GEOMETRY);
    BAD(key_tokens,16*1048576+1,IG_MIMO26F_DSA_GEOMETRY);
    BAD(logits_budget_bytes,0,IG_MIMO26F_DSA_EXTENT);
    BAD(logits_budget_bytes,2049*4,IG_MIMO26F_DSA_EXTENT);
    BAD(logits_f32.bytes,2049*4,IG_MIMO26F_DSA_EXTENT);
    BAD(schedule_i32.bytes,0,IG_MIMO26F_DSA_EXTENT);
    BAD(schedule_i32.data,(void*)0x80000000,IG_MIMO26F_DSA_ALIAS);
    BAD(query_fp8.bytes,0,IG_MIMO26F_DSA_EXTENT);
    BAD(keys_fp8.bytes,0,IG_MIMO26F_DSA_EXTENT);
    BAD(key_scales_f32.data,(void*)(UINTPTR_MAX-15),IG_MIMO26F_DSA_EXTENT);
    BAD(head_weights_f32.bytes,1,IG_MIMO26F_DSA_EXTENT);
    BAD(row_starts_i32.data,(void*)1,IG_MIMO26F_DSA_EXTENT);
    BAD(row_ends_i32.bytes,1,IG_MIMO26F_DSA_EXTENT);
    BAD(logits_f32.data,(void*)0x10000000,IG_MIMO26F_DSA_ALIAS);
    check(mimo26f_capacity_mqa_num_sms(),0);
    printf("{\"verdict\":\"PASS_MQA_HOST_ABI\",\"gates\":%u,\"gpu_qualified\":false,\"cold_valid_call_refused\":true}\n",gates);
    return 0;
}
