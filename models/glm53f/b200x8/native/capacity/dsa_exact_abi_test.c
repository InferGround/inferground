#include "dsa_exact.h"
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
_Static_assert(sizeof(Glm53fDsaGather)==112,"gather ABI size");
_Static_assert(sizeof(Glm53fDsaSelect)==176,"select ABI size");
_Static_assert(offsetof(Glm53fDsaGather,cache)==32,"gather buffer prefix");
_Static_assert(offsetof(Glm53fDsaSelect,scores_f32)==32,"select buffer prefix");
static unsigned gates=0;
static void gate(int actual,int expected,const char* label){if(actual!=expected){fprintf(stderr,"ABI_FAIL %s actual=%d expected=%d\n",label,actual,expected);exit(1);}++gates;}
static Glm53fDsaBuffer ghost(uintptr_t address,uint64_t bytes){return (Glm53fDsaBuffer){(void*)address,bytes};}
int main(void){
    Glm53fDsaGather g={0};Glm53fDsaSelect s={0};
    gate(glm53f_capacity_dsa_gather(NULL),GLM53F_DSA_GEOMETRY,"null gather");gate(glm53f_capacity_dsa_select_exact(NULL),GLM53F_DSA_GEOMETRY,"null select");
    gate(glm53f_capacity_dsa_gather(&g),0,"empty gather");gate(glm53f_capacity_dsa_select_exact(&s),0,"empty select");
    g=(Glm53fDsaGather){.stream=(void*)1,.sequences=2,.total_keys=4097,.max_sequence_tokens=2049,.page_stride=33,.cache_tokens=8192,
        .cache=ghost(0x1000000,8192*132),.page_table_i32=ghost(0x2000000,2*33*4),.cu_key_i32=ghost(0x3000000,12),
        .keys_fp8=ghost(0x4000000,4097*128),.scales_f32=ghost(0x5000000,4097*4)};
    s=(Glm53fDsaSelect){.stream=(void*)1,.rows=2,.key_tokens=4097,.score_stride=4352,.sequences=2,.page_stride=33,.cache_tokens=8192,
        .scores_f32=ghost(0x1000000,2*4352*4),.lengths_i32=ghost(0x2000000,8),.row_starts_i32=ghost(0x3000000,8),
        .zero_offsets_i32=ghost(0x4000000,8),.row_to_sequence_i32=ghost(0x5000000,8),.page_table_i32=ghost(0x6000000,2*33*4),
        .raw_indices_i32=ghost(0x7000000,2*2048*4),.physical_indices_i32=ghost(0x8000000,2*2048*4),.status_i32=ghost(0x9000000,4)};
    gate(glm53f_capacity_dsa_gather(&g),GLM53F_DSA_SELECT_NOT_PRELOADED,"valid cold gather refuses GPU call");
    gate(glm53f_capacity_dsa_select_exact(&s),GLM53F_DSA_SELECT_NOT_PRELOADED,"valid cold select refuses GPU call");
#define BAD_G(label,mutation,expected) do{Glm53fDsaGather a=g;mutation;gate(glm53f_capacity_dsa_gather(&a),expected,label);}while(0)
#define BAD_S(label,mutation,expected) do{Glm53fDsaSelect a=s;mutation;gate(glm53f_capacity_dsa_select_exact(&a),expected,label);}while(0)
    BAD_G("null stream",a.stream=NULL,GLM53F_DSA_GEOMETRY);
    BAD_G("no requests",a.sequences=0,GLM53F_DSA_GEOMETRY);BAD_G("thirty-three requests",a.sequences=33,GLM53F_DSA_GEOMETRY);
    BAD_G("thirty-two requests accepted",(a.sequences=32,a.page_table_i32.bytes=32*33*4,a.cu_key_i32.bytes=33*4),GLM53F_DSA_SELECT_NOT_PRELOADED);
    BAD_G("context overflow",a.max_sequence_tokens=1048577,GLM53F_DSA_GEOMETRY);BAD_G("short stride",a.page_stride=32,GLM53F_DSA_GEOMETRY);
    BAD_G("cache partial page",a.cache_tokens=8191,GLM53F_DSA_GEOMETRY);BAD_G("reserved",a.reserved=1,GLM53F_DSA_GEOMETRY);
    BAD_G("wrong total",a.total_keys=4099,GLM53F_DSA_GEOMETRY);BAD_G("short cache",a.cache.bytes--,GLM53F_DSA_EXTENT);
    BAD_G("short prefix",a.cu_key_i32.bytes--,GLM53F_DSA_EXTENT);BAD_G("short K",a.keys_fp8.bytes--,GLM53F_DSA_EXTENT);
    BAD_G("short scale",a.scales_f32.bytes--,GLM53F_DSA_EXTENT);BAD_G("unaligned K",a.keys_fp8.data=(void*)0x4000001,GLM53F_DSA_EXTENT);
    BAD_G("output alias",a.scales_f32=a.keys_fp8,GLM53F_DSA_ALIAS);BAD_G("cache alias",a.keys_fp8=a.cache,GLM53F_DSA_ALIAS);
    BAD_G("pointer overflow",a.cache.data=(void*)(UINTPTR_MAX-15),GLM53F_DSA_EXTENT);
    BAD_S("null stream",a.stream=NULL,GLM53F_DSA_GEOMETRY);BAD_S("rows overflow",a.rows=1025,GLM53F_DSA_GEOMETRY);
    BAD_S("zero keys",a.key_tokens=0,GLM53F_DSA_GEOMETRY);BAD_S("short stride",a.score_stride=4096,GLM53F_DSA_GEOMETRY);
    BAD_S("unaligned stride",a.score_stride=4353,GLM53F_DSA_GEOMETRY);BAD_S("request overflow",a.sequences=33,GLM53F_DSA_GEOMETRY);
    BAD_S("thirty-two requests accepted",(a.sequences=32,a.page_table_i32.bytes=32*33*4),GLM53F_DSA_SELECT_NOT_PRELOADED);
    BAD_S("partial cache page",a.cache_tokens=8191,GLM53F_DSA_GEOMETRY);BAD_S("empty page stride",a.page_stride=0,GLM53F_DSA_GEOMETRY);
    BAD_S("short score",a.scores_f32.bytes--,GLM53F_DSA_EXTENT);BAD_S("short raw",a.raw_indices_i32.bytes--,GLM53F_DSA_EXTENT);
    BAD_S("short physical",a.physical_indices_i32.bytes--,GLM53F_DSA_EXTENT);BAD_S("short status",a.status_i32.bytes--,GLM53F_DSA_EXTENT);
    BAD_S("mutable score alias",a.lengths_i32=a.scores_f32,GLM53F_DSA_ALIAS);BAD_S("outputs alias",a.physical_indices_i32=a.raw_indices_i32,GLM53F_DSA_ALIAS);
    BAD_S("status alias",a.status_i32=a.row_starts_i32,GLM53F_DSA_ALIAS);BAD_S("unaligned score",a.scores_f32.data=(void*)0x1000004,GLM53F_DSA_EXTENT);
    printf("{\"verdict\":\"PASS_DSA_EXACT_HOST_ABI\",\"gates\":%u,\"gpu_qualified\":false,\"cold_valid_calls_refused\":true}\n",gates);return 0;
}
