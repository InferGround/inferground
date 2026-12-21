#include "dsa_exact.h"
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
_Static_assert(sizeof(Mimo26fDsaGather)==112,"gather ABI size");
_Static_assert(sizeof(Mimo26fDsaSelect)==176,"select ABI size");
_Static_assert(offsetof(Mimo26fDsaGather,cache)==32,"gather buffer prefix");
_Static_assert(offsetof(Mimo26fDsaSelect,scores_f32)==32,"select buffer prefix");
static unsigned gates=0;
static void gate(int actual,int expected,const char* label){if(actual!=expected){fprintf(stderr,"ABI_FAIL %s actual=%d expected=%d\n",label,actual,expected);exit(1);}++gates;}
static Mimo26fDsaBuffer ghost(uintptr_t address,uint64_t bytes){return (Mimo26fDsaBuffer){(void*)address,bytes};}
int main(void){
    Mimo26fDsaGather g={0};Mimo26fDsaSelect s={0};
    gate(mimo26f_capacity_dsa_gather(NULL),IG_MIMO26F_DSA_GEOMETRY,"null gather");gate(mimo26f_capacity_dsa_select_exact(NULL),IG_MIMO26F_DSA_GEOMETRY,"null select");
    gate(mimo26f_capacity_dsa_gather(&g),0,"empty gather");gate(mimo26f_capacity_dsa_select_exact(&s),0,"empty select");
    g=(Mimo26fDsaGather){.stream=(void*)1,.sequences=2,.total_keys=4097,.max_sequence_tokens=2049,.page_stride=33,.cache_tokens=8192,
        .cache=ghost(0x1000000,8192*132),.page_table_i32=ghost(0x2000000,2*33*4),.cu_key_i32=ghost(0x3000000,12),
        .keys_fp8=ghost(0x4000000,4097*128),.scales_f32=ghost(0x5000000,4097*4)};
    s=(Mimo26fDsaSelect){.stream=(void*)1,.rows=2,.key_tokens=4097,.score_stride=4352,.sequences=2,.page_stride=33,.cache_tokens=8192,
        .scores_f32=ghost(0x1000000,2*4352*4),.lengths_i32=ghost(0x2000000,8),.row_starts_i32=ghost(0x3000000,8),
        .zero_offsets_i32=ghost(0x4000000,8),.row_to_sequence_i32=ghost(0x5000000,8),.page_table_i32=ghost(0x6000000,2*33*4),
        .raw_indices_i32=ghost(0x7000000,2*2048*4),.physical_indices_i32=ghost(0x8000000,2*2048*4),.status_i32=ghost(0x9000000,4)};
    gate(mimo26f_capacity_dsa_gather(&g),IG_MIMO26F_DSA_SELECT_NOT_PRELOADED,"valid cold gather refuses GPU call");
    gate(mimo26f_capacity_dsa_select_exact(&s),IG_MIMO26F_DSA_SELECT_NOT_PRELOADED,"valid cold select refuses GPU call");
#define BAD_G(label,mutation,expected) do{Mimo26fDsaGather a=g;mutation;gate(mimo26f_capacity_dsa_gather(&a),expected,label);}while(0)
#define BAD_S(label,mutation,expected) do{Mimo26fDsaSelect a=s;mutation;gate(mimo26f_capacity_dsa_select_exact(&a),expected,label);}while(0)
    BAD_G("null stream",a.stream=NULL,IG_MIMO26F_DSA_GEOMETRY);
    BAD_G("no requests",a.sequences=0,IG_MIMO26F_DSA_GEOMETRY);BAD_G("thirty-three requests",a.sequences=33,IG_MIMO26F_DSA_GEOMETRY);
    BAD_G("thirty-two requests accepted",(a.sequences=32,a.page_table_i32.bytes=32*33*4,a.cu_key_i32.bytes=33*4),IG_MIMO26F_DSA_SELECT_NOT_PRELOADED);
    BAD_G("context overflow",a.max_sequence_tokens=1048577,IG_MIMO26F_DSA_GEOMETRY);BAD_G("short stride",a.page_stride=32,IG_MIMO26F_DSA_GEOMETRY);
    BAD_G("cache partial page",a.cache_tokens=8191,IG_MIMO26F_DSA_GEOMETRY);BAD_G("reserved",a.reserved=1,IG_MIMO26F_DSA_GEOMETRY);
    BAD_G("wrong total",a.total_keys=4099,IG_MIMO26F_DSA_GEOMETRY);BAD_G("short cache",a.cache.bytes--,IG_MIMO26F_DSA_EXTENT);
    BAD_G("short prefix",a.cu_key_i32.bytes--,IG_MIMO26F_DSA_EXTENT);BAD_G("short K",a.keys_fp8.bytes--,IG_MIMO26F_DSA_EXTENT);
    BAD_G("short scale",a.scales_f32.bytes--,IG_MIMO26F_DSA_EXTENT);BAD_G("unaligned K",a.keys_fp8.data=(void*)0x4000001,IG_MIMO26F_DSA_EXTENT);
    BAD_G("output alias",a.scales_f32=a.keys_fp8,IG_MIMO26F_DSA_ALIAS);BAD_G("cache alias",a.keys_fp8=a.cache,IG_MIMO26F_DSA_ALIAS);
    BAD_G("pointer overflow",a.cache.data=(void*)(UINTPTR_MAX-15),IG_MIMO26F_DSA_EXTENT);
    BAD_S("null stream",a.stream=NULL,IG_MIMO26F_DSA_GEOMETRY);BAD_S("rows overflow",a.rows=1025,IG_MIMO26F_DSA_GEOMETRY);
    BAD_S("zero keys",a.key_tokens=0,IG_MIMO26F_DSA_GEOMETRY);BAD_S("short stride",a.score_stride=4096,IG_MIMO26F_DSA_GEOMETRY);
    BAD_S("unaligned stride",a.score_stride=4353,IG_MIMO26F_DSA_GEOMETRY);BAD_S("request overflow",a.sequences=33,IG_MIMO26F_DSA_GEOMETRY);
    BAD_S("thirty-two requests accepted",(a.sequences=32,a.page_table_i32.bytes=32*33*4),IG_MIMO26F_DSA_SELECT_NOT_PRELOADED);
    BAD_S("partial cache page",a.cache_tokens=8191,IG_MIMO26F_DSA_GEOMETRY);BAD_S("empty page stride",a.page_stride=0,IG_MIMO26F_DSA_GEOMETRY);
    BAD_S("short score",a.scores_f32.bytes--,IG_MIMO26F_DSA_EXTENT);BAD_S("short raw",a.raw_indices_i32.bytes--,IG_MIMO26F_DSA_EXTENT);
    BAD_S("short physical",a.physical_indices_i32.bytes--,IG_MIMO26F_DSA_EXTENT);BAD_S("short status",a.status_i32.bytes--,IG_MIMO26F_DSA_EXTENT);
    BAD_S("mutable score alias",a.lengths_i32=a.scores_f32,IG_MIMO26F_DSA_ALIAS);BAD_S("outputs alias",a.physical_indices_i32=a.raw_indices_i32,IG_MIMO26F_DSA_ALIAS);
    BAD_S("status alias",a.status_i32=a.row_starts_i32,IG_MIMO26F_DSA_ALIAS);BAD_S("unaligned score",a.scores_f32.data=(void*)0x1000004,IG_MIMO26F_DSA_EXTENT);
    printf("{\"verdict\":\"PASS_DSA_EXACT_HOST_ABI\",\"gates\":%u,\"gpu_qualified\":false,\"cold_valid_calls_refused\":true}\n",gates);return 0;
}
