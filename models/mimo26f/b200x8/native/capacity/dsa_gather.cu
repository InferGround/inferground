// Byte-preserving CUDA migration of SGLang's page64 GetKAndS address equations.
#include "dsa_select.h"
#include <cuda_runtime.h>
#include <cstdio>
namespace {
thread_local int owner=-1;thread_local char diagnostic[192]{};
int fail(int status,const char* operation){std::snprintf(diagnostic,sizeof(diagnostic),"%s status=%d",operation,status);return status;}
__global__ void gather_page64(const uint8_t* cache,const int32_t* table,const int32_t* cu,
        uint32_t stride,uint8_t* keys,uint32_t* scales){
    const uint32_t sequence=blockIdx.x,page=blockIdx.y;
    const uint32_t length=uint32_t(cu[sequence+1]-cu[sequence]),base=page*64;
    if(base>=length)return;
    const uint64_t physical_page=uint32_t(table[uint64_t(sequence)*stride+page]);
    for(uint32_t vector=threadIdx.x;vector<64*8;vector+=blockDim.x){
        const uint32_t token=base+vector/8,part=vector%8;
        if(token<length){
            const auto* source=reinterpret_cast<const uint4*>(cache+physical_page*8448+(token%64)*128);
            auto* destination=reinterpret_cast<uint4*>(keys+(uint64_t(cu[sequence])+token)*128);
            destination[part]=source[part];
        }
    }
    if(threadIdx.x<64&&base+threadIdx.x<length){
        const auto* source=reinterpret_cast<const uint32_t*>(cache+physical_page*8448+8192);
        scales[uint64_t(cu[sequence])+base+threadIdx.x]=source[threadIdx.x];
    }
}
}
extern "C" const char* mimo26f_capacity_gather_last_error(void){return diagnostic;}
extern "C" int mimo26f_capacity_gather_preload(int rank){
    owner=-1;if(rank<0||rank>=8)return fail(IG_MIMO26F_DSA_GEOMETRY,"invalid cold rank");
    int device=-1;auto status=cudaGetDevice(&device);if(status!=cudaSuccess)return fail(int(status),"get device");
    if(device!=rank)return fail(IG_MIMO26F_DSA_SELECT_NOT_PRELOADED,"cold device differs from rank");
    cudaFuncAttributes attributes{};status=cudaFuncGetAttributes(&attributes,gather_page64);
    if(status!=cudaSuccess)return fail(int(status),"preload gather");owner=rank;diagnostic[0]=0;return 0;
}
extern "C" int mimo26f_capacity_dsa_gather(const Mimo26fDsaGather* a){
    if(!a)return fail(IG_MIMO26F_DSA_GEOMETRY,"null gather arguments");
    if(a->total_keys==0)return 0;
    if(!a->stream||a->sequences==0||a->sequences>32||a->max_sequence_tokens==0||a->max_sequence_tokens>1048576||
        a->cache_tokens==0||a->cache_tokens>16*1048576||a->cache_tokens%64||a->reserved||
        a->page_stride<(a->max_sequence_tokens+63)/64||a->page_stride>16384||
        a->total_keys>uint64_t(a->sequences)*a->max_sequence_tokens)
        return fail(IG_MIMO26F_DSA_GEOMETRY,"invalid gather geometry");
    const Mimo26fDsaBuffer inputs[]={a->cache,a->page_table_i32,a->cu_key_i32};
    const uint64_t sizes[]={uint64_t(a->cache_tokens)*132,uint64_t(a->sequences)*a->page_stride*4,uint64_t(a->sequences+1)*4};
    const uint64_t aligns[]={16,4,4};
    if(!mimo26f_dsa_extent(a->keys_fp8,uint64_t(a->total_keys)*128,16)||!mimo26f_dsa_extent(a->scales_f32,uint64_t(a->total_keys)*4,4))
        return fail(IG_MIMO26F_DSA_EXTENT,"short or unaligned gather output");
    if(mimo26f_dsa_overlap(a->keys_fp8,a->scales_f32))return fail(IG_MIMO26F_DSA_ALIAS,"gather outputs alias");
    for(unsigned i=0;i<3;++i){
        if(!mimo26f_dsa_extent(inputs[i],sizes[i],aligns[i]))return fail(IG_MIMO26F_DSA_EXTENT,"short or unaligned gather input");
        if(mimo26f_dsa_overlap(inputs[i],a->keys_fp8)||mimo26f_dsa_overlap(inputs[i],a->scales_f32))return fail(IG_MIMO26F_DSA_ALIAS,"gather output aliases input");
    }
    if(owner<0)return fail(IG_MIMO26F_DSA_SELECT_NOT_PRELOADED,"cold gather preload required");
    const auto stream=static_cast<cudaStream_t>(a->stream);
    const cudaLaunchConfig_t config{.gridDim=dim3(a->sequences,(a->max_sequence_tokens+63)/64),.blockDim=dim3(128),.dynamicSmemBytes=0,.stream=stream,.attrs=nullptr,.numAttrs=0};
    const auto status=cudaLaunchKernelEx(&config,gather_page64,static_cast<const uint8_t*>(a->cache.data),
        static_cast<const int32_t*>(a->page_table_i32.data),static_cast<const int32_t*>(a->cu_key_i32.data),a->page_stride,
        static_cast<uint8_t*>(a->keys_fp8.data),static_cast<uint32_t*>(a->scales_f32.data));
    return status==cudaSuccess?0:fail(int(status),"launch gather");
}
