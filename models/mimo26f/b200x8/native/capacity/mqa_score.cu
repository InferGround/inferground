// Static ordinary-FP8 specialization of the pinned installed DeepGEMM core.
#include "mqa_score.h"
#include <cuda.h>
#include <cuda_runtime.h>
#include <deep_gemm/impls/sm100_mqa_logits.cuh>
#include <deep_gemm/scheduler/sm100_mqa_logits_metadata.cuh>
#include <cstdio>
#include <cstring>

#ifndef IG_MIMO26F_MQA_SPLIT_KV
#define IG_MIMO26F_MQA_SPLIT_KV 128
#endif
namespace {
constexpr uint32_t sms=148;
constexpr uint32_t split=IG_MIMO26F_MQA_SPLIT_KV;
static_assert(split==128||split==256);
constexpr auto score_kernel=deep_gemm::sm100_mqa_logits<32,128,false,false,false,true,
    4,split,3,3,sms,128,split,cutlass::float_e4m3_t,float,float>;
constexpr auto schedule_kernel=deep_gemm::sched::sm100_mqa_logits_metadata<4,split,sms,1,1,9>;
using Storage=deep_gemm::layout::MQALogitsSharedStorage<32,128,false,4,split,3,3,3,cutlass::float_e4m3_t,float>;
thread_local int owner=-1;
thread_local uint32_t actual_sms=0;
thread_local char diagnostic[256]{};
int fail(int code,const char* operation,int api=0) {
    std::snprintf(diagnostic,sizeof(diagnostic),"%s status=%d",operation,api?api:code);return code;
}
int cuda_status(cudaError_t status,const char* operation) {
    return status==cudaSuccess?0:fail(int(status),operation,int(status));
}
int map(CUtensorMap* result,void* pointer,CUtensorMapDataType dtype,uint32_t inner,uint32_t outer,
        uint64_t stride_bytes,uint32_t tile_inner,uint32_t tile_outer,CUtensorMapSwizzle swizzle) {
    const cuuint64_t shape[]={inner,outer},stride[]={stride_bytes};
    const cuuint32_t box[]={tile_inner,tile_outer},elements[]={1,1};
    const CUresult status=cuTensorMapEncodeTiled(result,dtype,2,pointer,shape,stride,box,elements,
        CU_TENSOR_MAP_INTERLEAVE_NONE,swizzle,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    return status==CUDA_SUCCESS?0:int(status);
}
cute::TmaDescriptor descriptor(const CUtensorMap& input) {
    static_assert(sizeof(cute::TmaDescriptor)==sizeof(CUtensorMap));
    cute::TmaDescriptor output;std::memcpy(&output,&input,sizeof(output));return output;
}
}

extern "C" const char* mimo26f_capacity_mqa_last_error(void){return diagnostic;}
extern "C" uint32_t mimo26f_capacity_mqa_num_sms(void){return actual_sms;}
extern "C" uint64_t mimo26f_capacity_mqa_shared_bytes(void){return sizeof(Storage);}
extern "C" uint64_t mimo26f_capacity_mqa_schedule_bytes(uint32_t rows){
    if(rows==0||rows>1024)return 0;
    return ((3*sms+1)/2*2+2*((uint64_t(rows)+3)/4))*4;
}
extern "C" uint32_t mimo26f_capacity_mqa_logits_stride(uint32_t key_tokens){
    if(key_tokens==0||key_tokens>16*1048576)return 0;
    return ((key_tokens+split-1)/split)*split+split;
}
extern "C" uint64_t mimo26f_capacity_mqa_logits_bytes(uint32_t rows,uint32_t key_tokens){
    if(rows==0||rows>1024)return 0;
    return ((uint64_t(rows)+3)/4*4)*mimo26f_capacity_mqa_logits_stride(key_tokens)*4;
}
extern "C" int mimo26f_capacity_mqa_preload(int rank) {
    owner=-1;actual_sms=0;
    if(rank<0||rank>=8)return fail(IG_MIMO26F_DSA_GEOMETRY,"invalid cold rank");
    int current=-1,count=0;
    int status=cuda_status(cudaGetDevice(&current),"cudaGetDevice");if(status)return status;
    if(current!=rank)return fail(IG_MIMO26F_MQA_WRONG_DEVICE,"cold device differs from rank");
    status=cuda_status(cudaDeviceGetAttribute(&count,cudaDevAttrMultiProcessorCount,rank),"cudaDeviceGetAttribute(SM count)");if(status)return status;
    actual_sms=uint32_t(count);
    if(count!=int(sms))return fail(IG_MIMO26F_MQA_WRONG_DEVICE,"unsupported SM count",count);
    status=cuda_status(cudaFuncSetAttribute(reinterpret_cast<const void*>(score_kernel),cudaFuncAttributeMaxDynamicSharedMemorySize,sizeof(Storage)),"set score shared memory");if(status)return status;
    cudaFuncAttributes attributes{};
    status=cuda_status(cudaFuncGetAttributes(&attributes,reinterpret_cast<const void*>(score_kernel)),"preload score function");if(status)return status;
    status=cuda_status(cudaFuncGetAttributes(&attributes,reinterpret_cast<const void*>(schedule_kernel)),"preload schedule function");if(status)return status;
    owner=rank;diagnostic[0]=0;return 0;
}

extern "C" int mimo26f_capacity_mqa_score(const Mimo26fMqaScore* a) {
    if(!a)return fail(IG_MIMO26F_DSA_GEOMETRY,"null score arguments");
    if(a->rows==0)return 0;
    if(!a->stream||a->rows>1024||a->key_tokens==0||a->key_tokens>16*1048576)
        return fail(IG_MIMO26F_DSA_GEOMETRY,"invalid score geometry");
    const uint64_t columns=a->key_tokens,rows=a->rows,logits_bytes=mimo26f_capacity_mqa_logits_bytes(a->rows,a->key_tokens);
    const uint32_t logits_stride=mimo26f_capacity_mqa_logits_stride(a->key_tokens);
    if(a->logits_budget_bytes<logits_bytes)return fail(IG_MIMO26F_DSA_EXTENT,"score exceeds logits budget");
    const Mimo26fDsaBuffer inputs[]={a->query_fp8,a->keys_fp8,a->key_scales_f32,a->head_weights_f32,a->row_starts_i32,a->row_ends_i32};
    const uint64_t required[]={rows*32*128,columns*128,columns*4,rows*32*4,rows*4,rows*4};
    const uint64_t alignment[]={16,16,16,16,4,4};
    const uint64_t blocks=(rows+3)/4,schedule_bytes=mimo26f_capacity_mqa_schedule_bytes(a->rows);
    if(!mimo26f_dsa_extent(a->logits_f32,logits_bytes,16)||!mimo26f_dsa_extent(a->schedule_i32,schedule_bytes,16))
        return fail(IG_MIMO26F_DSA_EXTENT,"short score output or schedule buffer");
    if(mimo26f_dsa_overlap(a->schedule_i32,a->logits_f32))return fail(IG_MIMO26F_DSA_ALIAS,"schedule aliases score output");
    for(size_t i=0;i<sizeof(inputs)/sizeof(inputs[0]);++i){
        if(!mimo26f_dsa_extent(inputs[i],required[i],alignment[i]))return fail(IG_MIMO26F_DSA_EXTENT,"short or unaligned score input",int(i+1));
        if(mimo26f_dsa_overlap(a->schedule_i32,inputs[i])||mimo26f_dsa_overlap(a->logits_f32,inputs[i]))return fail(IG_MIMO26F_DSA_ALIAS,"score output aliases input",int(i+1));
    }
    if(owner<0)return fail(IG_MIMO26F_MQA_NOT_PRELOADED,"cold preload required on this actor");
    CUtensorMap q{},k{},sf{},weights{};
    int status=map(&q,a->query_fp8.data,CU_TENSOR_MAP_DATA_TYPE_UINT8,128,a->rows*32,128,128,128,CU_TENSOR_MAP_SWIZZLE_128B);
    if(status)return fail(-2000-status,"encode Q TMA",status);
    status=map(&k,a->keys_fp8.data,CU_TENSOR_MAP_DATA_TYPE_UINT8,128,a->key_tokens,128,128,split,CU_TENSOR_MAP_SWIZZLE_128B);
    if(status)return fail(-2000-status,"encode K TMA",status);
    status=map(&sf,a->key_scales_f32.data,CU_TENSOR_MAP_DATA_TYPE_FLOAT32,a->key_tokens,1,(columns*4+15)/16*16,split,1,CU_TENSOR_MAP_SWIZZLE_NONE);
    if(status)return fail(-2000-status,"encode K scale TMA",status);
    status=map(&weights,a->head_weights_f32.data,CU_TENSOR_MAP_DATA_TYPE_FLOAT32,32,a->rows,128,32,4,CU_TENSOR_MAP_SWIZZLE_NONE);
    if(status)return fail(-2000-status,"encode head weights TMA",status);
    const auto stream=static_cast<cudaStream_t>(a->stream);
    cudaLaunchAttribute pdl{};pdl.id=cudaLaunchAttributeProgrammaticStreamSerialization;pdl.val.programmaticStreamSerializationAllowed=1;
    const cudaLaunchConfig_t metadata_config{.gridDim=dim3(1),.blockDim=dim3(256),.dynamicSmemBytes=size_t(blocks*2*4),.stream=stream,.attrs=&pdl,.numAttrs=1};
    status=cuda_status(cudaLaunchKernelEx(&metadata_config,schedule_kernel,a->rows,a->key_tokens,
        static_cast<const uint32_t*>(a->row_starts_i32.data),static_cast<const uint32_t*>(a->row_ends_i32.data),static_cast<uint32_t*>(a->schedule_i32.data)),"launch score schedule");if(status)return status;
    const cudaLaunchConfig_t score_config{.gridDim=dim3(sms),.blockDim=dim3(128+split),.dynamicSmemBytes=sizeof(Storage),.stream=stream,.attrs=&pdl,.numAttrs=1};
    return cuda_status(cudaLaunchKernelEx(&score_config,score_kernel,a->rows,a->key_tokens,logits_stride,
        static_cast<const uint32_t*>(a->row_starts_i32.data),static_cast<const uint32_t*>(a->row_ends_i32.data),static_cast<const uint32_t*>(a->schedule_i32.data),
        static_cast<float*>(a->logits_f32.data),descriptor(q),descriptor(sf),descriptor(k),descriptor(sf),descriptor(weights)),"launch FP8 F32 score");
}
