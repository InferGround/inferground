// Static paged FP8 specialization of the pinned installed DeepGEMM core for DSA decode.
// The launch recipe follows sgl-project/DeepGEMM v0.2.2, the source of the installed
// wheel: csrc/apis/attention.hpp:412-575 and csrc/jit_kernels/impls/sm100_mqa_logits.hpp
// (metadata 14-50, logits 294-423), with PDL on as SGLang enables it. The rows of one request
// share a pass over its keys, as SGLang scores a target-verify step (`next_n` rows a request,
// python/sglang/kernels/ops/attention/dsa/paged_mqa_logits.py).
#include "mqa_paged.h"
#include "mqa_score.h"
#include <cuda.h>
#include <cuda_runtime.h>
#include <deep_gemm/impls/sm100_mqa_logits.cuh>
#include <deep_gemm/scheduler/sm100_paged_mqa_logits.cuh>
#include <array>
#include <cstdio>
#include <cstring>
#include <type_traits>
#include <utility>

namespace {
constexpr uint32_t sms=148,split=256,page=64,page_bytes=8448,scale_offset=64*128;
constexpr uint32_t max_context_tokens=1048576,max_pages=16*1048576/page;
template <uint32_t scan_rows>
constexpr auto score_kernel=deep_gemm::sm100_paged_mqa_logits<scan_rows,32,128,page,false,true,false,
    3,5,split,16,128,256,cutlass::float_e4m3_t,float,float>;
template <uint32_t scan_rows>
constexpr auto schedule_kernel=deep_gemm::sched::sm100_paged_mqa_logits_metadata<scan_rows,true,false,split,sms>;
// The kernels of every scan_rows: [scan_rows - 1].
using Score=decltype(score_kernel<1>);
using Schedule=decltype(schedule_kernel<1>);
template <size_t... I>
constexpr auto score_table(std::index_sequence<I...>){return std::array<std::remove_const_t<Score>,sizeof...(I)>{score_kernel<I+1>...};}
template <size_t... I>
constexpr auto schedule_table(std::index_sequence<I...>){return std::array<std::remove_const_t<Schedule>,sizeof...(I)>{schedule_kernel<I+1>...};}
constexpr auto score_kernels=score_table(std::make_index_sequence<GLM53_MQA_PAGED_SCAN_ROWS>{});
constexpr auto schedule_kernels=schedule_table(std::make_index_sequence<GLM53_MQA_PAGED_SCAN_ROWS>{});
using Storage=deep_gemm::layout::MQALogitsSharedStorage<32,128,false,4,split,3,5,3,cutlass::float_e4m3_t,float>;
static_assert(sizeof(Storage)==220160,"Incorrect paged MQA logits shared-memory size");
thread_local int owner=-1;
thread_local char diagnostic[256]{};
int fail(int code,const char* operation,int api=0) {
    std::snprintf(diagnostic,sizeof(diagnostic),"%s status=%d",operation,api?api:code);return code;
}
int cuda_status(cudaError_t status,const char* operation) {
    return status==cudaSuccess?0:fail(int(status),operation,int(status));
}
int map(CUtensorMap* result,void* pointer,CUtensorMapDataType dtype,cuuint32_t rank,const cuuint64_t* shape,
        const cuuint64_t* stride_bytes,const cuuint32_t* box,CUtensorMapSwizzle swizzle) {
    const cuuint32_t elements[]={1,1,1};
    const CUresult status=cuTensorMapEncodeTiled(result,dtype,rank,pointer,shape,stride_bytes,box,elements,
        CU_TENSOR_MAP_INTERLEAVE_NONE,swizzle,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    return status==CUDA_SUCCESS?0:int(status);
}
cute::TmaDescriptor descriptor(const CUtensorMap& input) {
    static_assert(sizeof(cute::TmaDescriptor)==sizeof(CUtensorMap));
    cute::TmaDescriptor output;std::memcpy(&output,&input,sizeof(output));return output;
}
}

extern "C" const char* glm53_capacity_mqa_paged_last_error(void){return diagnostic;}
extern "C" uint64_t glm53_capacity_mqa_paged_shared_bytes(void){return sizeof(Storage);}
extern "C" uint64_t glm53_capacity_mqa_paged_schedule_bytes(void){return uint64_t(sms+1)*2*4;}
extern "C" uint32_t glm53_capacity_mqa_paged_logits_stride(uint32_t max_context){
    if(max_context==0||max_context>max_context_tokens)return 0;
    return (max_context+split-1)/split*split;
}
extern "C" uint64_t glm53_capacity_mqa_paged_logits_bytes(uint32_t rows,uint32_t max_context){
    if(rows==0||rows>sms)return 0;
    return uint64_t(rows)*glm53_capacity_mqa_paged_logits_stride(max_context)*4;
}
extern "C" int glm53_capacity_mqa_paged_preload(int rank) {
    owner=-1;
    if(rank<0||rank>=8)return fail(GLM53_DSA_GEOMETRY,"invalid cold rank");
    int current=-1,count=0;
    int status=cuda_status(cudaGetDevice(&current),"cudaGetDevice");if(status)return status;
    if(current!=rank)return fail(GLM53_MQA_WRONG_DEVICE,"cold device differs from rank");
    status=cuda_status(cudaDeviceGetAttribute(&count,cudaDevAttrMultiProcessorCount,rank),"cudaDeviceGetAttribute(SM count)");if(status)return status;
    if(count!=int(sms))return fail(GLM53_MQA_WRONG_DEVICE,"unsupported SM count",count);
    for(const auto kernel:score_kernels){
        status=cuda_status(cudaFuncSetAttribute(reinterpret_cast<const void*>(kernel),cudaFuncAttributeMaxDynamicSharedMemorySize,sizeof(Storage)),"set paged score shared memory");if(status)return status;
        cudaFuncAttributes attributes{};
        status=cuda_status(cudaFuncGetAttributes(&attributes,reinterpret_cast<const void*>(kernel)),"preload paged score function");if(status)return status;
    }
    for(const auto kernel:schedule_kernels){
        cudaFuncAttributes attributes{};
        status=cuda_status(cudaFuncGetAttributes(&attributes,reinterpret_cast<const void*>(kernel)),"preload paged schedule function");if(status)return status;
    }
    owner=rank;diagnostic[0]=0;return 0;
}

extern "C" int glm53_capacity_mqa_paged(const Glm53MqaPaged* a) {
    if(!a)return fail(GLM53_DSA_GEOMETRY,"null paged score arguments");
    if(a->rows==0)return 0;
    const uint32_t logits_stride=glm53_capacity_mqa_paged_logits_stride(a->max_context);
    if(!a->stream||a->rows>sms||logits_stride==0||a->page_stride<(a->max_context+page-1)/page||a->page_stride>16384||
        a->cache_pages==0||a->cache_pages>max_pages||a->scan_rows==0||a->scan_rows>GLM53_MQA_PAGED_SCAN_ROWS||a->rows%a->scan_rows!=0)
        return fail(GLM53_DSA_GEOMETRY,"invalid paged score geometry");
    const uint32_t requests=a->rows/a->scan_rows;
    const uint64_t rows=a->rows,logits_bytes=rows*logits_stride*4;
    if(a->logits_budget_bytes<logits_bytes)return fail(GLM53_DSA_EXTENT,"paged score exceeds logits budget");
    const Glm53DsaBuffer inputs[]={a->query_fp8,a->head_weights_f32,a->context_lens_i32,a->page_table_i32,a->cache};
    const uint64_t required[]={rows*32*128,rows*32*4,rows*4,uint64_t(requests)*a->page_stride*4,uint64_t(a->cache_pages)*page_bytes};
    const uint64_t alignment[]={16,16,4,4,16};
    if(!glm53_dsa_extent(a->logits_f32,logits_bytes,16)||!glm53_dsa_extent(a->schedule_i32,glm53_capacity_mqa_paged_schedule_bytes(),16))
        return fail(GLM53_DSA_EXTENT,"short paged score output or schedule buffer");
    if(glm53_dsa_overlap(a->schedule_i32,a->logits_f32))return fail(GLM53_DSA_ALIAS,"schedule aliases paged score output");
    for(size_t i=0;i<sizeof(inputs)/sizeof(inputs[0]);++i){
        if(!glm53_dsa_extent(inputs[i],required[i],alignment[i]))return fail(GLM53_DSA_EXTENT,"short or unaligned paged score input",int(i+1));
        if(glm53_dsa_overlap(a->schedule_i32,inputs[i])||glm53_dsa_overlap(a->logits_f32,inputs[i]))return fail(GLM53_DSA_ALIAS,"paged score output aliases input",int(i+1));
    }
    if(owner<0)return fail(GLM53_MQA_NOT_PRELOADED,"cold preload required on this actor");
    CUtensorMap q{},kv{},sf{},weights{};
    {
        const cuuint64_t shape[]={128,rows*32},stride[]={128};const cuuint32_t box[]={128,128};
        const int status=map(&q,a->query_fp8.data,CU_TENSOR_MAP_DATA_TYPE_UINT8,2,shape,stride,box,CU_TENSOR_MAP_SWIZZLE_128B);
        if(status)return fail(-2000-status,"encode Q TMA",status);
    }
    {
        const cuuint64_t shape[]={128,page,a->cache_pages},stride[]={128,page_bytes};const cuuint32_t box[]={128,page,1};
        const int status=map(&kv,a->cache.data,CU_TENSOR_MAP_DATA_TYPE_UINT8,3,shape,stride,box,CU_TENSOR_MAP_SWIZZLE_128B);
        if(status)return fail(-2000-status,"encode paged K TMA",status);
    }
    {
        const cuuint64_t shape[]={page,a->cache_pages},stride[]={page_bytes};const cuuint32_t box[]={page,1};
        void* scales=static_cast<uint8_t*>(a->cache.data)+scale_offset;
        const int status=map(&sf,scales,CU_TENSOR_MAP_DATA_TYPE_FLOAT32,2,shape,stride,box,CU_TENSOR_MAP_SWIZZLE_NONE);
        if(status)return fail(-2000-status,"encode paged K scale TMA",status);
    }
    {
        const cuuint64_t shape[]={32,rows},stride[]={128};const cuuint32_t box[]={32,4};
        const int status=map(&weights,a->head_weights_f32.data,CU_TENSOR_MAP_DATA_TYPE_FLOAT32,2,shape,stride,box,CU_TENSOR_MAP_SWIZZLE_NONE);
        if(status)return fail(-2000-status,"encode head weights TMA",status);
    }
    const auto stream=static_cast<cudaStream_t>(a->stream);
    const auto* lengths=static_cast<const uint32_t*>(a->context_lens_i32.data);
    const uint32_t* no_indices=nullptr;
    cudaLaunchAttribute pdl{};pdl.id=cudaLaunchAttributeProgrammaticStreamSerialization;pdl.val.programmaticStreamSerializationAllowed=1;
    const cudaLaunchConfig_t schedule_config{.gridDim=dim3(1),.blockDim=dim3(1024),.dynamicSmemBytes=size_t((requests+33)*4),.stream=stream,.attrs=&pdl,.numAttrs=1};
    int status=cuda_status(cudaLaunchKernelEx(&schedule_config,schedule_kernels[a->scan_rows-1],requests,a->rows,lengths,no_indices,
        static_cast<uint32_t*>(a->schedule_i32.data)),"launch paged score schedule");if(status)return status;
    const cudaLaunchConfig_t score_config{.gridDim=dim3(sms),.blockDim=dim3(128+256),.dynamicSmemBytes=sizeof(Storage),.stream=stream,.attrs=&pdl,.numAttrs=1};
    return cuda_status(cudaLaunchKernelEx(&score_config,score_kernels[a->scan_rows-1],a->rows,logits_stride,a->page_stride,lengths,
        static_cast<float*>(a->logits_f32.data),static_cast<const uint32_t*>(a->page_table_i32.data),no_indices,
        static_cast<const uint32_t*>(a->schedule_i32.data),descriptor(q),descriptor(sf),descriptor(kv),descriptor(sf),descriptor(weights)),
        "launch paged FP8 F32 score");
}
