// Pinned FlashInfer deterministic Small-tie profile; the original candidate stays unchanged.
#include "dsa_exact.h"
#include <flashinfer/math.cuh>
#include <flashinfer/topk.cuh>
#include <cstdio>
namespace {
thread_local int owner=-1;thread_local char diagnostic[192]{};
using namespace flashinfer::sampling;
constexpr auto select_kernel=FilteredTopKUnifiedKernel<float,int32_t,1,true,FilteredTopKMode::Ragged,TopKTieBreak::Small>;
constexpr auto finalize_kernel=FinalizeTopKIndicesKernel<true,FilteredTopKMode::Ragged,256,8,uint8_t,int32_t>;
int fail(int status,const char* operation){std::snprintf(diagnostic,sizeof(diagnostic),"%s status=%d",operation,status);return status;}
__global__ void physical_page64(const int32_t* raw,const int32_t* lengths,const int32_t* rows,
        const int32_t* pages,int32_t* output,uint32_t sequences,uint32_t stride,uint32_t cache_pages,int32_t* status){
    const uint32_t query=blockIdx.x;const int32_t sequence=rows[query],length=lengths[query];
    for(uint32_t col=threadIdx.x;col<2048;col+=blockDim.x){
        const uint64_t index=uint64_t(query)*2048+col;const int32_t local=raw[index];
        int32_t result=-1;
        if(local!=-1){
            if(sequence<0||uint32_t(sequence)>=sequences||local<0||local>=length||uint32_t(local)/64>=stride)atomicCAS(status,0,1);
            else{
                const int32_t page=pages[uint64_t(sequence)*stride+uint32_t(local)/64];
                if(page<0||uint32_t(page)>=cache_pages)atomicCAS(status,0,2);
                else result=page*64+local%64;
            }
        }
        output[index]=result;
    }
}
}
extern "C" const char* mimo26f_capacity_exact_select_last_error(void){return diagnostic;}
extern "C" int mimo26f_capacity_exact_select_preload(int rank){
    owner=-1;if(rank<0||rank>=8)return fail(IG_MIMO26F_DSA_GEOMETRY,"invalid cold rank");
    int device=-1;auto status=cudaGetDevice(&device);if(status!=cudaSuccess)return fail(int(status),"get device");
    if(device!=rank)return fail(IG_MIMO26F_DSA_SELECT_NOT_PRELOADED,"cold device differs from rank");
    status=cudaFuncSetAttribute(select_kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,FILTERED_TOPK_SMEM_DYNAMIC);
    if(status!=cudaSuccess)return fail(int(status),"set selector shared memory");
    cudaFuncAttributes attributes{};status=cudaFuncGetAttributes(&attributes,reinterpret_cast<const void*>(select_kernel));
    if(status!=cudaSuccess)return fail(int(status),"preload selector");
    status=cudaFuncGetAttributes(&attributes,reinterpret_cast<const void*>(finalize_kernel));
    if(status!=cudaSuccess)return fail(int(status),"preload deterministic finalizer");
    status=cudaFuncGetAttributes(&attributes,physical_page64);if(status!=cudaSuccess)return fail(int(status),"preload physical transform");
    owner=rank;diagnostic[0]=0;return 0;
}
extern "C" int mimo26f_capacity_dsa_select_exact(const Mimo26fDsaSelect* a){
    if(!a)return fail(IG_MIMO26F_DSA_GEOMETRY,"null selector arguments");
    if(a->rows==0)return 0;
    if(!a->stream||a->rows>1024||a->key_tokens==0||a->key_tokens>16*1048576||a->score_stride<a->key_tokens||a->score_stride%4||
        a->score_stride>16*1048576+256||a->sequences==0||a->sequences>32||a->page_stride==0||a->page_stride>16384||
        a->cache_tokens==0||a->cache_tokens>16*1048576||a->cache_tokens%64)return fail(IG_MIMO26F_DSA_GEOMETRY,"invalid selector geometry");
    const Mimo26fDsaBuffer inputs[]={a->scores_f32,a->lengths_i32,a->row_starts_i32,a->zero_offsets_i32,a->row_to_sequence_i32,a->page_table_i32};
    const uint64_t sizes[]={uint64_t(a->rows)*a->score_stride*4,uint64_t(a->rows)*4,uint64_t(a->rows)*4,uint64_t(a->rows)*4,uint64_t(a->rows)*4,uint64_t(a->sequences)*a->page_stride*4};
    const Mimo26fDsaBuffer outputs[]={a->raw_indices_i32,a->physical_indices_i32,a->status_i32};
    const uint64_t output_sizes[]={uint64_t(a->rows)*2048*4,uint64_t(a->rows)*2048*4,4};
    for(unsigned i=0;i<3;++i){
        if(!mimo26f_dsa_extent(outputs[i],output_sizes[i],4))return fail(IG_MIMO26F_DSA_EXTENT,"short selector output or status");
        for(unsigned j=0;j<i;++j)if(mimo26f_dsa_overlap(outputs[i],outputs[j]))return fail(IG_MIMO26F_DSA_ALIAS,"selector outputs alias");
        for(unsigned j=0;j<6;++j)if(mimo26f_dsa_overlap(outputs[i],inputs[j]))return fail(IG_MIMO26F_DSA_ALIAS,"selector output aliases input");
    }
    for(unsigned i=0;i<6;++i)if(!mimo26f_dsa_extent(inputs[i],sizes[i],i==0?16:4))return fail(IG_MIMO26F_DSA_EXTENT,"short or unaligned selector input");
    for(unsigned i=1;i<6;++i)if(mimo26f_dsa_overlap(a->scores_f32,inputs[i]))return fail(IG_MIMO26F_DSA_ALIAS,"mutable scores alias metadata");
    if(owner<0)return fail(IG_MIMO26F_DSA_SELECT_NOT_PRELOADED,"cold selector preload required");
    const auto stream=static_cast<cudaStream_t>(a->stream);
    // These are the exact selected SDK kernels. Ordinary launches fully wait for MQA.
    const float* input=static_cast<const float*>(a->scores_f32.data);
    int32_t* output=static_cast<int32_t*>(a->raw_indices_i32.data);
    float* unused_values=nullptr;const int32_t* offsets=static_cast<const int32_t*>(a->zero_offsets_i32.data);
    int64_t unused_stride=0;const int32_t* unused_rows=nullptr;
    const int32_t* lengths=static_cast<const int32_t*>(a->lengths_i32.data);
    const int32_t* starts=static_cast<const int32_t*>(a->row_starts_i32.data);
    uint32_t rows=a->rows,top_k=2048,score_stride=a->score_stride;
    void* select_args[]={&input,&output,&unused_values,&offsets,&unused_stride,&unused_rows,
        &lengths,&starts,&unused_rows,&rows,&top_k,&score_stride};
    auto status=cudaLaunchKernel(reinterpret_cast<const void*>(select_kernel),dim3(rows),dim3(FILTERED_TOPK_BLOCK_THREADS),
        select_args,FILTERED_TOPK_SMEM_DYNAMIC,stream);
    if(status!=cudaSuccess)return fail(int(status),"launch exact selector");
    uint8_t* no_values=nullptr;
    void* finalize_args[]={&output,&no_values,&offsets,&unused_stride,&unused_rows,&unused_rows,&top_k,&score_stride};
    status=cudaLaunchKernel(reinterpret_cast<const void*>(finalize_kernel),dim3(rows),dim3(256),finalize_args,0,stream);
    if(status!=cudaSuccess)return fail(int(status),"launch deterministic finalizer");
    // This ordinary same-stream launch waits for all top-k blocks before mapping.
    physical_page64<<<a->rows,256,0,stream>>>(static_cast<const int32_t*>(a->raw_indices_i32.data),static_cast<const int32_t*>(a->lengths_i32.data),
        static_cast<const int32_t*>(a->row_to_sequence_i32.data),static_cast<const int32_t*>(a->page_table_i32.data),
        static_cast<int32_t*>(a->physical_indices_i32.data),a->sequences,a->page_stride,a->cache_tokens/64,static_cast<int32_t*>(a->status_i32.data));
    status=cudaGetLastError();return status==cudaSuccess?0:fail(int(status),"launch physical transform");
}
