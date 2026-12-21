// Direct original SDK host helpers with independently named device functions.
#include "dsa_exact.h"
#define FilteredTopKUnifiedKernel Mimo26fReferenceFilteredTopKUnifiedKernel
#define FinalizeTopKIndicesKernel Mimo26fReferenceFinalizeTopKIndicesKernel
#include <flashinfer/math.cuh>
#include <flashinfer/topk.cuh>
using namespace flashinfer::sampling;
extern "C" int mimo26f_reference_exact_select_preload(void){
    constexpr auto kernel=FilteredTopKUnifiedKernel<float,int32_t,1,true,FilteredTopKMode::Ragged,TopKTieBreak::Small>;
    auto status=cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,FILTERED_TOPK_SMEM_DYNAMIC);
    if(status!=cudaSuccess)return int(status);
    cudaFuncAttributes attributes{};
    status=cudaFuncGetAttributes(&attributes,reinterpret_cast<const void*>(kernel));
    if(status!=cudaSuccess)return int(status);
    return int(cudaFuncGetAttributes(&attributes,reinterpret_cast<const void*>(
        FinalizeTopKIndicesKernel<true,FilteredTopKMode::Ragged,256,8,uint8_t,int32_t>)));
}
extern "C" int mimo26f_reference_dsa_select_exact(const Mimo26fDsaSelect* a){
    auto status=FilteredTopKRaggedTransform<float,int32_t>(static_cast<float*>(a->scores_f32.data),
        static_cast<int32_t*>(a->raw_indices_i32.data),static_cast<const int32_t*>(a->zero_offsets_i32.data),
        static_cast<int32_t*>(a->lengths_i32.data),static_cast<const int32_t*>(a->row_starts_i32.data),
        a->rows,2048,a->score_stride,true,TopKTieBreak::Small,static_cast<cudaStream_t>(a->stream),true);
    if(status!=cudaSuccess)return int(status);
    return int(LaunchFinalizeTopKIndices<true,FilteredTopKMode::Ragged,uint8_t,int32_t>(
        static_cast<int32_t*>(a->raw_indices_i32.data),nullptr,static_cast<const int32_t*>(a->zero_offsets_i32.data),
        0,nullptr,nullptr,a->rows,2048,a->score_stride,static_cast<cudaStream_t>(a->stream)));
}
