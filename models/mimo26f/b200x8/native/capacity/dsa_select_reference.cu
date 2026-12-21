#include "dsa_select.h"
#define topk_ragged_kernel mimo26f_reference_topk_ragged_kernel
#include <deepseek_v4/topk_v2.cuh>
extern "C" int mimo26f_reference_select_preload(void){
    cudaFuncAttributes attributes{};return int(cudaFuncGetAttributes(&attributes,reinterpret_cast<const void*>(sglang::topk_ragged_kernel<true>)));
}
extern "C" int mimo26f_reference_dsa_select(const Mimo26fDsaSelect* a){
    const sglang::TopKRaggedParams params{static_cast<float*>(a->scores_f32.data),static_cast<const int32_t*>(a->lengths_i32.data),
        static_cast<const int32_t*>(a->row_starts_i32.data),static_cast<const int32_t*>(a->zero_offsets_i32.data),
        static_cast<int32_t*>(a->raw_indices_i32.data),a->score_stride,2048};
    cudaLaunchAttribute pdl{};pdl.id=cudaLaunchAttributeProgrammaticStreamSerialization;pdl.val.programmaticStreamSerializationAllowed=1;
    const cudaLaunchConfig_t config{.gridDim=dim3(a->rows),.blockDim=dim3(sglang::kBlockSize),.dynamicSmemBytes=0,
        .stream=static_cast<cudaStream_t>(a->stream),.attrs=&pdl,.numAttrs=1};
    return int(cudaLaunchKernelEx(&config,sglang::topk_ragged_kernel<true>,params));
}
