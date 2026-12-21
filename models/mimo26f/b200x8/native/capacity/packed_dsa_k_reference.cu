// Qualification reference: direct pinned upstream K kernel with a contiguous
// destination map. This translation unit does not call the production ABI.
#include "packed_dsa.h"
#include <cuda_runtime.h>
#include "indexer_k.cuh"

extern "C" int mimo26f_reference_dsa_k(const Mimo26fDsaK *a) {
    const sglang::FusedKIndexerNormRopeStoreParams params{
        .k_input = a->projection.data, .cache = a->cache.data, .indices = a->locations.data,
        .weight = static_cast<const float*>(a->gamma.data), .bias = static_cast<const float*>(a->beta.data),
        .cos_sin_cache = static_cast<const float*>(a->rope.data), .positions = a->positions.data,
        .k_input_stride_batch = 160, .batch_size = a->rows, .eps = 1.0e-6f,
    };
    cudaLaunchAttribute attribute{};attribute.id=cudaLaunchAttributeProgrammaticStreamSerialization;
    attribute.val.programmaticStreamSerializationAllowed=1;
    const cudaLaunchConfig_t config{.gridDim=dim3((a->rows+3)/4),.blockDim=dim3(128),.dynamicSmemBytes=0,
        .stream=static_cast<cudaStream_t>(a->stream),.attrs=&attribute,.numAttrs=1};
    return cudaLaunchKernelEx(&config,sglang::fused_k_indexer_norm_rope_store<sglang::bf16_t,int64_t,true,6>,params);
}
