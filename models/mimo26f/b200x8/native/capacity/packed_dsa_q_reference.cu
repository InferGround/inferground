// Qualification reference: direct pinned upstream Q template specialization.
#include "packed_dsa.h"
#include <cuda_runtime.h>
#include "main_norm_rope.cuh"

extern "C" int mimo26f_reference_dsa_q(const Mimo26fDsaQ *a) {
    const sglang::FusedQIndexerRopeHadamardQuantParams params{
        .q_input=a->query.data,.q_fp8=a->query_fp8.data,.weight=a->gates.data,
        .weights_out=static_cast<float*>(a->weights_f32.data),.weight_scale=0.015625f,
        .rope_cache=static_cast<const float*>(a->rope.data),.positions=a->positions.data,
        .weight_stride_batch=160,.batch_size=a->rows,.num_heads=32,
    };
    cudaLaunchAttribute attribute{};attribute.id=cudaLaunchAttributeProgrammaticStreamSerialization;
    attribute.val.programmaticStreamSerializationAllowed=1;
    const cudaLaunchConfig_t config{.gridDim=dim3(a->rows*32/8),.blockDim=dim3(256),.dynamicSmemBytes=0,
        .stream=static_cast<cudaStream_t>(a->stream),.attrs=&attribute,.numAttrs=1};
    return cudaLaunchKernelEx(&config,sglang::fused_q_indexer_rope_hadamard_quant<sglang::bf16_t,int64_t,true,true,false>,params);
}
