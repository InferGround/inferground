// SPDX-License-Identifier: Apache-2.0
// Independent direct calls of the original SGLang math templates.
#include "main_mla.h"
#include <cuda_runtime.h>
#define fused_rope_kernel mimo26f_upstream_fused_rope_kernel
#define concat_mla_absorb_q_kernel mimo26f_upstream_concat_mla_absorb_q_kernel
#include "rope.cuh"
#include "concat_mla.cuh"
extern "C" int mimo26f_reference_main_rope(const Mimo26fMainRope *a) {
    auto kernel=sglang::mimo26f_upstream_fused_rope_kernel<false,64,true,
        sglang::bf16_t,sglang::bf16_t,int64_t,8>;
    int sm=0,current=0,occupancy=0;auto s=cudaGetDevice(&current);if(s)return s;
    s=cudaDeviceGetAttribute(&sm,cudaDevAttrMultiProcessorCount,current);if(s)return s;
    s=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occupancy,kernel,128,0);if(s)return s;
    sglang::FusedRopeParams p{};
    p.q_ptr=static_cast<uint16_t*>(a->query.data)+192;
    p.k_ptr=reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(a->kv_projection.data)+1024-32768);
    p.cos_sin_cache_ptr=a->rope.data;p.positions=a->positions.data;
    p.q_stride_bytes=32768;p.k_stride_bytes=1152;p.head_stride_bytes=512;
    p.num_qo_heads=64;p.num_kv_heads=1;p.num_tokens=a->rows;
    cudaLaunchAttribute attr{};attr.id=cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed=1;
    cudaLaunchConfig_t cfg{.gridDim=dim3(std::min(unsigned(sm*occupancy),(a->rows*65+15)/16)),
        .blockDim=dim3(128),.dynamicSmemBytes=0,.stream=static_cast<cudaStream_t>(a->stream),.attrs=&attr,.numAttrs=1};
    return cudaLaunchKernelEx(&cfg,kernel,p);
}
extern "C" int mimo26f_reference_main_concat(const Mimo26fMainConcat *a) {
    cudaLaunchAttribute attr{};attr.id=cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed=1;
    cudaLaunchConfig_t cfg{.gridDim=dim3((a->rows*64+31)/32),.blockDim=dim3(1024),
        .dynamicSmemBytes=0,.stream=static_cast<cudaStream_t>(a->stream),.attrs=&attr,.numAttrs=1};
    return cudaLaunchKernelEx(&cfg,sglang::mimo26f_upstream_concat_mla_absorb_q_kernel<true>,
        static_cast<const sglang::bf16_t*>(a->absorbed.data),static_cast<const sglang::bf16_t*>(a->query.data)+192,
        static_cast<sglang::bf16_t*>(a->output.data),int(a->rows*64),64,
        int64_t(512),int(a->rows*512),int64_t(16384),256,int64_t(36864),576);
}
