// SPDX-License-Identifier: Apache-2.0
// Independent original-host invocation with separate reference outputs.
// Copyright (c) 2023 by FlashInfer team.
#include "fp8_main.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <flashinfer/pos_enc.cuh>
extern "C" int mimo26f_reference_fp8_main(const Mimo26fFp8Main *a,
    void *q_rope,void *k_rope,void *q_nope,void *k_nope,int interleave) {
    if (interleave != 0 && interleave != 1) return IG_MIMO26F_FP8_GEOMETRY;
    // Match the original wrapper's disjoint contiguous output allocations.
    using B=__nv_bfloat16;using F=__nv_fp8_e4m3;
    return flashinfer::RopeQuantize<B,int64_t,F>(
        reinterpret_cast<B*>(a->query.data)+192,
        reinterpret_cast<B*>(a->kv_projection.data)+512,
        reinterpret_cast<B*>(a->absorbed.data),
        reinterpret_cast<B*>(a->latent.data),
        reinterpret_cast<F*>(q_rope),reinterpret_cast<F*>(k_rope),
        reinterpret_cast<F*>(q_nope),reinterpret_cast<F*>(k_nope),
        reinterpret_cast<float*>(a->rope.data),reinterpret_cast<int64_t*>(a->positions.data),
        a->rows,64,1,64,512,
        16384,256,512,size_t(a->rows)*512,
        4096,64,32768,512,576,64,512,512,64,64,512,512,
        1.0f,1.0f,interleave!=0,true,reinterpret_cast<cudaStream_t>(a->stream));
}
