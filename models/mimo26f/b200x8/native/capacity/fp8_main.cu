// SPDX-License-Identifier: Apache-2.0
// Thin launch of the original FlashInfer RopeQuantize template.
// Copyright (c) 2023 by FlashInfer team. The upstream header is unmodified.
// Rows of one call: 1,024, or the build's -DIG_MIMO26F_CAPACITY_ROWS (4,096 for the large-row build).
#ifndef IG_MIMO26F_CAPACITY_ROWS
#define IG_MIMO26F_CAPACITY_ROWS 1024
#endif
#include "fp8_main.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <flashinfer/pos_enc.cuh>
namespace {
thread_local int admitted_rank=-1;
// The stream the last eager call validated: a captured call on it skips the
// device query, which a stream capture refuses.
thread_local void *validated_stream=nullptr;
constexpr auto original_kernel =
    flashinfer::RopeQuantizeKernel<true,16,1,__nv_bfloat16,int64_t,__nv_fp8_e4m3>;
}
extern "C" int mimo26f_capacity_fp8_main_interleave(void) { return 1; }
extern "C" int mimo26f_capacity_fp8_main_preload(int rank) {
    admitted_rank=-1;
    validated_stream=nullptr;
    if(rank<0 || rank>=8) return IG_MIMO26F_FP8_GEOMETRY;
    int current=-1;auto status=cudaGetDevice(&current);
    if(status!=cudaSuccess)return status;
    if(current!=rank)return cudaErrorInvalidDevice;
    cudaFuncAttributes attributes{};
    status=cudaFuncGetAttributes(&attributes,original_kernel);
    if(status==cudaSuccess)admitted_rank=rank;
    return status;
}
extern "C" int mimo26f_capacity_fp8_main(const Mimo26fFp8Main *a) {
    if(!a)return IG_MIMO26F_FP8_GEOMETRY;
    if(!a->rows)return 0;
    if(!a->stream || a->rows>IG_MIMO26F_CAPACITY_ROWS || !a->model_context || a->model_context>1048576)
        return IG_MIMO26F_FP8_GEOMETRY;
    const Mimo26fDsaBuffer b[]={a->query,a->kv_projection,a->latent,a->absorbed,
        a->positions,a->rope,a->query_output,a->kv_output};
    const uint64_t n=a->rows;
    const uint64_t bytes[]={n*64*256*2,n*576*2,n*512*2,n*64*512*2,
        n*8,uint64_t(a->model_context)*64*4,n*64*576,n*576};
    for(unsigned i=0;i<8;++i)
        if(!mimo26f_dsa_extent(b[i],bytes[i],i==4?8:16))return IG_MIMO26F_FP8_EXTENT;
    for(unsigned i=0;i<8;++i)
        for(unsigned j=0;j<i;++j)
            if(mimo26f_dsa_overlap(b[i],b[j]))return IG_MIMO26F_FP8_ALIAS;
    if(admitted_rank<0)return IG_MIMO26F_FP8_NOT_READY;
    if(a->stream!=validated_stream){
        int device=-1;auto status=cudaStreamGetDevice(static_cast<cudaStream_t>(a->stream),&device);
        if(status!=cudaSuccess)return status;
        if(device!=admitted_rank)return cudaErrorInvalidDevice;
        validated_stream=a->stream;
    }
    return flashinfer::RopeQuantize<__nv_bfloat16,int64_t,__nv_fp8_e4m3>(
        static_cast<__nv_bfloat16*>(a->query.data)+192,
        static_cast<__nv_bfloat16*>(a->kv_projection.data)+512,
        static_cast<__nv_bfloat16*>(a->absorbed.data),
        static_cast<__nv_bfloat16*>(a->latent.data),
        static_cast<__nv_fp8_e4m3*>(a->query_output.data)+512,
        static_cast<__nv_fp8_e4m3*>(a->kv_output.data)+n*512,
        static_cast<__nv_fp8_e4m3*>(a->query_output.data),
        static_cast<__nv_fp8_e4m3*>(a->kv_output.data),
        static_cast<float*>(a->rope.data),static_cast<int64_t*>(a->positions.data),
        a->rows,64,1,64,512,
        64*256,256,512,n*512,64*576,576,64*576,576,
        576,64,512,512,64,64,512,512,
        1.0f,1.0f,true,true,static_cast<cudaStream_t>(a->stream));
}
