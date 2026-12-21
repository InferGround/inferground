// SPDX-License-Identifier: Apache-2.0
// Strided bit-copy migration of SGLang's token-location MLA cache scatter.
// Copyright 2023-2026 SGLang Team. No quantization is performed here.
// Rows of one call: 1,024, or the build's -DIG_MIMO26F_CAPACITY_ROWS (qualified value: 4,096).
#ifndef IG_MIMO26F_CAPACITY_ROWS
#define IG_MIMO26F_CAPACITY_ROWS 1024
#endif
#include "main_mla.h"
#include <cuda_runtime.h>
namespace {
__global__ void check(const int64_t *loc,uint32_t rows,uint32_t tokens,
                      uint32_t *status,bool unique) {
    uint32_t i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=rows)return;
    if(loc[i]<0 || uint64_t(loc[i])>=tokens) atomicOr(status,1u);
    if(unique) for(uint32_t j=0;j<i;++j)if(loc[i]==loc[j]){atomicOr(status,2u);break;}
}
template <typename T>
__global__ void store(const T *latent,const T *rope,const int64_t *loc,
                      T *cache,const uint32_t *status,uint64_t ls,uint64_t rs) {
    if(*status)return;
    uint64_t t=blockIdx.x, dst=uint64_t(loc[t])*576;
    for(uint32_t c=threadIdx.x;c<576;c+=blockDim.x)
        cache[dst+c]=c<512?latent[t*ls+c]:rope[t*rs+c-512];
}
template <typename T>
__global__ void gather(const int64_t *loc,const T *cache,T *out,const uint32_t *status) {
    if(*status)return;
    uint64_t t=blockIdx.x,src=uint64_t(loc[t])*576;
    for(uint32_t c=threadIdx.x;c<576;c+=blockDim.x)out[t*576+c]=cache[src+c];
}
bool shape(void *s,uint32_t rows,uint32_t tokens,uint32_t elem,uint32_t reserved) {
    return s && rows<=IG_MIMO26F_CAPACITY_ROWS && tokens && tokens<=1048576 && (elem==1 || elem==2) && !reserved;
}
int launch_check(void *s,Mimo26fDsaBuffer loc,uint32_t rows,uint32_t tokens,
                 Mimo26fDsaBuffer status,bool unique) {
    check<<<(rows+255)/256,256,0,static_cast<cudaStream_t>(s)>>>(
        static_cast<const int64_t*>(loc.data),rows,tokens,static_cast<uint32_t*>(status.data),unique);
    return cudaGetLastError();
}
}
extern "C" int mimo26f_capacity_main_math_preload(int rank);
extern "C" int mimo26f_capacity_main_preload(int rank) {
    int s=mimo26f_capacity_main_math_preload(rank);if(s)return s;
    cudaFuncAttributes a{};
    const void *kernels[]={reinterpret_cast<const void*>(check),
        reinterpret_cast<const void*>(store<uint8_t>),reinterpret_cast<const void*>(store<uint16_t>),
        reinterpret_cast<const void*>(gather<uint8_t>),reinterpret_cast<const void*>(gather<uint16_t>)};
    for(auto k:kernels){s=cudaFuncGetAttributes(&a,k);if(s)return s;}return 0;
}
namespace {
int main_store(const Mimo26fMainStore *a,bool checked) {
    if(!a)return IG_MIMO26F_MAIN_GEOMETRY;if(!a->rows)return 0;
    if(!shape(a->stream,a->rows,a->cache_tokens,a->element_bytes,a->reserved)
       || a->latent_stride<512 || a->latent_stride>1048576
       || a->rope_stride<64 || a->rope_stride>1048576)return IG_MIMO26F_MAIN_GEOMETRY;
    auto e=a->element_bytes;
    const Mimo26fDsaBuffer inputs[]={a->latent,a->rope,a->locations};
    const uint64_t need[]={((a->rows-1)*a->latent_stride+512)*e,
        ((a->rows-1)*a->rope_stride+64)*e,uint64_t(a->rows)*8};
    if(!mimo26f_dsa_extent(a->cache,uint64_t(a->cache_tokens)*576*e,16)
        || !mimo26f_dsa_extent(a->status,4,4))return IG_MIMO26F_MAIN_EXTENT;
    if(mimo26f_dsa_overlap(a->cache,a->status))return IG_MIMO26F_MAIN_ALIAS;
    for(unsigned i=0;i<3;++i){
        if(!mimo26f_dsa_extent(inputs[i],need[i],i==2?8:16))return IG_MIMO26F_MAIN_EXTENT;
        if(mimo26f_dsa_overlap(inputs[i],a->cache) || mimo26f_dsa_overlap(inputs[i],a->status))return IG_MIMO26F_MAIN_ALIAS;
    }
    if(checked){auto s=launch_check(a->stream,a->locations,a->rows,a->cache_tokens,a->status,true);if(s)return s;}
    auto stream=static_cast<cudaStream_t>(a->stream);
    if(e==1)store<<<a->rows,256,0,stream>>>(static_cast<const uint8_t*>(a->latent.data),
        static_cast<const uint8_t*>(a->rope.data),static_cast<const int64_t*>(a->locations.data),
        static_cast<uint8_t*>(a->cache.data),static_cast<const uint32_t*>(a->status.data),a->latent_stride,a->rope_stride);
    else store<<<a->rows,256,0,stream>>>(static_cast<const uint16_t*>(a->latent.data),
        static_cast<const uint16_t*>(a->rope.data),static_cast<const int64_t*>(a->locations.data),
        static_cast<uint16_t*>(a->cache.data),static_cast<const uint32_t*>(a->status.data),a->latent_stride,a->rope_stride);
    return cudaGetLastError();
}
}
extern "C" int mimo26f_capacity_main_store(const Mimo26fMainStore *a) { return main_store(a,true); }
// The same append without the O(rows^2) location check, for every later layer of a step
// whose first append already checked these locations into the same status word (the
// append kernels skip on a nonzero status).
extern "C" int mimo26f_capacity_main_store_prechecked(const Mimo26fMainStore *a) {
    return main_store(a,false);
}
extern "C" int mimo26f_capacity_main_gather(const Mimo26fMainGather *a) {
    if(!a)return IG_MIMO26F_MAIN_GEOMETRY;if(!a->rows)return 0;
    if(!shape(a->stream,a->rows,a->cache_tokens,a->element_bytes,a->reserved))return IG_MIMO26F_MAIN_GEOMETRY;
    const Mimo26fDsaBuffer b[]={a->locations,a->cache,a->output,a->status};
    const uint64_t need[]={uint64_t(a->rows)*8,uint64_t(a->cache_tokens)*576*a->element_bytes,
        uint64_t(a->rows)*576*a->element_bytes,4};
    for(unsigned i=0;i<4;++i){
        if(!mimo26f_dsa_extent(b[i],need[i],i==0?8:i==3?4:16))return IG_MIMO26F_MAIN_EXTENT;
        for(unsigned j=0;j<i;++j)if(mimo26f_dsa_overlap(b[i],b[j]))return IG_MIMO26F_MAIN_ALIAS;
    }
    auto s=launch_check(a->stream,a->locations,a->rows,a->cache_tokens,a->status,false);if(s)return s;
    auto stream=static_cast<cudaStream_t>(a->stream);
    if(a->element_bytes==1)gather<<<a->rows,256,0,stream>>>(static_cast<const int64_t*>(a->locations.data),
        static_cast<const uint8_t*>(a->cache.data),static_cast<uint8_t*>(a->output.data),static_cast<const uint32_t*>(a->status.data));
    else gather<<<a->rows,256,0,stream>>>(static_cast<const int64_t*>(a->locations.data),
        static_cast<const uint16_t*>(a->cache.data),static_cast<uint16_t*>(a->output.data),static_cast<const uint32_t*>(a->status.data));
    return cudaGetLastError();
}
