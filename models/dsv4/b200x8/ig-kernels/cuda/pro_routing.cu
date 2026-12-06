// Pro specialization of the approved K0 routing closures.
// Hash: SGLang Apache-2.0 hash_topk.cuh, 00c3b143c081b9edf5b8c30b23641f91ce9dfe8b.
// Score: existing ig_kernels.cu warp biased top-k, source SHA in the P2e audit.
// Adaptations: fixed Pro 384/6 geometry, I32 tokens/table, official no-floor
// normalization, explicit finite/range/sum flags, and device proof values.
// No framework, PDL, shared-expert slots or runtime compilation is required.
// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace {
constexpr int kExperts=384, kTop=6, kVocab=129280;
__device__ __forceinline__ float hash_score(float x) {
    // Pinned SGLang scalar closure, unchanged.
    const float softplus=fmaxf(x,0.0f)+log1pf(expf(-fabsf(x)));
    return sqrtf(softplus);
}
__device__ __forceinline__ float score_value(float x) {
    // Pinned K0 mode-3 scalar closure, unchanged.
    if(x>20.0f)return sqrtf(x);
    if(x< -20.0f)return sqrtf(expf(x));
    return sqrtf(log1pf(expf(x)));
}
__device__ __forceinline__ bool better(float a,int ai,float b,int bi) {
    return a>b||(a==b&&ai<bi);
}
template<bool Hash>
__device__ __forceinline__ void fail_row(int row,int lane,int reason,int* ids,float* weights,float* proof,int* invalid) {
    if(lane==0)atomicOr(invalid,reason);
    if(lane<kTop){ids[row*kTop+lane]=-1;weights[row*kTop+lane]=0.0f;}
    if constexpr(Hash){if(lane<kTop)proof[row*kTop+lane]=0.0f;}
    else {for(int e=lane;e<kExperts;e+=32)proof[row*kExperts+e]=0.0f;}
}
template<bool Hash>
__global__ void pro_route(int* ids,float* weights,float* proof,int* invalid,const float* logits,
    const float* bias,const int* tokens,const int* table,int rows,float scale,
    const int* real_rows) {
    const int tid=blockIdx.x*blockDim.x+threadIdx.x;
    const int row=tid/32,lane=threadIdx.x%32;
    if(row>=rows)return;
    if constexpr(Hash) {
        if (real_rows) {
            const int bound = *real_rows;
            if (bound < 0 || bound > rows) {
                fail_row<true>(row,lane,16,ids,weights,proof,invalid);
                return;
            }
            if (row >= bound) {
                if (lane < kTop) {
                    ids[row*kTop+lane] = -1;
                    weights[row*kTop+lane] = 0.0f;
                    proof[row*kTop+lane] = 0.0f;
                }
                return;
            }
        }
    }
    const float* log=logits+row*kExperts;
    bool invalid_value=false;
    for(int e=lane;e<kExperts;e+=32) {
        invalid_value|=!isfinite(log[e]);
        if constexpr(!Hash)invalid_value|=!isfinite(bias[e]);
    }
    if(__any_sync(0xffffffffu,invalid_value)) {
        fail_row<Hash>(row,lane,1,ids,weights,proof,invalid);return;
    }
    if constexpr(Hash) {
        const int token=tokens[row];
        if(token<0||token>=kVocab){fail_row<true>(row,lane,2,ids,weights,proof,invalid);return;}
        const int expert=lane<kTop?table[token*kTop+lane]:0;
        if(__any_sync(0xffffffffu,lane<kTop&&(expert<0||expert>=kExperts))) {
            fail_row<true>(row,lane,4,ids,weights,proof,invalid);return;
        }
        const float p=lane<kTop?hash_score(log[expert]):0.0f;
        float sum=p;
        #pragma unroll
        for(int mask=16;mask>0;mask>>=1)sum=__fadd_rn(sum,__shfl_xor_sync(0xffffffffu,sum,mask));
        if(__any_sync(0xffffffffu,!isfinite(sum)||!(sum>0.0f))) {
            fail_row<true>(row,lane,8,ids,weights,proof,invalid);return;
        }
        if(lane<kTop) {
            ids[row*kTop+lane]=expert;proof[row*kTop+lane]=p;
            weights[row*kTop+lane]=__fmul_rn(__fdiv_rn(p,sum),scale);
        }
    }else {
        float p[12],select[12];
        #pragma unroll
        for(int j=0;j<12;j++) {
            const int e=lane+j*32;
            p[j]=score_value(log[e]);select[j]=__fadd_rn(p[j],bias[e]);
            proof[row*kExperts+e]=p[j];
        }
        float sum=0.0f;
        #pragma unroll
        for(int slot=0;slot<kTop;slot++) {
            float best=-INFINITY,best_p=0.0f;int index=0x7fffffff;
            #pragma unroll
            for(int j=0;j<12;j++) {
                const int e=lane+j*32;
                if(better(select[j],e,best,index)){best=select[j];best_p=p[j];index=e;}
            }
            #pragma unroll
            for(int mask=16;mask>0;mask>>=1) {
                const float other=__shfl_xor_sync(0xffffffffu,best,mask);
                const float other_p=__shfl_xor_sync(0xffffffffu,best_p,mask);
                const int other_i=__shfl_xor_sync(0xffffffffu,index,mask);
                if(better(other,other_i,best,index)){best=other;best_p=other_p;index=other_i;}
            }
            #pragma unroll
            for(int j=0;j<12;j++)if(lane+j*32==index)select[j]=-INFINITY;
            if(lane==0){ids[row*kTop+slot]=index;weights[row*kTop+slot]=best_p;}
            sum=__fadd_rn(sum,best_p);
        }
        if(!isfinite(sum)||!(sum>0.0f)){fail_row<false>(row,lane,8,ids,weights,proof,invalid);return;}
        // K0 normalizes its own six stores on lane 0, preserving reduction
        // and divide/multiply order without cross-lane global reads.
        if(lane==0)for(int slot=0;slot<kTop;slot++) {
            const int i=row*kTop+slot;weights[i]=__fmul_rn(__fdiv_rn(weights[i],sum),scale);
        }
    }
}
} // namespace

extern "C" int ig_pro_routing(int* ids,float* weights,float* proof,int* invalid,const float* logits,
    const void* auxiliary,const int* tokens,int rows,int hash,float scale) {
    if(rows<1||(rows>128&&rows!=256&&rows!=512&&rows!=1024)||(hash!=0&&hash!=1)||!ids||!weights||!proof||!invalid||!logits||!auxiliary
        ||(hash&&!tokens)||!std::isfinite(scale)||!(scale>0.0f))return static_cast<int>(cudaErrorInvalidValue);
    auto status=cudaMemsetAsync(invalid,0,sizeof(int),cudaStreamPerThread);
    if(status!=cudaSuccess)return static_cast<int>(status);
    const dim3 block(128),grid((rows+3)/4);
    if(hash)pro_route<true><<<grid,block,0,cudaStreamPerThread>>>(ids,weights,proof,invalid,logits,nullptr,tokens,
        static_cast<const int*>(auxiliary),rows,scale,nullptr);
    else pro_route<false><<<grid,block,0,cudaStreamPerThread>>>(ids,weights,proof,invalid,logits,
        static_cast<const float*>(auxiliary),nullptr,nullptr,rows,scale,nullptr);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int ig_pro_hash_routing_decode_on_stream(
    int* ids, float* weights, float* proof, int* invalid, const float* logits,
    const int* table, const int* tokens, const int* real_rows, int rows, float scale, cudaStream_t stream) {
    switch (rows) {
        case 1: case 2: case 4: case 8: case 12: case 16: case 24: case 32: break;
        default: return static_cast<int>(cudaErrorInvalidValue);
    }
    if (!ids || !weights || !proof || !invalid || !logits || !table || !tokens || !stream
        || !std::isfinite(scale) || !(scale > 0.0f))
        return static_cast<int>(cudaErrorInvalidValue);
    const auto status = cudaMemsetAsync(invalid, 0, sizeof(int), stream);
    if (status != cudaSuccess) return static_cast<int>(status);
    pro_route<true><<<(rows + 3) / 4, 128, 0, stream>>>(ids, weights, proof, invalid, logits,
                                          nullptr, tokens, table, rows, scale, real_rows);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int ig_pro_hash_routing_b32_on_stream(
    int* ids, float* weights, float* proof, int* invalid, const float* logits,
    const int* table, const int* tokens, const int* real_rows, float scale, cudaStream_t stream) {
    return ig_pro_hash_routing_decode_on_stream(ids, weights, proof, invalid, logits, table,
                                               tokens, real_rows, 32, scale, stream);
}
