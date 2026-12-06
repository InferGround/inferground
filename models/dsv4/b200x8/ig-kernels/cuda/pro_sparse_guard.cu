// SPDX-License-Identifier: Apache-2.0
// Checked consumer glue for the K0-selected TRT sparse MLA cubins. This TU
// only validates resident data/metadata and output; attention math stays in
// the existing runner. Guard shape follows its P1 dual-pool contract.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <algorithm>

namespace {
__device__ __forceinline__ void value(__nv_bfloat16 raw, int* invalid, float& maximum) {
    const float x=__bfloat162float(raw);
    if (!isfinite(x)) atomicOr(invalid,1);
    else maximum=fmaxf(maximum,fabsf(x));
}
__global__ void inputs(const __nv_bfloat16* q,const __nv_bfloat16* swa,const __nv_bfloat16* dense,
                       const float* sinks,int* invalid,unsigned* maximum,int nq,int ns,int nd) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    float maxq=0.f,maxkv=0.f;
    if (i<nq) value(q[i],invalid,maxq);
    if (i<(ns+128)*512) {
        value(swa[i],invalid,maxkv);
        if (i>=ns*512 && __bfloat162float(swa[i])!=0.f) atomicOr(invalid,4);
    }
    if (i<(nd+128)*512) {
        value(dense[i],invalid,maxkv);
        if (i>=nd*512 && __bfloat162float(dense[i])!=0.f) atomicOr(invalid,4);
    }
    if (i<128 && !isfinite(sinks[i])) atomicOr(invalid,1);
    #pragma unroll
    for (int mask=16;mask>0;mask>>=1) {
        maxq=fmaxf(maxq,__shfl_xor_sync(0xffffffffu,maxq,mask));
        maxkv=fmaxf(maxkv,__shfl_xor_sync(0xffffffffu,maxkv,mask));
    }
    if (threadIdx.x%32==0) {
        atomicMax(maximum,__float_as_uint(maxq));
        atomicMax(maximum+1,__float_as_uint(maxkv));
    }
}
__global__ void metadata(const int* pages,const int* seq,const int* cumq,const int* lengths,
                         int* invalid,int width,int ns,int nd) {
    const int row=blockIdx.x, lane=threadIdx.x;
    const int length=lengths[row];
    const int visible=seq[row]<128 ? seq[row] : 128;
    if (lane==0 && (length<128 || length>width || seq[row]<1 || seq[row]>1048576 ||
                    cumq[row]!=row || cumq[row+1]!=row+1)) atomicOr(invalid,2);
    const int first=pages[static_cast<long long>(row)*width+lane];
    if (__syncthreads_count(first>=0)==0 && lane==0) atomicOr(invalid,2);
    for (int j=lane;j<width;j+=128) {
        const int index=pages[static_cast<long long>(row)*width+j];
        const bool valid=j<128 ? (j<visible ? (index>=0 && index<ns) : index==-1) :
            (j<length ? (index>=0 && index<nd) : index==-1);
        if (!valid) atomicOr(invalid,2);
    }
}
__global__ void numeric_bound(const unsigned* maximum,int* invalid,int width) {
    // A conservative finite FP32 accumulation domain, evaluated in F64 so
    // checking the bound cannot overflow. Actual Pro normalized inputs are
    // far inside it. No opaque attention launch consumes an unsafe bound.
    const double q=static_cast<double>(__uint_as_float(maximum[0]));
    const double kv=static_cast<double>(__uint_as_float(maximum[1]));
    if (512.0*q*kv>static_cast<double>(FLT_MAX) ||
        static_cast<double>(width)*kv>static_cast<double>(FLT_MAX)) atomicOr(invalid,16);
}
__global__ void output_values(const __nv_bfloat16* out,int count,int* invalid) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<count && !isfinite(__bfloat162float(out[i]))) atomicOr(invalid,8);
}
}
extern "C" int ig_pro_sparse_validate(const void* q,const void* swa,const void* dense,const float* sinks,
    const int* pages,const int* seq,const int* cumq,const int* lengths,int* invalid,unsigned* maximum,
    int m,int width,int ns,int nd) {
    if (!q || !swa || !dense || !sinks || !pages || !seq || !cumq || !lengths || !invalid || !maximum ||
        m<1 || m>128 || (width!=128 && width!=256 && width!=1152 && width!=8320) ||
        ns<1 || ns>16384 || nd<0 || nd>262144) return static_cast<int>(cudaErrorInvalidValue);
    int status=static_cast<int>(cudaMemsetAsync(invalid,0,4,cudaStreamPerThread));
    if (status) return status;
    status=static_cast<int>(cudaMemsetAsync(maximum,0,8,cudaStreamPerThread));
    if (status) return status;
    const int nq=m*128*512;
    const int count=std::max(nq,std::max((ns+128)*512,(nd+128)*512));
    inputs<<<(count+255)/256,256,0,cudaStreamPerThread>>>(static_cast<const __nv_bfloat16*>(q),
        static_cast<const __nv_bfloat16*>(swa),static_cast<const __nv_bfloat16*>(dense),sinks,invalid,maximum,nq,ns,nd);
    status=static_cast<int>(cudaGetLastError()); if (status) return status;
    metadata<<<m,128,0,cudaStreamPerThread>>>(pages,seq,cumq,lengths,invalid,width,ns,nd);
    status=static_cast<int>(cudaGetLastError()); if (status) return status;
    numeric_bound<<<1,1,0,cudaStreamPerThread>>>(maximum,invalid,width);
    return static_cast<int>(cudaGetLastError());
}
extern "C" int ig_pro_sparse_output(const void* output,int m,int* invalid) {
    if (!output || !invalid || m<1 || m>128) return static_cast<int>(cudaErrorInvalidValue);
    const int count=m*128*512;
    output_values<<<(count+255)/256,256,0,cudaStreamPerThread>>>(static_cast<const __nv_bfloat16*>(output),count,invalid);
    return static_cast<int>(cudaGetLastError());
}
