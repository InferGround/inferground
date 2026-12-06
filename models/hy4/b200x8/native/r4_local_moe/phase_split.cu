/*
 * Copyright (c) 2022-2024, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>
#include <limits>

static inline __device__ void st_flag_release(uint32_t const& flag, uint32_t* flag_addr)
{
#if __CUDA_ARCH__ >= 700
    asm volatile("st.global.release.sys.b32 [%1], %0;" ::"r"(flag), "l"(flag_addr));
#else
    __threadfence_system();
    asm volatile("st.global.volatile.b32 [%1], %0;" ::"r"(flag), "l"(flag_addr));
#endif
}

static inline __device__ uint32_t ld_flag_acquire(uint32_t* flag_addr)
{
    uint32_t flag;
#if __CUDA_ARCH__ >= 700
    asm volatile("ld.global.acquire.sys.b32 %0, [%1];" : "=r"(flag) : "l"(flag_addr));
#else
    asm volatile("ld.global.volatile.b32 %0, [%1];" : "=r"(flag) : "l"(flag_addr));
#endif
    return flag;
}

// Measurement only: immutable payload copies separated by fixed-rank system publication.
// The ordered flag operations above are preserved from the pinned Apache-2.0 TRT source.
struct PhaseParams {
    uint8_t* inputs[8];
    uint32_t* signals[8];
    const uint8_t* a;
    const uint8_t* b;
    uint8_t* output;
    uint32_t* epoch;
    uint32_t* status;
    uint64_t timeout_cycles;
    uint32_t row_bytes;
    int32_t rank;
    int32_t skipped_rank;
    uint32_t reserved;
};
static_assert(sizeof(PhaseParams)==192,"measurement phase ABI extent");
static_assert(offsetof(PhaseParams,epoch)==152,"measurement phase epoch ABI");
static constexpr uint32_t H=24576;
__device__ bool inactive(const PhaseParams& p) {return *p.status!=0;}
__global__ void producer(PhaseParams p,int frame) {
    if(inactive(p))return;
    if(*p.epoch==0u||*p.epoch>UINT32_MAX-2u) {
        if(blockIdx.x==0&&threadIdx.x==0)atomicCAS(p.status,0u,2001u);
        return;
    }
    if(p.rank==p.skipped_rank) {
        if(blockIdx.x==0&&threadIdx.x==0)atomicCAS(p.status,0u,3007u);
        return;
    }
    const uint4* src=reinterpret_cast<const uint4*>(frame==1?p.b:p.a);
    uint4* dst=reinterpret_cast<uint4*>(p.inputs[p.rank]);
    for(uint32_t i=blockIdx.x*blockDim.x+threadIdx.x;i<H/16;i+=blockDim.x*gridDim.x)dst[i]=src[i];
}
__global__ void phase_barrier(PhaseParams p,bool consumed) {
    if(inactive(p))return;
    const uint32_t tag=*p.epoch+uint32_t(consumed);
    const uint32_t offset=(tag%2u)*8u;
    if(threadIdx.x<8)st_flag_release(tag,p.signals[threadIdx.x]+offset+p.rank);
    __syncthreads();
    if(threadIdx.x<8) {
        const uint64_t start=clock64();
        while(ld_flag_acquire(p.signals[p.rank]+offset+threadIdx.x)!=tag) {
            if(atomicAdd(p.status,0u)!=0u)break;
            if(clock64()-start>=p.timeout_cycles) {
                atomicCAS(p.status,0u,1000u+uint32_t(consumed)*8u+threadIdx.x+1u);
                break;
            }
        }
    }
    __syncthreads();
    if(consumed&&threadIdx.x==0&&!inactive(p))*p.epoch+=2u;
}
__global__ void consumer(PhaseParams p,int frame) {
    if(inactive(p))return;
    uint4* dst=reinterpret_cast<uint4*>(p.output+uint64_t(frame)*8u*H);
    for(uint32_t i=blockIdx.x*blockDim.x+threadIdx.x;i<8u*H/16;i+=blockDim.x*gridDim.x) {
        const uint32_t source=i/(H/16),offset=i%(H/16);
        dst[i]=reinterpret_cast<const uint4*>(p.inputs[source])[offset];
    }
}
struct Span {uintptr_t begin,end;};
static bool span(Span* out,const void* pointer,size_t bytes,size_t alignment) {
    const uintptr_t begin=reinterpret_cast<uintptr_t>(pointer);
    if(!begin||begin%alignment||bytes>std::numeric_limits<uintptr_t>::max()-begin)return false;
    *out=Span{begin,begin+bytes};return true;
}
extern "C" int phase_probe_validate(const PhaseParams* p) noexcept {
    if(!p||p->rank<0||p->rank>=8||p->row_bytes!=H||p->reserved||p->timeout_cycles==0||p->timeout_cycles>200000000000ull||p->skipped_rank < -1||p->skipped_rank>7)return 1;
    Span spans[21];size_t count=0;
    for(int rank=0;rank<8;rank++) {
        if(!span(&spans[count++],p->inputs[rank],H,16)||!span(&spans[count++],p->signals[rank],64,4))return 2;
    }
    if(!span(&spans[count++],p->a,H,16)||!span(&spans[count++],p->b,H,16)||!span(&spans[count++],p->output,3*8*H,16)||!span(&spans[count++],p->epoch,4,4)||!span(&spans[count++],p->status,4,4))return 2;
    for(size_t i=0;i<count;i++)for(size_t j=0;j<i;j++)if(spans[i].begin<spans[j].end&&spans[j].begin<spans[i].end)return 3;
    return 0;
}
extern "C" int phase_probe_abi(uint64_t* fields) noexcept {
    if(!fields)return 1;
    fields[0]=sizeof(PhaseParams);fields[1]=offsetof(PhaseParams,a);fields[2]=offsetof(PhaseParams,epoch);fields[3]=offsetof(PhaseParams,timeout_cycles);fields[4]=offsetof(PhaseParams,rank);return 0;
}
extern "C" int phase_probe_load() noexcept {
    cudaFuncAttributes a{};cudaError_t rc=cudaFuncGetAttributes(&a,producer);if(rc!=cudaSuccess)return int(rc);
    rc=cudaFuncGetAttributes(&a,phase_barrier);if(rc!=cudaSuccess)return int(rc);
    return int(cudaFuncGetAttributes(&a,consumer));
}
extern "C" int phase_probe_launch(const PhaseParams* p,void* raw_stream) noexcept {
    const int valid=phase_probe_validate(p);if(valid)return valid;
    if(!raw_stream)return 4;
    int device=-1;cudaError_t rc=cudaGetDevice(&device);if(rc!=cudaSuccess)return 16+int(rc);
    if(device!=p->rank)return 5;
    cudaStream_t stream=static_cast<cudaStream_t>(raw_stream);
    for(int frame=0;frame<3;frame++) {
        producer<<<8,256,0,stream>>>(*p,frame);rc=cudaPeekAtLastError();if(rc!=cudaSuccess)return 16+int(rc);
        phase_barrier<<<1,32,0,stream>>>(*p,false);rc=cudaPeekAtLastError();if(rc!=cudaSuccess)return 16+int(rc);
        consumer<<<64,256,0,stream>>>(*p,frame);rc=cudaPeekAtLastError();if(rc!=cudaSuccess)return 16+int(rc);
        phase_barrier<<<1,32,0,stream>>>(*p,true);rc=cudaPeekAtLastError();if(rc!=cudaSuccess)return 16+int(rc);
    }
    return 0;
}

// Host-only split submission. The three original CUDA kernels above are unchanged.
extern "C" int phase_probe_enqueue_validate(const PhaseParams* p,void* raw_stream,
    int frame,int operation) noexcept {
    const int valid=phase_probe_validate(p);if(valid)return valid;
    if(!raw_stream)return 4;
    if(frame<0||frame>=3||operation<0||operation>=3)return 6;
    return 0;
}
extern "C" int phase_probe_enqueue(const PhaseParams* p,void* raw_stream,
    int frame,int operation) noexcept {
    const int valid=phase_probe_enqueue_validate(p,raw_stream,frame,operation);
    if(valid)return valid;
    int device=-1;cudaError_t rc=cudaGetDevice(&device);if(rc!=cudaSuccess)return 16+int(rc);
    if(device!=p->rank)return 5;
    cudaStream_t stream=static_cast<cudaStream_t>(raw_stream);
    if(operation==0)producer<<<8,256,0,stream>>>(*p,frame);
    else if(operation==1)phase_barrier<<<1,32,0,stream>>>(*p,false);
    else phase_barrier<<<1,32,0,stream>>>(*p,true);
    rc=cudaPeekAtLastError();return rc==cudaSuccess?0:16+int(rc);
}
