// Raw uint4 transfer follows TensorRT-LLM b7d6e624 vectorized_copy_impl.
// Copyright (c) 2025-2026, NVIDIA CORPORATION. Apache-2.0.
// The header is thin integer glue for the qualified fixed record protocol.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>
namespace mimo26f_source_record {
struct Header {int32_t ids[8];uint32_t weights[8];uint64_t epoch;uint32_t ordinal,layer;int32_t active;uint32_t reserved[3];};
static_assert(sizeof(Header)==96&&offsetof(Header,active)==80,"fixed record ABI");
__global__ void pack(const uint4* h3,const uint4* ids,const uint4* weights,uint4* output,
 uint64_t epoch,uint32_t ordinal,uint32_t layer,int active) {
 const unsigned lane=threadIdx.x;
 for(unsigned vector=lane;vector<1536;vector+=256)output[vector]=active?h3[vector]:uint4{0,0,0,0};
 auto* header=reinterpret_cast<Header*>(output+1536);
 if(lane<2)reinterpret_cast<uint4*>(header->ids)[lane]=active?ids[lane]:uint4{~0u,~0u,~0u,~0u};
 if(lane<2)reinterpret_cast<uint4*>(header->weights)[lane]=active?weights[lane]:uint4{0,0,0,0};
 if(lane==0){header->epoch=epoch;header->ordinal=ordinal;header->layer=layer;header->active=active;header->reserved[0]=header->reserved[1]=header->reserved[2]=0;}
}
}
extern "C" int mimo26f_source_record_load() {cudaFuncAttributes a{};return (int)cudaFuncGetAttributes(&a,mimo26f_source_record::pack);}
extern "C" int mimo26f_source_record_pack(void* stream,const void* h3,const void* ids,const void* weights,void* output,
 uint64_t epoch,uint32_t ordinal,uint32_t layer,int active) {
 if(!stream||!output||(active!=0&&active!=1)||(active&&(!h3||!ids||!weights))||layer<3||layer>=78)return -1;
 mimo26f_source_record::pack<<<1,256,0,static_cast<cudaStream_t>(stream)>>>(static_cast<const uint4*>(h3),static_cast<const uint4*>(ids),static_cast<const uint4*>(weights),static_cast<uint4*>(output),epoch,ordinal,layer,active);
 return (int)cudaPeekAtLastError();
}

// Production requests have a fixed nonempty peer set. The standalone transport
// fixture also allows empty work, so enforce this extra production invariant.
namespace mimo26f_source_record {
__global__ void check_scope(const int32_t* masks,int32_t* status,uint32_t expected) {
 if(threadIdx.x||blockIdx.x||*status)return;
 uint32_t actual=0;
 for(unsigned source=0;source<8;source++) {
  if(masks[source]!=0&&masks[source]!=1){*status=203;return;}
  if(masks[source])actual|=1u<<source;
 }
 if(actual!=expected)*status=202;
}
}
extern "C" int mimo26f_source_scope_load() {cudaFuncAttributes a{};return (int)cudaFuncGetAttributes(&a,mimo26f_source_record::check_scope);}
extern "C" int mimo26f_source_scope_check(void* stream,const int32_t* masks,int32_t* status,uint32_t expected) {
 if(!stream||!masks||!status||(expected!=1&&expected!=255))return -1;
 mimo26f_source_record::check_scope<<<1,1,0,static_cast<cudaStream_t>(stream)>>>(masks,status,expected);
 return (int)cudaPeekAtLastError();
}
