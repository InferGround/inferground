#include <cstdio>
#include <cstdlib>
// Host glue only. Kernel templates are copied from the selected upstream pins.
#pragma once
#include "r4_api.h"
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>
#include "cute/tensor.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/numeric_types.h"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/epilogue/dispatch_policy.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/group_array_problem_shape.hpp"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"
namespace mimo26f_r4 {
using namespace cute;
inline thread_local std::string last_error;
inline void cuda_ok(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
inline void cutlass_ok(cutlass::Status status) {
  if (status != cutlass::Status::kSuccess) throw std::runtime_error(cutlassGetStatusString(status));
}
struct Plan {
  int device = -1;
  int sms = 0;
  size_t allocated = 0;
  cudaStream_t last_stream = nullptr;
  std::vector<void*> allocations;
  Plan() {
    cuda_ok(cudaGetDevice(&device));
    cuda_ok(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
  }
  void* allocate(size_t bytes) {
    void* result = nullptr;
    if (bytes) { cuda_ok(cudaMalloc(&result,bytes));allocations.push_back(result);allocated+=bytes; }
    return result;
  }
  template<class T> T* upload(const std::vector<T>& rows) {
    auto* result=static_cast<T*>(allocate(rows.size()*sizeof(T)));
    if (!rows.empty()) cuda_ok(cudaMemcpy(result,rows.data(),rows.size()*sizeof(T),cudaMemcpyHostToDevice));
    return result;
  }
  virtual void run(cudaStream_t stream)=0;
  virtual ~Plan() {
    if(!allocations.empty()) {
      if(cudaDeviceSynchronize()!=cudaSuccess) {
        std::fputs("pointer probe: metadata final fence failed; aborting with live allocations\n",stderr);
        std::abort();
      }
      for(auto* ptr:allocations) {
        if(cudaFree(ptr)!=cudaSuccess) {
          std::fputs("pointer probe: freeing fenced metadata failed\n",stderr);
          std::abort();
        }
      }
    }
  }
};
struct EmptyPlan final:Plan { void run(cudaStream_t) override {} };
inline void validate(int groups,const int* rows,int n,int k,const void* a,const void* b,
                     const float* sa,const float* sb,void* output,bool grouped) {
  if (!rows || groups<1 || groups>32 || n<1 || n>131072 || k<128 || k>32768 || k%128)
    throw std::invalid_argument("invalid shape or missing row table");
  if (grouped && n%128) throw std::invalid_argument("grouped N requires block-128 alignment");
  int64_t total=0;
  for(int g=0;g<groups;++g) {
    if(rows[g]<0 || rows[g]>4096) throw std::invalid_argument("invalid group rows");
    total+=rows[g];
  }
  if(total>4096) throw std::invalid_argument("row capacity exceeded");
  if(!grouped && (groups!=1 || total>64)) throw std::invalid_argument("dense probe supports one group and M <= 64");
  if(total && (!a || !b || !sa || !sb || !output)) throw std::invalid_argument("missing device buffer");
  if(total && ((reinterpret_cast<uintptr_t>(a)|reinterpret_cast<uintptr_t>(b)|
      reinterpret_cast<uintptr_t>(sa)|reinterpret_cast<uintptr_t>(sb)|reinterpret_cast<uintptr_t>(output))%16))
    throw std::invalid_argument("device buffer requires 16-byte alignment");
}
}
extern "C" const char* mimo26f_r4_error() { return mimo26f_r4::last_error.c_str(); }
extern "C" int mimo26f_r4_run(void* opaque,void* stream) {
  using namespace mimo26f_r4;
  try {
    if(!opaque) throw std::invalid_argument("null plan");
    auto* plan=static_cast<Plan*>(opaque);int device=-1;cuda_ok(cudaGetDevice(&device));
    if(device!=plan->device) throw std::invalid_argument("plan device mismatch");
    plan->last_stream=static_cast<cudaStream_t>(stream);plan->run(plan->last_stream);
    last_error.clear();return 0;
  } catch(const std::exception& error) { last_error=error.what();return 1; }
}
extern "C" int mimo26f_r4_destroy(void* opaque) {
  using namespace mimo26f_r4;
  try {
    if(!opaque) throw std::invalid_argument("null plan");
    auto* plan=static_cast<Plan*>(opaque);int device=-1;cuda_ok(cudaGetDevice(&device));
    if(device!=plan->device) throw std::invalid_argument("destroy device mismatch");
    cuda_ok(cudaStreamSynchronize(plan->last_stream));delete plan;last_error.clear();return 0;
  } catch(const std::exception& error) { last_error=error.what();return 1; }
}
extern "C" size_t mimo26f_r4_bytes(void* opaque) {
  return opaque?static_cast<mimo26f_r4::Plan*>(opaque)->allocated:0;
}
extern "C" int mimo26f_r4_run_many(void* opaque,void* stream,int repetitions) {
  if(repetitions<1 || repetitions>10000) {
    mimo26f_r4::last_error="invalid timing repetition count";return 1;
  }
  for(int i=0;i<repetitions;++i) {
    if(mimo26f_r4_run(opaque,stream)) return 1;
  }
  return 0;
}
