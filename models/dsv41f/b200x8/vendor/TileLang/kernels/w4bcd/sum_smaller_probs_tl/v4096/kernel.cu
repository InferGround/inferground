#if defined(_MSC_VER) && !defined(__clang__) && _MSC_VER < 1940
#define _tl_orig_alignas alignas
#define alignas(N) _tl_orig_alignas((N) <= 64 ? (N) : 64)
#include <cuda.h>
#undef alignas
#define alignas _tl_orig_alignas
#endif
#include <tl_templates/cuda/copy_sm90.h>
#include <tl_templates/cuda/copy_sm100.h>
#include <tl_templates/cuda/reduce.h>
#include <tl_templates/cuda/scan.h>
#include <tl_templates/cuda/ldsm.h>
#include <tl_templates/cuda/threadblock_swizzle.h>
#include <tl_templates/cuda/debug.h>
#ifdef ENABLE_BF16
#include <tl_templates/cuda/cuda_bf16_fallbacks.cuh>
#endif

extern "C" __global__ void _sum_smaller_probs_kernel(const float* logprobs, float* output, const int* sample_results, int logprobs_stride, int num_tokens);
extern "C" __global__ void __launch_bounds__(512, 1) _sum_smaller_probs_kernel(const float* logprobs, float* output, const int* sample_results, int logprobs_stride, int num_tokens) {
  int sample_result = 0;
  float thread_sum[1];
  float logprob_limit = 0x0p+0f/*0.000000e+00*/;
  float thread_sum_result[1];
  float logprobs_frag[8];
  float val = 0x0p+0f/*0.000000e+00*/;
  extern __shared__ __align__(1024) float workspace[];
  cudaGridDependencySynchronize();
  sample_result = sample_results[((int64_t)((int)blockIdx.x))];
  thread_sum[0] = 0x0p+0f/*0.000000e+00*/;
  if (sample_result < 0) {
    if (((int)threadIdx.x) == 0) {
      output[((int64_t)((int)blockIdx.x))] = 0x0p+0f/*0.000000e+00*/;
    }
  } else {
    float condval;
    if (((0 <= sample_result) && (sample_result < 4096))) {
      condval = logprobs[((((int64_t)((int)blockIdx.x)) * ((int64_t)logprobs_stride)) + ((int64_t)sample_result))];
    } else {
      condval = 0x0p+0f/*0.000000e+00*/;
    }
    logprob_limit = condval;
    *(ulonglong4*)(logprobs_frag + 0) = tl::load_global_256(&(*(ulonglong4*)(logprobs + ((((int64_t)((int)threadIdx.x)) * (int64_t)8) + (((int64_t)((int)blockIdx.x)) * ((int64_t)logprobs_stride))))));
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      val = logprobs_frag[i];
      if ((val < logprob_limit) || ((val == logprob_limit) && (((((int)threadIdx.x) * 8) + i) <= sample_result))) {
        thread_sum[0] = (thread_sum[0] + expf(val));
      }
    }
    thread_sum[0] = tl::AllReduce<tl::SumOp, 512, 1, 0, tl::NamedBarrier<512>>::run(thread_sum[0], (&(workspace[0])));
    if (((int)threadIdx.x) < 1) {
      thread_sum_result[0] = thread_sum[0];
    }
    if (((int)threadIdx.x) == 0) {
      output[((int64_t)((int)blockIdx.x))] = thread_sum_result[0];
    }
  }
}

