#if defined(_MSC_VER) && !defined(__clang__) && _MSC_VER < 1940
#define _tl_orig_alignas alignas
#define alignas(N) _tl_orig_alignas((N) <= 64 ? (N) : 64)
#include <cuda.h>
#undef alignas
#define alignas _tl_orig_alignas
#endif
#include <tl_templates/cuda/reduce.h>
#include <tl_templates/cuda/scan.h>
#include <tl_templates/cuda/ldsm.h>
#include <tl_templates/cuda/threadblock_swizzle.h>
#include <tl_templates/cuda/debug.h>
#ifdef ENABLE_BF16
#include <tl_templates/cuda/cuda_bf16_fallbacks.cuh>
#endif

extern "C" __global__ void _compute_seqlens_k_zos_kernel(const int* prev_num_accepted_tokens, const int* remap, int* seqlens_k, const int* seqlens_q, int n_prev_seq, int n_seq);
extern "C" __global__ void __launch_bounds__(128, 1) _compute_seqlens_k_zos_kernel(const int* prev_num_accepted_tokens, const int* remap, int* seqlens_k, const int* seqlens_q, int n_prev_seq, int n_seq) {
  int sk = 0;
  cudaGridDependencySynchronize();
  if (((((int)blockIdx.x) * 128) + ((int)threadIdx.x)) < n_seq) {
    sk = (seqlens_k[((((int64_t)((int)blockIdx.x)) * (int64_t)128) + ((int64_t)((int)threadIdx.x)))] + seqlens_q[((((int64_t)((int)blockIdx.x)) * (int64_t)128) + ((int64_t)((int)threadIdx.x)))]);
    if (remap[((((int64_t)((int)blockIdx.x)) * (int64_t)128) + ((int64_t)((int)threadIdx.x)))] != -1) {
      int condval;
      if (((0 <= remap[((((int64_t)((int)blockIdx.x)) * (int64_t)128) + ((int64_t)((int)threadIdx.x)))]) && (remap[((((int64_t)((int)blockIdx.x)) * (int64_t)128) + ((int64_t)((int)threadIdx.x)))] < n_prev_seq))) {
        condval = prev_num_accepted_tokens[remap[((((int64_t)((int)blockIdx.x)) * (int64_t)128) + ((int64_t)((int)threadIdx.x)))]];
      } else {
        condval = 0;
      }
      sk = ((sk + condval) - 3);
    }
    seqlens_k[((((int64_t)((int)blockIdx.x)) * (int64_t)128) + ((int64_t)((int)threadIdx.x)))] = sk;
  }
}

