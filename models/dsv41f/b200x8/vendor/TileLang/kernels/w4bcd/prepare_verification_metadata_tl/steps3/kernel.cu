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

extern "C" __global__ void _prepare_verification_metadata_kernel(const int* ftp, signed char* is_verify, int* local_step, int* row_to_req, const int* seqlen_q, int req_cnt, int total_q);
extern "C" __global__ void __launch_bounds__(32, 1) _prepare_verification_metadata_kernel(const int* ftp, signed char* is_verify, int* local_step, int* row_to_req, const int* seqlen_q, int req_cnt, int total_q) {
  int start = 0;
  int length = 0;
  cudaGridDependencySynchronize();
  start = ftp[((int64_t)((int)blockIdx.x))];
  length = seqlen_q[((int64_t)((int)blockIdx.x))];
  for (int tile = 0; tile < ((length + 31) >> 5); ++tile) {
    if (((tile * 32) + ((int)threadIdx.x)) < length) {
      if (0 <= (((tile * 32) + start) + ((int)threadIdx.x))) {
        if ((((tile * 32) + start) + ((int)threadIdx.x)) < total_q) {
          row_to_req[(((((int64_t)tile) * (int64_t)32) + ((int64_t)start)) + ((int64_t)((int)threadIdx.x)))] = ((int)blockIdx.x);
        }
      }
    }
    if (((tile * 32) + ((int)threadIdx.x)) < length) {
      if (0 <= (((tile * 32) + start) + ((int)threadIdx.x))) {
        if ((((tile * 32) + start) + ((int)threadIdx.x)) < total_q) {
          local_step[(((((int64_t)tile) * (int64_t)32) + ((int64_t)start)) + ((int64_t)((int)threadIdx.x)))] = ((tile * 32) + ((int)threadIdx.x));
        }
      }
    }
    if (((tile * 32) + ((int)threadIdx.x)) < length) {
      if (0 <= (((tile * 32) + start) + ((int)threadIdx.x))) {
        if ((((tile * 32) + start) + ((int)threadIdx.x)) < total_q) {
          is_verify[(((((int64_t)tile) * (int64_t)32) + ((int64_t)start)) + ((int64_t)((int)threadIdx.x)))] = ((signed char)((((tile * 32) + ((int)threadIdx.x)) + 1) < length));
        }
      }
    }
  }
}

