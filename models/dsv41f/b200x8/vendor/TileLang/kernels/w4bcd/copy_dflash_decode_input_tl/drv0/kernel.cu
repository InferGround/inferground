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

extern "C" __global__ void _copy_dflash_decode_input_kernel(int* dst_first_token_positions, const int* padding_first_token_positions, const int* src_first_token_positions, int dst_req_cnt, int padding_req_cnt, int src_req_cnt);
extern "C" __global__ void __launch_bounds__(128, 1) _copy_dflash_decode_input_kernel(int* dst_first_token_positions, const int* padding_first_token_positions, const int* src_first_token_positions, int dst_req_cnt, int padding_req_cnt, int src_req_cnt) {
  cudaGridDependencySynchronize();
  if (((((int)blockIdx.x) * 128) + ((int)threadIdx.x)) < dst_req_cnt) {
    if (((((int)blockIdx.x) * 128) + ((int)threadIdx.x)) < src_req_cnt) {
      dst_first_token_positions[((((int64_t)((int)blockIdx.x)) * (int64_t)128) + ((int64_t)((int)threadIdx.x)))] = src_first_token_positions[((((int64_t)((int)blockIdx.x)) * (int64_t)128) + ((int64_t)((int)threadIdx.x)))];
    } else {
      int condval;
      if (((((((int)blockIdx.x) * 128) + ((int)threadIdx.x)) - src_req_cnt) < padding_req_cnt)) {
        condval = padding_first_token_positions[(((((int64_t)((int)blockIdx.x)) * (int64_t)128) + ((int64_t)((int)threadIdx.x))) - ((int64_t)src_req_cnt))];
      } else {
        condval = 0;
      }
      dst_first_token_positions[((((int64_t)((int)blockIdx.x)) * (int64_t)128) + ((int64_t)((int)threadIdx.x)))] = condval;
    }
  }
}

