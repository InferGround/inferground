// Generated artifact, not hand-written.
//
// Produced offline (CPU only, no GPU) from DeepInfer's tilelang_ops/cuda/swa_index.py
// with the pinned tilelang==0.1.15 venv:
//   fn = expand_swa_index_tl
//   pf = fn.get_tir(width=1024)
//   k  = tilelang.compile(pf, target={"kind": "cuda", "arch": "sm_100a"})
//   open("swa_index.cu", "w").write(k.get_kernel_source())
//
// Pristine export: 39 lines, 2085 bytes,
// sha256 ea963e841e49407ef51856f2b77a6ec192b67e9c950acc9c9652db64ff159db1.
// Only this comment block was added; the code below is byte-identical.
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

extern "C" __global__ void _expand_swa_index_kernel(int* output, const int* pivots, int n);
extern "C" __global__ void __launch_bounds__(128, 1) _expand_swa_index_kernel(int* output, const int* pivots, int n) {
  cudaGridDependencySynchronize();
  #pragma unroll
  for (int i = 0; i < 32; ++i) {
    if (((((int)blockIdx.x) * 4) + (i >> 3)) < n) {
      int condval;
      if (((((i & 7) * 128) + ((int)threadIdx.x)) < pivots[(((((int64_t)((int)blockIdx.x)) * (int64_t)16) + ((((int64_t)i) >> (int64_t)3) * (int64_t)4)) + (int64_t)1)])) {
        condval = ((((i & 7) * 128) + pivots[((((int64_t)((int)blockIdx.x)) * (int64_t)16) + ((((int64_t)i) >> (int64_t)3) * (int64_t)4))]) + ((int)threadIdx.x));
      } else {
        int condval_1;
        if (((((i & 7) * 128) + ((int)threadIdx.x)) < (pivots[(((((int64_t)((int)blockIdx.x)) * (int64_t)16) + ((((int64_t)i) >> (int64_t)3) * (int64_t)4)) + (int64_t)1)] + pivots[(((((int64_t)((int)blockIdx.x)) * (int64_t)16) + ((((int64_t)i) >> (int64_t)3) * (int64_t)4)) + (int64_t)3)]))) {
          condval_1 = (((((i & 7) * 128) + pivots[(((((int64_t)((int)blockIdx.x)) * (int64_t)16) + ((((int64_t)i) >> (int64_t)3) * (int64_t)4)) + (int64_t)2)]) + ((int)threadIdx.x)) - pivots[(((((int64_t)((int)blockIdx.x)) * (int64_t)16) + ((((int64_t)i) >> (int64_t)3) * (int64_t)4)) + (int64_t)1)]);
        } else {
          condval_1 = -1;
        }
        condval = condval_1;
      }
      output[(((((int64_t)((int)blockIdx.x)) * (int64_t)4096) + (((int64_t)i) * (int64_t)128)) + ((int64_t)((int)threadIdx.x)))] = condval;
    }
  }
}

