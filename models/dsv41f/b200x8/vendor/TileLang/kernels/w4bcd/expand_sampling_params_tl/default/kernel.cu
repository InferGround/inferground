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

extern "C" __global__ void _expand_sampling_params_kernel(const int* local_step, const int* row_to_req, const int* sample_positions, int* sample_positions_q, const uint64_t* seq_seeds, uint64_t* seq_seeds_q, const float* temperatures, float* temperatures_q, const int* top_ks, int* top_ks_q, const float* top_ps, float* top_ps_q, int req_cnt, int total_q);
extern "C" __global__ void __launch_bounds__(64, 1) _expand_sampling_params_kernel(const int* local_step, const int* row_to_req, const int* sample_positions, int* sample_positions_q, const uint64_t* seq_seeds, uint64_t* seq_seeds_q, const float* temperatures, float* temperatures_q, const int* top_ks, int* top_ks_q, const float* top_ps, float* top_ps_q, int req_cnt, int total_q) {
  int req = 0;
  cudaGridDependencySynchronize();
  if (((((int)blockIdx.x) * 64) + ((int)threadIdx.x)) < total_q) {
    req = row_to_req[((((int64_t)((int)blockIdx.x)) * (int64_t)64) + ((int64_t)((int)threadIdx.x)))];
    float condval;
    if (((0 <= req) && (req < req_cnt))) {
      condval = temperatures[req];
    } else {
      condval = 0x0p+0f/*0.000000e+00*/;
    }
    temperatures_q[((((int64_t)((int)blockIdx.x)) * (int64_t)64) + ((int64_t)((int)threadIdx.x)))] = condval;
    float condval_1;
    if (((0 <= req) && (req < req_cnt))) {
      condval_1 = top_ps[req];
    } else {
      condval_1 = 0x0p+0f/*0.000000e+00*/;
    }
    top_ps_q[((((int64_t)((int)blockIdx.x)) * (int64_t)64) + ((int64_t)((int)threadIdx.x)))] = condval_1;
    int condval_2;
    if (((0 <= req) && (req < req_cnt))) {
      condval_2 = top_ks[req];
    } else {
      condval_2 = 0;
    }
    top_ks_q[((((int64_t)((int)blockIdx.x)) * (int64_t)64) + ((int64_t)((int)threadIdx.x)))] = condval_2;
    int condval_3;
    if (((0 <= req) && (req < req_cnt))) {
      condval_3 = sample_positions[req];
    } else {
      condval_3 = 0;
    }
    sample_positions_q[((((int64_t)((int)blockIdx.x)) * (int64_t)64) + ((int64_t)((int)threadIdx.x)))] = ((local_step[((((int64_t)((int)blockIdx.x)) * (int64_t)64) + ((int64_t)((int)threadIdx.x)))] * 10000019) + condval_3);
    uint64_t condval_4;
    if (((0 <= req) && (req < req_cnt))) {
      condval_4 = seq_seeds[req];
    } else {
      condval_4 = (uint64_t)0;
    }
    seq_seeds_q[((((int64_t)((int)blockIdx.x)) * (int64_t)64) + ((int64_t)((int)threadIdx.x)))] = condval_4;
  }
}

