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

extern "C" __global__ void _prepare_cp_mirror_kernel(int* cu_lens, const int* cu_seqlens_k, const int* cu_seqlens_q, int batch_size);
extern "C" __global__ void _prepare_cp_mirror_kernel_1(const int* cu_lens, const int* cu_seqlens_k, const int* cu_seqlens_q, int* ke_out, int* ks_out, int* mirror_cp_index, int* mirror_cp_reverse_index, int batch_size, int cp_rank, int output_len, int total_q);
extern "C" __global__ void __launch_bounds__(256, 1) _prepare_cp_mirror_kernel(int* cu_lens, const int* cu_seqlens_k, const int* cu_seqlens_q, int batch_size) {
  int running_total = 0;
  extern __shared__ __align__(1024) int vals[];
  cudaGridDependencySynchronize();
  running_total = 0;
  for (int chunk = 0; chunk < ((batch_size + 255) >> 8); ++chunk) {
    if (((chunk * 256) + ((int)threadIdx.x)) < batch_size) {
      int sq = (cu_seqlens_q[(((((int64_t)chunk) * (int64_t)256) + ((int64_t)((int)threadIdx.x))) + (int64_t)1)] - cu_seqlens_q[((((int64_t)chunk) * (int64_t)256) + ((int64_t)((int)threadIdx.x)))]);
      int sk = (cu_seqlens_k[(((((int64_t)chunk) * (int64_t)256) + ((int64_t)((int)threadIdx.x))) + (int64_t)1)] - cu_seqlens_k[((((int64_t)chunk) * (int64_t)256) + ((int64_t)((int)threadIdx.x)))]);
      if (((int)blockIdx.x) == 3) {
        vals[((int)threadIdx.x)] = (((sq + 7) >> 3) * 2);
      }
      if (((int)blockIdx.x) == 0) {
        vals[((int)threadIdx.x)] = max(1, (sk >> 2));
      }
      if (((int)blockIdx.x) == 1) {
        vals[((int)threadIdx.x)] = max(1, (sk >> 3));
      }
      if (((int)blockIdx.x) == 2) {
        vals[((int)threadIdx.x)] = max(1, (sk >> 7));
      }
    } else {
      vals[((int)threadIdx.x)] = 0;
    }
    __syncthreads();
    tl::CumSum1D<256, false>::run((&(vals[0])), (&(vals[0])), 256);
    __syncthreads();
    if (((chunk * 256) + ((int)threadIdx.x)) < batch_size) {
      if (((int)threadIdx.x) == 0) {
        cu_lens[(((((int64_t)chunk) * (int64_t)256) + (((int64_t)((int)blockIdx.x)) * (((int64_t)batch_size) + (int64_t)1))) + ((int64_t)((int)threadIdx.x)))] = running_total;
      } else {
        cu_lens[(((((int64_t)chunk) * (int64_t)256) + (((int64_t)((int)blockIdx.x)) * (((int64_t)batch_size) + (int64_t)1))) + ((int64_t)((int)threadIdx.x)))] = (running_total + vals[(((int)threadIdx.x) - 1)]);
      }
    }
    running_total = (running_total + vals[255]);
    __syncthreads();
  }
  if (((int)threadIdx.x) == 0) {
    cu_lens[((((int64_t)((int)blockIdx.x)) * (((int64_t)batch_size) + (int64_t)1)) + ((int64_t)batch_size))] = running_total;
  }
}

extern "C" __global__ void __launch_bounds__(256, 1) _prepare_cp_mirror_kernel_1(const int* cu_lens, const int* cu_seqlens_k, const int* cu_seqlens_q, int* ke_out, int* ks_out, int* mirror_cp_index, int* mirror_cp_reverse_index, int batch_size, int cp_rank, int output_len, int total_q) {
  int seg = 0;
  int hi = 0;
  int mid = 0;
  int seg_1 = 0;
  int hi_1 = 0;
  int mid_1 = 0;
  cudaGridDependencySynchronize();
  if (((int)blockIdx.x) < ((total_q + 255) >> 8)) {
    if (((((int)blockIdx.x) * 256) + ((int)threadIdx.x)) < total_q) {
      seg = 0;
      hi = batch_size;
      while (1) {
        if (!((seg < hi))) { break; }
        mid = (((seg + hi) + 1) >> 1);
        int condval;
        if (((0 <= mid) && (mid <= batch_size))) {
          condval = cu_seqlens_q[mid];
        } else {
          condval = 0;
        }
        if (condval <= ((((int)blockIdx.x) * 256) + ((int)threadIdx.x))) {
          seg = mid;
        } else {
          hi = (mid - 1);
        }
      }
      int condval_1;
      if (((-1 <= seg) && (seg < batch_size))) {
        condval_1 = cu_seqlens_q[(((int64_t)seg) + (int64_t)1)];
      } else {
        condval_1 = 0;
      }
      int condval_2;
      if (((0 <= seg) && (seg <= batch_size))) {
        condval_2 = cu_seqlens_q[seg];
      } else {
        condval_2 = 0;
      }
      int sq = (condval_1 - condval_2);
      int condval_3;
      if (((0 <= seg) && (seg <= batch_size))) {
        condval_3 = cu_seqlens_q[seg];
      } else {
        condval_3 = 0;
      }
      int local_idx = (((((int)blockIdx.x) * 256) + ((int)threadIdx.x)) - condval_3);
      int rmod = (local_idx % ((sq + 7) >> 3));
      int rdiv = (local_idx / ((sq + 7) >> 3));
      int rmod_1 = (local_idx % ((sq + 7) >> 3));
      int rdiv_1 = (local_idx / ((sq + 7) >> 3));
      int rmod_2 = (local_idx % ((sq + 7) >> 3));
      int rdiv_2 = (local_idx / ((sq + 7) >> 3));
      int condval_4;
      if (((0 <= seg) && (seg <= batch_size))) {
        condval_4 = cu_lens[(((((int64_t)batch_size) * (int64_t)3) + ((int64_t)seg)) + (int64_t)3)];
      } else {
        condval_4 = 0;
      }
      int rmod_3 = (local_idx % ((sq + 7) >> 3));
      int rdiv_3 = (local_idx / ((sq + 7) >> 3));
      int rmod_4 = (local_idx % ((sq + 7) >> 3));
      int rdiv_4 = (local_idx / ((sq + 7) >> 3));
      mirror_cp_reverse_index[((((int64_t)((int)blockIdx.x)) * (int64_t)256) + ((int64_t)((int)threadIdx.x)))] = ((((((((((0 <= ((sq + 7) >> 3)) && (0 <= rmod)) || ((((sq + 7) >> 3) < 0) && (rmod <= 0))) ? rdiv : (rdiv - 1)) + ((((((0 <= ((sq + 7) >> 3)) && (0 <= rmod_1)) || ((((sq + 7) >> 3) < 0) && (rmod_1 <= 0))) ? rdiv_1 : (rdiv_1 - 1)) >> 2) * (7 - (((((0 <= ((sq + 7) >> 3)) && (0 <= rmod_2)) || ((((sq + 7) >> 3) < 0) && (rmod_2 <= 0))) ? rdiv_2 : (rdiv_2 - 1)) * 2)))) * cu_lens[((((int64_t)batch_size) * (int64_t)4) + (int64_t)3)]) + condval_4) + ((((((0 <= ((sq + 7) >> 3)) && (0 <= rmod_3)) || ((((sq + 7) >> 3) < 0) && (rmod_3 <= 0))) ? rdiv_3 : (rdiv_3 - 1)) >> 2) * ((sq + 7) >> 3))) + local_idx) - (((sq + 7) >> 3) * ((((0 <= ((sq + 7) >> 3)) && (0 <= rmod_4)) || ((((sq + 7) >> 3) < 0) && (rmod_4 <= 0))) ? rdiv_4 : (rdiv_4 - 1))));
    }
  } else {
    if ((((((int)blockIdx.x) * 256) + ((int)threadIdx.x)) - (((total_q + 255) >> 8) * 256)) < output_len) {
      seg_1 = 0;
      hi_1 = batch_size;
      while (1) {
        if (!((seg_1 < hi_1))) { break; }
        mid_1 = (((seg_1 + hi_1) + 1) >> 1);
        int condval_5;
        if (((0 <= mid_1) && (mid_1 <= batch_size))) {
          condval_5 = cu_lens[(((((int64_t)batch_size) * (int64_t)3) + ((int64_t)mid_1)) + (int64_t)3)];
        } else {
          condval_5 = 0;
        }
        if (condval_5 <= (((((int)blockIdx.x) * 256) + ((int)threadIdx.x)) - (((total_q + 255) >> 8) * 256))) {
          seg_1 = mid_1;
        } else {
          hi_1 = (mid_1 - 1);
        }
      }
      int condval_6;
      if (((-1 <= seg_1) && (seg_1 < batch_size))) {
        condval_6 = cu_seqlens_q[(((int64_t)seg_1) + (int64_t)1)];
      } else {
        condval_6 = 0;
      }
      int condval_7;
      if (((0 <= seg_1) && (seg_1 <= batch_size))) {
        condval_7 = cu_seqlens_q[seg_1];
      } else {
        condval_7 = 0;
      }
      int sq_1 = (condval_6 - condval_7);
      int condval_8;
      if (((-1 <= seg_1) && (seg_1 < batch_size))) {
        condval_8 = cu_seqlens_k[(((int64_t)seg_1) + (int64_t)1)];
      } else {
        condval_8 = 0;
      }
      int condval_9;
      if (((0 <= seg_1) && (seg_1 <= batch_size))) {
        condval_9 = cu_seqlens_k[seg_1];
      } else {
        condval_9 = 0;
      }
      int sk = (condval_8 - condval_9);
      int condval_10;
      if (((0 <= seg_1) && (seg_1 <= batch_size))) {
        condval_10 = cu_lens[(((((int64_t)batch_size) * (int64_t)3) + ((int64_t)seg_1)) + (int64_t)3)];
      } else {
        condval_10 = 0;
      }
      int off = ((((((int)blockIdx.x) * 256) + ((int)threadIdx.x)) - condval_10) - (((total_q + 255) >> 8) * 256));
      int rmod_5 = (off % ((sq_1 + 7) >> 3));
      int rdiv_5 = (off / ((sq_1 + 7) >> 3));
      int rmod_6 = (off % ((sq_1 + 7) >> 3));
      int rdiv_6 = (off / ((sq_1 + 7) >> 3));
      int condval_11;
      if (((((((sq_1 + 7) >> 3) * (cp_rank + (((((0 <= ((sq_1 + 7) >> 3)) && (0 <= rmod_5)) || ((((sq_1 + 7) >> 3) < 0) && (rmod_5 <= 0))) ? rdiv_5 : (rdiv_5 - 1)) * (7 - (cp_rank * 2))))) + off) - (((((0 <= ((sq_1 + 7) >> 3)) && (0 <= rmod_6)) || ((((sq_1 + 7) >> 3) < 0) && (rmod_6 <= 0))) ? rdiv_6 : (rdiv_6 - 1)) * ((sq_1 + 7) >> 3))) < sq_1)) {
        int condval_12;
        if (((0 <= seg_1) && (seg_1 <= batch_size))) {
          condval_12 = cu_seqlens_q[seg_1];
        } else {
          condval_12 = 0;
        }
        int rmod_7 = (off % ((sq_1 + 7) >> 3));
        int rdiv_7 = (off / ((sq_1 + 7) >> 3));
        int rmod_8 = (off % ((sq_1 + 7) >> 3));
        int rdiv_8 = (off / ((sq_1 + 7) >> 3));
        condval_11 = (((condval_12 + (((sq_1 + 7) >> 3) * (cp_rank + (((((0 <= ((sq_1 + 7) >> 3)) && (0 <= rmod_7)) || ((((sq_1 + 7) >> 3) < 0) && (rmod_7 <= 0))) ? rdiv_7 : (rdiv_7 - 1)) * (7 - (cp_rank * 2)))))) + off) - (((((0 <= ((sq_1 + 7) >> 3)) && (0 <= rmod_8)) || ((((sq_1 + 7) >> 3) < 0) && (rmod_8 <= 0))) ? rdiv_8 : (rdiv_8 - 1)) * ((sq_1 + 7) >> 3)));
      } else {
        condval_11 = -1;
      }
      mirror_cp_index[(((((int64_t)((int)blockIdx.x)) * (int64_t)256) + ((int64_t)((int)threadIdx.x))) - (((((int64_t)total_q) + (int64_t)255) >> (int64_t)8) * (int64_t)256))] = condval_11;
      int seg_2 = seg_1;
      int condval_13;
      if (((seg_2 <= batch_size) && (0 <= seg_2))) {
        condval_13 = cu_lens[((int64_t)seg_2)];
      } else {
        condval_13 = 0;
      }
      ks_out[(((((int64_t)((int)blockIdx.x)) * (int64_t)256) + ((int64_t)((int)threadIdx.x))) - (((((int64_t)total_q) + (int64_t)255) >> (int64_t)8) * (int64_t)256))] = condval_13;
      int rmod_9 = (off % ((sq_1 + 7) >> 3));
      int rdiv_9 = (off / ((sq_1 + 7) >> 3));
      int rmod_10 = (off % ((sq_1 + 7) >> 3));
      int rdiv_10 = (off / ((sq_1 + 7) >> 3));
      int condval_14;
      if (((((((sq_1 + 7) >> 3) * (cp_rank + (((((0 <= ((sq_1 + 7) >> 3)) && (0 <= rmod_9)) || ((((sq_1 + 7) >> 3) < 0) && (rmod_9 <= 0))) ? rdiv_9 : (rdiv_9 - 1)) * (7 - (cp_rank * 2))))) + off) - (((((0 <= ((sq_1 + 7) >> 3)) && (0 <= rmod_10)) || ((((sq_1 + 7) >> 3) < 0) && (rmod_10 <= 0))) ? rdiv_10 : (rdiv_10 - 1)) * ((sq_1 + 7) >> 3))) < sq_1)) {
        int rmod_11 = (off % ((sq_1 + 7) >> 3));
        int rdiv_11 = (off / ((sq_1 + 7) >> 3));
        int rmod_12 = (off % ((sq_1 + 7) >> 3));
        int rdiv_12 = (off / ((sq_1 + 7) >> 3));
        condval_14 = (((((sk + (((sq_1 + 7) >> 3) * (cp_rank + (((((0 <= ((sq_1 + 7) >> 3)) && (0 <= rmod_11)) || ((((sq_1 + 7) >> 3) < 0) && (rmod_11 <= 0))) ? rdiv_11 : (rdiv_11 - 1)) * (7 - (cp_rank * 2)))))) + off) + 1) - (((((0 <= ((sq_1 + 7) >> 3)) && (0 <= rmod_12)) || ((((sq_1 + 7) >> 3) < 0) && (rmod_12 <= 0))) ? rdiv_12 : (rdiv_12 - 1)) * ((sq_1 + 7) >> 3))) - sq_1);
      } else {
        condval_14 = 0;
      }
      int condval_15;
      if (((seg_2 <= batch_size) && (0 <= seg_2))) {
        condval_15 = cu_lens[((int64_t)seg_2)];
      } else {
        condval_15 = 0;
      }
      ke_out[(((((int64_t)((int)blockIdx.x)) * (int64_t)256) + ((int64_t)((int)threadIdx.x))) - (((((int64_t)total_q) + (int64_t)255) >> (int64_t)8) * (int64_t)256))] = ((condval_14 >> 2) + condval_15);
      int seg_3 = seg_1;
      int condval_16;
      if (((seg_3 <= batch_size) && (0 <= seg_3))) {
        condval_16 = cu_lens[((((int64_t)batch_size) + ((int64_t)seg_3)) + (int64_t)1)];
      } else {
        condval_16 = 0;
      }
      ks_out[((((((int64_t)((int)blockIdx.x)) * (int64_t)256) + ((int64_t)output_len)) + ((int64_t)((int)threadIdx.x))) - (((((int64_t)total_q) + (int64_t)255) >> (int64_t)8) * (int64_t)256))] = condval_16;
      int rmod_13 = (off % ((sq_1 + 7) >> 3));
      int rdiv_13 = (off / ((sq_1 + 7) >> 3));
      int rmod_14 = (off % ((sq_1 + 7) >> 3));
      int rdiv_14 = (off / ((sq_1 + 7) >> 3));
      int condval_17;
      if (((((((sq_1 + 7) >> 3) * (cp_rank + (((((0 <= ((sq_1 + 7) >> 3)) && (0 <= rmod_13)) || ((((sq_1 + 7) >> 3) < 0) && (rmod_13 <= 0))) ? rdiv_13 : (rdiv_13 - 1)) * (7 - (cp_rank * 2))))) + off) - (((((0 <= ((sq_1 + 7) >> 3)) && (0 <= rmod_14)) || ((((sq_1 + 7) >> 3) < 0) && (rmod_14 <= 0))) ? rdiv_14 : (rdiv_14 - 1)) * ((sq_1 + 7) >> 3))) < sq_1)) {
        int rmod_15 = (off % ((sq_1 + 7) >> 3));
        int rdiv_15 = (off / ((sq_1 + 7) >> 3));
        int rmod_16 = (off % ((sq_1 + 7) >> 3));
        int rdiv_16 = (off / ((sq_1 + 7) >> 3));
        condval_17 = (((((sk + (((sq_1 + 7) >> 3) * (cp_rank + (((((0 <= ((sq_1 + 7) >> 3)) && (0 <= rmod_15)) || ((((sq_1 + 7) >> 3) < 0) && (rmod_15 <= 0))) ? rdiv_15 : (rdiv_15 - 1)) * (7 - (cp_rank * 2)))))) + off) + 1) - (((((0 <= ((sq_1 + 7) >> 3)) && (0 <= rmod_16)) || ((((sq_1 + 7) >> 3) < 0) && (rmod_16 <= 0))) ? rdiv_16 : (rdiv_16 - 1)) * ((sq_1 + 7) >> 3))) - sq_1);
      } else {
        condval_17 = 0;
      }
      int condval_18;
      if (((seg_3 <= batch_size) && (0 <= seg_3))) {
        condval_18 = cu_lens[((((int64_t)batch_size) + ((int64_t)seg_3)) + (int64_t)1)];
      } else {
        condval_18 = 0;
      }
      ke_out[((((((int64_t)((int)blockIdx.x)) * (int64_t)256) + ((int64_t)output_len)) + ((int64_t)((int)threadIdx.x))) - (((((int64_t)total_q) + (int64_t)255) >> (int64_t)8) * (int64_t)256))] = ((condval_17 >> 3) + condval_18);
      int seg_4 = seg_1;
      int condval_19;
      if (((seg_4 <= batch_size) && (0 <= seg_4))) {
        condval_19 = cu_lens[(((((int64_t)batch_size) * (int64_t)2) + ((int64_t)seg_4)) + (int64_t)2)];
      } else {
        condval_19 = 0;
      }
      ks_out[((((((int64_t)((int)blockIdx.x)) * (int64_t)256) + (((int64_t)output_len) * (int64_t)2)) + ((int64_t)((int)threadIdx.x))) - (((((int64_t)total_q) + (int64_t)255) >> (int64_t)8) * (int64_t)256))] = condval_19;
      int rmod_17 = (off % ((sq_1 + 7) >> 3));
      int rdiv_17 = (off / ((sq_1 + 7) >> 3));
      int rmod_18 = (off % ((sq_1 + 7) >> 3));
      int rdiv_18 = (off / ((sq_1 + 7) >> 3));
      int condval_20;
      if (((((((sq_1 + 7) >> 3) * (cp_rank + (((((0 <= ((sq_1 + 7) >> 3)) && (0 <= rmod_17)) || ((((sq_1 + 7) >> 3) < 0) && (rmod_17 <= 0))) ? rdiv_17 : (rdiv_17 - 1)) * (7 - (cp_rank * 2))))) + off) - (((((0 <= ((sq_1 + 7) >> 3)) && (0 <= rmod_18)) || ((((sq_1 + 7) >> 3) < 0) && (rmod_18 <= 0))) ? rdiv_18 : (rdiv_18 - 1)) * ((sq_1 + 7) >> 3))) < sq_1)) {
        int rmod_19 = (off % ((sq_1 + 7) >> 3));
        int rdiv_19 = (off / ((sq_1 + 7) >> 3));
        int rmod_20 = (off % ((sq_1 + 7) >> 3));
        int rdiv_20 = (off / ((sq_1 + 7) >> 3));
        condval_20 = (((((sk + (((sq_1 + 7) >> 3) * (cp_rank + (((((0 <= ((sq_1 + 7) >> 3)) && (0 <= rmod_19)) || ((((sq_1 + 7) >> 3) < 0) && (rmod_19 <= 0))) ? rdiv_19 : (rdiv_19 - 1)) * (7 - (cp_rank * 2)))))) + off) + 1) - (((((0 <= ((sq_1 + 7) >> 3)) && (0 <= rmod_20)) || ((((sq_1 + 7) >> 3) < 0) && (rmod_20 <= 0))) ? rdiv_20 : (rdiv_20 - 1)) * ((sq_1 + 7) >> 3))) - sq_1);
      } else {
        condval_20 = 0;
      }
      int condval_21;
      if (((seg_4 <= batch_size) && (0 <= seg_4))) {
        condval_21 = cu_lens[(((((int64_t)batch_size) * (int64_t)2) + ((int64_t)seg_4)) + (int64_t)2)];
      } else {
        condval_21 = 0;
      }
      ke_out[((((((int64_t)((int)blockIdx.x)) * (int64_t)256) + (((int64_t)output_len) * (int64_t)2)) + ((int64_t)((int)threadIdx.x))) - (((((int64_t)total_q) + (int64_t)255) >> (int64_t)8) * (int64_t)256))] = ((condval_20 >> 7) + condval_21);
    }
  }
}

