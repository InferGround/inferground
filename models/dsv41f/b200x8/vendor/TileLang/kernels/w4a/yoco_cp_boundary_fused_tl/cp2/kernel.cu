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

extern "C" __global__ void _yoco_cp_boundary_fused_kernel(int* cu_lens, const int* cu_seqlens_q, const int* cu_seqlens_q_c, int batch_size);
extern "C" __global__ void _yoco_cp_boundary_fused_kernel_1(const int* cu_lens, const int* cu_seqlens_q, const int* cu_seqlens_q_c, int* yoco_contrib_index, int* yoco_gathered_reverse_index, int batch_size, int contrib_pad_len, int cp_rank, int total_q_c);
extern "C" __global__ void __launch_bounds__(256, 1) _yoco_cp_boundary_fused_kernel(int* cu_lens, const int* cu_seqlens_q, const int* cu_seqlens_q_c, int batch_size) {
  int running_total = 0;
  extern __shared__ __align__(1024) int vals[];
  cudaGridDependencySynchronize();
  running_total = 0;
  for (int chunk = 0; chunk < ((batch_size + 255) >> 8); ++chunk) {
    if (((chunk * 256) + ((int)threadIdx.x)) < batch_size) {
      int sq = (cu_seqlens_q[(((((int64_t)chunk) * (int64_t)256) + ((int64_t)((int)threadIdx.x))) + (int64_t)1)] - cu_seqlens_q[((((int64_t)chunk) * (int64_t)256) + ((int64_t)((int)threadIdx.x)))]);
      int sq_c = (cu_seqlens_q_c[(((((int64_t)chunk) * (int64_t)256) + ((int64_t)((int)threadIdx.x))) + (int64_t)1)] - cu_seqlens_q_c[((((int64_t)chunk) * (int64_t)256) + ((int64_t)((int)threadIdx.x)))]);
      if (((int)blockIdx.x) == 2) {
        vals[((int)threadIdx.x)] = (((sq + 3) >> 2) * 2);
      } else {
        vals[((int)threadIdx.x)] = (max(0, (min((((sq + 3) >> 2) * (((int)blockIdx.x) + 1)), sq) - max((((sq + 3) >> 2) * ((int)blockIdx.x)), (sq - sq_c)))) + max(0, (min((((sq + 3) >> 2) * (4 - ((int)blockIdx.x))), sq) - max((((sq + 3) >> 2) * (3 - ((int)blockIdx.x))), (sq - sq_c)))));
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

extern "C" __global__ void __launch_bounds__(256, 1) _yoco_cp_boundary_fused_kernel_1(const int* cu_lens, const int* cu_seqlens_q, const int* cu_seqlens_q_c, int* yoco_contrib_index, int* yoco_gathered_reverse_index, int batch_size, int contrib_pad_len, int cp_rank, int total_q_c) {
  int seg = 0;
  int hi = 0;
  int mid = 0;
  int seg_1 = 0;
  int hi_1 = 0;
  int mid_1 = 0;
  cudaGridDependencySynchronize();
  if (((int)blockIdx.x) < ((total_q_c + 255) >> 8)) {
    if (((((int)blockIdx.x) * 256) + ((int)threadIdx.x)) < total_q_c) {
      seg = 0;
      hi = batch_size;
      while (1) {
        if (!((seg < hi))) { break; }
        mid = (((seg + hi) + 1) >> 1);
        int condval;
        if (((0 <= mid) && (mid <= batch_size))) {
          condval = cu_seqlens_q_c[mid];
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
      if (((-1 <= seg) && (seg < batch_size))) {
        condval_3 = cu_seqlens_q_c[(((int64_t)seg) + (int64_t)1)];
      } else {
        condval_3 = 0;
      }
      int condval_4;
      if (((0 <= seg) && (seg <= batch_size))) {
        condval_4 = cu_seqlens_q_c[seg];
      } else {
        condval_4 = 0;
      }
      int sq_c = (condval_3 - condval_4);
      int condval_5;
      if (((0 <= seg) && (seg <= batch_size))) {
        condval_5 = cu_seqlens_q_c[seg];
      } else {
        condval_5 = 0;
      }
      int local_idx = (((((((int)blockIdx.x) * 256) + sq) + ((int)threadIdx.x)) - sq_c) - condval_5);
      int rmod = (local_idx % ((sq + 3) >> 2));
      int rdiv = (local_idx / ((sq + 3) >> 2));
      int rmod_1 = (local_idx % ((sq + 3) >> 2));
      int rdiv_1 = (local_idx / ((sq + 3) >> 2));
      int rmod_2 = (local_idx % ((sq + 3) >> 2));
      int rdiv_2 = (local_idx / ((sq + 3) >> 2));
      int condval_6;
      if ((((0 <= seg) && (seg <= batch_size)) && (0 <= (((((0 <= ((sq + 3) >> 2)) && (0 <= rmod)) || ((((sq + 3) >> 2) < 0) && (rmod <= 0))) ? rdiv : (rdiv - 1)) + ((((((0 <= ((sq + 3) >> 2)) && (0 <= rmod_1)) || ((((sq + 3) >> 2) < 0) && (rmod_1 <= 0))) ? rdiv_1 : (rdiv_1 - 1)) >> 1) * (3 - (((((0 <= ((sq + 3) >> 2)) && (0 <= rmod_2)) || ((((sq + 3) >> 2) < 0) && (rmod_2 <= 0))) ? rdiv_2 : (rdiv_2 - 1)) * 2))))))) {
        int64_t rmod_3 = (((int64_t)local_idx) % ((((int64_t)sq) + (int64_t)3) >> (int64_t)2));
        int64_t rdiv_3 = (((int64_t)local_idx) / ((((int64_t)sq) + (int64_t)3) >> (int64_t)2));
        int64_t rmod_4 = (((int64_t)local_idx) % ((((int64_t)sq) + (int64_t)3) >> (int64_t)2));
        int64_t rdiv_4 = (((int64_t)local_idx) / ((((int64_t)sq) + (int64_t)3) >> (int64_t)2));
        int64_t rmod_5 = (((int64_t)local_idx) % ((((int64_t)sq) + (int64_t)3) >> (int64_t)2));
        int64_t rdiv_5 = (((int64_t)local_idx) / ((((int64_t)sq) + (int64_t)3) >> (int64_t)2));
        int64_t rmod_6 = (((int64_t)local_idx) % ((((int64_t)sq) + (int64_t)3) >> (int64_t)2));
        int64_t rdiv_6 = (((int64_t)local_idx) / ((((int64_t)sq) + (int64_t)3) >> (int64_t)2));
        int64_t rmod_7 = (((int64_t)local_idx) % ((((int64_t)sq) + (int64_t)3) >> (int64_t)2));
        int64_t rdiv_7 = (((int64_t)local_idx) / ((((int64_t)sq) + (int64_t)3) >> (int64_t)2));
        int64_t rmod_8 = (((int64_t)local_idx) % ((((int64_t)sq) + (int64_t)3) >> (int64_t)2));
        int64_t rdiv_8 = (((int64_t)local_idx) / ((((int64_t)sq) + (int64_t)3) >> (int64_t)2));
        condval_6 = cu_lens[((((((((int64_t)0 <= ((((int64_t)sq) + (int64_t)3) >> (int64_t)2)) && ((int64_t)0 <= rmod_6)) || ((((((int64_t)sq) + (int64_t)3) >> (int64_t)2) < (int64_t)0) && (rmod_6 <= (int64_t)0))) ? rdiv_6 : (rdiv_6 - (int64_t)1)) + (((((((int64_t)0 <= ((((int64_t)sq) + (int64_t)3) >> (int64_t)2)) && ((int64_t)0 <= rmod_7)) || ((((((int64_t)sq) + (int64_t)3) >> (int64_t)2) < (int64_t)0) && (rmod_7 <= (int64_t)0))) ? rdiv_7 : (rdiv_7 - (int64_t)1)) >> (int64_t)1) * ((int64_t)3 - ((((((int64_t)0 <= ((((int64_t)sq) + (int64_t)3) >> (int64_t)2)) && ((int64_t)0 <= rmod_8)) || ((((((int64_t)sq) + (int64_t)3) >> (int64_t)2) < (int64_t)0) && (rmod_8 <= (int64_t)0))) ? rdiv_8 : (rdiv_8 - (int64_t)1)) * (int64_t)2)))) * (((int64_t)batch_size) + (int64_t)1)) + ((int64_t)seg))];
      } else {
        condval_6 = 0;
      }
      int rmod_9 = (local_idx % ((sq + 3) >> 2));
      int rdiv_9 = (local_idx / ((sq + 3) >> 2));
      int rmod_10 = (local_idx % ((sq + 3) >> 2));
      int rdiv_10 = (local_idx / ((sq + 3) >> 2));
      int rmod_11 = (local_idx % ((sq + 3) >> 2));
      int rdiv_11 = (local_idx / ((sq + 3) >> 2));
      int rmod_12 = (local_idx % ((sq + 3) >> 2));
      int rdiv_12 = (local_idx / ((sq + 3) >> 2));
      int rmod_13 = (local_idx % ((sq + 3) >> 2));
      int rdiv_13 = (local_idx / ((sq + 3) >> 2));
      int rmod_14 = (local_idx % ((sq + 3) >> 2));
      int rdiv_14 = (local_idx / ((sq + 3) >> 2));
      int rmod_15 = (local_idx % ((sq + 3) >> 2));
      int rdiv_15 = (local_idx / ((sq + 3) >> 2));
      int rmod_16 = (local_idx % ((sq + 3) >> 2));
      int rdiv_16 = (local_idx / ((sq + 3) >> 2));
      int ordinal = (((condval_6 + ((((((0 <= ((sq + 3) >> 2)) && (0 <= rmod_9)) || ((((sq + 3) >> 2) < 0) && (rmod_9 <= 0))) ? rdiv_9 : (rdiv_9 - 1)) >> 1) * max(0, (min((((sq + 3) >> 2) * ((((((0 <= ((sq + 3) >> 2)) && (0 <= rmod_10)) || ((((sq + 3) >> 2) < 0) && (rmod_10 <= 0))) ? rdiv_10 : (rdiv_10 - 1)) + ((((((0 <= ((sq + 3) >> 2)) && (0 <= rmod_11)) || ((((sq + 3) >> 2) < 0) && (rmod_11 <= 0))) ? rdiv_11 : (rdiv_11 - 1)) >> 1) * (3 - (((((0 <= ((sq + 3) >> 2)) && (0 <= rmod_12)) || ((((sq + 3) >> 2) < 0) && (rmod_12 <= 0))) ? rdiv_12 : (rdiv_12 - 1)) * 2)))) + 1)), sq) - max((((sq + 3) >> 2) * (((((0 <= ((sq + 3) >> 2)) && (0 <= rmod_13)) || ((((sq + 3) >> 2) < 0) && (rmod_13 <= 0))) ? rdiv_13 : (rdiv_13 - 1)) + ((((((0 <= ((sq + 3) >> 2)) && (0 <= rmod_14)) || ((((sq + 3) >> 2) < 0) && (rmod_14 <= 0))) ? rdiv_14 : (rdiv_14 - 1)) >> 1) * (3 - (((((0 <= ((sq + 3) >> 2)) && (0 <= rmod_15)) || ((((sq + 3) >> 2) < 0) && (rmod_15 <= 0))) ? rdiv_15 : (rdiv_15 - 1)) * 2))))), (sq - sq_c)))))) + local_idx) - max((((sq + 3) >> 2) * ((((0 <= ((sq + 3) >> 2)) && (0 <= rmod_16)) || ((((sq + 3) >> 2) < 0) && (rmod_16 <= 0))) ? rdiv_16 : (rdiv_16 - 1))), (sq - sq_c)));
      int rmod_17 = (local_idx % ((sq + 3) >> 2));
      int rdiv_17 = (local_idx / ((sq + 3) >> 2));
      int rmod_18 = (local_idx % ((sq + 3) >> 2));
      int rdiv_18 = (local_idx / ((sq + 3) >> 2));
      int rmod_19 = (local_idx % ((sq + 3) >> 2));
      int rdiv_19 = (local_idx / ((sq + 3) >> 2));
      yoco_gathered_reverse_index[((((int64_t)((int)blockIdx.x)) * (int64_t)256) + ((int64_t)((int)threadIdx.x)))] = (((((((0 <= ((sq + 3) >> 2)) && (0 <= rmod_17)) || ((((sq + 3) >> 2) < 0) && (rmod_17 <= 0))) ? rdiv_17 : (rdiv_17 - 1)) + ((((((0 <= ((sq + 3) >> 2)) && (0 <= rmod_18)) || ((((sq + 3) >> 2) < 0) && (rmod_18 <= 0))) ? rdiv_18 : (rdiv_18 - 1)) >> 1) * (3 - (((((0 <= ((sq + 3) >> 2)) && (0 <= rmod_19)) || ((((sq + 3) >> 2) < 0) && (rmod_19 <= 0))) ? rdiv_19 : (rdiv_19 - 1)) * 2)))) * contrib_pad_len) + ordinal);
    }
  } else {
    if ((((((int)blockIdx.x) * 256) + ((int)threadIdx.x)) - (((total_q_c + 255) >> 8) * 256)) < contrib_pad_len) {
      int condval_7;
      if (((cp_rank < 3) && (0 <= cp_rank))) {
        condval_7 = cu_lens[((((int64_t)cp_rank) * (((int64_t)batch_size) + (int64_t)1)) + ((int64_t)batch_size))];
      } else {
        condval_7 = 0;
      }
      if (condval_7 <= (((((int)blockIdx.x) * 256) + ((int)threadIdx.x)) - (((total_q_c + 255) >> 8) * 256))) {
        yoco_contrib_index[(((((int64_t)((int)blockIdx.x)) * (int64_t)256) + ((int64_t)((int)threadIdx.x))) - (((((int64_t)total_q_c) + (int64_t)255) >> (int64_t)8) * (int64_t)256))] = -1;
      } else {
        seg_1 = 0;
        hi_1 = batch_size;
        while (1) {
          if (!((seg_1 < hi_1))) { break; }
          mid_1 = (((seg_1 + hi_1) + 1) >> 1);
          int condval_8;
          if (((((0 <= mid_1) && (mid_1 <= batch_size)) && (0 <= cp_rank)) && (cp_rank < 3))) {
            condval_8 = cu_lens[((((int64_t)cp_rank) * (((int64_t)batch_size) + (int64_t)1)) + ((int64_t)mid_1))];
          } else {
            condval_8 = 0;
          }
          if (condval_8 <= (((((int)blockIdx.x) * 256) + ((int)threadIdx.x)) - (((total_q_c + 255) >> 8) * 256))) {
            seg_1 = mid_1;
          } else {
            hi_1 = (mid_1 - 1);
          }
        }
        int condval_9;
        if (((-1 <= seg_1) && (seg_1 < batch_size))) {
          condval_9 = cu_seqlens_q[(((int64_t)seg_1) + (int64_t)1)];
        } else {
          condval_9 = 0;
        }
        int condval_10;
        if (((0 <= seg_1) && (seg_1 <= batch_size))) {
          condval_10 = cu_seqlens_q[seg_1];
        } else {
          condval_10 = 0;
        }
        int sq_1 = (condval_9 - condval_10);
        int condval_11;
        if (((-1 <= seg_1) && (seg_1 < batch_size))) {
          condval_11 = cu_seqlens_q_c[(((int64_t)seg_1) + (int64_t)1)];
        } else {
          condval_11 = 0;
        }
        int condval_12;
        if (((0 <= seg_1) && (seg_1 <= batch_size))) {
          condval_12 = cu_seqlens_q_c[seg_1];
        } else {
          condval_12 = 0;
        }
        int sq_c_1 = (condval_11 - condval_12);
        int condval_13;
        if (((((0 <= seg_1) && (seg_1 <= batch_size)) && (0 <= cp_rank)) && (cp_rank < 3))) {
          condval_13 = cu_lens[((((int64_t)cp_rank) * (((int64_t)batch_size) + (int64_t)1)) + ((int64_t)seg_1))];
        } else {
          condval_13 = 0;
        }
        int off = ((((((int)blockIdx.x) * 256) + ((int)threadIdx.x)) - condval_13) - (((total_q_c + 255) >> 8) * 256));
        int condval_14;
        if (((off < 0) || (off < (min((((sq_1 + 3) >> 2) * (cp_rank + 1)), sq_1) - max((((sq_1 + 3) >> 2) * cp_rank), (sq_1 - sq_c_1)))))) {
          condval_14 = 0;
        } else {
          condval_14 = 1;
        }
        int condval_15;
        if (((0 <= seg_1) && (seg_1 <= batch_size))) {
          condval_15 = cu_lens[(((((int64_t)batch_size) * (int64_t)2) + ((int64_t)seg_1)) + (int64_t)2)];
        } else {
          condval_15 = 0;
        }
        int condval_16;
        if (((off < 0) || (off < (min((((sq_1 + 3) >> 2) * (cp_rank + 1)), sq_1) - max((((sq_1 + 3) >> 2) * cp_rank), (sq_1 - sq_c_1)))))) {
          condval_16 = 0;
        } else {
          condval_16 = 1;
        }
        int condval_17;
        if (((off < 0) || (off < (min((((sq_1 + 3) >> 2) * (cp_rank + 1)), sq_1) - max((((sq_1 + 3) >> 2) * cp_rank), (sq_1 - sq_c_1)))))) {
          condval_17 = 0;
        } else {
          condval_17 = 1;
        }
        int condval_18;
        if (((off < 0) || (off < (min((((sq_1 + 3) >> 2) * (cp_rank + 1)), sq_1) - max((((sq_1 + 3) >> 2) * cp_rank), (sq_1 - sq_c_1)))))) {
          condval_18 = 0;
        } else {
          condval_18 = 1;
        }
        yoco_contrib_index[(((((int64_t)((int)blockIdx.x)) * (int64_t)256) + ((int64_t)((int)threadIdx.x))) - (((((int64_t)total_q_c) + (int64_t)255) >> (int64_t)8) * (int64_t)256))] = (((((max((((sq_1 + 3) >> 2) * (cp_rank + (condval_14 * (3 - (cp_rank * 2))))), (sq_1 - sq_c_1)) + condval_15) + (condval_16 * ((sq_1 + 3) >> 2))) + off) - (condval_17 * max(0, (min((((sq_1 + 3) >> 2) * (cp_rank + 1)), sq_1) - max((((sq_1 + 3) >> 2) * cp_rank), (sq_1 - sq_c_1)))))) - (((sq_1 + 3) >> 2) * (cp_rank + (condval_18 * (3 - (cp_rank * 2))))));
      }
    }
  }
}

