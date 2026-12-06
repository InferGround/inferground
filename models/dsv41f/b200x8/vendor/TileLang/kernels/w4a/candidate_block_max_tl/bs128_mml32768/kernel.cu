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

extern "C" __global__ void _candidate_block_max_kernel(int* num_tasks, int* task_ids, int* valid_blocks, const int* valid_lens, int num_rows, int valid_blocks_size);
extern "C" __global__ void _candidate_block_max_kernel_1(bfloat16_t* block_scores, const bfloat16_t* logits, const int* num_tasks, const int* task_ids, const int* valid_blocks, int logits_stride, int num_rows, int score_stride);
extern "C" __global__ void __launch_bounds__(128, 1) _candidate_block_max_kernel(int* num_tasks, int* task_ids, int* valid_blocks, const int* valid_lens, int num_rows, int valid_blocks_size) {
  extern __shared__ __align__(1024) uchar buf_dyn_shmem[];
  void* task_ends = ((void*)((char*)buf_dyn_shmem + 0));
  void* workspace = ((void*)((char*)buf_dyn_shmem + 0));
  int offset = 0;
  int prefix_tasks[1];
  int group_lens[2];
  int group_max[1];
  int prefix_tasks_result[1];
  offset = 0;
  cudaGridDependencySynchronize();
  if (0 < ((int)blockIdx.x)) {
    prefix_tasks[0] = 0;
    for (int prefix_chunk = 0; prefix_chunk < ((int)blockIdx.x); ++prefix_chunk) {
      *(int2*)(group_lens + 0) = *(int2*)(valid_lens + ((((int64_t)prefix_chunk) * (int64_t)256) + (((int64_t)((int)threadIdx.x)) * (int64_t)2)));
      group_max[0] = -2147483648;
      #pragma unroll
      for (int rv = 0; rv < 2; ++rv) {
        group_max[0] = max(group_max[0], group_lens[rv]);
      }
      prefix_tasks[0] = (((group_max[0] + 16383) >> 14) + prefix_tasks[0]);
    }
    prefix_tasks[0] = tl::AllReduce<tl::SumOp, 128, 1, 0, tl::NamedBarrier<128>>::run(prefix_tasks[0], (&(((int*)workspace)[0])));
    prefix_tasks_result[0] = prefix_tasks[0];
    offset = prefix_tasks_result[0];
  }
  int broadcast_var = 0;
  *(int2*)(group_lens + 0) = make_int2(broadcast_var, broadcast_var);
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    if ((((((int)blockIdx.x) * 256) + (((int)threadIdx.x) * 2)) + i) < num_rows) {
      group_lens[i] = valid_lens[(((((int64_t)((int)blockIdx.x)) * (int64_t)256) + (((int64_t)((int)threadIdx.x)) * (int64_t)2)) + ((int64_t)i))];
    }
    if (((((int)blockIdx.x) * 256) + (((int)threadIdx.x) * 2)) < valid_blocks_size) {
      valid_blocks[(((((int64_t)((int)blockIdx.x)) * (int64_t)256) + (((int64_t)((int)threadIdx.x)) * (int64_t)2)) + ((int64_t)i))] = min(((group_lens[i] + 127) >> 7), 256);
    }
  }
  group_max[0] = -2147483648;
  #pragma unroll
  for (int rv_1 = 0; rv_1 < 2; ++rv_1) {
    group_max[0] = max(group_max[0], group_lens[rv_1]);
  }
  __syncthreads();
  ((int*)task_ends)[((int)threadIdx.x)] = ((group_max[0] + 16383) >> 14);
  __syncthreads();
  tl::CumSum1D<128, false>::run((&(((int*)task_ends)[0])), (&(((int*)task_ends)[0])), 128);
  __syncthreads();
  if ((((int)blockIdx.x) == (((num_rows + 255) >> 8) - 1)) && (((int)threadIdx.x) == 0)) {
    num_tasks[0] = (offset + ((int*)task_ends)[127]);
  }
  for (int _tmp = 0; _tmp < (((min(128, (((num_rows + 1) >> 1) - (((int)blockIdx.x) * 128))) + 3) - (((int)threadIdx.x) >> 5)) >> 2); ++_tmp) {
    int condval;
    if ((((_tmp * 4) + (((int)threadIdx.x) >> 5)) == 0)) {
      condval = 0;
    } else {
      condval = ((int*)task_ends)[(((_tmp * 4) + (((int)threadIdx.x) >> 5)) - 1)];
    }
    int start = condval;
    int count = (((int*)task_ends)[((_tmp * 4) + (((int)threadIdx.x) >> 5))] - start);
    for (int _tmp_1 = 0; _tmp_1 < (((count + 31) - (((int)threadIdx.x) & 31)) >> 5); ++_tmp_1) {
      if (0 <= ((((_tmp_1 * 32) + offset) + start) + (((int)threadIdx.x) & 31))) {
        if (((((_tmp_1 * 32) + offset) + start) + (((int)threadIdx.x) & 31)) < (((num_rows + 1) >> 1) * 2)) {
          task_ids[((((((int64_t)_tmp_1) * (int64_t)32) + ((int64_t)offset)) + ((int64_t)start)) + (((int64_t)((int)threadIdx.x)) & (int64_t)31))] = (((((((int)blockIdx.x) * 256) + (_tmp_1 * 32)) + (_tmp * 8)) + ((((int)threadIdx.x) >> 5) * 2)) + (((int)threadIdx.x) & 31));
        }
      }
    }
  }
}

extern "C" __global__ void __launch_bounds__(1024, 1) _candidate_block_max_kernel_1(bfloat16_t* block_scores, const bfloat16_t* logits, const int* num_tasks, const int* task_ids, const int* valid_blocks, int logits_stride, int num_rows, int score_stride) {
  bfloat16_t logits_shared[32];
  uint1 scores_frag_pack[2];
  bfloat16_t scores_frag[2];
  int valid_blocks_frag[2];
  cudaGridDependencySynchronize();
  int total_tasks = num_tasks[0];
  for (int _tmp = 0; _tmp < (((total_tasks + 147) - ((int)blockIdx.x)) / 148); ++_tmp) {
    int task = task_ids[((((int64_t)_tmp) * (int64_t)148) + ((int64_t)((int)blockIdx.x)))];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      bfloat16_t broadcast_var = bfloat16_t(0x0p+0f/*0.000000e+00*/);
      ulonglong4 condval;
      if (((((task >> 1) * 2) + i) < num_rows)) {
        condval = tl::load_global_256(&(*(ulonglong4*)(logits + ((((((int64_t)task) & (int64_t)1) * (int64_t)16384) + (((int64_t)((int)threadIdx.x)) * (int64_t)16)) + ((((((int64_t)task) >> (int64_t)1) * (int64_t)2) + ((int64_t)i)) * ((int64_t)logits_stride))))));
      } else {
        condval = make_ulonglong4(tl::pack_bfloat16x4(broadcast_var, broadcast_var, broadcast_var, broadcast_var), tl::pack_bfloat16x4(broadcast_var, broadcast_var, broadcast_var, broadcast_var), tl::pack_bfloat16x4(broadcast_var, broadcast_var, broadcast_var, broadcast_var), tl::pack_bfloat16x4(broadcast_var, broadcast_var, broadcast_var, broadcast_var));
      }
      *(ulonglong4*)(logits_shared + (i * 16)) = condval;
    }
    #pragma unroll
    for (int i_1 = 0; i_1 < 2; ++i_1) {
      bfloat16_t broadcast_var_1 = -std::numeric_limits<bfloat16_t>::infinity();
      scores_frag_pack[i_1] = make_uint1(__pack_nv_bfloat162(broadcast_var_1, broadcast_var_1));
      #pragma unroll
      for (int rv = 0; rv < 8; ++rv) {
        scores_frag_pack[i_1] = tl::to_uint1(tl::max2(tl::from_uint1<__nv_bfloat162>(scores_frag_pack[i_1]), tl::from_uint1<__nv_bfloat162>(*(uint1*)(logits_shared + ((i_1 * 16) + (rv * 2))))));
      }
      scores_frag[i_1] = cutlass::bfloat16_t(__hmax((bfloat16_t(((nv_bfloat162*)(&(scores_frag_pack[i_1])))->x)).to_nv_bfloat16(), (bfloat16_t(((nv_bfloat162*)(&(scores_frag_pack[i_1])))->y)).to_nv_bfloat16()));
      scores_frag[i_1] = tl::AllReduce<tl::MaxOp, 8, 1, 0, tl::NamedBarrier<1024>>::run(scores_frag[i_1]);
    }
    *(int2*)(valid_blocks_frag + 0) = *(int2*)(valid_blocks + ((((int64_t)task) >> (int64_t)1) * (int64_t)2));
    #pragma unroll
    for (int i_2 = 0; i_2 < 2; ++i_2) {
      if ((((task & 1) * 128) + (((int)threadIdx.x) >> 3)) == (valid_blocks_frag[i_2] - 1)) {
        scores_frag[i_2] = std::numeric_limits<bfloat16_t>::infinity();
      }
    }
    if ((((int)threadIdx.x) % 8) == 0) {
      #pragma unroll
      for (int i_3 = 0; i_3 < 2; ++i_3) {
        if ((((task >> 1) * 2) + i_3) < num_rows) {
          block_scores[((((((int64_t)task) & (int64_t)1) * (int64_t)128) + (((int64_t)((int)threadIdx.x)) >> (int64_t)3)) + ((((((int64_t)task) >> (int64_t)1) * (int64_t)2) + ((int64_t)i_3)) * ((int64_t)score_stride)))] = scores_frag[i_3];
        }
      }
    }
  }
}

