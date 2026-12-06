/* w5g1_mhc_cuda.cu - CUDA launchers for the mHC operator group.
 *
 * Binds the offline TileLang exports vendored under
 * models/dsv41f/b200x8/vendor/TileLang/kernels/w5g1/ behind the six C ABI entries
 * declared in csrc/d41f_abi_mhc.h:
 *
 *   d41f_mhc_expand                      <- expand_to_mhc/v41
 *   d41f_mhc_pre_apply_mix               <- mhc_pre_apply_mix/v41
 *   d41f_mhc_pre_split_mixes             <- mhc_pre_split_mixes/v41
 *   d41f_mhc_post                        <- mhc_post/v41
 *   d41f_mhc_sinkhorn                    <- mhc_sinkhorn/v41
 *   d41f_mhc_reduce_partials_and_rmsnorm <- mhc_reduce_partials_and_rmsnorm/v41
 *
 * plus the two fused pairs of this group, which are written here rather than
 * exported (see the "Fused entries" section):
 *
 *   d41f_mhc_split_sinkhorn              = d41f_mhc_pre_split_mixes + d41f_mhc_sinkhorn
 *   d41f_mhc_post_apply_mix              = d41f_mhc_post + d41f_mhc_pre_apply_mix
 *
 * That is 8 bound variants: the six exports one each, and the two fused pairs.
 * The fused entries exist so a steady decode step spends one launch on a pair
 * whose intermediate is a 16-float row or a register value; the unfused entries
 * stay exported and working, so a switch can select either path from the same
 * binary. Rules copied from
 * csrc/cuda/w4c_sampling_cuda.cu and the w4a_* and w4b_* launchers:
 *
 * 1. The generated kernel.cu is included verbatim: no line of it is edited.
 * 2. Argument order is the manifest's `kernels[].params_cu_order`, never the
 *    Python wrapper's order (mhc_post's ABI order is (comb, residual, post_mix,
 *    x, out) while the kernel order is (a, b, c, d, x, n) - the launcher is the
 *    only place that knows the mapping).
 * 3. Grid/block/smem come from the variant's host.c launch stack, through the
 *    single-sourced table csrc/d41f_mhc_launch_table.h. The manifests report
 *    dyn_smem 0 for all six; host.c shows 8192 B for mhc_pre_apply_mix and
 *    20480 B for mhc_post, and those two are the only entries that pass a smem
 *    argument at all.
 * 4. Every launch clears the sticky CUDA error state, launches, then attributes
 *    cudaGetLastError() to the entry and variant name. A device failure is never
 *    reported against the next launch.
 *
 * The six entries take only pointers plus the single dynamic extent
 * (`n` / `num_tokens`); every other extent is baked into the device code and is
 * checked below before the first write. There is no host fallback: a call either
 * reaches a compiled kernel or the descriptor gate rejects it.
 */

#include <cuda_runtime.h>

#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <unordered_set>

#include <dlfcn.h>

#include "d41f_abi.h"
#include "d41f_abi_mhc.h"
#include "d41f_internal.h"

/* Launch geometry, single-sourced from csrc/d41f_mhc_launch_table.h; the same
 * header is parsed by the non-GPU gate in src/w4c_mhc.rs. */
#define D41F_MHC_LAUNCH(id, threads, smem, kernel, host) kGeom_##id,
enum : int32_t {
#include "d41f_mhc_launch_table.h"
    kGeomCount
};
#undef D41F_MHC_LAUNCH

struct LaunchGeometry {
    int32_t threads;
    int64_t smem;
};

#define D41F_MHC_LAUNCH(id, threads, smem, kernel, host) {threads, smem},
static const LaunchGeometry kLaunches[] = {
#include "d41f_mhc_launch_table.h"
};
#undef D41F_MHC_LAUNCH

static_assert(sizeof(kLaunches) / sizeof(kLaunches[0]) == kGeomCount,
              "launch table and geometry enum disagree");

/* ------------------------------------------------------------------ kernels */
/* One include per bound variant: the six exported symbols are distinct, so no
 * symbol renaming macro is needed. The vendored debug.h, which every generated
 * kernel.cu includes, defines __device__ entities with external linkage; the
 * other launcher TUs each take their own set of names (a third set here) so a
 * link that pulls several of them cannot collide. The kernels never call them. */
#define debug_print_msg tl_w5g1_mhc_debug_print_msg
#define debug_print_buffer_value tl_w5g1_mhc_debug_print_buffer_value

/* expand_to_mhc/v41: grid (ceildiv(n, 32), 40, 1), block 128. */
#include "../../../vendor/TileLang/kernels/w5g1/expand_to_mhc/v41/kernel.cu"

/* mhc_pre_apply_mix/v41: grid (n * 5, 1, 1), block 64, 8192 B dynamic smem. */
#include "../../../vendor/TileLang/kernels/w5g1/mhc_pre_apply_mix/v41/kernel.cu"

/* mhc_pre_split_mixes/v41: grid (ceildiv(num_tokens, 32), 1, 1), block 128. */
#include "../../../vendor/TileLang/kernels/w5g1/mhc_pre_split_mixes/v41/kernel.cu"

/* mhc_post/v41: grid (n, 1, 1), block 128, 20480 B dynamic smem. */
#include "../../../vendor/TileLang/kernels/w5g1/mhc_post/v41/kernel.cu"

/* mhc_sinkhorn/v41: grid (ceildiv(num_tokens, 8), 1, 1), block 128. */
#include "../../../vendor/TileLang/kernels/w5g1/mhc_sinkhorn/v41/kernel.cu"

/* mhc_reduce_partials_and_rmsnorm/v41: grid (num_tokens, 1, 1), block 32. */
#include "../../../vendor/TileLang/kernels/w5g1/mhc_reduce_partials_and_rmsnorm/v41/kernel.cu"

#undef debug_print_msg
#undef debug_print_buffer_value

/* ------------------------------------------------------------------------- */
/* Fused entries                                                             */
/* ------------------------------------------------------------------------- */
/* Two pairs of the six exports are adjacent with no dependency between them but
 * a host-side view of the intermediate: sinkhorn reads exactly the 16 f32 the
 * split wrote for the same token, and apply reads exactly the trunk post wrote.
 * Each pair is therefore one kernel here, with the intermediate staying in
 * shared memory / registers. The arithmetic is not re-derived - it is the pair's
 * own, and the comments below say which invariant is preserved and why that
 * makes the result bitwise identical.
 *
 * Both kernels live in this translation unit on purpose: it already includes the
 * tl_templates headers under a private set of debug symbol names, so a second
 * translation unit would need a second set. Neither kernel edits a vendored file.
 */

/* d41f_mhc_split_sinkhorn = mhc_pre_split_mixes + mhc_sinkhorn.
 *
 * Geometry: the sinkhorn's (grid ceildiv(num_tokens, 8), block 128), because its
 * lane map is the narrow one at 16 lanes per token. The split's 32-token block
 * would have to run four sinkhorn passes to spend the same 128 threads; with the
 * sinkhorn's geometry the split half runs one token per 16-lane group and covers
 * every token exactly once.
 *
 * Split half - which lane computes which element is the only thing that changes.
 * The exported split gives a token to one thread and computes its 24 values as
 * fma -> 0-z -> expf -> 1+e -> 1/(1+e) -> +1e-6 (pre), *2.0 (post) and fma (comb),
 * each element an independent chain with no reduction and no ordering against its
 * neighbours. Here lane L of a token's group computes comb element L and, for
 * L < 4, pre element L and post element L - the same chains, the same primitives,
 * the same group boundaries ([0,4) pre, [4,8) post, [8,24) comb), on the same
 * inputs. A per-element chain cannot depend on which lane runs it, so the bytes
 * cannot move. (tl::fma2's __ffma2_rn and fmaf are both one IEEE-754 fused
 * multiply-add per lane, and the packed add/sub/mul the export uses are the same
 * single-rounded operations as their scalar spellings.)
 *
 * Sinkhorn half - the body below is the exported one with exactly one change: the
 * conditional load of comb_res_mix[token * 16 + lane] reads the shared row the
 * split half just wrote instead of global memory. The lane map (token = tid/16,
 * m = (tid%16)/4, n = tid%4), the two reduction widths (row over n: 4 lanes at
 * stride 1; column over m: 16 lanes at stride 4), the 20 iterations, the eps 1e-6
 * of every divisor and the conditional store are the export's, unchanged - so the
 * butterfly trees (offset 2 then 1; offset 8 then 4) and therefore the rounding
 * order are the export's too. All 128 threads take part in every tl::AllReduce
 * unconditionally, exactly as in the export, so the full-mask shuffles stay
 * converged.
 *
 * Out-of-range tokens keep the export's behaviour: they contribute the 0 that the
 * guarded load would have produced and are not stored, so the last block of a
 * token count that is not a multiple of 8 reads no shared row and writes nothing.
 */
extern "C" __global__ void __launch_bounds__(128, 1) mhc_split_sinkhorn_fwd_cuda_kernel(
    const float* __restrict__ input_mixes, const float* __restrict__ mhc_scale,
    const float* __restrict__ mhc_base, float* __restrict__ pre_layer_mix,
    float* __restrict__ post_layer_mix, float* __restrict__ comb_res_mix_out,
    int num_tokens) {
  /* One 16-lane group per token, 8 groups per block: the sinkhorn lane map. */
  const int lane = ((int)threadIdx.x) & 15;
  const int token = (((int)blockIdx.x) * 8) + (((int)threadIdx.x) >> 4);
  __shared__ float comb_shared[128];
  float comb_frag = 0x0p+0f/*0.000000e+00*/;
  if (token < num_tokens) {
    const float* row = input_mixes + (((int64_t)token) * (int64_t)24);
    comb_frag = fmaf(row[8 + lane], mhc_scale[2], mhc_base[8 + lane]);
    if (lane < 4) {
      const float pre_z = fmaf(row[lane], mhc_scale[0], mhc_base[lane]);
      /* __fadd_rn / __fmul_rn and not plain '+' / '*': nvcc contracts a
       * multiply followed by an add into one fma, and the exported code does
       * NOT - its 1.0f + e is a separate add.rn.f32x2 after expf's final
       * mul. One extra rounding step cannot change a value here (the
       * multiplier is an exact power of two) but the intrinsics make that
       * structural instead of an argument about exponent ranges. */
      const float pre_e = expf(0x0p+0f/*0.000000e+00*/ - pre_z);
      pre_layer_mix[(((int64_t)token) * (int64_t)4) + lane] =
          (0x1p+0f/*1.000000e+00*/ / __fadd_rn(0x1p+0f/*1.000000e+00*/, pre_e)) +
          0x1.0c6f7a0b5ed8dp-20f/*1.000000e-06*/;
      const float post_z = fmaf(row[4 + lane], mhc_scale[1], mhc_base[4 + lane]);
      const float post_e = expf(0x0p+0f/*0.000000e+00*/ - post_z);
      post_layer_mix[(((int64_t)token) * (int64_t)4) + lane] =
          __fmul_rn(0x1p+0f/*1.000000e+00*/ / __fadd_rn(0x1p+0f/*1.000000e+00*/, post_e),
                    0x1p+1f/*2.000000e+00*/);
    }
  }
  comb_shared[((int)threadIdx.x)] = comb_frag;
  __syncthreads();
  /* ---- sinkhorn: mhc_sinkhorn/v41, comb row from shared memory ---- */
  float comb_frag_out[1];
  float row_max[1];
  float row_sum[1];
  float col_sum[1];
  float condval;
  if ((((((int)blockIdx.x) * 8) + (((int)threadIdx.x) >> 4)) < num_tokens)) {
    condval = comb_shared[((int)threadIdx.x)];
  } else {
    condval = 0x0p+0f/*0.000000e+00*/;
  }
  comb_frag_out[0] = condval;
  row_max[0] = -CUDART_INF_F;
  row_max[0] = max(row_max[0], comb_frag_out[0]);
  row_max[0] = tl::AllReduce<tl::MaxOp, 4, 1, 0, tl::NamedBarrier<128>>::run(row_max[0]);
  comb_frag_out[0] = expf((comb_frag_out[0] - row_max[0]));
  row_sum[0] = 0x0p+0f/*0.000000e+00*/;
  row_sum[0] = (row_sum[0] + comb_frag_out[0]);
  row_sum[0] = tl::AllReduce<tl::SumOp, 4, 1, 0, tl::NamedBarrier<128>>::run(row_sum[0]);
  comb_frag_out[0] = ((comb_frag_out[0] / row_sum[0]) + 0x1.0c6f7a0b5ed8dp-20f/*1.000000e-06*/);
  col_sum[0] = 0x0p+0f/*0.000000e+00*/;
  col_sum[0] = (col_sum[0] + comb_frag_out[0]);
  col_sum[0] = tl::AllReduce<tl::SumOp, 16, 4, 0, tl::NamedBarrier<128>>::run(col_sum[0]);
  comb_frag_out[0] = (comb_frag_out[0] / (col_sum[0] + 0x1.0c6f7a0b5ed8dp-20f/*1.000000e-06*/));
  for (int __1 = 0; __1 < 19; ++__1) {
    row_sum[0] = 0x0p+0f/*0.000000e+00*/;
    row_sum[0] = (row_sum[0] + comb_frag_out[0]);
    row_sum[0] = tl::AllReduce<tl::SumOp, 4, 1, 0, tl::NamedBarrier<128>>::run(row_sum[0]);
    comb_frag_out[0] = (comb_frag_out[0] / (row_sum[0] + 0x1.0c6f7a0b5ed8dp-20f/*1.000000e-06*/));
    col_sum[0] = 0x0p+0f/*0.000000e+00*/;
    col_sum[0] = (col_sum[0] + comb_frag_out[0]);
    col_sum[0] = tl::AllReduce<tl::SumOp, 16, 4, 0, tl::NamedBarrier<128>>::run(col_sum[0]);
    comb_frag_out[0] = (comb_frag_out[0] / (col_sum[0] + 0x1.0c6f7a0b5ed8dp-20f/*1.000000e-06*/));
  }
  if (((((int)blockIdx.x) * 8) + (((int)threadIdx.x) >> 4)) < num_tokens) {
    comb_res_mix_out[((((int64_t)((int)blockIdx.x)) * (int64_t)128) + ((int64_t)((int)threadIdx.x)))] = comb_frag_out[0];
  }
}

/* The apply half of the fused post+apply kernel, for one 1024-hidden chunk.
 *
 * x_frag holds this thread's 32 post values: path m = i_mhc, element e = i & 7 of
 * the chunk. The result is the uint4 image apply's store would have written, i.e.
 * eight bf16 values of out[token, chunk * 1024 + tid * 8 + e].
 *
 * Order: apply's own - the accumulator starts at 0.0f and each of the four m is
 * one tl::fma2 (its 'for i_mhc = 0; i_mhc < 4' loop), so every element is
 * ((0 + m0*x0) + m1*x1) + m2*x2 + m3*x3 with the same rounding per step. The
 * operand is the widened bf16 post value, exactly what apply would have loaded;
 * the rounding back to bf16 is apply's __float22bfloat162_rn.
 */
__device__ __forceinline__ uint4 mhc_apply_mix_pack(const bfloat16_t* x_frag,
                                                   const float* pre_mix_frag) {
  uint4 image;
  #pragma unroll
  for (int i_pair = 0; i_pair < 4; ++i_pair) {
    float2 acc = make_float2(0x0p+0f/*0.000000e+00*/, 0x0p+0f/*0.000000e+00*/);
    #pragma unroll
    for (int i_mhc = 0; i_mhc < 4; ++i_mhc) {
      float2 widened;
      widened.x = (float)x_frag[((i_mhc * 8) + (i_pair * 2))];
      widened.y = (float)x_frag[(((i_mhc * 8) + (i_pair * 2)) + 1)];
      acc = tl::fma2(make_float2(pre_mix_frag[i_mhc], pre_mix_frag[i_mhc]), widened, acc);
    }
    (reinterpret_cast<__nv_bfloat162*>(&image))[i_pair] = __float22bfloat162_rn(acc);
  }
  return image;
}

/* d41f_mhc_post_apply_mix = mhc_post + mhc_pre_apply_mix.
 *
 * Geometry: post's (grid num_tokens, block 128, 20480 B dynamic smem). The body
 * below is the exported post body with one addition per hidden chunk: the four
 * path values a thread has just written to x_frag are also summed into the eight
 * apply accumulators it owns and stored as the mixed output.
 *
 * Why that is bitwise:
 *   - post's kernel gives one thread all four mhc paths of the same eight hidden
 *     columns (its i_3 loop walks m = i_3 >> 3 for a fixed element e = i_3 & 7),
 *     and apply has no cross-thread reduction - out[t, h] = sum_m mix[t, m] *
 *     x[t, m, h] is one thread's chain. So the four values never have to leave
 *     registers and no lane assignment changes.
 *   - the m order is apply's, see mhc_apply_mix_pack.
 *   - the operand is post's stored bf16 value, not the f32 that produced it:
 *     x_frag holds the (bfloat16_t) rounding the store writes, and widening it
 *     back is exact, exactly as apply's __bfloat1622float2 of the loaded value is.
 *   - apply's own output rounding is reused (__float22bfloat162_rn).
 * Both outputs are written because post's tensor also feeds the mix chain.
 */
extern "C" __global__ void __launch_bounds__(128, 1) mhc_post_apply_mix_fwd_cuda_kernel(
    const float* __restrict__ a, const bfloat16_t* __restrict__ b, const float* __restrict__ c,
    const bfloat16_t* __restrict__ d, const float* __restrict__ pre_mix,
    bfloat16_t* __restrict__ x, bfloat16_t* __restrict__ mixed, int n) {
  extern __shared__ __align__(1024) uchar buf_dyn_shmem[];
  void* b_shared = ((void*)((char*)buf_dyn_shmem + 0));
  void* d_shared = ((void*)((char*)buf_dyn_shmem + 16384));
  float a_frag[16];
  float c_frag[4];
  float pre_mix_frag[4];
  float x_local = 0x0p+0f/*0.000000e+00*/;
  bfloat16_t x_frag[32];
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    *(ulonglong4*)(a_frag + (i * 8)) = tl::load_global_256(&(*(ulonglong4*)(a + ((((int64_t)((int)blockIdx.x)) * (int64_t)16) + (((int64_t)i) * (int64_t)8)))));
  }
  *(float4*)(c_frag + 0) = *(float4*)(c + (((int64_t)((int)blockIdx.x)) * (int64_t)4));
  *(float4*)(pre_mix_frag + 0) = *(float4*)(pre_mix + (((int64_t)((int)blockIdx.x)) * (int64_t)4));
  #pragma unroll
  for (int i_1 = 0; i_1 < 4; ++i_1) {
    tl::cp_async_gs<16>((&(((bfloat16_t*)b_shared)[((i_1 * 1024) + (((int)threadIdx.x) * 8))])), (&(b[(((((int64_t)((int)blockIdx.x)) * (int64_t)20480) + (((int64_t)i_1) * (int64_t)5120)) + (((int64_t)((int)threadIdx.x)) * (int64_t)8))])));
  }
  tl::cp_async_gs<16>((&(((bfloat16_t*)d_shared)[(((int)threadIdx.x) * 8)])), (&(d[((((int64_t)((int)blockIdx.x)) * (int64_t)5120) + (((int64_t)((int)threadIdx.x)) * (int64_t)8))])));
  tl::cp_async_commit();
  #pragma unroll
  for (int i_2 = 0; i_2 < 4; ++i_2) {
    tl::cp_async_gs<16>((&(((bfloat16_t*)b_shared)[(((i_2 * 1024) + (((int)threadIdx.x) * 8)) + 4096)])), (&(b[((((((int64_t)((int)blockIdx.x)) * (int64_t)20480) + (((int64_t)i_2) * (int64_t)5120)) + (((int64_t)((int)threadIdx.x)) * (int64_t)8)) + (int64_t)1024)])));
  }
  tl::cp_async_gs<16>((&(((bfloat16_t*)d_shared)[((((int)threadIdx.x) * 8) + 1024)])), (&(d[(((((int64_t)((int)blockIdx.x)) * (int64_t)5120) + (((int64_t)((int)threadIdx.x)) * (int64_t)8)) + (int64_t)1024)])));
  tl::cp_async_commit();
  for (int i0_h = 0; i0_h < 3; ++i0_h) {
    tl::cp_async_wait<1>();
    __syncthreads();
    #pragma unroll
    for (int i_3 = 0; i_3 < 32; ++i_3) {
      x_local = (c_frag[(i_3 >> 3)] * ((float)((bfloat16_t*)d_shared)[((((i0_h & 1) * 1024) + (((int)threadIdx.x) * 8)) + (i_3 & 7))]));
      #pragma unroll
      for (int i_mhci = 0; i_mhci < 4; ++i_mhci) {
        x_local = (x_local + (a_frag[((i_mhci * 4) + (i_3 >> 3))] * ((float)((bfloat16_t*)b_shared)[(((((i0_h & 1) * 4096) + (i_mhci * 1024)) + (((int)threadIdx.x) * 8)) + (i_3 & 7))])));
      }
      x_frag[i_3] = ((bfloat16_t)x_local);
    }
    __syncthreads();
    #pragma unroll
    for (int i_4 = 0; i_4 < 4; ++i_4) {
      tl::cp_async_gs<16>((&(((bfloat16_t*)b_shared)[((((i0_h & 1) * 4096) + (i_4 * 1024)) + (((int)threadIdx.x) * 8))])), (&(b[(((((((int64_t)((int)blockIdx.x)) * (int64_t)20480) + (((int64_t)i_4) * (int64_t)5120)) + (((int64_t)i0_h) * (int64_t)1024)) + (((int64_t)((int)threadIdx.x)) * (int64_t)8)) + (int64_t)2048)])));
    }
    tl::cp_async_gs<16>((&(((bfloat16_t*)d_shared)[(((i0_h & 1) * 1024) + (((int)threadIdx.x) * 8))])), (&(d[((((((int64_t)((int)blockIdx.x)) * (int64_t)5120) + (((int64_t)i0_h) * (int64_t)1024)) + (((int64_t)((int)threadIdx.x)) * (int64_t)8)) + (int64_t)2048)])));
    tl::cp_async_commit();
    #pragma unroll
    for (int i_5 = 0; i_5 < 4; ++i_5) {
      *(uint4*)(x + ((((((int64_t)((int)blockIdx.x)) * (int64_t)20480) + (((int64_t)i_5) * (int64_t)5120)) + (((int64_t)i0_h) * (int64_t)1024)) + (((int64_t)((int)threadIdx.x)) * (int64_t)8))) = *(uint4*)(x_frag + (i_5 * 8));
    }
    *(uint4*)(mixed + ((int64_t)blockIdx.x * 5120 + (int64_t)i0_h * 1024 + (int64_t)threadIdx.x * 8)) = mhc_apply_mix_pack(x_frag, pre_mix_frag);
  }
  tl::cp_async_wait<1>();
  __syncthreads();
  #pragma unroll
  for (int i_6 = 0; i_6 < 32; ++i_6) {
    x_local = (c_frag[(i_6 >> 3)] * ((float)((bfloat16_t*)d_shared)[(((((int)threadIdx.x) * 8) + (i_6 & 7)) + 1024)]));
    #pragma unroll
    for (int i_mhci_1 = 0; i_mhci_1 < 4; ++i_mhci_1) {
      x_local = (x_local + (a_frag[((i_mhci_1 * 4) + (i_6 >> 3))] * ((float)((bfloat16_t*)b_shared)[((((i_mhci_1 * 1024) + (((int)threadIdx.x) * 8)) + (i_6 & 7)) + 4096)])));
    }
    x_frag[i_6] = ((bfloat16_t)x_local);
  }
  #pragma unroll
  for (int i_7 = 0; i_7 < 4; ++i_7) {
    *(uint4*)(x + ((((((int64_t)((int)blockIdx.x)) * (int64_t)20480) + (((int64_t)i_7) * (int64_t)5120)) + (((int64_t)((int)threadIdx.x)) * (int64_t)8)) + (int64_t)3072)) = *(uint4*)(x_frag + (i_7 * 8));
  }
  *(uint4*)(mixed + ((int64_t)blockIdx.x * 5120 + (int64_t)threadIdx.x * 8 + 3072)) = mhc_apply_mix_pack(x_frag, pre_mix_frag);
  tl::cp_async_wait<0>();
  __syncthreads();
  #pragma unroll
  for (int i_8 = 0; i_8 < 32; ++i_8) {
    x_local = (c_frag[(i_8 >> 3)] * ((float)((bfloat16_t*)d_shared)[((((int)threadIdx.x) * 8) + (i_8 & 7))]));
    #pragma unroll
    for (int i_mhci_2 = 0; i_mhci_2 < 4; ++i_mhci_2) {
      x_local = (x_local + (a_frag[((i_mhci_2 * 4) + (i_8 >> 3))] * ((float)((bfloat16_t*)b_shared)[(((i_mhci_2 * 1024) + (((int)threadIdx.x) * 8)) + (i_8 & 7))])));
    }
    x_frag[i_8] = ((bfloat16_t)x_local);
  }
  #pragma unroll
  for (int i_9 = 0; i_9 < 4; ++i_9) {
    *(uint4*)(x + ((((((int64_t)((int)blockIdx.x)) * (int64_t)20480) + (((int64_t)i_9) * (int64_t)5120)) + (((int64_t)((int)threadIdx.x)) * (int64_t)8)) + (int64_t)4096)) = *(uint4*)(x_frag + (i_9 * 8));
  }
  *(uint4*)(mixed + ((int64_t)blockIdx.x * 5120 + (int64_t)threadIdx.x * 8 + 4096)) = mhc_apply_mix_pack(x_frag, pre_mix_frag);
}

namespace {

int32_t failf(int32_t code, const char *format, ...) {
    char message[256];
    va_list args;
    va_start(args, format);
    std::vsnprintf(message, sizeof(message), format, args);
    va_end(args);
    d41f_internal_set_error(message);
    return code;
}

/* The variant the last call on this thread selected. */
thread_local const char *g_last_variant = "";
void note_variant(const char *name) { g_last_variant = name; }

void clear_error() { (void)cudaGetLastError(); }

int32_t launch_error(const char *entry, const char *variant) {
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return failf(D41F_ERR_BACKEND, "%s[%s]: cudaGetLastError %d (%s)", entry, variant,
                     static_cast<int>(err), cudaGetErrorString(err));
    }
    return D41F_OK;
}

constexpr int64_t ceildiv(int64_t value, int64_t divisor) {
    return (value + divisor - 1) / divisor;
}

constexpr int64_t kHidden = D41F_MHC_HIDDEN;      /* 5120, baked everywhere */
constexpr int64_t kMult = D41F_MHC_MULT;          /* 4 */
constexpr int64_t kMult2 = D41F_MHC_MULT2;        /* 16 */
constexpr int64_t kMult3 = D41F_MHC_MULT3;        /* 24 */
constexpr int64_t kNSplits = D41F_MHC_N_SPLITS;   /* 16 */
/* expand_to_mhc: one 128-element hidden chunk per gridDim.y block. */
constexpr int64_t kExpandChunks = kHidden / 128;  /* 40 */
/* mhc_pre_apply_mix: 5 gridDim.x blocks per token, 1024 hidden each. */
constexpr int64_t kApplyChunks = kHidden / 1024;  /* 5 */
/* mhc_sinkhorn: 8 tokens per 128-thread block (16 lanes per 4x4 matrix). */
constexpr int64_t kSinkhornTokens = 8;

/* ------------------------------------------------------------------ gates */

/* Exact shape, dense row-major, expected dtype. These kernels have no stride
 * arguments, so anything but the dense layout the export assumed is rejected. */
int32_t require_shape(const d41f_tensor *tensor, const char *role, int32_t dtype, int32_t ndim,
                      const int64_t *shape) {
    if (tensor == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: descriptor is null", role);
    }
    if (d41f_check_tensor(tensor) != D41F_OK) {
        return failf(D41F_ERR_INVALID, "%s: malformed descriptor", role);
    }
    if (tensor->data == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: data pointer is null", role);
    }
    if (tensor->dtype != dtype) {
        return failf(D41F_ERR_UNSUPPORTED, "%s: dtype %d is not the entry's dtype %d", role,
                     static_cast<int>(tensor->dtype), static_cast<int>(dtype));
    }
    if (tensor->ndim != ndim) {
        return failf(D41F_ERR_SHAPE, "%s: expected %d-D, got ndim %d", role,
                     static_cast<int>(ndim), static_cast<int>(tensor->ndim));
    }
    int64_t dense = 1;
    for (int32_t axis = ndim - 1; axis >= 0; --axis) {
        if (tensor->shape[axis] != shape[axis]) {
            return failf(D41F_ERR_SHAPE, "%s: shape[%d] is %lld, expected %lld", role,
                         static_cast<int>(axis), static_cast<long long>(tensor->shape[axis]),
                         static_cast<long long>(shape[axis]));
        }
        if (tensor->stride[axis] != dense) {
            return failf(D41F_ERR_UNSUPPORTED,
                         "%s: must be dense row-major, stride[%d] is %lld, expected %lld", role,
                         static_cast<int>(axis), static_cast<long long>(tensor->stride[axis]),
                         static_cast<long long>(dense));
        }
        dense *= shape[axis];
    }
    return D41F_OK;
}

/* Device-class check for a buffer this launcher is about to hand to a kernel.
 *
 * Why: the entry points are also the host oracle's names, so a caller (or a test)
 * can accidentally pass host memory to the CUDA path. That used to reach the
 * kernel and fault as an "out of bounds" access with no attribution (the first
 * device run of these kernels hit exactly that: 421 sanitizer errors
 * and a sticky error that poisoned the next four tests). cudaPointerGetAttributes
 * turns it into a clean D41F_ERR_INVALID before the launch.
 *
 * The validated set is why this costs nothing in steady state: the layer reuses
 * the same buffers for every step, so after the first call each pointer is a hash
 * lookup (tens of ns) and no CUDA API call at all. */
thread_local std::unordered_set<const void *> g_validated_pointers;

const char *memory_type_name(int32_t type) {
    switch (type) {
        case 0:
            return "unregistered host";
        case 1:
            return "host (registered/pinned)";
        case 2:
            return "device";
        case 3:
            return "managed";
        default:
            return "unknown";
    }
}

/* A successful query is NOT proof that a kernel may read the buffer.
 *
 * cudaPointerGetAttributes answers two questions and only one of them used to be
 * checked here: it returns cudaSuccess for registered/pinned HOST memory (and,
 * on older drivers, for unregistered host memory too, with
 * cudaMemoryTypeUnregistered), carrying the answer in `attributes.type`. Trusting
 * the return code alone let a host pointer through to the kernel, which then
 * faulted asynchronously - the entry had already returned D41F_OK and
 * cudaGetLastError() had nothing to report. That is the class of the 421
 * sanitizer errors of that device run and of the prenorm GEMM's report.
 *
 * Policy: `cudaMemoryTypeDevice` is required. `cudaMemoryTypeManaged` is
 * accepted, because a unified-memory buffer is device-dereferenceable and the
 * kernels' 256-bit loads are legal on it (it is a performance choice, not a
 * correctness one). Everything else - registered host, unregistered host,
 * unknown - is D41F_ERR_INVALID with the memory type in the message.
 *
 * The classification is a pure function of (pointer, type) so the test seam
 * below can exercise it with a forced type on a machine with no device. */
int32_t classify_pointer_type(const void *pointer, int32_t type, const char *role) {
    if (type == static_cast<int32_t>(cudaMemoryTypeDevice) ||
        type == static_cast<int32_t>(cudaMemoryTypeManaged)) {
        return D41F_OK;
    }
    return failf(D41F_ERR_INVALID,
                 "%s: pointer %p is not device memory (cudaPointerAttributes.type = %s); a kernel "
                 "cannot access host memory, so this launch is refused instead of faulting "
                 "asynchronously",
                 role, pointer, memory_type_name(type));
}

int32_t require_device(const d41f_tensor *tensor, const char *role) {
    const void *pointer = tensor->data;
    if (g_validated_pointers.find(pointer) != g_validated_pointers.end()) {
        return D41F_OK;
    }
    cudaPointerAttributes attributes{};
    const cudaError_t err = cudaPointerGetAttributes(&attributes, pointer);
    if (err == cudaSuccess) {
        const int32_t verdict =
            classify_pointer_type(pointer, static_cast<int32_t>(attributes.type), role);
        if (verdict != D41F_OK) {
            return verdict;
        }
        g_validated_pointers.insert(pointer);
        return D41F_OK;
    }
    (void)cudaGetLastError(); /* the query's failure is not the launch's */
    /* Two very different diagnoses share this call, and conflating them made a
     * GPU-less CUDA build report six mHC oracle tests as pointer bugs:
     *   - no usable device (cudaErrorNoDevice / cudaErrorInsufficientDriver):
     *     D41F_ERR_BACKEND, "no CUDA device", so the caller knows the machine,
     *     not the argument, is the problem;
     *   - a device is present but this address is not CUDA memory
     *     (cudaErrorInvalidValue): D41F_ERR_INVALID, the pointer-class gate. */
    if (err == cudaErrorNoDevice || err == cudaErrorInsufficientDriver) {
        return failf(D41F_ERR_BACKEND,
                     "%s: no CUDA device available on this machine "
                     "(cudaPointerGetAttributes returned %d, %s)",
                     role, static_cast<int>(err), cudaGetErrorString(err));
    }
    return failf(D41F_ERR_INVALID,
                 "%s: data pointer %p is not a CUDA device pointer "
                 "(cudaPointerGetAttributes returned %d, %s)",
                 role, pointer, static_cast<int>(err), cudaGetErrorString(err));
}

/* The emitted code uses 256-bit (32-byte) global accesses in some entries, so the
 * base pointer must be at least that aligned; a misaligned buffer would fault in
 * the kernel instead of being reported. Only the device path knows this, so the
 * check lives here and not in the host oracle (which uses scalar accesses). */
int32_t require_align(const d41f_tensor *tensor, const char *role, uintptr_t alignment) {
    if (reinterpret_cast<uintptr_t>(tensor->data) % alignment != 0u) {
        return failf(D41F_ERR_UNSUPPORTED, "%s: base pointer is not %llu-byte aligned", role,
                     static_cast<unsigned long long>(alignment));
    }
    return D41F_OK;
}

/* The device-class gate has no notion of allocation SIZE (cudaPointerGetAttributes
 * answers "is this CUDA memory", not "how much"), so a descriptor can claim a
 * shape larger than the buffer it points at and the launch would still be issued.
 * That is the failure the third device run reported (
 * "Invalid __global__ read of size 4 ... 75,300,760 bytes before the nearest
 * allocation", block 6 of the reduce kernel). The driver API can answer the size
 * question, so the gate compares the descriptor's byte requirement with the real
 * allocation range. It is reached through dlopen on purpose: a machine with the
 * toolkit but no driver (the GPU-less CI hosts) then degrades to the device-class
 * check instead of failing to link, and a failed query (no context, managed
 * memory, a fake device) is not a launch error - the earlier gates own those. */
using CuMemGetAddressRange = int (*)(unsigned long long *, size_t *, unsigned long long);

struct DriverRangeQuery {
    bool probed = false;
    CuMemGetAddressRange function = nullptr;
};

thread_local DriverRangeQuery g_range_query;

CuMemGetAddressRange driver_range_query() {
    if (!g_range_query.probed) {
        g_range_query.probed = true;
        void *handle = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (handle == nullptr) {
            handle = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
        }
        if (handle != nullptr) {
            g_range_query.function =
                reinterpret_cast<CuMemGetAddressRange>(dlsym(handle, "cuMemGetAddressRange"));
        }
    }
    return g_range_query.function;
}

int64_t dtype_bytes(int32_t dtype) {
    switch (dtype) {
        case D41F_DTYPE_F32:
        case D41F_DTYPE_I32:
            return 4;
        case D41F_DTYPE_BF16:
            return 2;
        case D41F_DTYPE_FP8_E4M3:
        case D41F_DTYPE_FP8_E5M2:
        case D41F_DTYPE_FP4:
        case D41F_DTYPE_U8:
            return 1;
        default:
            return 0; /* unknown width: skip rather than guess */
    }
}

/* Bytes a dense descriptor addresses. The shape gates above already rejected
 * anything that is not dense, so the product of the extents is the footprint. */
int64_t descriptor_bytes(const d41f_tensor *tensor) {
    const int64_t element = dtype_bytes(tensor->dtype);
    if (element == 0) {
        return 0;
    }
    int64_t count = 1;
    for (int32_t axis = 0; axis < tensor->ndim; ++axis) {
        count *= tensor->shape[axis];
    }
    return count * element;
}

int32_t require_capacity(const d41f_tensor *tensor, const char *role) {
    const int64_t required = descriptor_bytes(tensor);
    if (required <= 0) {
        return D41F_OK;
    }
    const CuMemGetAddressRange query = driver_range_query();
    if (query == nullptr) {
        return D41F_OK; /* no driver to ask; the device-class gate still ran */
    }
    unsigned long long base = 0;
    size_t size = 0;
    const unsigned long long begin =
        static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(tensor->data));
    if (query(&base, &size, begin) != 0) {
        return D41F_OK; /* not a plain device allocation this query knows about */
    }
    const unsigned long long end = begin + static_cast<unsigned long long>(required);
    if (begin < base || end > base + size) {
        return failf(D41F_ERR_SHAPE,
                     "%s: shape needs %lld bytes at %p but the CUDA allocation is [%p, +%llu) - "
                     "the buffer is smaller than the descriptor says",
                     role, static_cast<long long>(required), tensor->data,
                     reinterpret_cast<void *>(static_cast<uintptr_t>(base)),
                     static_cast<unsigned long long>(size));
    }
    return D41F_OK;
}

/* One descriptor gate: device class always, alignment when the emitted accesses
 * need it (0 = the kernel only uses scalar accesses). */
struct BufferGate {
    const d41f_tensor *tensor;
    const char *role;
    uintptr_t alignment;
};

int32_t gate_buffers(const BufferGate *gates, int32_t count) {
    for (int32_t i = 0; i < count; ++i) {
        int32_t rc = require_device(gates[i].tensor, gates[i].role);
        if (rc != D41F_OK) {
            return rc;
        }
        if (gates[i].alignment != 0) {
            rc = require_align(gates[i].tensor, gates[i].role, gates[i].alignment);
            if (rc != D41F_OK) {
                return rc;
            }
        }
        /* Byte requirement against the real allocation: the one check that turns
         * "the caller passed a buffer smaller than the shape" into a clean
         * D41F_ERR_SHAPE instead of a device fault. */
        rc = require_capacity(gates[i].tensor, gates[i].role);
        if (rc != D41F_OK) {
            return rc;
        }
    }
    return D41F_OK;
}

const float *f32c(const d41f_tensor *t) { return static_cast<const float *>(t->data); }
float *f32m(d41f_tensor *t) { return static_cast<float *>(t->data); }
/* bfloat16_t comes from the generated kernels' includes (cuda_bf16.h). */
const bfloat16_t *bf16c(const d41f_tensor *t) {
    return static_cast<const bfloat16_t *>(t->data);
}
bfloat16_t *bf16m(d41f_tensor *t) { return static_cast<bfloat16_t *>(t->data); }

constexpr int32_t kF32 = D41F_DTYPE_F32;
constexpr int32_t kBF16 = D41F_DTYPE_BF16;

}  // namespace

extern "C" {

/* Number of bound variants in this translation unit. Used by the Rust side to
 * pin the dispatch table and to keep this object linked. */
int32_t d41f_cuda_w5g1_mhc_variant_count(void) { return 8; }

/* Weak: w4a_meta_decode_cuda.cu carries the strong definition, and a link that
 * only pulls this object still resolves it. */
__attribute__((weak)) uint32_t d41f_cuda_ops_active(void) { return 1u; }

const char *d41f_cuda_w5g1_mhc_last_variant(void) { return g_last_variant; }

/* Test seam: run the pointer classification with a FORCED cudaMemoryType, so the
 * "the query succeeded but the memory is host" case is a CPU-only test instead of
 * a surprise found only on the device. `kind` is 0 = registered host, 1 = managed, 2 = device,
 * 3 = unregistered; returns the code the gate would return and copies its message
 * into `message` (the shim's thread-local error slot is the source). */
int32_t d41f_cuda_w5g1_mhc_probe_pointer_type(int32_t kind, char *message, int32_t capacity) {
    int32_t type = 0;
    switch (kind) {
        case 0:
            type = static_cast<int32_t>(cudaMemoryTypeHost);
            break;
        case 1:
            type = static_cast<int32_t>(cudaMemoryTypeManaged);
            break;
        case 2:
            type = static_cast<int32_t>(cudaMemoryTypeDevice);
            break;
        default:
            type = static_cast<int32_t>(cudaMemoryTypeUnregistered);
            break;
    }
    const int32_t code = classify_pointer_type(reinterpret_cast<const void *>(0x1000), type, "probe");
    if (message != nullptr && capacity > 0) {
        std::snprintf(message, static_cast<size_t>(capacity), "%s", d41f_last_error());
    }
    return code;
}

/* ------------------------------------------------------------------------- */
/* d41f_mhc_expand                                                           */
/* ------------------------------------------------------------------------- */

/* expand_to_mhc/v41: grid (ceildiv(n, 32), 40, 1), block 128, smem 0.
 * Kernel order (o, x, n); every gridDim.y block owns 128 hidden elements. */
int32_t d41f_mhc_expand(const d41f_tensor *x, d41f_tensor *out, void *stream) {
    constexpr const char *entry = "d41f_mhc_expand";
    constexpr const char *variant = "expand_to_mhc/v41";
    if (x == nullptr || x->ndim != 2) {
        return failf(D41F_ERR_SHAPE, "%s: x must be 2-D [n, 5120]", entry);
    }
    const int64_t n = x->shape[0];
    const int64_t x_shape[2] = {n, kHidden};
    const int64_t out_shape[3] = {n, kMult, kHidden};
    int32_t rc = require_shape(x, "x", kBF16, 2, x_shape);
    if (rc != D41F_OK) return rc;
    rc = require_shape(out, "out", kBF16, 3, out_shape);
    if (rc != D41F_OK) return rc;
    const BufferGate gates[] = {{x, "x", 32}, {out, "out", 32}};
    rc = gate_buffers(gates, 2);
    if (rc != D41F_OK) return rc;
    note_variant(variant);
    clear_error();
    const LaunchGeometry &geom = kLaunches[kGeom_expand_to_mhc];
    expand_to_mhc_fwd_cuda_kernel<<<dim3(static_cast<unsigned>(ceildiv(n, 32)),
                                         static_cast<unsigned>(kExpandChunks), 1u),
                                    static_cast<unsigned>(geom.threads), geom.smem,
                                    static_cast<cudaStream_t>(stream)>>>(
        bf16m(out), bf16c(x), static_cast<int32_t>(n));
    return launch_error(entry, variant);
}

/* ------------------------------------------------------------------------- */
/* d41f_mhc_pre_apply_mix                                                    */
/* ------------------------------------------------------------------------- */

/* mhc_pre_apply_mix/v41: grid (n * 5, 1, 1), block 64, smem 8192.
 * Kernel order (mix, o, x, n); block b handles token b / 5, chunk b % 5 of 1024
 * hidden elements. */
int32_t d41f_mhc_pre_apply_mix(const d41f_tensor *x, const d41f_tensor *mix, d41f_tensor *out,
                               void *stream) {
    constexpr const char *entry = "d41f_mhc_pre_apply_mix";
    constexpr const char *variant = "mhc_pre_apply_mix/v41";
    if (x == nullptr || x->ndim != 3) {
        return failf(D41F_ERR_SHAPE, "%s: x must be 3-D [n, 4, 5120]", entry);
    }
    const int64_t n = x->shape[0];
    const int64_t x_shape[3] = {n, kMult, kHidden};
    const int64_t mix_shape[2] = {n, kMult};
    const int64_t out_shape[2] = {n, kHidden};
    int32_t rc = require_shape(x, "x", kBF16, 3, x_shape);
    if (rc != D41F_OK) return rc;
    rc = require_shape(mix, "mix", kF32, 2, mix_shape);
    if (rc != D41F_OK) return rc;
    rc = require_shape(out, "out", kBF16, 2, out_shape);
    if (rc != D41F_OK) return rc;
    const BufferGate gates[] = {{x, "x", 16}, {out, "out", 16}};
    rc = gate_buffers(gates, 2);
    if (rc != D41F_OK) return rc;
    note_variant(variant);
    clear_error();
    const LaunchGeometry &geom = kLaunches[kGeom_mhc_pre_apply_mix];
    mhc_pre_apply_mix_fwd_cuda_kernel<<<dim3(static_cast<unsigned>(n * kApplyChunks), 1u, 1u),
                                        static_cast<unsigned>(geom.threads), geom.smem,
                                        static_cast<cudaStream_t>(stream)>>>(
        f32c(mix), bf16m(out), bf16c(x), static_cast<int32_t>(n));
    return launch_error(entry, variant);
}

/* ------------------------------------------------------------------------- */
/* d41f_mhc_pre_split_mixes                                                  */
/* ------------------------------------------------------------------------- */

/* mhc_pre_split_mixes/v41: grid (ceildiv(num_tokens, 32), 1, 1), block 128,
 * smem 0. Kernel order (comb_res_mix, input_mixes, mhc_base, mhc_scale,
 * post_layer_mix, pre_layer_mix, num_tokens) - alphabetical, outputs first. */
int32_t d41f_mhc_pre_split_mixes(const d41f_tensor *input_mixes, const d41f_tensor *mhc_scale,
                                 const d41f_tensor *mhc_base, d41f_tensor *pre_layer_mix,
                                 d41f_tensor *post_layer_mix, d41f_tensor *comb_res_mix,
                                 void *stream) {
    constexpr const char *entry = "d41f_mhc_pre_split_mixes";
    constexpr const char *variant = "mhc_pre_split_mixes/v41";
    if (input_mixes == nullptr || input_mixes->ndim != 2) {
        return failf(D41F_ERR_SHAPE, "%s: input_mixes must be 2-D [n, 24]", entry);
    }
    const int64_t n = input_mixes->shape[0];
    const int64_t in_shape[2] = {n, kMult3};
    const int64_t scale_shape[1] = {3};
    const int64_t base_shape[1] = {kMult3};
    const int64_t pre_shape[2] = {n, kMult};
    const int64_t post_shape[2] = {n, kMult};
    const int64_t comb_shape[2] = {n, kMult2};
    int32_t rc = require_shape(input_mixes, "input_mixes", kF32, 2, in_shape);
    if (rc != D41F_OK) return rc;
    rc = require_shape(mhc_scale, "mhc_scale", kF32, 1, scale_shape);
    if (rc != D41F_OK) return rc;
    rc = require_shape(mhc_base, "mhc_base", kF32, 1, base_shape);
    if (rc != D41F_OK) return rc;
    rc = require_shape(pre_layer_mix, "pre_layer_mix", kF32, 2, pre_shape);
    if (rc != D41F_OK) return rc;
    rc = require_shape(post_layer_mix, "post_layer_mix", kF32, 2, post_shape);
    if (rc != D41F_OK) return rc;
    rc = require_shape(comb_res_mix, "comb_res_mix", kF32, 2, comb_shape);
    if (rc != D41F_OK) return rc;
    const BufferGate gates[] = {
        {input_mixes, "input_mixes", 32}, {mhc_scale, "mhc_scale", 0},
        {mhc_base, "mhc_base", 32},       {pre_layer_mix, "pre_layer_mix", 16},
        {post_layer_mix, "post_layer_mix", 16}, {comb_res_mix, "comb_res_mix", 32},
    };
    rc = gate_buffers(gates, 6);
    if (rc != D41F_OK) return rc;
    note_variant(variant);
    clear_error();
    const LaunchGeometry &geom = kLaunches[kGeom_mhc_pre_split_mixes];
    mhc_pre_split_mixes_fwd_cuda_kernel<<<dim3(static_cast<unsigned>(ceildiv(n, 32)), 1u, 1u),
                                          static_cast<unsigned>(geom.threads), geom.smem,
                                          static_cast<cudaStream_t>(stream)>>>(
        f32m(comb_res_mix), f32c(input_mixes), f32c(mhc_base), f32c(mhc_scale),
        f32m(post_layer_mix), f32m(pre_layer_mix), static_cast<int32_t>(n));
    return launch_error(entry, variant);
}

/* ------------------------------------------------------------------------- */
/* d41f_mhc_post                                                             */
/* ------------------------------------------------------------------------- */

/* mhc_post/v41: grid (n, 1, 1), block 128, smem 20480 (double-buffered
 * 2 x (4 mhc paths + 1) x 1024 bf16). Kernel order (a, b, c, d, x, n) with
 * a = comb_res_mix, b = residual, c = post_layer_mix, d = x, x = out. */
int32_t d41f_mhc_post(const d41f_tensor *comb_res_mix, const d41f_tensor *residual,
                      const d41f_tensor *post_layer_mix, const d41f_tensor *x, d41f_tensor *out,
                      void *stream) {
    constexpr const char *entry = "d41f_mhc_post";
    constexpr const char *variant = "mhc_post/v41";
    if (x == nullptr || x->ndim != 2) {
        return failf(D41F_ERR_SHAPE, "%s: x must be 2-D [n, 5120]", entry);
    }
    const int64_t n = x->shape[0];
    const int64_t comb_shape[3] = {n, kMult, kMult};
    const int64_t residual_shape[3] = {n, kMult, kHidden};
    const int64_t mix_shape[2] = {n, kMult};
    const int64_t x_shape[2] = {n, kHidden};
    int32_t rc = require_shape(comb_res_mix, "comb_res_mix", kF32, 3, comb_shape);
    if (rc != D41F_OK) return rc;
    rc = require_shape(residual, "residual", kBF16, 3, residual_shape);
    if (rc != D41F_OK) return rc;
    rc = require_shape(post_layer_mix, "post_layer_mix", kF32, 2, mix_shape);
    if (rc != D41F_OK) return rc;
    rc = require_shape(x, "x", kBF16, 2, x_shape);
    if (rc != D41F_OK) return rc;
    rc = require_shape(out, "out", kBF16, 3, residual_shape);
    if (rc != D41F_OK) return rc;
    const BufferGate gates[] = {{comb_res_mix, "comb_res_mix", 32},
                                {residual, "residual", 16},
                                {post_layer_mix, "post_layer_mix", 0},
                                {x, "x", 16},
                                {out, "out", 16}};
    rc = gate_buffers(gates, 5);
    if (rc != D41F_OK) return rc;
    note_variant(variant);
    clear_error();
    const LaunchGeometry &geom = kLaunches[kGeom_mhc_post];
    mhc_post_fwd_cuda_kernel<<<dim3(static_cast<unsigned>(n), 1u, 1u),
                               static_cast<unsigned>(geom.threads), geom.smem,
                               static_cast<cudaStream_t>(stream)>>>(
        f32c(comb_res_mix), bf16c(residual), f32c(post_layer_mix), bf16c(x), bf16m(out),
        static_cast<int32_t>(n));
    return launch_error(entry, variant);
}

/* ------------------------------------------------------------------------- */
/* d41f_mhc_sinkhorn                                                         */
/* ------------------------------------------------------------------------- */

/* mhc_sinkhorn/v41: grid (ceildiv(num_tokens, 8), 1, 1), block 128, smem 0.
 * Kernel order (comb_res_mix, comb_res_mix_out, num_tokens). The 20 iterations
 * and eps 1e-6 are unrolled/literal in the device code. */
int32_t d41f_mhc_sinkhorn(const d41f_tensor *comb_res_mix, d41f_tensor *out, void *stream) {
    constexpr const char *entry = "d41f_mhc_sinkhorn";
    constexpr const char *variant = "mhc_sinkhorn/v41";
    if (comb_res_mix == nullptr || comb_res_mix->ndim != 3) {
        return failf(D41F_ERR_SHAPE, "%s: comb_res_mix must be 3-D [n, 4, 4]", entry);
    }
    const int64_t n = comb_res_mix->shape[0];
    const int64_t shape[3] = {n, kMult, kMult};
    int32_t rc = require_shape(comb_res_mix, "comb_res_mix", kF32, 3, shape);
    if (rc != D41F_OK) return rc;
    rc = require_shape(out, "out", kF32, 3, shape);
    if (rc != D41F_OK) return rc;
    const BufferGate gates[] = {{comb_res_mix, "comb_res_mix", 0}, {out, "out", 0}};
    rc = gate_buffers(gates, 2);
    if (rc != D41F_OK) return rc;
    note_variant(variant);
    clear_error();
    const LaunchGeometry &geom = kLaunches[kGeom_mhc_sinkhorn];
    mhc_sinkhorn_fwd_cuda_kernel<<<dim3(static_cast<unsigned>(ceildiv(n, kSinkhornTokens)), 1u, 1u),
                                   static_cast<unsigned>(geom.threads), geom.smem,
                                   static_cast<cudaStream_t>(stream)>>>(
        f32c(comb_res_mix), f32m(out), static_cast<int32_t>(n));
    return launch_error(entry, variant);
}

/* ------------------------------------------------------------------------- */
/* d41f_mhc_reduce_partials_and_rmsnorm                                      */
/* ------------------------------------------------------------------------- */

/* mhc_reduce_partials_and_rmsnorm/v41: grid (num_tokens, 1, 1), block 32,
 * smem 0. Kernel order (out, out_mul, out_mul_splitted, sqrsum,
 * sqrsum_splitted, num_tokens) - outputs first. 16 splits, rms_group 20480 and
 * eps 1e-20 are baked. */
int32_t d41f_mhc_reduce_partials_and_rmsnorm(const d41f_tensor *out_mul_splitted,
                                             const d41f_tensor *sqrsum_splitted,
                                             d41f_tensor *out_mul, d41f_tensor *sqrsum,
                                             d41f_tensor *out, void *stream) {
    constexpr const char *entry = "d41f_mhc_reduce_partials_and_rmsnorm";
    constexpr const char *variant = "mhc_reduce_partials_and_rmsnorm/v41";
    if (out_mul_splitted == nullptr || out_mul_splitted->ndim != 4) {
        return failf(D41F_ERR_SHAPE, "%s: out_mul_splitted must be 4-D [16, n, 1, 24]", entry);
    }
    const int64_t n = out_mul_splitted->shape[1];
    const int64_t om_shape[4] = {kNSplits, n, 1, kMult3};
    const int64_t ss_shape[3] = {kNSplits, n, 1};
    const int64_t out_mul_shape[3] = {n, 1, kMult3};
    const int64_t sqrsum_shape[2] = {n, 1};
    const int64_t out_shape[2] = {n, kMult3};
    int32_t rc = require_shape(out_mul_splitted, "out_mul_splitted", kF32, 4, om_shape);
    if (rc != D41F_OK) return rc;
    rc = require_shape(sqrsum_splitted, "sqrsum_splitted", kF32, 3, ss_shape);
    if (rc != D41F_OK) return rc;
    rc = require_shape(out_mul, "out_mul", kF32, 3, out_mul_shape);
    if (rc != D41F_OK) return rc;
    rc = require_shape(sqrsum, "sqrsum", kF32, 2, sqrsum_shape);
    if (rc != D41F_OK) return rc;
    rc = require_shape(out, "out", kF32, 2, out_shape);
    if (rc != D41F_OK) return rc;
    const BufferGate gates[] = {{out_mul_splitted, "out_mul_splitted", 0},
                                {sqrsum_splitted, "sqrsum_splitted", 0},
                                {out_mul, "out_mul", 0},
                                {sqrsum, "sqrsum", 0},
                                {out, "out", 0}};
    rc = gate_buffers(gates, 5);
    if (rc != D41F_OK) return rc;
    note_variant(variant);
    clear_error();
    const LaunchGeometry &geom = kLaunches[kGeom_mhc_reduce_partials_and_rmsnorm];
    mhc_reduce_partials_and_rmsnorm_fwd_cuda_kernel<<<dim3(static_cast<unsigned>(n), 1u, 1u),
                                                      static_cast<unsigned>(geom.threads),
                                                      geom.smem,
                                                      static_cast<cudaStream_t>(stream)>>>(
        f32m(out), f32m(out_mul), f32c(out_mul_splitted), f32m(sqrsum), f32c(sqrsum_splitted),
        static_cast<int32_t>(n));
    return launch_error(entry, variant);
}

/* ------------------------------------------------------------------------- */
/* FUSED d41f_mhc_split_sinkhorn                                             */
/* ------------------------------------------------------------------------- */

/* The pair's gates, unchanged: split's six descriptors and sinkhorn's output are
 * the same shapes the two exported entries accept, so a call that the unfused
 * path accepts is accepted here and the other way round. Only the intermediate
 * comb row is gone - it is not an argument because it never leaves the kernel. */
int32_t d41f_mhc_split_sinkhorn(const d41f_tensor *input_mixes, const d41f_tensor *mhc_scale,
                                const d41f_tensor *mhc_base, d41f_tensor *pre_layer_mix,
                                d41f_tensor *post_layer_mix, d41f_tensor *comb_res_mix,
                                void *stream) {
    constexpr const char *entry = "d41f_mhc_split_sinkhorn";
    constexpr const char *variant = "mhc_split_sinkhorn/fused";
    if (input_mixes == nullptr || input_mixes->ndim != 2) {
        return failf(D41F_ERR_SHAPE, "%s: input_mixes must be 2-D [n, 24]", entry);
    }
    const int64_t n = input_mixes->shape[0];
    const int64_t in_shape[2] = {n, kMult3};
    const int64_t scale_shape[1] = {3};
    const int64_t base_shape[1] = {kMult3};
    const int64_t pre_shape[2] = {n, kMult};
    const int64_t post_shape[2] = {n, kMult};
    const int64_t comb_shape[3] = {n, kMult, kMult};
    int32_t rc = require_shape(input_mixes, "input_mixes", kF32, 2, in_shape);
    if (rc != D41F_OK) return rc;
    rc = require_shape(mhc_scale, "mhc_scale", kF32, 1, scale_shape);
    if (rc != D41F_OK) return rc;
    rc = require_shape(mhc_base, "mhc_base", kF32, 1, base_shape);
    if (rc != D41F_OK) return rc;
    rc = require_shape(pre_layer_mix, "pre_layer_mix", kF32, 2, pre_shape);
    if (rc != D41F_OK) return rc;
    rc = require_shape(post_layer_mix, "post_layer_mix", kF32, 2, post_shape);
    if (rc != D41F_OK) return rc;
    /* sinkhorn's output shape: the post-iteration matrix, not the split's [n, 16]
     * row. The two spellings describe the same 16 floats per token. */
    rc = require_shape(comb_res_mix, "comb_res_mix", kF32, 3, comb_shape);
    if (rc != D41F_OK) return rc;
    const BufferGate gates[] = {
        {input_mixes, "input_mixes", 32}, {mhc_scale, "mhc_scale", 0},
        {mhc_base, "mhc_base", 32},       {pre_layer_mix, "pre_layer_mix", 16},
        {post_layer_mix, "post_layer_mix", 16}, {comb_res_mix, "comb_res_mix", 32},
    };
    rc = gate_buffers(gates, 6);
    if (rc != D41F_OK) return rc;
    note_variant(variant);
    clear_error();
    const LaunchGeometry &geom = kLaunches[kGeom_mhc_split_sinkhorn];
    mhc_split_sinkhorn_fwd_cuda_kernel<<<dim3(static_cast<unsigned>(ceildiv(n, kSinkhornTokens)), 1u, 1u),
                                         static_cast<unsigned>(geom.threads), geom.smem,
                                         static_cast<cudaStream_t>(stream)>>>(
        f32c(input_mixes), f32c(mhc_scale), f32c(mhc_base), f32m(pre_layer_mix),
        f32m(post_layer_mix), f32m(comb_res_mix), static_cast<int32_t>(n));
    return launch_error(entry, variant);
}

/* ------------------------------------------------------------------------- */
/* FUSED d41f_mhc_post_apply_mix                                             */
/* ------------------------------------------------------------------------- */

/* post's five descriptors plus apply's mix, and both outputs. Geometry is post's
 * (one block per token, 128 threads, 20480 B), so the alignment requirements are
 * post's plus the 16 B the apply mix is loaded with (its float4 read). */
int32_t d41f_mhc_post_apply_mix(const d41f_tensor *comb_res_mix, const d41f_tensor *residual,
                                const d41f_tensor *post_layer_mix, const d41f_tensor *x,
                                const d41f_tensor *pre_layer_mix, d41f_tensor *trunk,
                                d41f_tensor *mixed, void *stream) {
    constexpr const char *entry = "d41f_mhc_post_apply_mix";
    constexpr const char *variant = "mhc_post_apply_mix/fused";
    if (x == nullptr || x->ndim != 2) {
        return failf(D41F_ERR_SHAPE, "%s: x must be 2-D [n, 5120]", entry);
    }
    const int64_t n = x->shape[0];
    const int64_t comb_shape[3] = {n, kMult, kMult};
    const int64_t residual_shape[3] = {n, kMult, kHidden};
    const int64_t mix_shape[2] = {n, kMult};
    const int64_t x_shape[2] = {n, kHidden};
    int32_t rc = require_shape(comb_res_mix, "comb_res_mix", kF32, 3, comb_shape);
    if (rc != D41F_OK) return rc;
    rc = require_shape(residual, "residual", kBF16, 3, residual_shape);
    if (rc != D41F_OK) return rc;
    rc = require_shape(post_layer_mix, "post_layer_mix", kF32, 2, mix_shape);
    if (rc != D41F_OK) return rc;
    rc = require_shape(x, "x", kBF16, 2, x_shape);
    if (rc != D41F_OK) return rc;
    rc = require_shape(pre_layer_mix, "pre_layer_mix", kF32, 2, mix_shape);
    if (rc != D41F_OK) return rc;
    rc = require_shape(trunk, "trunk", kBF16, 3, residual_shape);
    if (rc != D41F_OK) return rc;
    rc = require_shape(mixed, "mixed", kBF16, 2, x_shape);
    if (rc != D41F_OK) return rc;
    const BufferGate gates[] = {{comb_res_mix, "comb_res_mix", 32},
                                {residual, "residual", 16},
                                {post_layer_mix, "post_layer_mix", 0},
                                {x, "x", 16},
                                {pre_layer_mix, "pre_layer_mix", 16},
                                {trunk, "trunk", 16},
                                {mixed, "mixed", 16}};
    rc = gate_buffers(gates, 7);
    if (rc != D41F_OK) return rc;
    note_variant(variant);
    clear_error();
    const LaunchGeometry &geom = kLaunches[kGeom_mhc_post_apply_mix];
    mhc_post_apply_mix_fwd_cuda_kernel<<<dim3(static_cast<unsigned>(n), 1u, 1u),
                                         static_cast<unsigned>(geom.threads), geom.smem,
                                         static_cast<cudaStream_t>(stream)>>>(
        f32c(comb_res_mix), bf16c(residual), f32c(post_layer_mix), bf16c(x), f32c(pre_layer_mix),
        bf16m(trunk), bf16m(mixed), static_cast<int32_t>(n));
    return launch_error(entry, variant);
}

}  // extern "C"
