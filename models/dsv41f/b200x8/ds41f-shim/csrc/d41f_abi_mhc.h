/* d41f_abi_mhc.h - the six mHC (multi-head collective residual) entries.
 *
 * Upstream (tile-kernels==2.1.0, wheel; source not in the DeepInfer tree):
 *   tile_kernels.mhc.expand_kernel            expand_to_mhc_fwd
 *   tile_kernels.mhc.pre_apply_mix_kernel     mhc_pre_apply_mix_fwd
 *   tile_kernels.mhc.pre_split_mixes_kernel   mhc_pre_split_mixes_fwd
 *   tile_kernels.mhc.sinkhorn_kernel          mhc_sinkhorn_fwd
 *   tile_kernels.mhc.post_kernel              mhc_post_fwd
 *   tile_kernels.mhc.norm_fn_kernel           mhc_reduce_partials_and_rmsnorm_fwd
 * driven by DeepInfer deepinfer/model_executor/models/v4_modules/mhc_ops.py:8-14
 * and hc.py:317-364 (_hc_pre). The two remaining modules the wheel exposes
 * (head_compute_mix with hc_shifted=True, fn_normw_merge) are NOT reachable from
 * V4.1 and are deliberately not exported.
 *
 * Shapes are the ones the exported device code hard-codes (hidden = 5120,
 * mhc_mult = 4, mhc_mult3 = 24, n_splits = 16, rms_group_size = 20480), so a
 * descriptor whose baked extent differs is rejected with D41F_ERR_UNSUPPORTED
 * instead of being computed differently. `num_tokens` is the ONLY dynamic extent
 * of every entry; the sinkhorn iteration count (20) is unrolled in the device
 * code and is not an argument.
 *
 * Layouts (row-major, last axis dense, token axis flattened by the caller):
 *   S1  expand          x   [n, 5120] bf16      -> out [n, 4, 5120] bf16
 *   S2  pre_apply_mix   x   [n, 4, 5120] bf16 + mix [n, 4] f32
 *                                                  -> out [n, 5120] bf16
 *   S2  pre_split_mixes input_mixes [n, 24] f32 + mhc_scale [3] f32 +
 *                       mhc_base [24] f32 -> pre [n, 4] f32,
 *                                            post [n, 4] f32, comb [n, 16] f32
 *   S2  sinkhorn        comb [n, 4, 4] f32      -> out [n, 4, 4] f32
 *   S2  post            comb [n, 4, 4] f32 + residual [n, 4, 5120] bf16 +
 *                       post_layer_mix [n, 4] f32 + x [n, 5120] bf16
 *                                                  -> out [n, 4, 5120] bf16
 *   S2  reduce          out_mul_splitted [16, n, 1, 24] f32 +
 *                       sqrsum_splitted [16, n, 1] f32
 *                        -> out_mul [n, 1, 24] f32, sqrsum [n, 1] f32,
 *                           out [n, 24] f32
 *
 * Upstream calls these with a leading batch dim ([1, n, ...], hc.py:328/161);
 * the token axis is dense, so the ABI takes it flattened into `n` and the
 * launchers never look at a batch dim.
 *
 * Alignment: the exported code uses 256-bit global accesses, so the entries that
 * reach one require the base pointer to be 32-byte aligned (`expand`, the
 * `input_mixes`/`mhc_base`/`comb_res_mix`/`mhc_scale` side of `pre_split_mixes`,
 * `mhc_post`'s `comb_res_mix`; 16 bytes where the code only uses float4/uint4).
 * A misaligned buffer is rejected with D41F_ERR_UNSUPPORTED on the device path;
 * the host oracle uses scalar accesses and does not care.
 *
 * EXACT vs ORDER-DEPENDENT:
 *   (a) expand is a bitwise copy (x row replicated into the 4 mhc paths): exact.
 *   (b) pre_split_mixes is an affine map (fma per lane) plus one sigmoid:
 *       pre = 1/(1+expf(-(in*s0+b0))) + 1e-6,
 *       post = (1/(1+expf(-(in*s1+b1))))*2.0,
 *       comb = in*s2+b2. The affine parts are exact; the two expf calls are the
 *       device libm and may differ from the host oracle in the last bit (see
 *       csrc/mhc_ops.cpp).
 *   (c) pre_apply_mix and post accumulate 4 f32 products (the emitted code uses
 *       explicit tl::fma2 for pre_apply_mix); the result is rounded to bf16.
 *   (d) sinkhorn is 20 row/column normalisation steps; each 4-term sum is the
 *       butterfly tree of tl::AllReduce (pinned in csrc/mhc_ops.cpp, not a
 *       left-to-right sum): all-f32, order-dependent in the last bit.
 *   (e) reduce sums 16 split partials in ascending split order (a serial loop in
 *       the device code) and applies rsqrtf(sqrsum/20480 + 1e-20): `out_mul` and
 *       `sqrsum` are exact sums, `out` carries the rsqrtf rounding.
 *   The parity tests compare bytes; the four floating-point caveats above are
 *   the places a device run can legitimately disagree by 1 ulp (and nowhere else).
 */
#ifndef D41F_ABI_MHC_H
#define D41F_ABI_MHC_H

#include <stdint.h>

#include "d41f_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* The extents baked into the exported device code. A descriptor that does not
 * match is D41F_ERR_UNSUPPORTED: re-export the kernel instead of computing
 * something else. */
#define D41F_MHC_HIDDEN 5120
#define D41F_MHC_MULT 4
#define D41F_MHC_MULT2 16
#define D41F_MHC_MULT3 24
#define D41F_MHC_N_SPLITS 16
#define D41F_MHC_RMS_GROUP 20480
#define D41F_MHC_SINKHORN_ITERS 20

/* S1: replicate the single-path trunk into the 4-path mHC trunk.
 * x [n, 5120] bf16, out [n, 4, 5120] bf16. */
int32_t d41f_mhc_expand(const d41f_tensor *x, d41f_tensor *out, void *stream);

/* S2: mix the 4-path trunk down to one sub-layer input: out[t, h] =
 * sum_m mix[t, m] * x[t, m, h], rounded to bf16.
 * x [n, 4, 5120] bf16, mix [n, 4] f32, out [n, 5120] bf16. */
int32_t d41f_mhc_pre_apply_mix(const d41f_tensor *x, const d41f_tensor *mix, d41f_tensor *out,
                               void *stream);

/* S2: split the 24 raw mixes of one token into the pre mix, the post mix and
 * the 4x4 residual combination matrix. mhc_scale [3] f32 selects one scale per
 * group (pre, post, comb); mhc_base [24] f32 is the per-lane bias.
 * input_mixes [n, 24] f32 -> pre [n, 4] f32, post [n, 4] f32, comb [n, 16] f32.
 * `mhc_post_mult_value` (2.0) and `mhc_pre_eps` (1e-6) are baked in the device
 * code. 2.0 is DeepInfer's
 * `hc_post_mult_value` default (hugging_face/config.py:27) and is NOT
 * `hc_dynamic_scale` (0.01, config.py:24), which only initialises the [3]
 * lane-scale parameter (hc_blocks.py:39,41). The export bakes the value as a
 * literal, so a checkpoint that overrides it needs a re-export, not a new call. */
int32_t d41f_mhc_pre_split_mixes(const d41f_tensor *input_mixes, const d41f_tensor *mhc_scale,
                                 const d41f_tensor *mhc_base, d41f_tensor *pre_layer_mix,
                                 d41f_tensor *post_layer_mix, d41f_tensor *comb_res_mix,
                                 void *stream);

/* S2: 20 Sinkhorn iterations (row softmax, then 19 x row/column
 * normalisation with eps 1e-6) on the per-token 4x4 combination matrix.
 * comb_res_mix [n, 4, 4] f32 -> out [n, 4, 4] f32. `repeat` is baked (=20). */
int32_t d41f_mhc_sinkhorn(const d41f_tensor *comb_res_mix, d41f_tensor *out, void *stream);

/* S2/S15/S19: write the sub-layer output back into the trunk:
 * out[t, m, h] = post_layer_mix[t, m] * x[t, h]
 *              + sum_j comb_res_mix[t, j, m] * residual[t, j, h], rounded to bf16.
 * comb_res_mix [n, 4, 4] f32, residual [n, 4, 5120] bf16,
 * post_layer_mix [n, 4] f32, x [n, 5120] bf16, out [n, 4, 5120] bf16. */
int32_t d41f_mhc_post(const d41f_tensor *comb_res_mix, const d41f_tensor *residual,
                      const d41f_tensor *post_layer_mix, const d41f_tensor *x, d41f_tensor *out,
                      void *stream);

/* FUSED S2: `d41f_mhc_pre_split_mixes` + `d41f_mhc_sinkhorn` in one launch.
 *
 * The sinkhorn's only input is the 16 f32 values the split wrote for the same
 * token, so the pair is one kernel with the comb row in shared memory instead of
 * a round trip through global memory. The arithmetic is neither entry's
 * neighbour's: the split half reproduces `pre_split_mixes` element for element
 * (fma -> 0-z -> expf -> 1+e -> 1/(1+e) -> +1e-6 for pre, *2.0 for post, fma for
 * comb), and the sinkhorn half is the exported body with its load replaced by the
 * shared-memory read: same lane map (token = tid/16, m = (tid%16)/4, n = tid%4),
 * same 4-wide row and 16-wide column reductions (tl::AllReduce<SumOp, 4, 1> and
 * <SumOp, 16, 4>, i.e. the (v0+v2)+(v1+v3) and (m0+m2)+(m1+m3) butterflies), same
 * 20 iterations and eps 1e-6.
 *
 * Both outputs of the pair are written: pre/post are the split's, `comb_res_mix`
 * is the sinkhorn's (the post-iteration matrix, the same tensor the unfused chain
 * puts in sinkhorn's `out`). The pre-sinkhorn matrix is not an argument - it
 * never leaves the kernel.
 *
 * Geometry: the sinkhorn's grid and block (ceildiv(n, 8) x 128), because its lane
 * map is the narrow one; the split half then runs one token per 16-lane group.
 * Exported next to the two entries it replaces so a switch can pick either; the
 * results are bit for bit the pair's. */
int32_t d41f_mhc_split_sinkhorn(const d41f_tensor *input_mixes, const d41f_tensor *mhc_scale,
                                const d41f_tensor *mhc_base, d41f_tensor *pre_layer_mix,
                                d41f_tensor *post_layer_mix, d41f_tensor *comb_res_mix,
                                void *stream);

/* FUSED S2/S15/S19: `d41f_mhc_post` + `d41f_mhc_pre_apply_mix` in one launch.
 *
 * post writes `trunk [n, 4, 5120]` and apply reads exactly that tensor, column by
 * column, as `sum_m pre_mix[t, m] * trunk[t, m, h]`. Apply has no cross-thread
 * reduction (every hidden column of every token is one thread's own chain), so
 * the four post values stay in registers, are rounded to bf16 exactly as the store
 * would have rounded them, and are summed in the same ascending m order apply
 * uses. Only the container changes: post's arithmetic is the exported body
 * verbatim (same geometry, same 20480 B double buffer, same expressions), and the
 * apply half is apply's own fma chain over the widened bf16 values.
 *
 * Both outputs are written, because post's tensor is consumed by the mix chain as
 * well as by apply: `trunk` is post's `[n, 4, 5120]`, `mixed` is apply's
 * `[n, 5120]`. Geometry: post's (grid n, block 128, 20480 B dynamic smem). */
int32_t d41f_mhc_post_apply_mix(const d41f_tensor *comb_res_mix, const d41f_tensor *residual,
                                const d41f_tensor *post_layer_mix, const d41f_tensor *x,
                                const d41f_tensor *pre_layer_mix, d41f_tensor *trunk,
                                d41f_tensor *mixed, void *stream);

/* S2: reduce the 16 split-K partials of the prenorm GEMM and apply the RMSNorm
 * epilogue (no weight: the norm weight is folded into `fn` upstream):
 *   sqrsum[t]   = sum_s sqrsum_splitted[s, t, 0]
 *   rms         = rsqrtf(sqrsum[t] / 20480 + 1e-20)
 *   out_mul[t, 0, c] = sum_s out_mul_splitted[s, t, 0, c]
 *   out[t, c]        = out_mul[t, 0, c] * rms
 * out_mul_splitted [16, n, 1, 24] f32, sqrsum_splitted [16, n, 1] f32,
 * out_mul [n, 1, 24] f32, sqrsum [n, 1] f32, out [n, 24] f32. */
int32_t d41f_mhc_reduce_partials_and_rmsnorm(const d41f_tensor *out_mul_splitted,
                                             const d41f_tensor *sqrsum_splitted,
                                             d41f_tensor *out_mul, d41f_tensor *sqrsum,
                                             d41f_tensor *out, void *stream);

#ifdef __cplusplus
}
#endif

#endif /* D41F_ABI_MHC_H */
