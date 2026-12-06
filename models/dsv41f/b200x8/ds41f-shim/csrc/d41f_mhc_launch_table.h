/* d41f_mhc_launch_table.h - launch geometry of the six mHC kernels and of
 * the two fused entries built on top of them.
 *
 * This file is the single source of truth for the (threads, dynamic shared
 * memory) pair of every kernel this group binds, and it is read BOTH by the
 * launcher translation unit (csrc/cuda/w5g1_mhc_cuda.cu, which includes it twice
 * to build an enum and a table) and by the non-GPU geometry gate
 * (src/w4c_mhc.rs::geometry_gate::launcher_geometry_matches_the_exported_host_stack,
 * which parses it as text with include_str!).
 *
 * Why the numbers are reverse-solved from host.c and not read off the manifest:
 * the exporter's derived `dyn_smem` field reports 0 for every entry of this
 * batch, and two of the six kernels really do take dynamic shared memory
 * (`mhc_pre_apply_mix` 8192 B, `mhc_post` 20480 B). The only authority is the raw
 * launch stack in the generated host.c, laid out as
 *
 *     [kernel args..., grid dims..., block.x, block.y, block.z, (smem), stream]
 *
 * with one extra, never-passed slot at the end (the TVM codegen always writes it
 * and never includes it in num_args). For a variant with `g` grid dimensions and
 * `p` kernel arguments the stack therefore pushes
 *
 *     p + g + 3 + (1 if dynamic smem else 0) + 1 slots,
 *
 * and the smem size, when present, sits at slot `p + g + 3`. `expand_to_mhc` is
 * the only 2-D grid (gridDim.y = 40 = hidden / 128), so `g` is a real variable of
 * this group and the gate solves for it instead of assuming 1.
 *
 * Grid (from the same host.c stacks, all launched with the block below):
 *   expand_to_mhc                    dim3(ceildiv(n, 32), hidden / 128 = 40, 1)
 *   mhc_pre_apply_mix                dim3(n * 5, 1, 1)       (5 = hidden / 1024)
 *   mhc_pre_split_mixes              dim3(ceildiv(num_tokens, 32), 1, 1)
 *   mhc_post                         dim3(n, 1, 1)
 *   mhc_sinkhorn                     dim3(ceildiv(num_tokens, 8), 1, 1)
 *   mhc_reduce_partials_and_rmsnorm  dim3(num_tokens, 1, 1)
 *   mhc_split_sinkhorn               dim3(ceildiv(num_tokens, 8), 1, 1)  (sinkhorn's)
 *   mhc_post_apply_mix               dim3(num_tokens, 1, 1)              (post's)
 *
 * Each line is: D41F_MHC_LAUNCH(<table id>, <threads>, <dynamic smem bytes>,
 *                              <kernel index inside host.c>,
 *                              "<host.c path under vendor/TileLang/kernels>")
 *
 * The geometry gate compares this table against the reverse-solved host.c stack
 * line by line, so editing a value here without editing the export (or the other
 * way round) turns the test red. Its negative case: setting mhc_pre_apply_mix's 8192 (or
 * mhc_post's 20480) back to 0 makes exactly that row fail.
 */

#ifndef D41F_MHC_LAUNCH
#error "define D41F_MHC_LAUNCH(id, threads, smem, kernel, host_path) before including \
d41f_mhc_launch_table.h"
#endif

D41F_MHC_LAUNCH(expand_to_mhc, 128, 0, 0,
                "w5g1/expand_to_mhc/v41/host.c")
D41F_MHC_LAUNCH(mhc_pre_apply_mix, 64, 8192, 0,
                "w5g1/mhc_pre_apply_mix/v41/host.c")
D41F_MHC_LAUNCH(mhc_pre_split_mixes, 128, 0, 0,
                "w5g1/mhc_pre_split_mixes/v41/host.c")
D41F_MHC_LAUNCH(mhc_post, 128, 20480, 0,
                "w5g1/mhc_post/v41/host.c")
D41F_MHC_LAUNCH(mhc_sinkhorn, 128, 0, 0,
                "w5g1/mhc_sinkhorn/v41/host.c")
D41F_MHC_LAUNCH(mhc_reduce_partials_and_rmsnorm, 32, 0, 0,
                "w5g1/mhc_reduce_partials_and_rmsnorm/v41/host.c")

/* The two fused entries have no exported `host.c` of their own - no TVM codegen
 * produced them - so each row names the export it INHERITS its geometry from and
 * the gate holds it to that export's launch stack:
 *
 *   mhc_pre_split_mixes + mhc_sinkhorn   -> sinkhorn's (ceildiv(num_tokens, 8),
 *                                           128 threads), because the sinkhorn
 *                                           lane map is the narrow one (16 lanes
 *                                           per token) and the split half then
 *                                           runs one token per 16-lane group.
 *                                           Shared memory stays 0: the 8 x 16
 *                                           f32 comb rows are a static
 *                                           __shared__ array in the kernel.
 *   mhc_post + mhc_pre_apply_mix         -> post's (num_tokens, 128 threads,
 *                                           20480 B), because the fused kernel is
 *                                           post's body with apply's accumulation
 *                                           in registers; the smem is post's
 *                                           double buffer, unchanged.
 *
 * The fused rows therefore sit under the same independent anchor as every other
 * row: the numbers still have to agree with a generated host.c, and editing one
 * without the other turns the geometry gate red. */
D41F_MHC_LAUNCH(mhc_split_sinkhorn, 128, 0, 0,
                "w5g1/mhc_sinkhorn/v41/host.c")
D41F_MHC_LAUNCH(mhc_post_apply_mix, 128, 20480, 0,
                "w5g1/mhc_post/v41/host.c")

#undef D41F_MHC_LAUNCH
