/* d41f_w4c_fused2_launch_table.h - launch geometry of the second fused batch.
 *
 * Companion of csrc/d41f_w4c_fused_launch_table.h, with the same two readers
 * (csrc/cuda/w4c_fused2_cuda.cu and the non-GPU geometry gate in
 * src/w4c_fused2.rs) and the same rule: the geometry is reverse-solved from the
 * raw launch stack of each variant's host.c, never read off the manifest's
 * `dyn_smem` / `host_c_authoritative.smem` fields, which under-report dynamic
 * shared memory in this export batch. Both random_sampling variants push 16448 B
 * while their manifest says 0; the two e4m3 fused_transform variants push 2048 B
 * and 1024 B, and norm_only_bf16_nocache pushes a literal 0.
 *
 * Layout: [kernel args..., grid dims..., block.xyz, (smem), (stream)], so with
 * `n` values pushed after the last argument, `n == grid_dims + 4` means no smem
 * slot at all (norm_only_bf16_nocache) and `n == grid_dims + 5` means the slot at
 * index `n_params + grid_dims` is the smem size.
 *
 * Every row is a 1-D grid; no row exceeds 48 KiB, so no launch needs the
 * cudaFuncAttributeMaxDynamicSharedMemorySize opt-in.
 *
 * Each line is: D41F_W4C_FUSED2_LAUNCH(<table id>, <threads>, <dynamic smem bytes>,
 *                                      <grid dims>, <kernel index inside host.c>,
 *                                      "<host.c path under vendor/TileLang/kernels>")
 */

#ifndef D41F_W4C_FUSED2_LAUNCH
#error "define D41F_W4C_FUSED2_LAUNCH(id, threads, smem, grid_dims, kernel, host_path) \
before including d41f_w4c_fused2_launch_table.h"
#endif

D41F_W4C_FUSED2_LAUNCH(random_sampling_nextn0, 128, 16448, 1, 0, "w4bcd/random_sampling_tl/v4096_nextn0/host.c")
D41F_W4C_FUSED2_LAUNCH(random_sampling_nextn1, 128, 16448, 1, 0, "w4bcd/random_sampling_tl/v4096_nextn1/host.c")
/* fused_transform: the two 512-wide pipelines (8 rows per CTA) stage the rope
 * window in shared memory; norm_only_bf16_nocache is a 128-wide norm-only pass
 * with no shared staging at all. */
D41F_W4C_FUSED2_LAUNCH(fused_transform_neox_rot128, 128, 2048, 1, 0, "w4bcd/fused_norm_rope_hadamard_cast_store_kvcache_tl/e4m3_ue8m0_neox_rot128/host.c")
D41F_W4C_FUSED2_LAUNCH(fused_transform_norm_rope_store, 128, 1024, 1, 0, "w4bcd/fused_norm_rope_hadamard_cast_store_kvcache_tl/e4m3_ue8m0_norm_rope_store/host.c")
D41F_W4C_FUSED2_LAUNCH(fused_transform_norm_only_bf16, 128, 0, 1, 0, "w4bcd/fused_norm_rope_hadamard_cast_store_kvcache_tl/norm_only_bf16_nocache/host.c")

#undef D41F_W4C_FUSED2_LAUNCH
