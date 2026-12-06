/* d41f_w4c_fused_launch_table.h - launch geometry of the first fused batch.
 *
 * Single source of truth for the (threads, dynamic shared memory) pair of every
 * kernel the first fused launcher TU binds. It is read BOTH by the launcher
 * (csrc/cuda/w4c_fused_cuda.cu, which includes it twice to build an enum and a
 * table) and by the non-GPU geometry gate in src/w4c_fused.rs, which parses it as
 * text with include_str!.
 *
 * Why the numbers are reverse-solved from host.c and not read off the manifest:
 * the exporter's derived `dyn_smem` / `host_c_authoritative.smem` fields
 * under-report dynamic shared memory across this export batch (all five entries
 * of this group report smem 0 while their host.c pushes 512..33920 bytes). The
 * only authority is the raw launch stack in the generated host.c, laid out as
 *
 *     [kernel args..., grid dims..., block.x, block.y, block.z, (smem), (stream)]
 *
 * With `n` the number of pushed values after the last argument:
 *   n == grid_dims + 4                 => [grid..., block.xyz, stream], smem 0
 *   n == grid_dims + 5                 => [grid..., block.xyz, smem, stream]
 *   n == grid_dims + 5, smem == 0      => a literal zero smem slot (also 0)
 * Any other `n` is a layout this file does not describe and the gate fails loudly.
 * `grid_dims` is 1 for every kernel here except apply_token_bitmask_by_step,
 * whose grid is (1, num_rows).
 *
 * No row exceeds 48 KiB, so the launcher needs no
 * cudaFuncAttributeMaxDynamicSharedMemorySize opt-in (the largest is 33920 B,
 * fused_sample's reject-sampling body).
 *
 * Each line is: D41F_W4C_FUSED_LAUNCH(<table id>, <threads>, <dynamic smem bytes>,
 *                                      <grid dims>, <kernel index inside host.c>,
 *                                      "<host.c path under vendor/TileLang/kernels>")
 *
 * The geometry gate compares this table against the reverse-solved host.c stack
 * line by line; its negative case: setting the fused_sample
 * reject body's smem back to 0 makes exactly that row fail.
 */

#ifndef D41F_W4C_FUSED_LAUNCH
#error "define D41F_W4C_FUSED_LAUNCH(id, threads, smem, grid_dims, kernel, host_path) \
before including d41f_w4c_fused_launch_table.h"
#endif

D41F_W4C_FUSED_LAUNCH(sum_smaller_probs_4096, 512, 2048, 1, 0, "w4bcd/sum_smaller_probs_tl/v4096/host.c")
D41F_W4C_FUSED_LAUNCH(bitmask_no_ftp_4096, 128, 1024, 2, 0, "w4bcd/apply_token_bitmask_by_step_inplace_tl/v4096_ftp0/host.c")
D41F_W4C_FUSED_LAUNCH(bitmask_ftp_4096, 128, 1024, 2, 0, "w4bcd/apply_token_bitmask_by_step_inplace_tl/v4096_ftp1/host.c")
/* fused_sample is a pair per variant: the LSE kernel (2 floats per row of the
 * workspace, 512 B of shared memory) and the sampling/selection body. The body
 * carries the widest request of the group: 18544 B without reject sampling and
 * 33920 B with it. */
D41F_W4C_FUSED_LAUNCH(fused_sample_lse_s0r0, 128, 512, 1, 0, "w4bcd/fused_sample_tl/v4096_s0_r0/host.c")
D41F_W4C_FUSED_LAUNCH(fused_sample_body_s0r0, 128, 18544, 1, 1, "w4bcd/fused_sample_tl/v4096_s0_r0/host.c")
D41F_W4C_FUSED_LAUNCH(fused_sample_lse_s1r0, 128, 512, 1, 0, "w4bcd/fused_sample_tl/v4096_s1_r0/host.c")
D41F_W4C_FUSED_LAUNCH(fused_sample_body_s1r0, 128, 18544, 1, 1, "w4bcd/fused_sample_tl/v4096_s1_r0/host.c")
D41F_W4C_FUSED_LAUNCH(fused_sample_lse_s1r1, 128, 512, 1, 0, "w4bcd/fused_sample_tl/v4096_s1_r1/host.c")
D41F_W4C_FUSED_LAUNCH(fused_sample_body_s1r1, 128, 33920, 1, 1, "w4bcd/fused_sample_tl/v4096_s1_r1/host.c")

#undef D41F_W4C_FUSED_LAUNCH
