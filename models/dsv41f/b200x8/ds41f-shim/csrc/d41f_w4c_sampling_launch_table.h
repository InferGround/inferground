/* d41f_w4c_sampling_launch_table.h - launch geometry of the sampler kernels.
 *
 * This file is the single source of truth for the (threads, dynamic shared
 * memory) pair of every kernel this group binds, and it is read BOTH by the
 * launcher translation unit (csrc/cuda/w4c_sampling_cuda.cu, which includes it
 * twice to build an enum and a table) and by the non-GPU geometry gate
 * (src/w4c_sampling.rs::launcher_geometry_matches_the_exported_host_stack, which
 * parses it as text with include_str!).
 *
 * Why the numbers are reverse-solved from host.c and not read off the manifest:
 * the exporter's derived `dyn_smem` / `host_c_authoritative.smem` fields are
 * known to under-report dynamic shared memory across this export batch (the
 * sanitizer run on another group found the same class of mismatch on five other
 * entries). The only authority is the raw launch stack in the generated host.c,
 * laid out as
 *
 *     [kernel args..., grid dims..., block.x, block.y, block.z, (smem), (stream)]
 *
 * so with `n` the number of values pushed after the last argument:
 *   n == 4  -> [grid..., block.xyz, stream]        => dynamic smem is 0
 *   n == 5  -> [grid..., block.xyz, smem, stream]  => dynamic smem is the 5th
 * Any other `n` is a layout this file does not describe and the gate fails
 * loudly. Every entry of this group is a 1-D grid, so `n` is measured from the
 * first pushed scalar after the arguments.
 *
 * Each line is: D41F_W4C_LAUNCH(<table id>, <threads>, <dynamic smem bytes>,
 *                              <kernel index inside host.c>,
 *                              "<host.c path under vendor/TileLang/kernels>")
 *
 * The geometry gate compares this table against the reverse-solved host.c stack
 * line by line, so editing a value here without editing the export (or the other
 * way round) turns the test red. Its negative case: setting the
 * remap_draft_topk smem back to 0 makes exactly that row fail.
 */

#ifndef D41F_W4C_LAUNCH
#error "define D41F_W4C_LAUNCH(id, threads, smem, kernel, host_path) before including \
d41f_w4c_sampling_launch_table.h"
#endif

D41F_W4C_LAUNCH(prepare_metadata_steps3, 32, 0, 0,
                "w4bcd/prepare_verification_metadata_tl/steps3/host.c")
D41F_W4C_LAUNCH(expand_params_default, 64, 0, 0,
                "w4bcd/expand_sampling_params_tl/default/host.c")
D41F_W4C_LAUNCH(map_lookup_by_index_topk32_i32, 32, 0, 0,
                "w4bcd/map_lookup_tl/topk32_by_index_i32/host.c")
D41F_W4C_LAUNCH(map_lookup_by_key_topk64_f32, 256, 0, 0,
                "w4bcd/map_lookup_tl/topk64_by_key_f32/host.c")
/* 103424 B = 25856 floats of `extern __shared__ float pool[]`; above the 48 KiB
 * default, so the launcher opts in with cudaFuncAttributeMaxDynamicSharedMemorySize
 * before the first launch. */
D41F_W4C_LAUNCH(remap_draft_topk_topk64_v4096, 256, 103424, 0,
                "w4bcd/remap_draft_topk_tl/topk64_v4096/host.c")
D41F_W4C_LAUNCH(get_accept_result_golden0, 32, 0, 0,
                "w4bcd/get_accept_result_tl/golden0/host.c")
D41F_W4C_LAUNCH(get_accept_result_golden1, 32, 0, 0,
                "w4bcd/get_accept_result_tl/golden1/host.c")
/* finalize_verification is a pair per variant: the one-CTA zeroing launch (first
 * kernel of the host.c) and the per-row launch (second kernel). */
D41F_W4C_LAUNCH(finalize_ssp0_conf0_init, 32, 0, 0,
                "w4bcd/finalize_verification_tl/ssp0_conf0_s3_st1/host.c")
D41F_W4C_LAUNCH(finalize_ssp0_conf0_row, 128, 0, 1,
                "w4bcd/finalize_verification_tl/ssp0_conf0_s3_st1/host.c")
D41F_W4C_LAUNCH(finalize_ssp1_conf1_init, 32, 0, 0,
                "w4bcd/finalize_verification_tl/ssp1_conf1_s3_st2/host.c")
D41F_W4C_LAUNCH(finalize_ssp1_conf1_row, 128, 0, 1,
                "w4bcd/finalize_verification_tl/ssp1_conf1_s3_st2/host.c")

#undef D41F_W4C_LAUNCH
