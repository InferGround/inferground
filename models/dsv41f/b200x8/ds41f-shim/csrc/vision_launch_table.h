/* vision_launch_table.h - launch geometry of the two vision kernels (2-D rotary, SwiGLU).
 *
 * Single source of truth for the (threads, dynamic shared memory) pair of every
 * kernel this group binds. It is read BOTH by the launcher translation unit
 * (csrc/cuda/w5v_ops_cuda.cu, which includes it twice to build an enum and a
 * table) and by the non-GPU geometry gate
 * (src/w5v_ops.rs::geometry_gate::launcher_geometry_matches_the_exported_host_stack,
 * which parses it as text with include_str!).
 *
 * The numbers are reverse-solved from each variant's host.c, whose raw launch
 * stack is laid out as
 *
 *     [kernel args..., grid dims..., block.x, block.y, block.z, (smem), stream]
 *
 * with one extra, never-passed slot at the end (the TVM codegen always writes it
 * and never counts it in num_args). For `p` kernel arguments and `g` grid
 * dimensions that is p + g + 4 real slots without dynamic shared memory and
 * p + g + 5 with it; the smem literal, when present, sits at slot p + g + 3. The
 * gate solves for both `g` and the presence of the smem slot instead of assuming
 * them, and cross-checks `threads` against the kernel's __launch_bounds__ in the
 * manifest.
 *
 *   apply_rotary   p = 5 (cos_sin_cache, x, seqlen, seqlen_offsets, seqlen_ro),
 *                  g = 1, 10 real slots of 11, smem slot present and 0,
 *                  block 32 = __launch_bounds__(32, 1)
 *   swiglu         p = 3 (out, x, num_expanded_tokens), g = 1, 7 real slots of
 *                  8, no smem slot, block 1024 = __launch_bounds__(1024, 1)
 *
 * Grid (both expressions are pinned on both sides by the gate):
 *   apply_rotary   dim3(seqlen, 1, 1)     seqlen = rows of x (one 64-wide row per block)
 *   swiglu         dim3(148, 1, 1)        148 = the SM count injected at export
 *                                         time; 143 of those blocks work
 *
 * Each line is: D41F_VISION_LAUNCH(<table id>, <threads>, <dynamic smem bytes>,
 *                                  <kernel index inside host.c>,
 *                                  "<host.c path under vendor/TileLang/kernels>")
 *
 * Negative case (run live, by hand): set apply_rotary's 32 to 16 and
 * the gate's "threads == __launch_bounds__" row goes red; set swiglu's smem 0 to
 * 1 and its slot-count row goes red.
 */

#ifndef D41F_VISION_LAUNCH
#error "define D41F_VISION_LAUNCH(id, threads, smem, kernel, host_path) before including \
vision_launch_table.h"
#endif

D41F_VISION_LAUNCH(apply_rotary_2d, 32, 0, 0,
                   "w5v06/apply_rotary/interleaved_false/host.c")
D41F_VISION_LAUNCH(swiglu, 1024, 0, 0,
                   "w5v06/swiglu_forward/bf16_2816/host.c")

#undef D41F_VISION_LAUNCH
