/* d41f_abi_vision_ops.h - the vision tower's 2-D rotary and SwiGLU entries.
 *
 * Upstream (tile-kernels wheel, module `tile_kernels.transform.rope_cuda` /
 * `tile_kernels.quant.swiglu_forward_cuda`) driven by DeepInfer
 * `deepinfer/model_executor/models/vit.py`:
 *
 *   vit.py:203  the 2-D rotary cache is built as four 16-wide segments per row,
 *               in the column order (cos_row, cos_col, sin_row, sin_col);
 *   vit.py:135  swiglu_forward(gate, dtype).view(n, shape // 2) - a reshape of
 *               the already 2816-wide output, so the half split lives entirely
 *               in the kernel.
 *
 * Both kernels are vendored under
 * models/dsv41f/b200x8/vendor/TileLang/kernels/w5v06/ with their own manifest.json,
 * which is the evidence for the two orders below.
 *
 * 1. Rotary - `apply_rotary/interleaved_false`
 *
 * The exported device code (`_rope_kernel_kernel`) takes
 * (cos_sin_cache, x, seqlen, seqlen_offsets, seqlen_ro) and is launched with
 * grid [seqlen], block 32, dynamic shared memory 0. One block owns the whole
 * 1024-wide row of ONE position: x is [seqlen, nheads = 16, rotary_dim = 64],
 * flattened to [seqlen, 1024], and the row stride the export was built with is
 * 1024 (manifest `factory_args.x_stride_0 = 1024`, `x_stride_1 = 64`:
 * `rope_cuda.py:32-33` declares x as (batch, seqlen, nheads, rotary_dim), so
 * x_stride_0 is the SEQLEN stride and x_stride_1 the NHEADS stride - not
 * 64/1). Inside a block, thread `t` handles heads 4 * (t >> 3) + i for
 * i in [0, 4) and columns (t & 7) * 4 + j for j in [0, 4), each column both as
 * the first half [0, 32) and as its partner at +32: 32 threads x 4 heads x
 * 4 columns x 2 halves = 1024 elements, every column of every head exactly
 * once. The cache row is still 64 wide and split at 32:
 *
 *     cos = cache[p, 0:32], sin = cache[p, 32:64], p = seqlen_offsets + blockIdx.x
 *
 * and within each head, column c pairs with column c + 32 (RoPE "NeoX" style,
 * `interleaved=False`), using the angle of column c:
 *
 *     x[h, c]      = bf16(fma(x[h, c], cos[c], -(x[h, c+32] * sin[c])))
 *     x[h, c + 32] = bf16(fma(x[h, c], sin[c],   x[h, c+32] * cos[c]))
 *
 * The angle-to-column tie is checked by the non-GPU gate
 * (src/w5v_ops.rs::geometry_gate::the_exported_rotary_index_map_is_complete),
 * which replays this index arithmetic instead of trusting the manifest text.
 *
 * The four-segment order is what makes that pairing a 2-D (row, col) rotary:
 * columns 0..15 and 32..47 carry the row axis (cos_row / sin_row), columns
 * 16..31 and 48..63 the column axis. The "half = 16" of vit.py:203 is the
 * per-axis width, NOT the kernel's `half_dim = 32` (= rotary_dim / 2); both are
 * right and they describe different things.
 *
 * A position outside [0, seqlen_ro) is not clamped and not skipped: the emitted
 * code substitutes cos = sin = 0, which zeroes both halves of that row. The
 * reference reproduces that, so "one row past the window" is a defined result
 * rather than an out-of-bounds read.
 *
 * `interleaved` is an explicit argument because it is the one factory flag that
 * changes the arithmetic. Only 0 is served (the vendored variant is
 * interleaved_false); 1 is rejected with D41F_ERR_UNSUPPORTED naming the flag,
 * never silently reinterpreted. `conjugate` is likewise baked false; a
 * conjugate call needs a different export, not a flag here.
 *
 * 2. SwiGLU - `swiglu_forward/bf16_2816`
 *
 * The exported device code (`swiglu_forward_and_per_token_cast_kernel_cuda_kernel`)
 * takes (out, x, num_expanded_tokens) and is launched with grid [148], block
 * 1024, dynamic shared memory 0. 2816 = 11 column chunks of 256, so a block
 * owns one chunk, 32 tokens (one token per warp), and the token walk strides
 * 416 = 13 * 32 per iteration; the grid must therefore cover 143 = 13 * 11
 * working blocks. The halve order (read from the wheel's own indexing, recorded
 * in the manifest as `swiglu_half_order`):
 *
 *     gate = x[:, 0:2816]      (left / first half, loaded at offset 0)
 *     up   = x[:, 2816:5632]   (right / second half, loaded at offset +2816)
 *     out  = bf16( (gate / (1 + exp(-gate))) * up )
 *
 * so a swapped half is a silent numerical error, not a shape error - which is
 * why the entry documents it and the tests carry the swapped-half negative.
 *
 * EXACT vs ORDER-DEPENDENT:
 *   (a) rotary: two `__fmaf_rn`/multiply pairs and one bf16 round per element;
 *       the host reference uses std::fma with the same operand order, so the
 *       bytes must agree exactly.
 *   (b) swiglu: one device `expf` (documented <= 2 ulp), one correctly rounded
 *       divide, one multiply, one bf16 round. The host uses std::exp, so a
 *       last-bit difference in f32 is possible; bf16 keeps 8 mantissa bits, so
 *       such a difference survives the round only for values within ~2^-16 of a
 *       bf16 midpoint. A device disagreement, if any, can only be that.
 */
#ifndef D41F_ABI_VISION_OPS_H
#define D41F_ABI_VISION_OPS_H

#include <stdint.h>

#include "d41f_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Baked into the exported device code. A descriptor that disagrees is rejected
 * with D41F_ERR_UNSUPPORTED/DS41F_ERR_SHAPE; re-export the kernel instead of
 * computing something else. */
#define D41F_VISION_ROTARY_DIM 64
#define D41F_VISION_ROTARY_HALF 32
#define D41F_VISION_ROTARY_SEGMENT 16
#define D41F_VISION_ROTARY_HEADS 16
/* One block per position covers the whole row: nheads * rotary_dim = 1024. This
 * is also the row stride the export was built with. */
#define D41F_VISION_ROTARY_ROW 1024

#define D41F_VISION_SWIGLU_HIDDEN 2816
#define D41F_VISION_SWIGLU_COLS 5632
#define D41F_VISION_SWIGLU_BLOCK 1024
#define D41F_VISION_SWIGLU_CHUNKS 11
#define D41F_VISION_SWIGLU_GROUPS 13
#define D41F_VISION_SWIGLU_TOKENS_PER_GROUP 32
#define D41F_VISION_SWIGLU_WAVE (D41F_VISION_SWIGLU_GROUPS * D41F_VISION_SWIGLU_TOKENS_PER_GROUP)
/* grid.x of the export = the SM count injected at export time (148 = B200). It
 * is a persistent grid: blocks 143..147 return immediately. A host with fewer
 * than 143 SMs would leave the last 32-token group of every wave unwritten and
 * therefore needs a re-export, not a different grid. */
#define D41F_VISION_SWIGLU_GRID 148

/* One entry, called once for q and once for k: the wheel launches the same
 * kernel twice with different base pointers and the same `seqlen_offsets`
 * scalar, so a two-tensor entry would add a q/k aliasing contract and a second
 * rejection matrix for no kernel-side benefit.
 *
 * cos_sin_cache [seqlen_ro, 64] f32 (dense), x [rows, 1024] bf16 (dense,
 * updated in place: 16 heads of 64, one row per position), seqlen_offset >= 0.
 * `interleaved` must be 0. Alignment: the cache is loaded as float4 (16 B), x
 * as uint2 (8 B). */
int32_t d41f_vision_apply_rotary_2d(const d41f_tensor *cos_sin_cache, d41f_tensor *x,
                                    int32_t seqlen_offset, int32_t interleaved, void *stream);

/* x [n, 5632] bf16 -> out [n, 2816] bf16, gate = the left half of x. */
int32_t d41f_vision_swiglu(const d41f_tensor *x, d41f_tensor *out, void *stream);

/* Host oracles, always compiled (see csrc/vision_ops.cpp). The dispatching names
 * above are weak aliases of these unless the CUDA translation unit is linked. */
int32_t d41f_vision_apply_rotary_2d_ref(const d41f_tensor *cos_sin_cache, d41f_tensor *x,
                                        int32_t seqlen_offset, int32_t interleaved, void *stream);
int32_t d41f_vision_swiglu_ref(const d41f_tensor *x, d41f_tensor *out, void *stream);

#ifdef __cplusplus
}
#endif

#endif /* D41F_ABI_VISION_OPS_H */
