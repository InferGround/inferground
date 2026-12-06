/* d41f_abi_indexer_mxfp4.h - the packed-MXFP4 producer the indexer entry needs.
 *
 * Why this entry exists, and why it is not `d41f_fused_transform`
 * --------------------------------------------------------------
 * `d41f_indexer` (csrc/d41f_abi_indexer.h) consumes q and k in the *packed*
 * index-cache form: two E2M1 values per byte plus one UE8M0 exponent per 32
 * columns. Nothing in the tree produced that form, so the indexer had no
 * operands. The nearest existing producer, `d41f_fused_transform`
 * (csrc/d41f_abi_w4c_fused.h), walks the same pipeline -- optional RMSNorm,
 * optional RoPE, then a per-group cast -- but its `out_quant` / `cache_quant`
 * are `d41f_tensor`s whose strides are **in elements** (d41f_abi.h:20-24), and a
 * nibble-packed fp4 buffer cannot be addressed that way; that is exactly why the
 * fused_transform entry returns D41F_ERR_UNSUPPORTED for every e2m1 tuple
 * (csrc/w4c_fused2_ops.cpp:681-687 and :909-915, csrc/d41f_abi_w4c_fused.h:454-462). Adding a
 * byte-stride mode to that entry would give one ABI struct two incompatible
 * stride units, so this is a **separate entry** whose outputs are byte-strided
 * by construction, and whose only outputs are the two indexer operands. The
 * arithmetic is not duplicated: the norm and the rope are produced by the
 * fused_transform reference itself (see "What is reused" below), so a column that the fp8 path
 * would compute differently cannot appear here.
 *
 * What it computes, in order
 * --------------------------
 *   per (token, head) row of `x`:
 *     1. optional RMSNorm over all `head_dim` columns with `weight`, `norm_eps`;
 *     2. optional interleaved RoPE on the trailing `rope_dim` columns, at
 *        `rope_offset = head_dim - rope_dim`;
 *     3. per group of 32 consecutive columns: `amax` over the *normalised and
 *        rotated* row, a UE8M0 exponent, and an E2M1 cast of
 *        `bf16(x * 2^-exp)`; 32 values -> 16 bytes, 4 groups -> 1 scale word.
 * Every value is bf16 between the steps, exactly as the TileLang kernel keeps it
 * in registers (x_bf16_local, deepinfer cuda/fused_transform.py:504-547).
 *
 * The three facts that had to come from sources rather than be guessed
 * -------------------------------------------------------------------
 * (a) Packing order: element 2*i goes in the **low** nibble, 2*i+1 in the high
 *     nibble. The producer is TileLang's fp4 storage type, which the kitchen
 *     wheel under models/dsv41f/b200x8/vendor/TileLang:
 *       - vendor/TileLang/include/tl_templates/cuda/cuda_fp4.h:63-70
 *         ("Get low 4 bits (first fp4)", "Get high 4 bits (second fp4)");
 *       - vendor/TileLang/include/tl_templates/cuda/cuda_fp4.h:121-122
 *         `bytes[i] = (vals[2i] & 0x0F) | ((vals[2i+1] & 0x0F) << 4)`.
 *     The kernel hands its quantised columns to that type
 *     (deepinfer cuda/fused_transform.py:538-541 casts to `T.float4_e2m1fn`,
 *     declared at :180; `value_element_scale = 2` at :196 packs two columns per
 *     byte). The consumer agrees: `d41f_indexer` reads the even column from the
 *     low nibble (csrc/w6_indexer_ops.cpp:205-206 for q, :229-230 for k), so
 *     producer and consumer cannot disagree without breaking the indexer's own
 *     tests.
 *
 * (b) Exponent bias and where amax is taken: UE8M0, bias **127**, `sf` byte =
 *     `exp + 127` with `exp = ceil(log2(amax / 6))`, computed from the block
 *     maximum **after** normalisation and RoPE (the cast is the last stage of
 *     the fused kernel, so `amax` is reduced over the post-rope bf16 registers):
 *       - deepinfer cuda/quant.py:5-9 `ue8m0_exp_scale` returns
 *         `-ceil(log2(scale))` and its docstring pins the byte to
 *         `-exp_scale + 127` -- bias 127;
 *       - deepinfer cuda/fused_transform.py:514-520: `amax = max(scale, margin)`,
 *         `exp_scale = -ue8m0_exp_scale(amax * (1/finfo_max))` (so `exp_scale =
 *         ceil(log2(amax/finfo_max))`), multiplier bf16 `(-exp_scale + 127) << 7`
 *         = 2^-exp_scale, stored byte `exp_scale + 127`;
 *       - `finfo_max = 6` and `FP4_AMAX_MARGIN = 6 * 2^-126` for e2m1:
 *         deepinfer layers/tilelang_ops/common.py:22-24, selected at
 *         cuda/fused_transform.py:181-182;
 *       - the amax reduction reads `x_bf16_local` at cuda/fused_transform.py:474-501,
 *         i.e. after the norm block (:294-370) and the rope block (:378-433);
 *       - the index cache's own format record is
 *         `FP4_INDEX_KV_FORMAT = (e2m1, 128 elements, 32 per sf, ue8m0)`
 *         (deepinfer layers/tilelang_ops/cache_common.py:129-136), and
 *         `CastArgs.from_cache_format` turns it into
 *         `(fmt=e2m1, num_per_channels=32, round_sf=True, sf_format=ue8m0)`
 *         (layers/tilelang_ops/fused_transform.py:78-83), the only e2m1 tuple the
 *         kernel accepts (cuda/fused_transform.py:62-63).
 *
 * (c) Rotary: applied **before** the cast, on the trailing 64 columns, in the
 *     **interleaved** pairing (pairs (2j, 2j+1) inside the window, not
 *     (j, half+j)), with `cos` in the first half of the cache row and `sin` in
 *     the second:
 *       - `index_attn.py:83` `rope_offset = head_dim - rope_dim` (= 64);
 *       - `index_attn.py:146-162` (k: norm + rope + cast in one call) and
 *         `:167-177` (q: rope + cast), both `fused_norm_rope_hadamard_cast_store_kvcache`;
 *         the cast argument is the FP4 cache format (:86-87, :156, :176), so the
 *         rope is necessarily upstream of the cast;
 *       - `attn.py:97-102` builds the rope module the indexer is handed
 *         (`MQA(..., self.rotary_emb, ...)` at :355-361) through
 *         `utils.py:39-46`, which sets `is_neox_style = not rope_module.interleaved`;
 *       - `hugging_face/config.py:36` (`rope_interleaved: True`) and
 *         `mla_attn.py:193` (`assert cfg.rope_interleaved`): this model is
 *         interleaved, so `is_neox_style = False`;
 *       - the cache layout is `cat(cos, sin, -1)` (`rotary_embedding.py:35-41`),
 *         split by the caller of the kernel into `cos = cache[:, :half]` and
 *         `sin = cache[:, half:]` (`layers/tilelang_ops/fused_transform.py:240-243`);
 *       - the pair indices and the fma forms are
 *         `cuda/fused_transform.py:399-408` and `:416-420`:
 *           is_neox: x0 = j, x1 = half + j; else x0 = 2j, x1 = 2j + 1
 *           y0 = fma(x0, c, -(x1*s));  y1 = fma(x0, s, x1*c)
 *         with each bf16-rounded. This is the same convention the port pinned
 *         for the kv side (csrc/d41f_kvnorm_ops.cpp:1-30 and the header's
 *         rope paragraph, csrc/d41f_abi_kvnorm.h:11-13), so the two entries
 *         cannot rotate differently. The "twice bitten" convention, stated
 *         explicitly: **interleaved pairs (2j, 2j+1), angle = position *
 *         compress_rope_theta^(-2j/64), applied to the trailing [64, 128)**.
 *     The entry therefore **rejects is_neox != 0 and conjugate != 0 by name**
 *     instead of silently computing a different rotation.
 *
 * What is reused rather than re-derived
 * ------------------------------------
 * `_ref` calls `d41f_fused_transform_ref` (norm + rope only: do_cast = none,
 * return_bf16 = 1, bf16_stage = transform) and then applies the e2m1 group cast
 * to that bf16 output. The lane-split RMSNorm tree with its per-lane rstd, the
 * separately rounded `x1*s` product inside the fma, and both bf16 rounding
 * points are therefore the fused_transform oracle's, bit for bit
 * (csrc/w4c_fused2_ops.cpp:1102-1146 norm, :1151-1183 rope); this file adds only
 * the 32-column e2m1 group and the packing. A future device entry is the same
 * pipeline as one kernel, so the reuse is a reference-side property, not a
 * scheduling statement.
 *
 * The E2M1 conversion (round to nearest even, saturate at 6, sign of zero kept)
 * ----------------------------------------------------------------------------
 * Defined by the toolkit the kernels are built with, CUDA 12.8
 * (`/usr/local/cuda/include/cuda_fp4.hpp:121-205`,
 * `__nv_cvt_double_to_fp4(x, __NV_E2M1, cudaRoundNearest)`, which the
 * `__nv_fp4_e2m1(float)` constructor used by the TileLang storage type
 * (`cuda_fp4.h:28-31`) calls on every fallback path, and which
 * `cvt.rn.satfinite.e2m1x2.f32` implements in hardware on sm_100,
 * cuda_fp4.hpp:226-240):
 *   - magnitudes are {0, 0.5, 1, 1.5, 2, 3, 4, 6} (code 1 is the subnormal 0.5);
 *   - |x| <= 0.25 -> zero (the 0.25 midpoint is a tie and 0 is the even code);
 *     |x| > 6 -> code 7 (saturate), sign preserved;
 *   - otherwise round to nearest with ties to the even code;
 *   - the sign bit is the input's, so -0.1 -> code 0x8 (-0.0) and a negative
 *     overflow -> 0xF.
 * The product fed to that conversion is the fused_transform `round_sf` product:
 * `bf16(f32(x) * f32(2^-exp))`, i.e. the bf16 power-of-two multiplier, one bf16
 * rounding, then the conversion.
 *
 * Tensor contract. Every stride is in **elements** and for `out_packed` one
 * element is one byte, so a byte-strided view is expressible; the indexer's
 * tensors are exactly these buffers reinterpreted (a 3-D [n, 1, 64] view of
 * out_packed is the indexer's 2-D [s_kv, 64] k, and [n, 1, 1] i32 is its
 * [s_kv] k_sf):
 *   x              [n, num_heads, head_dim] bf16, stride (x_stride_n, x_stride_h, 1).
 *                  x_stride_h % 16 == 0 and x_stride_n % 16 == 0 (upstream
 *                  T.assume, cuda/fused_transform.py:257-258), x_stride_h >=
 *                  head_dim, x_stride_n >= num_heads * x_stride_h.
 *   weight         [head_dim] bf16 contiguous, required iff do_norm.
 *   positions      [n] i32 or 8-byte i64 view, required iff do_rope; the dtype
 *                  convention is the fused group's (csrc/d41f_abi_w4c_fused.h:344-348).
 *   cos_sin_cache  [seqlen_ro, rope_dim] f32, stride (cos_sin_stride, 1),
 *                  required iff do_rope, cos_sin_stride >= rope_dim. Column j of
 *                  a row is cos, column rope_dim/2 + j is sin, because that is
 *                  how `cat(cos, sin, -1)` lays the row out
 *                  (rotary_embedding.py:35-41), so the split is the entry's job
 *                  and not a caller choice.
 *   out_packed     [n, num_heads, head_dim/2] u8. stride[2] == 1,
 *                  stride[1] >= head_dim/2, stride[0] >= num_heads * stride[1].
 *                  Byte b of a row holds columns 2b (low nibble) and 2b+1 (high).
 *   out_sf         [n, num_heads, head_dim/128] i32. Little-endian: group g
 *                  (columns [32g, 32g+32)) is byte g of word g/4, which is the
 *                  layout `d41f_indexer` decodes (csrc/w6_indexer_ops.cpp:190-192,
 *                  :218-220) and the one the packed-SF consumer DeepGEMM reads.
 *                  stride[2] == 1, stride[1] >= head_dim/128,
 *                  stride[0] >= num_heads * stride[1].
 * Scalars: `head_dim` must be 128 (D41F_INDEXER_HEAD_DIM), `rope_dim` and
 * `rope_offset` must be 64 (trailing window: rope_offset + rope_dim == head_dim),
 * `num_per_channels` must be 32, `num_heads >= 1`, `norm_eps` finite and >= 0.
 *
 * Rejections. Every one happens before the first output write, and every message
 * names the field and the source of the pinned value:
 *   D41F_ERR_INVALID   null args/descriptor; a bool scalar outside {0,1};
 *                      norm_eps < 0 or not finite; positions outside
 *                      [0, seqlen_ro); a non-finite x (see below).
 *   D41F_ERR_SHAPE     wrong rank, wrong extent, wrong fixed stride, an output
 *                      stride that does not cover the rows, out_sf's width
 *                      disagreeing with head_dim/128, cos_sin_cache narrower
 *                      than rope_dim.
 *   D41F_ERR_UNSUPPORTED  head_dim != 128; rope_dim != 64; rope_offset != 64;
 *                      num_per_channels != 32; is_neox != 0 (this model is
 *                      interleaved); conjugate != 0 (the indexer path never
 *                      conjugates); a dtype other than the one named above.
 * The last two are value checks, so they belong to the oracle: a CUDA launcher
 * cannot read a device buffer on the host (csrc/d41f_kvnorm_ops.cpp:15-19), and
 * a device entry's caller owns them -- the same split as `d41f_kv_norm_rope`.
 * A non-finite `x` is rejected by the reference (D41F_ERR_INVALID, naming token,
 * head and column): the ue8m0 rule maps an infinite or NaN amax to
 * `exp = -129`, byte `0xFE` and a bf16 multiplier of bit pattern 0x8000, i.e. a
 * 2^127 scale with a sign-flipped multiplier and all-zero codes. Upstream has no
 * such input (the block maxima come from a bf16 RMSNorm output); rejecting it is
 * cheaper than publishing a scale the indexer would dequantise as 2^127.
 */
#ifndef D41F_ABI_INDEXER_MXFP4_H
#define D41F_ABI_INDEXER_MXFP4_H

#include <stdint.h>

#include "d41f_abi.h"
#include "d41f_abi_indexer.h"

#ifdef __cplusplus
extern "C" {
#endif

/* The indexer geometry this entry serves (csrc/d41f_abi_indexer.h:154-158) and
 * the two scalars the FP4 index cache pins
 * (deepinfer cache_common.py:129-136, cuda/fused_transform.py:62-63). */
#define D41F_INDEXER_MXFP4_HEAD_DIM D41F_INDEXER_HEAD_DIM /* 128 */
#define D41F_INDEXER_MXFP4_GROUP 32
#define D41F_INDEXER_MXFP4_ROPE_DIM 64
#define D41F_INDEXER_MXFP4_ROPE_OFFSET 64
#define D41F_INDEXER_MXFP4_PACKED_DIM (D41F_INDEXER_MXFP4_HEAD_DIM / 2)
#define D41F_INDEXER_MXFP4_SCALE_WORDS (D41F_INDEXER_MXFP4_HEAD_DIM / 128)

/* E2M1's largest finite magnitude and the e2m1 amax margin,
 * `FP4_AMAX_MARGIN = 6 * 2^-126` (deepinfer layers/tilelang_ops/common.py:23).
 * 6 * 2^-126 == 1.5 * 2^-124, written as an exact hex float. */
#define D41F_INDEXER_MXFP4_E2M1_MAX 6.0f
#define D41F_INDEXER_MXFP4_AMAX_MARGIN 0x1.8p-124f

typedef struct d41f_indexer_mxfp4_args {
    const d41f_tensor *x;
    const d41f_tensor *weight;         /* iff do_norm */
    const d41f_tensor *positions;      /* iff do_rope */
    const d41f_tensor *cos_sin_cache;  /* iff do_rope */
    d41f_tensor *out_packed;
    d41f_tensor *out_sf;
    int32_t num_heads;
    int32_t head_dim;
    int32_t rope_dim;
    int32_t rope_offset;
    int32_t do_norm;
    int32_t do_rope;
    int32_t is_neox;
    int32_t conjugate;
    int32_t num_per_channels;
    float norm_eps;
} d41f_indexer_mxfp4_args;

/* Geometry the shared gate resolves; written only on D41F_OK. */
typedef struct d41f_indexer_mxfp4_geometry {
    int64_t n;
    int64_t num_heads;
    int64_t head_dim;
    int64_t groups;
    int64_t scale_words;
    int64_t packed_stride;
    int64_t sf_stride;
} d41f_indexer_mxfp4_geometry;

/* The dispatching entry. csrc/cuda/w6_indexer_mxfp4_cuda.cu defines it in a build
 * that compiles that translation unit (`-DD41F_INDEXER_MXFP4_DEVICE=1`): the
 * fused norm + rope + e2m1 group and the packing as one kernel, with its
 * expressions taken from this header and from the fused_transform reference
 * that defines the norm and the rope. In a build without the device unit the weak definition in
 * csrc/w6_indexer_mxfp4_ops.cpp *is* the host reference, which still validates
 * first and still names every rejection.
 *
 * The device entry keeps the same gate and therefore the same descriptor accept
 * set; the two *value* checks (positions in range, a finite x) remain the
 * oracle's and the caller's, and the reason is the oracle/caller split quoted above: a
 * CUDA launcher cannot read device memory on the host. */
int32_t d41f_indexer_mxfp4_pack(const d41f_indexer_mxfp4_args *args, void *stream);

/* Which body of `d41f_indexer_mxfp4_pack` this build linked: 1 = the compiled
 * device launcher, 0 = the host reference (or the named refusal a device build
 * without the translation unit returns). */
int32_t d41f_indexer_mxfp4_pack_dispatch_kind(void);

/* Host oracle: always compiled, never launches. Shares the gate with the
 * dispatching entry, so their accept sets cannot drift; the only extra work it
 * does is the finiteness pre-pass over `x`, which is a value check and belongs
 * before the first output write. */
int32_t d41f_indexer_mxfp4_pack_ref(const d41f_indexer_mxfp4_args *args, void *stream);

/* Geometry gate: descriptors and fixed scalars only, no device, no tensor data. */
int32_t d41f_int_indexer_mxfp4_validate(const d41f_indexer_mxfp4_args *args,
                                        d41f_indexer_mxfp4_geometry *geometry);

#ifdef __cplusplus
}
#endif

#endif /* D41F_ABI_INDEXER_MXFP4_H */
