/* d41f_abi_bf16cast.h - the device bf16 -> f32 widening.
 *
 * Why this entry exists
 * ---------------------
 * The compressor's two projections (wgate, wkv) write bf16 rows and the
 * compressor entry that consumes them takes f32 (`compress_and_update_state`'s
 * `score`/`latent`). The port read each row back, widened it on the host and
 * uploaded the f32 copy: two device-to-host reads and two uploads per call, and
 * in the decode step a read-back that a captured graph cannot hold (the host
 * cannot observe the bytes until the graph has run). This entry widens where the
 * bytes are.
 *
 * Semantics (bit-preserving against the host body)
 * ------------------------------------------------
 * bf16 is the top half of an f32: the widening is `bits << 16`, exactly, for
 * every value including NaN, the infinities and the bf16 subnormals. The host
 * oracle writes the same 32-bit words, so `out` is byte-identical either way.
 *
 * Descriptor contract
 * -------------------
 *   * `in`: bf16, contiguous, one to four dimensions; `n` is its element count.
 *   * `out`: f32, contiguous, the same `n` elements (any rank with that count).
 *   * `in` and `out` must not alias.
 *
 * Rejections, all before the first output byte: D41F_ERR_INVALID for a null
 * descriptor or data pointer, or an unknown dtype; D41F_ERR_UNSUPPORTED when
 * `in` is not bf16 or `out` is not f32; D41F_ERR_SHAPE for a non-contiguous
 * tensor, an element-count mismatch or an aliased pair.
 *
 * Two bodies, one per build (the d41f_top2_row rule)
 * -------------------------------------------------
 * `csrc/bf16_to_f32_ops.cpp` always defines the oracle `d41f_bf16_to_f32_ref`.
 * The dispatching entry is defined by `csrc/cuda/bf16_to_f32_cuda.cu` in a build
 * that compiles it (`-DD41F_BF16CAST_DEVICE=1`, set by build.rs when the
 * translation unit is present) and by `csrc/bf16_to_f32_ops.cpp` otherwise.
 */
#ifndef D41F_ABI_BF16CAST_H
#define D41F_ABI_BF16CAST_H

#include "d41f_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Widens `in` (bf16) into `out` (f32) on `stream`. */
int32_t d41f_bf16_to_f32(const d41f_tensor *in, d41f_tensor *out, void *stream);

/* The host oracle: the same bytes, written by the CPU. */
int32_t d41f_bf16_to_f32_ref(const d41f_tensor *in, d41f_tensor *out);

/* 1 when the compiled device body is linked, 0 for the host oracle build. */
int32_t d41f_bf16_to_f32_dispatch_kind(void);

/* The shared gate both bodies run first; `n` receives the element count. */
int32_t d41f_int_bf16_to_f32_validate(const d41f_tensor *in, const d41f_tensor *out, int64_t *n);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* D41F_ABI_BF16CAST_H */
