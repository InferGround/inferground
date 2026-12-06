/* d41f_abi_prefill_attn.h - the prefill attention operand assembly.
 *
 * Why this entry exists
 * ---------------------
 * The reference builds a prefill layer's attention index in two TileLang steps:
 * expand_swa_index_tl(width) over the window pivots and kv_index_cat_tl(...)
 * over the window and compressed blocks (both already have ABI entries in
 * d41f_abi_w4a_idx.h). The offline export bound only width 64/1024/4096 and
 * (window, top-k, stride) 128/128/128, 512/512/640 and 2048/1024/2176, so the
 * port's production tuple (window 128, top-k 512, stride 640) has no exported
 * kernel. The tilelang generator is not installed on this host, so this entry is
 * the fallback: one kernel writes the complete packed index row.
 *
 * Semantics (the two upstream steps composed)
 * --------------------------------------------
 * `pivots[r] = (offset1, len1, offset2, len2)` expands the first
 * D41F_PREFILL_ATTN_WINDOW columns of row r:
 *   col < len1            -> offset1 + col
 *   col < len1 + len2     -> offset2 - len1 + col
 *   otherwise             -> -1
 * with the comparison taken against the int32-wrapped `len1 + len2` and every
 * add/sub done modulo 2^32, exactly like the TileLang body.
 * `topk[r, j]` fills the next `topk->shape[1]` columns:
 *   value == -1           -> -1
 *   otherwise             -> value + total_k + total_k_swa   (int32 wrap)
 * `-1` is the causal-pad sentinel and stays `-1`; it is not rebased.
 * Any remaining column up to `index->shape[1]` is `-1`. The production tuple is
 * 128 + 512 = 640, so there are none. The row stride is `out_stride`; the row
 * pad `[cols, out_stride)` is left untouched, exactly like kv_index_cat.
 *
 * Descriptor contract
 * -------------------
 *   pivots [rows,4] i32, row-major, stride[1] == 1, stride[0] >= 4.
 *   topk   [rows,topk_cols] i32, row-major, stride[1] == 1,
 *          stride[0] >= topk_cols; topk_cols is 512 in production.
 *   index  [rows,cols] i32, row-major, stride[1] == 1, cols >=
 *          D41F_PREFILL_ATTN_WINDOW + topk_cols; cols is 640 in production.
 *          index->stride[0] must equal `out_stride` and out_stride >= cols.
 * All three descriptors have the same number of rows. Every rejection happens
 * before the first output write.
 *
 * Value checks stay with the caller: a top-k entry is rebased modulo 2^32 by
 * both bodies, because a device kernel cannot read it on the host. The previous
 * host loop rejected a compressed row index >= total_c; that check belongs to a
 * caller that can still see the values.
 *
 * Window pin
 * ----------
 * `D41F_PREFILL_ATTN_WINDOW` is 128, the checkpoint's sliding window and the
 * width the reference expands. `total_k_swa` (the cached SWA prefix) is a caller
 * scalar and may differ from it in a chunked call; the window width does not.
 *
 * Two bodies, one per build (the d41f_top2_row rule)
 * -------------------------------------------------
 * `csrc/prefill_attn_ops.cpp` always defines the host oracle
 * `d41f_prefill_attn_index_ref`. The dispatching entry
 * `d41f_prefill_attn_index` is defined by `csrc/cuda/prefill_attn_cuda.cu` in a
 * build that compiles it (`-DD41F_PREFILL_ATTN_DEVICE=1`, set by build.rs when
 * the translation unit is present) and by `csrc/prefill_attn_ops.cpp` otherwise.
 * A device build without the translation unit refuses by name instead of falling
 * back to the oracle: the oracle would dereference cudaMalloc memory on the CPU,
 * which is a dead process rather than a status code.
 */
#ifndef D41F_ABI_PREFILL_ATTN_H
#define D41F_ABI_PREFILL_ATTN_H

#include <stdint.h>

#include "d41f_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* The reference's sliding window, and the width the fallback expands. */
#define D41F_PREFILL_ATTN_WINDOW 128

/* Geometry the shared gate resolves; written only on D41F_OK. */
typedef struct d41f_prefill_attn_index_geometry {
    int64_t rows;
    int64_t window;     /* always D41F_PREFILL_ATTN_WINDOW */
    int64_t topk_cols;  /* topk->shape[1], 512 in production */
    int64_t cols;       /* index->shape[1], 640 in production */
    int64_t out_stride; /* index->stride[0], the row stride in elements */
} d41f_prefill_attn_index_geometry;

/* The dispatching entry: writes every column of every row of `index` on
 * `stream`. Its operands are device memory in a CUDA build and host memory in
 * the mock build. */
int32_t d41f_prefill_attn_index(const d41f_tensor *pivots, const d41f_tensor *topk,
                                d41f_tensor *index, int32_t out_stride, int32_t total_k_swa,
                                int32_t total_k, void *stream);

/* The host oracle: always compiled, never launches. Same descriptors and the
 * same arithmetic, written by the CPU, so a parity harness can compare the two
 * bodies element by element and the mock build can run the entry. */
int32_t d41f_prefill_attn_index_ref(const d41f_tensor *pivots, const d41f_tensor *topk,
                                    d41f_tensor *index, int32_t out_stride, int32_t total_k_swa,
                                    int32_t total_k, void *stream);

/* 1 when the compiled device body is linked, 0 for the host build (or the named
 * refusal a device build without the translation unit returns). */
int32_t d41f_prefill_attn_index_dispatch_kind(void);

/* The descriptor gate both bodies run first: ranks, dtypes, extents, strides and
 * the row-count agreement. Reads no tensor data and writes nothing on failure. */
int32_t d41f_int_prefill_attn_index_validate(const d41f_tensor *pivots,
                                             const d41f_tensor *topk,
                                             const d41f_tensor *index, int32_t out_stride,
                                             int32_t total_k_swa, int32_t total_k,
                                             d41f_prefill_attn_index_geometry *geometry);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* D41F_ABI_PREFILL_ATTN_H */
