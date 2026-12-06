/* d41f_abi_vision_attn.h - the vision tower's varlen non-causal attention.
 *
 * Why this entry exists
 * ---------------------
 * The vision tower's attention is one upstream call (`vit.py:107-122`):
 *
 *   out = flash_attn_varlen_func(q, k, v, cu_seqlens_q=cu_seqlens,
 *                                cu_seqlens_k=cu_seqlens, max_seqlen_q=max_seqlen,
 *                                max_seqlen_k=max_seqlen, dropout_p=0.0,
 *                                softmax_scale=None, causal=False, ...)
 *
 * with q, k, v each `[total_patches, 16, 64]` bf16. Nothing in this ABI covers
 * that shape, and the two MLA entries cannot: `d41f_mla_decode` is
 * `q[b, s_q, h_q, d_qk]` against a paged bf16/fp8 kv cache with a top-k index
 * list and an optional attention sink, and `d41f_mla_prefill_fused` is
 * d_qk = d_v = 512 with 1 or 128 kv heads (`vendor/FlashMLA/.../kernel.cuh`).
 * The tower is 16 heads x 64 dims, has no cache, no sink, no top-k, no
 * compression, so it is
 * neither entry's shape. Hence a separate entry.
 *
 * Where the kernel comes from, stated plainly
 * -------------------------------------------
 * Upstream calls flash-attn-4 `4.0.0b34` (`requirements-nvidia.txt:5`,
 * `vit.py:13`). That package is not vendored in this tree and pulling it in is a
 * new multi-hundred-megabyte dependency plus a CuTe build for one shape, so this
 * entry is a **from-source implementation of a standard, fully specified
 * operation**, not a re-export:
 *
 *   - the shape is tiny and fixed: 16 heads, 64 dims, sequences of a few
 *     thousand patches, no GQA (num_heads_q == num_heads_kv == 16), d_v == d_qk;
 *   - the semantics are pinned by `vit.py:107-122` and are
 *     the textbook ones: per-sequence varlen segmentation from `cu_seqlens`,
 *     non-causal, dense softmax over the whole sequence, `1/sqrt(64)` scale, no
 *     split-KV, no window, no dropout, no bias, no softcap, no alibi, no sink;
 *   - **there is no upstream dump for this step**, so this entry cannot be
 *     dump-verified. Its device path is verified against `d41f_vision_attn_varlen_ref`
 *     (written from the same source: fp64, same segmentation, same scale, same
 *     non-causal mask range) with a tolerance derived from the fp32-vs-fp64
 *     accumulation gap (`parity_tolerance`, src/w5v_attn.rs):
 *     **reference-verified, not dump-verified.**
 *
 * The pinned scalars, each read from the source rather than assumed
 * ----------------------------------------------------------------
 * The upstream call passes `softmax_scale=None`, which flash-attn resolves to
 * `head_dim ** -0.5` (its own default when the argument is None). For
 * head_dim = 64 that is 64^-0.5 = 0.125, which is exactly representable in fp32
 * and in bf16, so the pin is an equality test, not a comparison with a slack.
 * The upstream call fixes the same three facts: `softmax_scale=64^-0.5`,
 * `num_splits=1`, `cu_seqlens`-based varlen, non-causal, and
 * `window_size_left/right = -1`.
 *
 * All four are **arguments of the upstream call**, so they stay arguments here
 * and the entry refuses the values the tower does not pass:
 *
 *   | field          | tower value            | why it is pinned                                    |
 *   | -------------- | ---------------------- | --------------------------------------------------- |
 *   | num_heads      | 16                     | `vit.py:96` qkv width 3072 = 3 * 16 * 64             |
 *   | head_dim       | 64                     | same; also the rope table width (`vit.py:203`)       |
 *   | causal         | 0                      | `vit.py:116` `causal=False`                          |
 *   | window_left    | -1                     | no sliding window                                    |
 *   | window_right   | -1                     | same                                                 |
 *   | num_splits     | 1                      | upstream value; a split-KV changes the reduction order    |
 *   | softmax_scale  | 0.125f (64^-0.5)       | `vit.py:115` `softmax_scale=None` -> head_dim**-0.5  |
 *
 * `causal` and `softmax_scale` are the two knobs the negatives turn, and the
 * negatives have to run against the *same* arithmetic, so the oracle
 * (`d41f_vision_attn_varlen_ref`) accepts any `causal` in {0, 1} and any finite
 * positive scale. The production entry (`d41f_vision_attn_varlen`) pins both:
 * `causal != 0` or `softmax_scale != 0.125f` is UNSUPPORTED, naming the field
 * and the tower value. `window_*` and `num_splits` are pinned in **both**, since
 * no negative needs them and a caller that sets them is simply wrong.
 *
 * `max_seqlen_q` / `max_seqlen_k` are not carried. They are a second copy of a
 * fact `cu_seqlens` already holds, they only size the launch, and a mismatch
 * cannot change a rounded result - so carrying them would add a value-only check
 * that can never catch a real error.
 *
 * Tensor contract (total = number of packed patches, batch = number of images;
 * `cu_seqlens` is the upstream `cu_seqlens_vit`, csrc/d41f_abi_w4c_vision.h):
 *   | field       | shape               | dtype | constraints                              |
 *   | ----------- | ------------------- | ----- | ---------------------------------------- |
 *   | q, k, v     | [total, 16, 64]     | bf16  | stride[2] == 1, stride[1] == 64,         |
 *   |             |                     |       | stride[0] >= 1024                        |
 *   | cu_seqlens  | [batch + 1]         | i32   | contiguous; 0 == cu[0] <= ... <= cu[batch] == total |
 *   | out         | [total, 16, 64]     | bf16  | same stride rules as q                   |
 *
 * q, k and v are separate tensors because upstream slices them out of one qkv
 * projection (`vit.py:101-104` produces three non-overlapping views); a caller
 * that keeps them in one allocation passes three descriptors into it, which the
 * stride rules above allow. The three `stride[0]` values are independent, so a
 * padded row stride survives the round trip; `stride[1] == 64` is required
 * because the kernel indexes `row * stride[0] + head * 64`, i.e. a head slice is
 * dense inside its row.
 *
 * Value checks and the host/device split
 * --------------------------------------
 * `cu_seqlens` is *data*, so the device path must not touch it on the host (the
 * rule: a launch that reads device buffers from the host is a
 * host-side SIGSEGV - csrc/cuda/w4c_fused2_cuda.cu:64-67, seen on
 * the device). Consequently:
 *   - `d41f_int_vision_attn_validate` is descriptor-only and is shared by both
 *     paths, so the entry and the oracle can never disagree about what is
 *     accepted;
 *   - the oracle runs `d41f_int_vision_attn_check_packing` (0 == cu[0],
 *     monotone, cu[batch] == total) before its first write;
 *   - the device launcher sizes its grid from `total` alone (one query tile per
 *     `D41F_VISION_ATTN_QUERIES_PER_BLOCK` rows, in `blockIdx.z`) and lets the
 *     blocks whose tile is past a sequence's end return immediately, so it never
 *     needs the per-sequence lengths. The kernel reads `cu_seqlens` on the
 *     device, where reading it is ordinary work.
 *
 * No exceptions cross the boundary, no host tensor data is read in a device
 * build, and every rejection happens before the first write.
 */
#ifndef D41F_ABI_VISION_ATTN_H
#define D41F_ABI_VISION_ATTN_H

#include "d41f_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* `vit.py:96` builds qkv as 3 * 1024 wide and `vit.py:101-104` reshapes to
 * [n, 16, 64]: 16 * 64 = 1024 = EMBED_DIM. */
#define D41F_VISION_ATTN_NUM_HEADS 16
#define D41F_VISION_ATTN_HEAD_DIM 64
/* 64^-0.5 == 0.125 exactly (and 0.125 is exactly representable in bf16 and f32),
 * which is what flash-attn's `softmax_scale=None` resolves to for head_dim 64. */
#define D41F_VISION_ATTN_SCALE 0.125f
/* Upstream passes num_splits=1, so there is no split-KV
 * partial-softmax recombination (which would also change the reduction order). */
#define D41F_VISION_ATTN_NUM_SPLITS 1
/* A negative window means "no sliding window" in the flash-attn API. */
#define D41F_VISION_ATTN_WINDOW_NONE (-1)
/* Query rows per device block. A block never spans two sequences, so this value
 * is a launch-shape constant and not part of the arithmetic contract; it is in
 * the header only so the parity test can predict the grid it exercises. */
#define D41F_VISION_ATTN_QUERIES_PER_BLOCK 64
/* Longest sequence the packing gate accepts. The tower's longest side is ~4096
 * patches (MAX_GRID_SIZE at vit.py:34), so 65536 is a sanity bound that a real
 * packing never approaches; the fp32 accumulation bound (`parity_tolerance`) is
 * derived for any N and does not depend on this value. */
#define D41F_VISION_ATTN_MAX_SEQ 65536

typedef struct d41f_vision_attn_varlen_args {
    const d41f_tensor *q;    /* [total, 16, 64] bf16, one row per patch */
    const d41f_tensor *k;    /* [total, 16, 64] bf16 */
    const d41f_tensor *v;    /* [total, 16, 64] bf16 */
    const d41f_tensor *cu_seqlens; /* [batch + 1] i32, 0 == cu[0] <= ... == total */
    d41f_tensor *out;        /* [total, 16, 64] bf16 */
    int32_t num_heads;       /* must be 16 */
    int32_t head_dim;        /* must be 64 */
    int32_t batch;           /* number of sequences == cu_seqlens length - 1 */
    int32_t causal;          /* production entry: must be 0. Oracle: 0 or 1 */
    int32_t window_left;     /* must be -1 (no window) */
    int32_t window_right;    /* must be -1 (no window) */
    int32_t num_splits;      /* must be 1 */
    float softmax_scale;     /* production entry: must be 0.125f. Oracle: finite, > 0 */
} d41f_vision_attn_varlen_args;

/* The resolved call. Produced by the shared gate and consumed by both the host
 * oracle and the CUDA launcher, so the gate exists exactly once. */
typedef struct d41f_vision_attn_plan {
    int64_t batch;
    int64_t total;
    int64_t q_row_stride;
    int64_t k_row_stride;
    int64_t v_row_stride;
    int64_t out_row_stride;
    int32_t causal;
    float softmax_scale;
} d41f_vision_attn_plan;

/* Shared parameter gate (host only, no tensor data). Returns D41F_OK and fills
 * `plan`, or an error code with the reason in the shim slot.
 *
 * `oracle_knobs` = 0 for the production entry: `causal` must be 0 and
 * `softmax_scale` must be 64^-0.5 exactly. = 1 for the host oracle: `causal` may
 * be 0 or 1 and `softmax_scale` may be any finite positive float, which is how
 * the causal and scale negatives are expressed against the same arithmetic. The
 * two knobs are the only difference between the modes. */
int32_t d41f_int_vision_attn_validate(const d41f_vision_attn_varlen_args *args,
                                      int32_t oracle_knobs, d41f_vision_attn_plan *plan);

/* Value-only companion: reads `cu_seqlens` (tensor data), so the device path must
 * not call it. The oracle calls it after the descriptor gate and before the
 * first write. Rejects 0 != cu[0], a decreasing prefix sum, cu[batch] != total,
 * and a sequence longer than D41F_VISION_ATTN_MAX_SEQ (a bound the fp32 kernel's
 * reduction comment depends on). */
int32_t d41f_int_vision_attn_check_packing(const d41f_vision_attn_varlen_args *args,
                                           const d41f_vision_attn_plan *plan);

/* Varlen non-causal attention, packed sequences. Returns D41F_OK or one of the
 * D41F_ERR_* codes; the message names the offending field and value. In a build
 * without DS41F_WITH_CUDA_OPS=1 this is the host reference (same body as
 * `_ref`), never a half device path. */
int32_t d41f_vision_attn_varlen(const d41f_vision_attn_varlen_args *args, void *stream);

/* Host oracle, always compiled: fp64 accumulation, RNE to bf16 at the output
 * only. What it reproduces of the fused upstream kernel and what it does not is
 * documented at the top of csrc/vision_attn_ops.cpp. */
int32_t d41f_vision_attn_varlen_ref(const d41f_vision_attn_varlen_args *args, void *stream);

/* 1 when csrc/cuda/w5v_attn_cuda.cu replaced the weak host fallback, else 0. */
int32_t d41f_vision_attn_varlen_device_active(void);

#ifdef __cplusplus
}
#endif

#endif /* D41F_ABI_VISION_ATTN_H */
