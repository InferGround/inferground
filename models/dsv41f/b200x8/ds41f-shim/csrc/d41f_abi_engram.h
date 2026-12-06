/* d41f_abi_engram.h - the Engram gate, step S-E3 of the Engram hook.
 *
 * Upstream, and why this entry exists
 * -----------------------------------
 * A layer mounts Engram when its id is in `engram_layer_ids`
 * (deepinfer/model_executor/models/decoder_layer.py:80-83, mounted through
 * `hc_post_intervention` at :111-118). The hook itself is three steps:
 *
 *   S-E1  hash the n-gram ids and fetch the sharded table rows
 *         (`engram.py:211-219`; the fetch is DeepEP
 *         `vendor/DeepEP/csrc/buffers/engram.hpp:157-249`);
 *   S-E2  one fused KV projection `sum(n_embed_per_ngram) -> hidden*(hc_mult+1)`
 *         (`engram.py:124-131`, called at `:151`);
 *   S-E3  THIS ENTRY: gate the projected kv back into the residual stream
 *         (`engram.py:152-161`).
 *
 * The arithmetic is not guessed: the `tile-kernels==2.1.0` wheel is on the build
 * host and carries both a pure-PyTorch reference and the compiled kernel.
 *
 *   tile_kernels/torch/engram.py:160-217            `engram_gate_ref`
 *   tile_kernels/engram/engram_gate_fwd_cuda.py:13-193  `engram_gate_fwd`
 *   tile_kernels/engram/engram_fused_weight_kernel.py:7-27 `fused_weight`
 *
 * The reference (`torch/engram.py:196-213`) computes, with x = hidden,
 * k = kv[:, :hc], v = kv[:, hc], and scalar = hidden_size ** -0.5:
 *
 *   rstd_x = rsqrt(mean(x^2, -1) + eps)                      (:200)
 *   rstd_k = rsqrt(mean(k^2, -1) + eps)                      (:201)
 *   raw    = sum_d (x_d * wh_d) * (k_d * we_d)               (:205)
 *   dot    = raw * rstd_x * rstd_k * scalar                  (:206)
 *   signed = sqrt(max(|dot|, clamp_value)) * sign(dot)       (:207)
 *   out    = bf16(x + sigmoid(signed) * v)                   (:208-211)
 *
 * `fused_weight` (`engram_fused_weight_kernel.py:7-27`) precomputes
 * `weight_fused = float(wh) * float(we)` once, and the device kernel consumes
 * only that product (`engram_gate_fwd_cuda.py:139-141`, `x*w*k`). The ABI takes
 * the already-fused f32 weight, exactly like `engram.py:134-137` does once per
 * layer, so the fusion is not repeated per call.
 *
 * Device reduction order (load-bearing, and different from the ds4 lineage):
 * one warp (32 threads) per (token, head); lane L accumulates `vec_size = 8`
 * contiguous elements per chunk, chunks of `32*8 = 256` (`:55-56`, `:123-131`),
 * then `T.warp_reduce_sum` folds the 32 lanes (`:149-151`) as a shuffle-down
 * tree. A twin that walks lane-stride-32 instead is computing a different
 * float sum, which is why this file declares the order.
 *
 * There is NO clamp/eps repair here: `eps` and `clamp_value` are the caller's
 * (DeepInfer passes `rms_norm_eps` and the module literal `1e-6`,
 * `engram_parameters.py:70-71`), and an image-token row is copied through
 * unchanged (`torch/engram.py:212-213`; the device kernel skips its store when
 * it writes in place, `engram_gate_fwd_cuda.py:94-100`).
 *
 * Shapes (all row-major, last axis dense):
 *   hidden       [tokens, hc, hidden]      bf16, in/out
 *   kv           [tokens, hc + 1, hidden]  bf16 (first hc = keys, last = value)
 *   weight_fused [hc, hidden]              f32
 *   image_mask   [tokens]                  u8, 0/1; NULL when absent
 *   out          [tokens, hc, hidden]      bf16; NULL means in-place on hidden
 *
 * The compiled V4.1 kernel exists for `hc = 4`, `hidden = 5120` only
 * (`engram_gate_fwd_cuda.py:29-47` chooses `blk_d = 1024`), so a device build
 * rejects other extents as D41F_ERR_UNSUPPORTED; the host oracle accepts any
 * `hidden % 32 == 0` so a small hand-computed case can be graded.
 */
#ifndef D41F_ABI_ENGRAM_H
#define D41F_ABI_ENGRAM_H

#include <stdint.h>

#include "d41f_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Baked extents of the compiled kernel (engram_gate_fwd_cuda.py:29-47). */
#define D41F_ENGRAM_HC_MULT 4
#define D41F_ENGRAM_HIDDEN 5120
/* Fetched entries per token: (max_ngram_size - 1) * n_heads = 3 * 8. */
#define D41F_ENGRAM_ENTRIES_PER_TOKEN 24
/* One table row width. */
#define D41F_ENGRAM_TABLE_ROW_DIM 256

typedef struct d41f_engram_gate_args {
    const d41f_tensor *hidden;       /* [tokens, hc, hidden] bf16, in/out */
    const d41f_tensor *kv;           /* [tokens, hc+1, hidden] bf16 */
    const d41f_tensor *weight_fused; /* [hc, hidden] f32 = float(wh)*float(we) */
    const d41f_tensor *image_mask;   /* optional [tokens] u8, NULL = absent */
    d41f_tensor *out;                /* NULL = in-place on hidden */
    int32_t hc_mult;                 /* must equal hidden.shape[1] */
    int32_t hidden_size;             /* must equal hidden.shape[2] */
    float eps;                       /* inside the rsqrt; 1e-20 upstream */
    float clamp_value;               /* floor of |dot| before sqrt; 1e-6 */
} d41f_engram_gate_args;

/* S-E3. Returns D41F_OK, or D41F_ERR_INVALID / D41F_ERR_SHAPE /
 * D41F_ERR_UNSUPPORTED / D41F_ERR_BACKEND with a message naming the field and
 * the offending value.
 *
 * Which body this is depends on the build, and there is exactly one per build
 * (build.rs selects it; the linker never chooses between two definitions):
 *
 *   - csrc/cuda/w6_engram_cuda.cu compiled: the two-variant kernel launcher.
 *     It refuses a shape the export was not lowered for (hc_mult 4,
 *     hidden_size 5120), a non-NULL `out` (the exports are inplace=True), and a
 *     device whose SM count differs from the 148 the persistent grid was baked
 *     for. It clears the sticky CUDA error, launches, and attributes
 *     cudaGetLastError to this entry, variant and geometry.
 *   - a device build (DS41F_WITH_CUDA_OPS or DS41F_WITH_VENDOR) WITHOUT that
 *     translation unit: D41F_ERR_BACKEND naming the missing kernel. There is no
 *     host fallback: the oracle reads its operands on the CPU, so handing it
 *     device buffers is a SIGSEGV, not a wrong number.
 *   - otherwise (the host build): the oracle. */
int32_t d41f_engram_gate(const d41f_engram_gate_args *args, void *stream);

/* Which body the link selected: 0 = the host oracle (or the device-build
 * refusal), 1 = the compiled kernel launcher. A CUDA-ops build must answer 1;
 * its test suite asserts it, so a build that silently lost the device TU fails
 * where it can be read instead of on the device. */
int32_t d41f_engram_gate_dispatch_kind(void);

/* Host oracle: the same arithmetic in the same reduction order, no device.
 * Always compiled. */
int32_t d41f_engram_gate_ref(const d41f_engram_gate_args *args, void *stream);

/* The shared descriptor gate, consumed by both the host oracle and the CUDA
 * launcher so the checks exist exactly once. Returns D41F_OK and the token count,
 * or the same named error the entry would return. */
int32_t d41f_int_engram_gate_validate(const d41f_engram_gate_args *args, int64_t *tokens);

#ifdef __cplusplus
}
#endif

#endif /* D41F_ABI_ENGRAM_H */
