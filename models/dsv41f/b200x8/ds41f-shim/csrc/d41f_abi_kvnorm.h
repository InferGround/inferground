/* d41f_abi_kvnorm.h - kv-side RMSNorm + RoPE for the prefill window.
 *
 * Why this entry exists
 * ---------------------
 * `d41f_mla_prefill_fused` fuses the **query** side only: its `kv`
 * argument is bf16 [s_kv, 1, d_qk] that must already be normalised and roped
 * (`vendor/FlashMLA/csrc/api/fused_norm_rope_attn_rope_cast_fwd.cpp:88-121`,
 * `kernel.cuh:27-33`). Nothing in this ABI produced that tensor, so the fused
 * attention could only be called with raw projections and its numbers were
 * wrong rather than merely untapped.
 *
 * Source of the arithmetic (all facts read from DeepInfer @774ce24):
 *
 *   1. The kv projection module holds `DropoutAddRMSNorm(kv_lora_rank +
 *      rope_head_dim)` with `use_weight = cfg.use_kv_norm_weight`
 *      (`deepinfer/model_executor/models/v4_modules/mla_attn.py:232-247`), i.e.
 *      the norm covers the **whole** 512-wide row including the 64 rope dims,
 *      with a learned bf16 weight of 512 entries.
 *   2. The runtime conversion keeps that weight and epsilon unchanged
 *      (`v4_modules/utils.py:convert_rmsnorm` -> `layers/layernorm.py:33-51`);
 *      the norm's `out_scale` is asserted to be 1 (`v4_modules/attn.py:80`), so
 *      it is **not** an ABI parameter.
 *   3. Prefill builds the kv tensor with exactly one call:
 *      `fused_norm_rope_hadamard_cast_store_kvcache(kv_swa, norm_args=NormArgs(
 *      self.kv_swa_norm.weight, self.kv_swa_norm.variance_epsilon),
 *      rope_args=RopeArgs(positions, cos_sin_cache, qk_rope_head_dim,
 *      is_neox_style, offset=qk_head_dim - qk_rope_head_dim), cast_args=
 *      CastArgs("e4m3", 32, round_sf=True, sf_format="ue8m0", cast_back=True),
 *      out_args=<bf16 tensor>)` (`v4_modules/attn.py:404-437`). That is the same
 *      entry already ported as `d41f_fused_transform`
 *      (`csrc/d41f_abi_w4c_fused.h`, reference in `csrc/w4c_fused2_ops.cpp`).
 *   4. RoPE offset and layout therefore come from the source, not from symmetry
 *      with q: `rope_dim = qk_rope_head_dim = 64`,
 *      `rope_offset = head_dim - rope_dim = 448`, and `is_neox_style = not
 *      rope_interleaved` (`v4_modules/utils.py:convert_rope`). The V4.1 config
 *      sets `rope_interleaved = True`, which is also the only layout the fused
 *      attention accepts (`is_rope_neox_style == False`,
 *      `fused_norm_rope_attn_rope_cast_fwd.cpp:108`) and the pairing its reader
 *      uses (`kernel.cuh:27-33`, `:561-562`, `:604-613`): the 64 rotated dims
 *      are the suffix [448, 512) and the pairs are (2j, 2j+1) inside it.
 *   5. The cos/sin cache is the **same tensor the query side reads**:
 *      `[max_position, rope_dim]` f32 with `cos` in the first half and `sin` in
 *      the second half (`layers/rotary_embedding.py:35-38`, `:60-72`; the split
 *      is spelled out at `layers/tilelang_ops/fused_transform.py:240-243`).
 *      One cache, two consumers, one layout.
 *   6. `cast_back`: on prompt the upstream call passes `cast_back=True`, so the
 *      bf16 the attention reads is the **e4m3 round trip** of the normed+roped
 *      row, per 32 channels with a ue8m0 scale (upstream keeps prompt and
 *      decode KV numerically identical: decode reads the quantised cache).
 *      That is why this ABI carries `cast_back` and `num_per_channels` instead
 *      of pretending the plain bf16 row is the upstream value:
 *      `cast_back = 1` is the upstream prefill path, `cast_back = 0` is the
 *      unquantised variant (useful when the caller compares attention numerics
 *      against an unfused oracle, and the only one that has an exact
 *      hand-computable reference).
 *
 *   7. The **cache store** is the same upstream call's other output mode. On
 *      decode the caller passes `out_args=KVCacheOutArgs(swa_cache,
 *      slot_mapping_store_swa)` and no bf16 tensor
 *      (`v4_modules/attn.py:422-448`); the kernel writes the quantised row and
 *      its scales into the token's 528-byte cache record instead of returning
 *      `[512 e4m3 | 16 ue8m0]` as bf16. This header exposes that mode through
 *      the optional `cache_quant` / `cache_sf` / `slot_mapping` /
 *      `cache_block_size` / `cache_num_blocks` fields. The prefill path leaves
 *      them null; the port's decode step sets them, which is why the same
 *      narrow facade serves both.
 *
 * Reuse rule (the reason this file has no new arithmetic)
 * -------------------------------------------------------
 * The pipeline above is *already* ported: `d41f_fused_transform` is the
 * port of `fused_transform.py` and its host oracle
 * (`csrc/w4c_fused2_ops.cpp:d41f_fused_transform_ref`) reproduces the norm
 * (16-element lane partials, warp xor tree, `1/sqrt(ms+eps)`), the interleaved
 * and neox rope (`fma` semantics, separately rounded product, bf16 rounding)
 * and the e4m3/ue8m0 cast_back round trip element for element. This entry is a
 * **narrowing facade** over it: it fixes the eight upstream scalars that the
 * kv path pins (head_dim 512, num_heads 1, do_norm, rotary_dim 64, offset 448,
 * interleaved, no hadamard, no conjugate) and validates them, then hands the
 * same descriptors to that entry. So `d41f_kv_norm_rope_ref` contains no
 * arithmetic of its own, and the device path adds the compiled shapes the
 * fused_transform variant set lacks: the no-cache 512-wide tuple
 * (csrc/cuda/w5_kvnorm_cuda.cu) and, since the decode step, the same tuple with
 * the token-interleaved store at the caller's own ring length.
 *
 * Rejected shapes (all decided before the first write):
 *   - `is_neox != 0` -> UNSUPPORTED, naming the interleaved contract above;
 *   - `rope_dim != 64` or `rope_offset != head_dim - rope_dim` -> UNSUPPORTED;
 *   - `head_dim != 512` -> UNSUPPORTED (the fused prefill reader is 512-wide);
 *   - `cast_back` not in {0, 1} -> INVALID; `num_per_channels` other than 32
 *     with `cast_back == 1` (or non-zero without it) -> UNSUPPORTED. 32 is the
 *     upstream SWA value (`model_metadata_utils.py:37-39`, `is_swa=True`);
 *   - `norm_eps` NaN or negative -> INVALID;
 *   - descriptor violations -> SHAPE (rank, dtype, extent, stride, alignment);
 *   - a `positions` value outside `[0, n_pos)` -> INVALID, **oracle only**.
 *
 * The position-values rule is the one check that cannot live in the shared gate:
 * the device entry must never dereference tensor data, because a CUDA launch
 * reads device buffers from the host (the rule in
 * csrc/cuda/w4c_fused2_cuda.cu:64-67, and the host-side SIGSEGV seen
 * on the device). `d41f_kv_norm_rope` is descriptor-only; the oracle runs
 * the value check before its first write. A device caller owns that range.
 *
 * Tensor contract (n = number of kv tokens, d = head_dim = 512):
 *   | field           | shape             | dtype | constraints                  |
 *   | kv              | [n, 1, d]         | bf16  | stride[2]==1, stride[1]>=d   |
 *   |                 |                   |       | and %16==0, stride[0]%16==0  |
 *   |                 |                   |       | and >= stride[1], base %16   |
 *   | weight          | [d]               | bf16  | contiguous                   |
 *   | positions       | [n]               | i32   | contiguous, in [0, n_pos)    |
 *   | cos_sin_cache   | [n_pos, rope_dim] | f32   | stride[1]==1                 |
 *   | out             | [n, 1, d]         | bf16  | **dense** (strides d, d, 1), |
 *   |                 |                   |       | base %16                     |
 *
 * `out` is dense because `d41f_fused_transform` requires its bf16 output dense
 * (`require_dense_3d`); the fused attention itself tolerates a padded row
 * stride, so this entry is deliberately stricter than its consumer. Relaxing it
 * means widening the fused_transform output check, not just this header.
 * The fused attention's own prefill tensor-map gate wants
 * `out->stride[0] * 2 % 16 == 0` (`kernel.cuh:1657-1661`), which a dense row of
 * 512 bf16 satisfies.
 */
#ifndef D41F_ABI_KVNORM_H
#define D41F_ABI_KVNORM_H

#include "d41f_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* The fused prefill reader is d_qk = d_v = 512 and rotates the last 64 dims. */
#define D41F_KV_NORM_ROPE_HEAD_DIM 512
#define D41F_KV_NORM_ROPE_ROPE_DIM 64
/* rows = head_dim - rope_dim, the upstream `offset=self.qk_head_dim - ...`. */
#define D41F_KV_NORM_ROPE_OFFSET 448
/* The upstream SWA scale-factor granularity (`num_per_channels`). */
#define D41F_KV_NORM_ROPE_CAST_GROUP 32

typedef struct d41f_kv_norm_rope_args {
    const d41f_tensor *kv;            /* raw kv projection, [n, 1, 512] bf16 */
    const d41f_tensor *weight;        /* RMSNorm weight, [512] bf16 */
    const d41f_tensor *positions;     /* rope positions, [n] i32 */
    const d41f_tensor *cos_sin_cache; /* [n_pos, 64] f32, cos then sin halves */
    d41f_tensor *out;                 /* [n, 1, 512] bf16, dense */
    int32_t head_dim;                 /* must be 512 */
    int32_t rope_dim;                 /* must be 64 */
    int32_t rope_offset;              /* must be head_dim - rope_dim (448) */
    int32_t is_neox;                  /* must be 0: the reader is interleaved */
    int32_t cast_back;                /* 0 = plain bf16, 1 = e4m3 round trip */
    int32_t num_per_channels;         /* 32 when cast_back, else 0 */
    float norm_eps;                   /* inside the rsqrt, as upstream */
    /* ---- optional decode store; all five fields are null/0 together ---- */
    int32_t cache_num_blocks;         /* state slots: cache_quant.shape[0] */
    int32_t cache_block_size;         /* ring rows per slot: cache_quant.shape[1] */
    d41f_tensor *cache_quant;         /* [slots, ring, 512] fp8_e4m3, token stride 528 */
    d41f_tensor *cache_sf;            /* [slots, ring, 16] u8: token stride 16 (dense) or
                                       * 528 (the record's own bytes, base = cache_quant + 512) */
    const d41f_tensor *slot_mapping;  /* [n] i32: state*ring + pos%ring, or -1 */
    /* ---- optional row offset into `out` ---- */
    /* Where the n rows land inside `out`: the kernel stores row `i` at
     * `out + (out_row_offset + i) * head_dim`. Null keeps the original contract
     * (`out` receives the rows from row 0), so every existing caller is unchanged.
     * A run that feeds several sources into one `out` block binds this scalar per
     * source instead of handing the kernel a different `out` view per source: a
     * view pointer is part of what a captured graph fixes, a scalar's contents are
     * not. */
    const d41f_tensor *out_row_offset; /* [1] i32 device scalar, or null: rows start at 0 */
} d41f_kv_norm_rope_args;

/* Decode-store tensor contract (the token-interleaved cache of
 * csrc/d41f_abi_w4c_fused.h, and of DeepInfer's `swa_cache`):
 *
 *   A token record is [512 e4m3 value bytes | 16 ue8m0 scale bytes] = 528 B
 *   (`cache_common.py:104-116`). `cache_quant` and `cache_sf` are two element
 *   views of that one record, and both carry the same block (slot) stride in
 *   BYTES, because the sf element is one byte. The block stride must be a
 *   multiple of 32 and the value token stride a multiple of 16; DeepInfer aligns
 *   a state slot to lcm(32, 528) = 1056 (`cache_engine.py:305-307`).
 *
 *   `cache_sf` has two accepted token strides, both addressing the record's own
 *   sixteen scale bytes:
 *     - 16:  a stand-alone dense scale plane, [slots, ring, 16] contiguous per
 *            token. Kept for callers that stage the scale row separately;
 *     - 528: the record-internal view, base = cache_quant's base + 512, token
 *            stride = the whole record. This is the shape a **captured** decode
 *            step needs: the destination is `record + 512` where the record is
 *            addressed by the slot the kernel reads, so no host-computed
 *            destination offset enters a graph node.
 *   A descriptor that is neither (token stride other than 16 or 528, or a 528
 *   view whose base is not cache_quant's base + 512) is rejected as SHAPE.
 *
 *   `slot_mapping` is the scheduler's `state_id*ring + pos%ring`
 *   (`prepare_tensor_input_v4.cpp:98-107`); a negative slot or one outside
 *   [0, num_blocks*block_size) stores nothing. The store requires
 *   cast_back != 0 (it stores the cast's bytes) and num_per_channels == 32.
 */

/* Normalise and rope one prefill window of kv. Returns D41F_OK or one of the
 * D41F_ERR_* codes; the message names the offending field and value. */
int32_t d41f_kv_norm_rope(const d41f_kv_norm_rope_args *args, void *stream);

/* Explicit arithmetic mode: 0 preserves the original entry; 1 follows the
 * fixed native DeepInfer T.rsqrt expression. Other values refuse before any
 * launch or write. CPU-only builds refuse mode1 rather than reuse the old
 * 1/sqrt oracle as native CUDA truth. The args/plan ABI is unchanged. */
int32_t d41f_kv_norm_rope_mode(const d41f_kv_norm_rope_args *args, void *stream,
                             int32_t native_rsqrt);


/* Host oracle: identical arithmetic, no device. Always compiled. */
int32_t d41f_kv_norm_rope_ref(const d41f_kv_norm_rope_args *args, void *stream);

/* The resolved call, produced by the shared gate and consumed by both the host
 * oracle and the CUDA launcher so the gate exists exactly once. */
typedef struct d41f_kv_norm_rope_plan {
    int64_t n;
    int64_t n_pos;
    int64_t in_stride0;
    int64_t in_stride1;
    int64_t cache_stride0;
    int32_t cast_back;
    float norm_eps;
    /* decode store, resolved (all zero when the cache fields are absent). The
     * int64 members sit before the int32 ones so the struct has no implicit
     * padding at all: the gate's writer clears the whole struct, and a padded
     * struct is one the padding audit has to classify. */
    int64_t cache_block_stride;    /* bytes per state slot */
    int64_t cache_token_stride;    /* bytes per value token record (528) */
    int64_t cache_sf_token_stride; /* scale bytes per token: 16 or 528 (record) */
    int32_t store;
    int32_t cache_num_blocks;
    int32_t cache_block_size;
} d41f_kv_norm_rope_plan;

/* Shared parameter gate (host only, no arithmetic on tensor data). Returns
 * D41F_OK and fills `plan`, or an error code with the reason in the shim slot.
 * One gate for both the host oracle and the CUDA launcher, so the two can never
 * disagree about what the entry accepts. */
int32_t d41f_int_kv_norm_rope_validate(const d41f_kv_norm_rope_args *args,
                                       d41f_kv_norm_rope_plan *plan);

/* Value-only companion: reads `positions` (tensor data), so the device path must
 * not call it. The oracle calls it after the descriptor gate and before the
 * first write. */
int32_t d41f_int_kv_norm_rope_check_positions(const d41f_kv_norm_rope_args *args,
                                              const d41f_kv_norm_rope_plan *plan);

/* ------------------------------------------------------------------------- *
 * The compressor's pre-RoPE RMSNorm, in the host loop's summation order.
 *
 * Why this entry exists
 * ---------------------
 * The compressor's publish tail normalises its pre-RoPE rows before the
 * compress-RoPE entry rotates them. It used to do that with a host loop, one
 * row at a time:
 *
 *   float sum = 0.0f;
 *   for (int d = 0; d < 512; ++d) sum = sum + x[d] * x[d];  // index order
 *   float rstd = 1.0f / sqrtf(sum / 512.0f + eps);
 *   out[d] = bf16_round(x[d] * rstd * w[d]);
 *
 * `d41f_kv_norm_rope` above is not that arithmetic. Its reduction is the
 * fused-transform shape: 32 chunk lanes of 16 elements (even/odd partial sums,
 * then even + odd) followed by the xor tree of masks 16, 8, 4, 2, 1
 * (csrc/cuda/w5_kvnorm_cuda.cu). The two orders agree mathematically and
 * differ in the last bits, so substituting the tree for the host loop changes
 * results, and a bitwise gate cannot tell a real regression from that change.
 * This entry is the host loop's order on the device: **one thread owns one
 * row** and accumulates its 512 squares sequentially in f32.
 *
 * The two roundings the host loop performs are kept apart: the square of an
 * element is rounded before it is added (no FMA contraction), and the output
 * product is `(x[d] * rstd) * weight[d]` left to right. The device body uses
 * `__fmul_rn` / `__fadd_rn` / `__fdiv_rn` / `__fsqrt_rn` so the same two
 * roundings hold whatever flags a translation unit is compiled with. `rstd`
 * itself is `1.0f / sqrtf(mean + eps)`, correctly rounded, not `rsqrtf`.
 *
 * `row_scale` is an optional diagnostic output: the per-row `rstd`, in f32.
 * The default publish passes null. It exists because the entry's bf16 rows have
 * an 8-bit mantissa and can hide a one-ulp difference in the row's sum, so a
 * check of the summation order itself needs a witness that is not rounded to
 * bf16 first. A caller that wants to prove the order compares this value, and
 * the rows, against its own loop.
 *
 * Tensor contract (n rows, d = 512):
 *   | field     | shape     | dtype | constraints                                    |
 *   | x         | [n, 1, d] | bf16  | stride[2]==1, stride[1]>=d, stride[1]%16==0,    |
 *   |           |           |       | stride[0]>=stride[1], stride[0]%16==0, base%16 |
 *   | weight    | [d]       | bf16  | contiguous                                     |
 *   | out       | [n, 1, d] | bf16  | **dense** (strides d, d, 1), shape[0]>=n, base%16 |
 *   | row_scale | [>= n]    | f32   | contiguous; optional, null disables the write  |
 *
 * The summation order is part of the contract. A caller that needs another
 * order needs another entry; passing this one's rows through a tree is a
 * different result.
 */
#define D41F_KV_NORM_PRE_ROPE_HEAD_DIM 512

typedef struct d41f_kv_norm_pre_rope_args {
    const d41f_tensor *x;        /* raw compressor projection, [n, 1, 512] bf16 */
    const d41f_tensor *weight;   /* compressor norm weight, [512] bf16 */
    d41f_tensor *out;            /* [n, 1, 512] bf16, dense */
    d41f_tensor *row_scale;      /* optional [n] f32; null on the production path */
    float norm_eps;              /* inside the rsqrt, as the host loop has it */
} d41f_kv_norm_pre_rope_args;

/* The resolved call, produced by the shared gate and consumed by both the host
 * oracle and the CUDA launcher. Two int64 members first and then a float and an
 * explicit word: sizeof is 24 with no implicit padding, so a caller may hash or
 * compare the struct. */
typedef struct d41f_kv_norm_pre_rope_plan {
    int64_t n;
    int64_t in_stride0;
    float norm_eps;
    int32_t reserved;
} d41f_kv_norm_pre_rope_plan;

/* One row per thread, sequential in f32 over the columns. Returns D41F_OK or
 * one of the D41F_ERR_* codes; the message names the offending field. */
int32_t d41f_kv_norm_pre_rope(const d41f_kv_norm_pre_rope_args *args, void *stream);

/* Host oracle: the same arithmetic and the same order, no device. Always
 * compiled. */
int32_t d41f_kv_norm_pre_rope_ref(const d41f_kv_norm_pre_rope_args *args, void *stream);

/* Shared parameter gate (host only, no arithmetic on tensor data). Returns
 * D41F_OK and fills `plan`, or an error code with the reason in the shim slot.
 * Descriptor-only: the device launcher calls it, so it must never dereference a
 * tensor `data` pointer (the rule quoted above). */
int32_t d41f_int_kv_norm_pre_rope_validate(const d41f_kv_norm_pre_rope_args *args,
                                           d41f_kv_norm_pre_rope_plan *plan);

#ifdef __cplusplus
}
#endif

#endif /* D41F_ABI_KVNORM_H */
