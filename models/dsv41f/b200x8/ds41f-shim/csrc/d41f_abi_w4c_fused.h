/* d41f_abi_w4c_fused.h - "fused" operator group.
 *
 * Group rules (on top of the d41f_abi_w4.h contract):
 *   - masks are dtype 6 (u8, values exactly 0 or 1); float results that must be
 *     bit-comparable state their rounding mode in the header;
 *   - factory parameters become runtime scalars validated before the first
 *     write, so a rejected call writes nothing;
 *   - reuse the conventions the earlier groups already settled (see
 *     csrc/d41f_abi_w4b_kvcache.h for fp8/ue8m0, csrc/d41f_abi_w4b_quant.h for
 *     norm semantics) instead of inventing new ones.
 *
 * Upstream modules (DeepInfer deepinfer/model_executor/layers/tilelang_ops/cuda)
 * and the entries this file declares:
 *   sum_smaller_probs.py  sum_smaller_probs_tl(vocab_size)
 *                           -> d41f_sum_smaller_probs
 *   structure_output.py   apply_token_bitmask_by_step_inplace_tl(vocab_size, has_ftp)
 *                           -> d41f_apply_token_bitmask_by_step
 *   fused_sample.py       fused_sample_tl(vocab_size, do_sample, do_reject_sampling)
 *                           -> d41f_fused_sample
 *   fused_transform.py    fused_norm_rope_hadamard_cast_store_kvcache_tl(...)
 *                           -> d41f_fused_transform
 *   random_sampling.py    random_sampling_tl(vocab_size, is_nextn_predict)
 *                           -> d41f_random_sampling
 *
 * Every entry here is numerically delicate; the rounding mode and the
 * accumulation order are part of the contract, not an implementation detail:
 *
 *   - `d41f_sum_smaller_probs` sums `expf` in ascending column order, f32, from
 *     a zero accumulator (the device `thread_sum` is a block reducer whose order
 *     is unspecified; parity cases must pick exactly summable values).
 *   - `d41f_apply_token_bitmask_by_step` is bit exact: it only stores
 *     `-inf (0xFF800000)` or leaves the input word alone.
 *   - `d41f_fused_sample` mixes exact integer arithmetic (the top-p/top-k
 *     fixed-point selection and the sampling CDF are u32) with f32 `expf` /
 *     `logf`. Its RNG is *not* reproduced: see the RNG note below.
 *
 * Upstream `T.rng_init`/`T.rng_rand` live in TileLang, which is not part of the
 * pinned tree (`models/dsv41f/b200x8/vendor` holds headers only, there is no TileLang
 * Python runtime in this sandbox), so the device generator cannot be reproduced
 * bit for bit here. The entry therefore consumes an explicit stream of
 * pre-drawn u64 words (`rng_uniforms`) in the exact order the kernel draws
 * them, and documents the two mappings the caller-side generator must
 * implement:
 *   `rnd = (uint32)word`                                  (T.rng_rand)
 *   `uniform = (float)((uint32)word >> 8) * 0x1p-24f`     (T.rng_rand_float(32, "uniform"))
 * A CUDA takeover replaces the stream with T.rng_init(seed, seq)/T.rng_rand and
 * keeps every other expression identical.
 */
#ifndef D41F_ABI_W4C_FUSED_H
#define D41F_ABI_W4C_FUSED_H

#include <stdint.h>

#include "d41f_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------ sum_smaller_probs.py --- */

/* sum_smaller_probs.py::sum_smaller_probs_tl(vocab_size)
 *
 *   logprobs       [num_tokens, vocab_size] f32, strided; `stride[0]` carries
 *                  the row pad and upstream asserts `stride[0] % 8 == 0` (the
 *                  kernel copies whole 8-element vectors), so a stride that is
 *                  not a multiple of 8 is rejected.
 *   sample_results [num_tokens] i32: the sampled column of each row.
 *   output         [num_tokens] f32: the truncated-mass sum.
 *
 * Per row: `sample_result < 0` -> `output = 0.0f`. Otherwise, with
 * `limit = logprobs[row, sample_result]`,
 *
 *   output = sum over col in [0, vocab_size), in ascending col order, of
 *            expf(logprobs[row, col])
 *   where col is included iff
 *            value < limit  or  (value == limit and col <= sample_result).
 *
 * The tie rule is the `col <= sample_result` comparison (a `<` keeps one
 * element too few, a `>` keeps the whole tie run). `expf` is the CUDA `expf`
 * that `T.exp` lowers to; the device reduction order inside `thread_sum` is
 * unspecified and the host reference sums sequentially ascending, so a parity
 * case must use values whose partial sums are exact in f32.
 */
int32_t d41f_sum_smaller_probs(const d41f_tensor *logprobs, const d41f_tensor *sample_results,
                               d41f_tensor *output, int32_t vocab_size, void *stream);

/* ------------------------------------------------ structure_output.py --- */

/* structure_output.py::apply_token_bitmask_by_step_inplace_tl(vocab_size, has_ftp)
 *
 * Enforces a per-request token bitmask on a row of logits, in place.
 *
 *   logits   [logits_rows, vocab_size] f32, strided, written in place.
 *   bitmask  [bitmask_rows, ceil(vocab_size/32)] i32 (read as u32), strided.
 *   indices  [num_rows] i32: `indices[n]` is the request of output row n.
 *   ftp      [num_requests] i32, optional (null exactly when `has_ftp == 0`):
 *            the first logits row of each request.
 *   step     the draft step, only used when `has_ftp != 0`.
 *
 * Per row n (upstream grid axis 1 is `num_rows`):
 *   has_ftp:  logits_row = ftp[req] + step;
 *             end = (req + 1 < num_requests) ? ftp[req + 1] : logits_rows;
 *             if logits_row >= end the row is skipped entirely (upstream
 *             `T.thread_return()` before the first store);
 *   else:     logits_row = req.
 * Then for every col in [0, vocab_size):
 *             if ((bitmask[req, col / 32] >> (col % 32)) & 1) == 0
 *                 logits[logits_row, col] = -inf.
 *
 * A set bit means "token allowed". The mask word is addressed by the *request*
 * row while the logits row is the (possibly stepped) ftp row: the two rows
 * differ and swapping them is a silent corruption.
 *
 * `vocab_size` is a runtime scalar. Upstream's `block_size` is `128 * 64` and
 * its tile stores reach past `vocab_size` on the last tile; the port only
 * touches `col < vocab_size` (as the norm.py port does).
 */
int32_t d41f_apply_token_bitmask_by_step(const d41f_tensor *logits, const d41f_tensor *bitmask,
                                         const d41f_tensor *indices, const d41f_tensor *ftp,
                                         int32_t vocab_size, int32_t has_ftp, int32_t step,
                                         void *stream);

/* ------------------------------------------------------ fused_sample.py --- */

/* `d41f_fused_sample_args::flags` bits, mirroring the boolean factory args. */
#define D41F_FUSED_SAMPLE_DO_SAMPLE 1u          /* do_sample */
#define D41F_FUSED_SAMPLE_DO_REJECT_SAMPLING 2u /* do_reject_sampling (needs DO_SAMPLE) */

/* fused_sample.py::fused_sample_tl(vocab_size, do_sample, do_reject_sampling)
 *
 * Two launches upstream (an LSE pass and the select/sample pass); this entry is
 * the pair, because the second launch reads the first one's `lse_workspace`.
 *
 *   logits          [total_q, vocab_size] f32 strided, `stride[0] % 8 == 0`.
 *   temperatures    [total_q] f32 strided, finite and > 0.
 *   top_p           [total_q] f32 strided, finite, 0 <= top_p (1.0 = inactive).
 *   top_k           [total_q] i32 strided; active iff 0 <= top_k < vocab_size.
 *   sample_positions[total_q] i32, >= 0 (RNG sequence `pos * 3 + {0,1,2}`).
 *   seq_seeds       [total_q] u64 as an 8-byte u8 view (8 * total_q elements),
 *                   the same convention as dflash's `seq_seeds`.
 *   is_verify       [total_q] u8 mask (0/1): the row is a verify row.
 *   logprobs        [total_q, vocab_size] f32 strided out (`stride[0] % 8 == 0`).
 *   candidate_token_ids [total_q] i32 out.
 *   last_nextn_token_logprobs [pool_rows, vocab_size] f32 strided, required
 *                   exactly when DO_REJECT_SAMPLING is set (`stride[0] % 8`).
 *   mtp_info_read_rows   [total_q] i32, same condition; each value in
 *                   [0, pool_rows).
 *   last_next_n_token_ids [pool_rows] i32, same condition; -1 = "no draft".
 *   accept_result_verify [total_q] u8 out, same condition.
 *   draft_selected_logprobs [total_q] f32 out, same condition.
 *   accept_probs    [total_q] f32 out, same condition.
 *   lse_workspace   [total_q, 2] f32 out: (-log(sum_exp), -max_logit).
 *   rng_uniforms    u8 view of `rng_draws` u64 words, required when the call
 *                   draws (DO_SAMPLE or DO_REJECT_SAMPLING); consumed in kernel
 *                   order, see the RNG note at the top.
 *
 * Numerics, per row (the exact statements are the ones the port guarantees):
 *
 *   1. LSE (kernel 1): `inv_t = 1 / temperature`; the row is scanned in
 *      `lse_bd`-wide chunks (`lse_bd = 8192 if vocab >= 8192 else
 *      next_pow2(vocab)`), tail columns read as -inf, and
 *          max_v   = max(-1e30, chunk max)                  (exact, order free)
 *          sum_v   = expf((max_v - new_max) * inv_t) * sum_v + chunk_sum
 *          chunk_sum = sum_j expf((x_j - new_max) * inv_t)    (f32, order
 *                      unspecified on device; the host sums ascending)
 *          lse0 = -logf(sum_v), lse1 = -max_v.
 *      A row whose `sum_v` is not finite and positive (NaN/+inf logits, or all
 *      -inf) is rejected, which is upstream's `device_assert`.
 *   2. Top-p/top-k threshold (kernel 2, `find_threshold`): the kernel runs a
 *      descending radix select over the f32 *sortable* keys and accumulates
 *      integer masses, so its result is exactly
 *          K = the largest logit value with  #{x > K} < ks
 *                                        and  mass{x >= K} >= ps
 *      where `ps = (u32)(top_p * 2^31) + 1` (top_p active) and `ks = top_k`
 *      (top_k active), and `mass` is the u32 sum of `(u32)(p(x) * 2^31)` with
 *      `p(x) = expf((x + lse1) * inv_t + lse0)`. `+0` and `-0` are the same key
 *      upstream, so they are the same value here. This part is order
 *      independent, hence bit comparable.
 *   3. `sel_f = min(ks - #{x > K}, vocab_size)` is the *tie budget*: upstream
 *      compares it against the number of `x == K` columns, not against the
 *      number of retained columns, so a top-k cut inside a tie run retains
 *      `sel_f` ties on top of every `x > K` column (the retained count can
 *      exceed `ks`). The port reproduces that literally, because the host
 *      reference must match the kernel. When top_p is active, `sel_f` is
 *      further capped by `ceil(ps_norm / threshold_p)` with
 *      `ps_norm = (ps - mass{x > K}) / 2^31` and `threshold_p = p(K)`;
 *      `threshold_p <= 0` gives `sel_f = 0` (all ties dropped).
 *   4. Retained set: `x > K`, plus the first `min(sel_f, #ties)` columns with
 *      `x == K` in ascending column order (`sel_f == 0` keeps none).
 *      `lse0 -= logf(mass)` over the retained set (f32, device order
 *      unspecified), and the emitted logprob is
 *          logprobs = -inf                            (dropped column)
 *          logprobs = (x + lse1) * inv_t + lse0'      (retained column)
 *      with `lse0' = lse0 - logf(mass)`; `lse_workspace` keeps the *unmasked*
 *      `lse0` (upstream stores it before the mass subtraction).
 *   5. Sampling (kernel 2, `random_sampling.sample_offset/sample_select`):
 *      `bd = 2048 if vocab >= 8192 else next_pow2(vocab)`, lanes
 *      `acc[k] = sum_m (u32)(pf[k + m * bd] * 2^31)` with `pf = expf(logprob)`,
 *      a u32 inclusive lane cumsum `cdf`, `total = cdf[bd - 1]`,
 *      `limit = (0xFFFFFFFF / total) * total`, redraw while `rnd >= limit`,
 *      `r = rnd % total`, the unique lane with `cdf[k - 1] <= r < cdf[k]`
 *      (lane 0 has `cdf[-1] = 0`), `r2 = r - cdf[k - 1]`. Then, only when
 *      `ceil(vocab / bd) > 1`, a fine pass over the columns `k + m * bd` with
 *      `slot[m] = expf(logprobs[k + m * bd])`, `fixed(t) = (u32)(t * 2^31)`,
 *      a u32 inclusive cumsum and the column whose interval holds `r2`.
 *      All of it is integer (or `expf` of an already stored value), so it is
 *      bit comparable once `lse0'` is.
 *   6. Reject path (`DO_REJECT_SAMPLING`, verify rows only): the draft token
 *      `T = last_next_n_token_ids[draft_row]`; `draft_selected_logprobs =
 *      last_nextn[draft_row, T]` (or -inf when T < 0); the target logprob of T
 *      is masked exactly like step 4, `accept_lp = min(target - draft, 0)`, and
 *      `accepted = uniform < expf(accept_lp)`. An accepted row sets
 *      `accept_probs = max(1 - residual / 2^31, 0)` with `residual` the u32
 *      lane sum of the draft-corrected distribution; a rejected row resamples
 *      from `max(p - expf(draft - DRAFT_PROB_PENALTY), 0)` with
 *      `DRAFT_PROB_PENALTY = 5e-5` and falls back to the first column holding
 *      the row max when the residual mass is zero.
 */
typedef struct d41f_fused_sample_args {
    const d41f_tensor *logits;
    const d41f_tensor *temperatures;
    const d41f_tensor *top_p;
    const d41f_tensor *top_k;
    const d41f_tensor *sample_positions;
    const d41f_tensor *seq_seeds;
    const d41f_tensor *is_verify;
    d41f_tensor *logprobs;
    d41f_tensor *candidate_token_ids;
    const d41f_tensor *last_nextn_token_logprobs;
    const d41f_tensor *mtp_info_read_rows;
    const d41f_tensor *last_next_n_token_ids;
    d41f_tensor *accept_result_verify;
    d41f_tensor *draft_selected_logprobs;
    d41f_tensor *accept_probs;
    d41f_tensor *lse_workspace;
    const d41f_tensor *rng_uniforms;
    int32_t vocab_size;
    int32_t seed_offset;
    uint32_t flags;
    int64_t rng_draws;
} d41f_fused_sample_args;

int32_t d41f_fused_sample(const d41f_fused_sample_args *args, void *stream);

/* ------------------------------------------------ random_sampling.py --- */

/* `d41f_random_sampling_args::probs` is [num_tokens, vocab_size] f32, strided;
 * upstream asserts `probs_stride % 8 == 0`.
 *
 * random_sampling.py::random_sampling_tl(vocab_size, is_nextn_predict)
 *
 * Two-level weighted sampling, one CTA per row. `cfg.threads`/`cfg.bd` are
 * derived from `vocab_size` (`bd = 2048 if vocab_size >= 8192 else
 * next_pow2(vocab_size)`), so neither is an ABI scalar.
 *
 *   1. Coarse lane masses: `acc[k] = sum_m (u32)(probs[row, k + m*bd] * 2^31)`
 *      for k in [0, bd), summed in u32 (upstream reads `bd` wide chunks; the
 *      columns at or past `vocab_size` are defined to read 0.0f here, because
 *      the last chunk's tail is an out-of-bounds read upstream).
 *   2. `lane_cdf` is the u32 inclusive scan of `acc`; `total = lane_cdf[bd-1]`.
 *      A row whose total is zero is rejected (upstream's
 *      `device_assert(total > 0)`). Because upstream documents `probs` as
 *      non-negative with row sums <= 1, the port validates exactly that
 *      precondition: every probability must be finite and in [0, 1], no lane
 *      mass may overflow u32, and the row's fixed-point total must be in
 *      (0, 2^31]. Anything past that wraps the u32 CDF and is undefined
 *      upstream.
 *   3. One 64-bit draw: `limit = (0xFFFFFFFF / total) * total`; `rnd` starts at
 *      `limit` and is redrawn while `rnd >= limit`; `r = rnd % total`. r is
 *      always < total, so the lane k with `lane_cdf[k-1] <= r < lane_cdf[k]`
 *      (k = 0 has `lane_cdf[-1] = 0`) is unique; the port finds it directly.
 *   4. Fine pass over the columns `k + m*bd`, m in [0, ceil(vocab/bd)):
 *      `slot[m] = (u32)(probs[row, k + m*bd] * 2^31)` (0 past the row end),
 *      inclusive u32 scan, `r2 = r - lane_cdf[k-1]`, and the result is the
 *      column `k + m*bd` whose interval holds r2. If no interval does (all
 *      fixed slots on that lane are zero, which needs r2 == 0), the result is
 *      column 0: upstream's `sel_s` is zero-filled and never overwritten.
 *
 * RNG: `T.rng_init(seed, seq)`/`T.rng_rand()` (TileLang) cannot be reproduced
 * here, so the entry consumes **pre-drawn** u64 words in kernel order, exactly
 * like `d41f_fused_sample`: draw number j is `(uint32)word[j]` (`T.rng_rand`
 * for a 32-bit `scale_dtype`), one word per redraw of the accept/reject loop.
 * `seq_seeds` and `sample_positions` therefore do not enter the host arithmetic;
 * they stay in the ABI because the CUDA takeover needs them
 * (`seq = sample_positions[row] * 3 + sample_case`, `T.rng_init(seq_seeds[row],
 * seq)`), and because the caller's pre-drawn stream has to be in that order.
 * If the stream runs dry the whole call is rejected before the first write.
 *
 * The sampled column is the column index in the row's own coordinate system
 * (`probs[row, col]`); `out[row]` is that index.
 */
typedef struct d41f_random_sampling_args {
    const d41f_tensor *probs;            /* [num_tokens, vocab_size] f32 strided */
    const d41f_tensor *seq_seeds;        /* [num_tokens] u64 as an 8-byte u8 view */
    const d41f_tensor *sample_positions; /* [num_tokens] i32, >= 0 */
    d41f_tensor *out;                    /* [num_tokens] i32 */
    const d41f_tensor *rng_uniforms;     /* u8 view of rng_draws u64 words */
    int32_t vocab_size;
    int32_t is_nextn_predict;            /* sample_case: 0 or 1 */
    int64_t rng_draws;
} d41f_random_sampling_args;

int32_t d41f_random_sampling(const d41f_random_sampling_args *args, void *stream);

/* ------------------------------------------------- fused_transform.py --- */

/* Factory enum values. They are runtime scalars here; the shim validates them
 * against the descriptor arguments and returns D41F_ERR_INVALID on a mismatch.
 * The numbering is part of the ABI (Rust mirrors it). */
#define D41F_CAST_FMT_NONE 0
#define D41F_CAST_FMT_E4M3 1
#define D41F_CAST_FMT_E2M1 2 /* V41_FP4 main-cache tuple; see below */

#define D41F_SF_FORMAT_NONE 0
#define D41F_SF_FORMAT_UE8M0 1
#define D41F_SF_FORMAT_E4M3 2
#define D41F_SF_FORMAT_FP32 3

#define D41F_BF16_STAGE_NORM 0
#define D41F_BF16_STAGE_TRANSFORM 1
#define D41F_BF16_STAGE_CAST_BACK 2

/* fused_transform.py::fused_norm_rope_hadamard_cast_store_kvcache_tl(num_heads,
 * head_dim, *, do_norm, norm_eps, do_rope, rotary_dim, rope_offset,
 * positions_dtype, is_neox, conjugate, do_hadamard, hadamard_scale, cast_fmt,
 * num_per_channels, round_sf, sf_format, return_bf16, bf16_stage, return_quant,
 * cache_layout, block_size, small_batch)
 *
 * One fused pipeline in this order: optional RMSNorm -> optional RoPE ->
 * optional Hadamard -> optional e4m3 cast with per-group scale factors ->
 * optional quantized KV-cache store. The 24 factory parameters are the fields
 * of `d41f_fused_transform_args`; every one of them is validated before the
 * first write, so a rejected call leaves every output byte untouched.
 *
 * Runtime scalars vs descriptors:
 *   - `n` is `x.shape[0]`; `seqlen_ro` is `cos.shape[0]`; `num_blocks` is
 *     `cache_quant.shape[0]`; `groups = head_dim / num_per_channels`;
 *     `half_rotary_dim = rotary_dim / 2`;
 *   - `small_batch` only selects the upstream tile height (16 vs 32 elements per
 *     thread). It does not reach the arithmetic: the per-row norm reduction is
 *     over `chunks_per_row = head_dim / thread_vec_size` lanes (32 for
 *     head_dim == 512, 8 for 128), independent of the tile height. The entry
 *     therefore accepts it, validates it, and ignores it.
 *   - `positions_dtype` is implied by the descriptor: dtype 5 (i32) or dtype 6
 *     as an 8-byte little-endian i64 view (`shape[0] == 8 * n`), the same
 *     convention dflash uses for `seq_seeds`. Every position must be in
 *     [0, seqlen_ro); upstream only `T.assume`s that.
 *
 * Tensor contract:
 *   x            [n, num_heads, head_dim] bf16, stride (x_stride_n, x_stride_h, 1).
 *                `x_stride_h % 16 == 0` and `x_stride_n % 16 == 0` (upstream
 *                `T.assume`), `x_stride_h >= head_dim`,
 *                `x_stride_n >= num_heads * x_stride_h`.
 *   weight       [head_dim] bf16 contiguous, required iff do_norm.
 *   positions    [n] i32 or 8-byte i64 view, required iff do_rope.
 *   cos, sin     [seqlen_ro, rotary_dim/2] f32, stride (cos_sin_stride, 1),
 *                required iff do_rope; `cos_sin_stride >= half_rotary_dim`.
 *                cos = cos_sin_cache[:, :half], sin = cos_sin_cache[:, half:].
 *   out_bf16     [n, num_heads, head_dim] bf16 contiguous, required iff
 *                return_bf16. Written from `bf16_stage`:
 *                  norm       -> value right after (optional) RMSNorm;
 *                  transform  -> value right after (optional) Hadamard;
 *                  cast_back  -> bf16(f32(quantized) * sf).
 *   out_quant    [n, num_heads, head_dim] fp8_e4m3 contiguous, required iff
 *                return_quant (upstream also writes out_sf then).
 *   out_sf       [n, num_heads, groups] contiguous, dtype u8 for ue8m0,
 *                fp8_e4m3 for e4m3, f32 for fp32 (one element per group; the
 *                pack-into-int32 view the ops wrapper builds is the caller's
 *                concern, the kernel writes bytes). Required iff return_quant.
 *   cache_quant, cache_sf, slot_mapping
 *                required iff the cache layout is present; see the cache
 *                contract below.
 *
 * Norm (do_norm), exactly as the kernel:
 *   x is bf16, all arithmetic f32. A row's `head_dim` elements are split into
 *   `chunks_per_row` chunks of 16 consecutive elements; chunk i is owned by
 *   lane i. Per lane, with v[k] the f32 value of column 16*i + k:
 *       p0 = v0 + v2 + v4 + ... + v14   (ascending, f32)
 *       p1 = v1 + v3 + ... + v15        (ascending, f32)
 *       lane = p0 + p1
 *   then the warp xor tree, masks chunks_per_row/2 down to 1:
 *       for mask in (16, 8, 4, 2, 1)   [512] or (4, 2, 1) [128]:
 *           next[i] = cur[i] + cur[i ^ mask]   for every lane i
 *   `rstd[i] = 1 / sqrt(sum_i / head_dim + norm_eps)` is computed **per lane**
 *   from that lane's own tree result (the kernel keeps one register per lane;
 *   lanes can differ by an ulp), and lives before the multiply:
 *       x[col] = bf16( f32(x[col]) * rstd[lane(col)] * f32(weight[col]) )
 *   The device `T.rsqrt` is CUDA's approximate `rsqrtf`; the host oracle uses
 *   `1/sqrtf`, so parity cases must pick a mean square whose rstd is exact
 *   (or accept an ulp). Epsilon belongs inside the rsqrt argument: adding it
 *   after the normalization is a different function.
 *
 * RoPE (do_rope), applied to the tail columns [rope_offset, head_dim) and
 * indexed inside that window by k = col - rope_offset, with half = rotary_dim/2,
 * position = positions[token], (c, s) = (cos[position, j], sin[position, j]):
 *   is_neox:     x0 = k = j,        x1 = k = half + j
 *   interleaved: x0 = k = 2*j,      x1 = k = 2*j + 1
 *   conjugate:   x0' = bf16(fma(x0, c,  x1*s))
 *                x1' = bf16(fma(x0, -s, x1*c))
 *   else:        x0' = bf16(fma(x0, c, -(x1*s)))
 *                x1' = bf16(fma(x0,  s,  x1*c))
 * fma is a single-rounded f32 fused multiply-add; the second term of the fma
 * (`x1*s` or `-(x1*s)`) is a separately rounded f32 product, exactly as
 * `T.ieee_fmaf` is emitted. Both members of a pair are read before either is
 * written. The rotary window ends at head_dim (rope_offset + rotary_dim ==
 * head_dim), so the columns before rope_offset are untouched.
 *
 * Hadamard (do_hadamard, head_dim must be 128): the natural-order Walsh-Hadamard
 * transform, i.e. out[n] = hadamard_scale * sum_m (-1)^popcount(n & m) * x[m],
 * computed in f32 (16-point register butterflies inside each 16-element chunk,
 * then three warp xor stages over the 8 chunks of the row), rounded to bf16
 * once after the scale multiply. The scale is applied once, after the
 * transform; folding 1/sqrt(128) into every stage is a different result.
 *
 * Cast (do_cast), per group of `num_per_channels` consecutive columns:
 *   amax  = max(|x_bf16[col]|) over the group (max is order free),
 *   amax  = max(amax, 1e-4f)                      (FP8_AMAX_MARGIN)
 *   finfo_max = 448.0f                            (e4m3 max)
 *   round_sf:
 *       exp      = -ue8m0_exp_scale(amax / finfo_max)  (the ue8m0 exponent,
 *                  i.e. ceil(log2(amax / finfo_max)); see d41f_abi_w4b_kvcache.h)
 *       multiplier = bf16 with bit pattern (127 - exp) << 7  == 2^-exp
 *       sf       = 2^exp: u8 byte (exp + 127) for ue8m0, f32 2^exp for fp32
 *       quant    = e4m3( bf16( f32(x) * f32(multiplier) ) )
 *   e4m3 scale (requires round_sf == 0):
 *       sf_e4m3  = e4m3( min( max(amax, 2^-9 * 448) / 448, 448 ) )
 *       sf       = f32(sf_e4m3);  quant = e4m3( f32(x) * (1 / sf) )
 *   fp32 scale (round_sf == 0):
 *       sf       = amax / 448;    quant = e4m3( f32(x) * (448 / amax) )
 *   fp32 scale with round_sf == 1 uses the round_sf multiplier and stores the
 *   power-of-two sf as f32.
 * `out_sf` is one element per group. `cast_back` (bf16_stage == cast_back)
 * writes bf16( f32(quant) * sf ), i.e. the same sf the quantization used
 * (for the round_sf path that is 2^exp, for the e4m3 path the e4m3 scale
 * widened to f32, for fp32 the fp32 scale). e4m3 conversion is round-to-
 * nearest-even with saturation at 448 (the shim's `f32_to_fp8_e4m3`); bf16 is
 * round-to-nearest-even.
 *
 * Rejected factory combinations (D41F_ERR_INVALID unless stated):
 *   - head_dim not in (128, 512); num_heads < 1;
 *   - do_rope with rotary_dim <= 0, odd, > head_dim, or
 *     rope_offset + rotary_dim != head_dim, or rope_offset < 0;
 *   - do_hadamard with head_dim != 128;
 *   - do_cast with num_per_channels not in (16, 32, 64, 128) or not dividing
 *     head_dim; sf_format == ue8m0 without round_sf; sf_format == e4m3 with
 *     round_sf; sf_format == "" with do_cast; num_per_channels != 0 or
 *     sf_format != "" without do_cast;
 *   - bf16_stage == cast_back or return_quant without do_cast;
 *   - any bool scalar outside {0, 1}, or an unknown enum value;
 *   - positions outside [0, seqlen_ro) (upstream T.assume only);
 *   - a cache layout that violates the contract below.
 *
 * FP4 (e2m1): `cast_fmt == e2m1` is served for the
 * **plain cast + cache-store** shape of the V4.1-FP4 main KV: num_per_channels
 * 16, round_sf 0, sf_format e4m3, head_dim 512, cast_fmt == cache value dtype
 * e2m1, cache_elements_per_sf 16, token-interleaved, and no
 * norm/rope/hadamard/return_quant. The value view is the **byte payload**
 * (head_dim/2 = 256 B per token), the scale view 32 e4m3 bytes, and the two
 * views are the two halves of one 288-byte token record. The earlier limit,
 * "nibble-packing cannot be expressed with element-unit strides", is
 * resolved by treating the fp4 cache value view as bytes (dtype u8), which is
 * exactly how `d41f_abi_lib.h`'s decode `extra_kv` already carries a byte row;
 * the fp4 cast is no longer a half-support, an e2m1 cache with a non-e2m1 cast
 * (or any other tuple) is still rejected and writes nothing. The device variant
 * is `w4c_fp4_cast_store/v41_fp4` in `csrc/cuda/w4c_fused2_cuda.cu` (the
 * compiled TileLang tuple set has no fp4 variant); its arithmetic is the same
 * host oracle's, which remains the one written definition.
 *
 * Cache layout contract (pinned here; `cache_quantized_dtype == 0` means no
 * cache and every other cache field must be 0):
 *   - `cache_quantized_dtype` is 1 (e4m3) or 2 (e2m1); the cache value dtype
 *     must equal cast_fmt, and the cache is only allowed with do_cast and
 *     num_heads == 1.
 *   - `cache_quantized_elements == head_dim`; `cache_bf16_elements == 0`;
 *     `cache_elements_per_sf == num_per_channels` (the kernel's own assert is
 *     weaker in the non-do_cast branch, but its only caller pins equality, and
 *     an inequality would leave an sf tail the kernel never writes);
 *   - `cache_do_cast == 0` requires head_dim == 128 and
 *     sf_format == cache_sf_format; `cache_do_cast != 0` requires
 *     head_dim == 512, elementwise equality with the cast scalars, and
 *     `cache_token_interleaved != 0` (upstream assert);
 *   - `block_size` must equal `cache_quant.shape[1] == cache_sf.shape[1]` and
 *     be > 0; `num_blocks = cache_quant.shape[0] == cache_sf.shape[0]` > 0;
 *   - `cache_quant.shape[2] == quant_value_bytes`, i.e. head_dim for e4m3 and
 *     head_dim/2 for the packed e2m1 payload;
 *     `cache_sf.shape[2] == num_scales = ceil(cache_quantized_elements /
 *     cache_elements_per_sf)`; both last strides are 1;
 *   - for the e2m1 main cache both token strides are exactly 288 (the
 *     `[256 packed | 32 e4m3]` record) and the two views share one block byte
 *     stride;
 *   - the value/scale strides are derived from the caller's views, exactly as
 *     upstream: cache_sf has stride (sf_block, sf_token, 1) and cache_quant has
 *     stride (sf_block * sf_element_size, quant_token, 1), where sf_element_size
 *     is 1 for ue8m0/e4m3 and 4 for fp32. The port accepts any `sf_token` /
 *     `quant_token` that satisfies the byte relation and the upstream alignment
 *     assumptions: `sf_block * sf_element_size % 32 == 0` and
 *     `quant_token % 16 == 0`. (With token-interleaved main caches the block
 *     stride is the whole token record, so data and scales are two views of the
 *     same storage; with block-wide index caches it is the block's byte size.)
 *   - `slot_mapping` is [n] i32; per token `slot`:
 *       slot < 0                  -> no store (upstream keeps it negative),
 *       slot >= num_blocks*block_size -> no store (upstream selects -1),
 *       else store at block `slot / block_size`, token `slot % block_size`.
 *     Only the value columns [0, head_dim) and the `num_scales` scale columns
 *     are written; no other cache byte is touched.
 *
 * `out_quant`/`out_sf`/`out_bf16` and the cache may be written in the same
 * call (upstream's cache path can also request a bf16 out at any stage); any
 * absent output is simply not written.
 */
typedef struct d41f_fused_transform_args {
    const d41f_tensor *x;
    const d41f_tensor *weight;
    const d41f_tensor *positions;
    const d41f_tensor *cos;
    const d41f_tensor *sin;
    d41f_tensor *out_bf16;
    d41f_tensor *out_quant;
    d41f_tensor *out_sf;
    d41f_tensor *cache_quant;
    d41f_tensor *cache_sf;
    const d41f_tensor *slot_mapping;
    int32_t num_heads;
    int32_t head_dim;
    int32_t do_norm;
    float norm_eps;
    int32_t do_rope;
    int32_t rotary_dim;
    int32_t rope_offset;
    int32_t is_neox;
    int32_t conjugate;
    int32_t do_hadamard;
    float hadamard_scale;
    int32_t cast_fmt;          /* D41F_CAST_FMT_* */
    int32_t num_per_channels;
    int32_t round_sf;
    int32_t sf_format;         /* D41F_SF_FORMAT_* */
    int32_t return_bf16;
    int32_t bf16_stage;        /* D41F_BF16_STAGE_* */
    int32_t return_quant;
    int32_t cache_quantized_dtype;   /* 0 = none, 1 = e4m3, 2 = e2m1 */
    int32_t cache_quantized_elements;
    int32_t cache_elements_per_sf;
    int32_t cache_bf16_elements;
    int32_t cache_do_cast;
    int32_t cache_sf_format;         /* D41F_SF_FORMAT_* */
    int32_t cache_token_interleaved;
    int32_t block_size;
    int32_t small_batch;
} d41f_fused_transform_args;

int32_t d41f_fused_transform(const d41f_fused_transform_args *args, void *stream);

/* ------------------------------------------------ dispatch convention --- */

/* Every entry of this group is exported twice:
 *
 *   d41f_<op>_ref  the host oracle above, always compiled, never launches;
 *   d41f_<op>      the dispatching entry. csrc/cuda/w4c_fused_cuda.cu and
 *                  csrc/cuda/w4c_fused2_cuda.cu give it a strong definition
 *                  under DS41F_WITH_CUDA_OPS=1; without the CUDA translation
 *                  units csrc/w4c_fused_ops.cpp and csrc/w4c_fused2_ops.cpp
 *                  provide it as a weak alias of `_ref`.
 *
 * So a call either reaches a compiled device kernel (and the kernel's tuple
 * match decides which variant, or returns D41F_ERR_UNSUPPORTED naming the
 * requested tuple) or, in a build without CUDA operators, is exactly the host
 * reference. The switch is link-time: there is no runtime fallback and no
 * arithmetic that differs between the two paths.
 */
int32_t d41f_sum_smaller_probs_ref(const d41f_tensor *logprobs, const d41f_tensor *sample_results,
                                   d41f_tensor *output, int32_t vocab_size, void *stream);
int32_t d41f_apply_token_bitmask_by_step_ref(const d41f_tensor *logits, const d41f_tensor *bitmask,
                                             const d41f_tensor *indices, const d41f_tensor *ftp,
                                             int32_t vocab_size, int32_t has_ftp, int32_t step,
                                             void *stream);
int32_t d41f_fused_sample_ref(const d41f_fused_sample_args *args, void *stream);
int32_t d41f_random_sampling_ref(const d41f_random_sampling_args *args, void *stream);
int32_t d41f_fused_transform_ref(const d41f_fused_transform_args *args, void *stream);

#ifdef __cplusplus
}
#endif

#endif /* D41F_ABI_W4C_FUSED_H */
