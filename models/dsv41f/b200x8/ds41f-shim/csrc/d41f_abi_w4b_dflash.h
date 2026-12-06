/* d41f_abi_w4b_dflash.h - "dflash" operator group.
 *
 * Group rules (on top of the d41f_abi_w4.h contract):
 *   - masks are dtype 6 (u8, values exactly 0 or 1);
 *   - factory parameters become runtime scalars and are validated against the
 *     descriptors before the first write, so a rejected call writes nothing;
 *   - copy the ABI/dtype/layout decisions the earlier groups settled (see
 *     csrc/d41f_abi_w4a_idx.h for the house style) instead of inventing new ones.
 *
 *
 * Group-wide rules that fall out of the two sources:
 *   - neither module writes a mask, so the u8 rule above only reaches the
 *     seq_seeds payload described below;
 *   - dflash.py is bf16 in, f32 out: the GEMV weight and both embedding operands
 *     are bf16 and the confidence scalar is f32; dflash_input_store_tl hardcodes
 *     `dtype = T.bfloat16` internally. dflash_copy.py moves i32 / f32 / u64
 *     fields verbatim. No module in this group has an fp4/e2m1 path (unlike
 *     store_kv_cache / load_paged_kv_cache), so a dtype 4 (fp4) descriptor is
 *     rejected with D41F_ERR_UNSUPPORTED on every bf16 slot instead of being
 *     half-supported;
 *   - this ABI (d41f_abi.h) has no int64 dtype code and upstream `seq_seeds` is
 *     T.uint64. That entry only copies the field, so it crosses the boundary as
 *     a D41F_DTYPE_U8 byte view of shape (8 * req_cnt) with stride[0] == 1:
 *     eight raw bytes per request, no arithmetic and no endianness decision
 *     inside the shim. Any other dtype on that slot is rejected;
 *   - layouts: 1-D tensors are contiguous (stride[0] == 1) except the f32
 *     confidence output, which is a strided column (out_stride >= 1) exactly as
 *     upstream allocates it (`torch.empty(N * 7)[::7]`). 2-D and 3-D inputs are
 *     row-major with an innermost stride of 1; only the bf16 embedding operand
 *     (x0) and the two 2-D outputs may carry a row pad (stride[0] >= shape[1]),
 *     and the pad is read / written by nobody;
 *   - every `T.dynamic` axis is derived from a descriptor: the row count from
 *     shape[0], hidden_stride / out_stride from stride[0]. No dynamic extent
 *     arrives as an unchecked scalar, and the two factory constants that bound a
 *     store (n_embed, hc_mult / markov_rank) are cross-checked against the
 *     descriptor before the first write;
 *   - the upstream `T.pdl_sync()` calls are programmatic-dependent-launch hints
 *     with no effect on the bytes produced; the port carries no equivalent.
 */
#pragma once

#include <stdint.h>

#include "d41f_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Device access bounds (audited against the exported .cu):
 *
 *   confidence_head    reads x0 rows [0,n) columns [0,n_embed) with row stride
 *                      hidden_stride, so x0 must hold (n-1)*hidden_stride +
 *                      n_embed elements; reads weight [0, n_embed+markov_rank);
 *                      reads x1 rows [0,n) columns [0,markov_rank); writes only
 *                      out[r*out_stride] for r < n, so out must hold
 *                      (n-1)*out_stride + 1 elements. The kernel also needs 512
 *                      bytes of dynamic shared memory for its AllReduce
 *                      workspace (the manifest's dyn_smem says 0; the host stack
 *                      says 512 and this port launches with 512).
 *   input_store        reads x [0, n*hc_mult*n_embed), writes out rows [0,n)
 *                      columns [0,n_embed) with row stride out_stride, so out
 *                      must hold (n-1)*out_stride + n_embed elements. The row pad
 *                      is never written.
 *   copy_decode_input  reads src rows [0,src_req_cnt) and padding rows
 *                      [0,dst_req_cnt-src_req_cnt) of every used field, writes
 *                      dst rows [0,dst_req_cnt); the seq_seeds slot crosses as a
 *                      u8 view, so it must hold 8*req_cnt bytes. No element
 *                      outside a destination's row count is written, so the tail
 *                      lanes of the last CTA never reach the caller's buffer.
 *
 * None of the three kernels reads or writes past the ranges above; the only
 * device values they depend on are the payloads they copy (copy_decode_input) and
 * the confidence math (which has no index dependency).
 */

/* Host references (oracles) and the dispatch rule for the three entries below.
 *
 * The `_ref` functions take the same arguments, run the same validation and the
 * same arithmetic on the host, and exist in every build: they are what the
 * parity harness compares against and what the oracle unit tests call.
 *
 *   - DS41F_WITH_CUDA_OPS=1: csrc/cuda/w4b_quant_dflash_cuda.cu defines
 *     d41f_<op> strongly and launches a compiled TileLang kernel when the factory
 *     tuple is bound (confidence head: 1024/0/0 and 2048/64/1; input store:
 *     2048/1; copy: has_driver_inputs 0 and 1); any other tuple returns
 *     D41F_ERR_UNSUPPORTED naming it. No silent fallback to the oracle.
 *   - DS41F_WITH_CUDA_OPS unset/0: the weak definition in w4b_dflash_ops.cpp is
 *     the only one, so d41f_<op> is the host reference.
 * The CUDA dispatcher validates descriptor-level properties only; per-element
 * value checks stay in the reference.
 */

/* dflash.py::confidence_head_fused_tl(n_embed, markov_rank, has_markov_emb)
 *
 * One row per CTA upstream (grid n, 128 threads). For every row r:
 *
 *   acc = sum_{k < n_embed} x0[r, k] * weight[k]
 *       + sum_{j < markov_rank} x1[r, j] * weight[n_embed + j]   (if enabled)
 *   scaled = min(max(acc / temp, -60), 60)
 *   out[r] = 1 / (1 + exp(-scaled))
 *
 * Tensors:
 *   x0:     (n, n_embed) bf16, row stride hidden_stride >= n_embed with
 *           hidden_stride % 8 == 0 (upstream `T.assume(hidden_stride % 8 == 0)`
 *           and the wrapper asserts it). The row pad is never read;
 *   x1:     (n, markov_rank) bf16, dense, required iff has_markov_emb == 1 and
 *           optional (may be null, unread) otherwise. When it is present while
 *           disabled it must only be a well-formed bf16 2-D descriptor;
 *   weight: (n_embed + markov_rank) bf16, contiguous, flat (upstream views the
 *           caller's (D, 1) weight with `view(-1)`). The markov block starts at
 *           element n_embed, so the length is n_embed + markov_rank even when
 *           the markov path is disabled;
 *   out:    (n) f32 with stride[0] == out_stride >= 1, i.e. a strided column;
 *           only element r * out_stride is written for each r < n.
 *
 * n_embed, markov_rank and has_markov_emb are TileLang factory constants
 * upstream and runtime scalars here. n_embed >= 1 and markov_rank >= 0, with
 * markov_rank >= 1 required by has_markov_emb; upstream tiles the GEMV with
 * B0 == gcd(1024, n_embed), which always divides n_embed, so no n_embed multiple
 * is required. temp is a runtime scalar upstream too and must be finite and
 * > 0 (upstream documents a positive sigmoid temperature; 0, a negative value or
 * a non-finite value is refused because the division would not be a
 * temperature).
 *
 * The host reference accumulates the dot product in double and rounds once at
 * the store; the device kernel accumulates in f32 lanes and tree-reduces them,
 * so parity is "same formula", not "same reduction order" for arbitrary values.
 * `stream` is unused by the host reference and is last for that reason.
 *
 * Returns D41F_ERR_SHAPE when a row count, the weight length or the x1 shape
 * disagrees with the call; D41F_ERR_UNSUPPORTED for a foreign dtype, a strided
 * 1-D input, a strided x1 or an x0 row stride that is not a multiple of 8;
 * D41F_ERR_INVALID for a malformed scalar.
 */
int32_t d41f_dflash_confidence_head(const d41f_tensor *x0, const d41f_tensor *x1,
                                    const d41f_tensor *weight, d41f_tensor *out,
                                    int32_t n_embed, int32_t markov_rank,
                                    int32_t has_markov_emb, float temp, void *stream);
int32_t d41f_dflash_confidence_head_ref(const d41f_tensor *x0, const d41f_tensor *x1,
                                        const d41f_tensor *weight, d41f_tensor *out,
                                        int32_t n_embed, int32_t markov_rank,
                                        int32_t has_markov_emb, float temp, void *stream);

/* dflash.py::dflash_input_store_tl(n_embed, hc_mult)
 *
 * Fused mean-reduce over the hc_mult head axis plus a strided store: one CTA per
 * (row, 1024-column tile) upstream (grid n x ceildiv(n_embed, 1024), 128
 * threads). With B = 1024 and only the columns below n_embed written:
 *
 *   hc_mult == 1:  out[r, c] = x[r, 0, c]                       (bit copy)
 *   hc_mult >  1:  out[r, c] = bf16( (1 / hc_mult)
 *                                    * sum_{j < hc_mult} f32(x[r, j, c]) )
 *
 * Tensors:
 *   x:   (n, hc_mult, n_embed) bf16, dense (the wrapper calls
 *        `hidden_states.view(-1, hc_mult, n_embed)`), hc_mult >= 1;
 *   out: (n, n_embed) bf16, stride[1] == 1 and stride[0] == out_stride with
 *        out_stride >= n_embed and out_stride % 4 == 0 (upstream
 *        `T.assume(out_stride % 4 == 0)` and the wrapper's assert). The row pad
 *        is never written.
 *
 * n_embed and hc_mult are factory constants upstream and runtime scalars here.
 * The upstream tail tile is predicated on `i * 1024 + c < n_embed` (TileLang
 * bounds legalisation; upstream's own tests drive n_embed = 512, so the
 * predicated form is the observable contract), so any n_embed >= 1 is supported
 * and columns at or past n_embed of the last tile are neither read nor written.
 * hc_mult > 1 accumulates in f32 in ascending j and multiplies by
 * float(1 / hc_mult), mirroring `sum_frag[k] *= 1 / hc_mult` (not a division),
 * then rounds once to bf16 with round-half-to-even.
 *
 * `stream` is unused by the host reference and is last for that reason.
 *
 * Returns D41F_ERR_SHAPE when a shape or the row stride disagrees with the
 * scalars; D41F_ERR_UNSUPPORTED for a foreign dtype, a non-dense x or an
 * out_stride that is not a multiple of 4; D41F_ERR_INVALID for n_embed < 1 or
 * hc_mult < 1.
 */
int32_t d41f_dflash_input_store(const d41f_tensor *x, d41f_tensor *out, int32_t n_embed,
                                int32_t hc_mult, void *stream);
int32_t d41f_dflash_input_store_ref(const d41f_tensor *x, d41f_tensor *out, int32_t n_embed,
                                    int32_t hc_mult, void *stream);

/* dflash_copy.py::copy_dflash_decode_input_tl(has_driver_inputs)
 *
 * Fills the DFlash decode graph's per-request inputs in one launch: the first
 * src_req_cnt destination rows come from `src`, the rest from the head of
 * `padding`. One CTA per 128 rows upstream, and the tail lane is guarded by
 * `req_idx < dst_req_cnt`.
 *
 * Each of the three groups is nine 1-D tensors in this fixed order:
 *   0 first_token_positions  i32
 *   1 last_valid_offset      i32
 *   2 golden_tokens          i32
 *   3 sample_positions       i32
 *   4 temperatures           f32
 *   5 top_ps                 f32
 *   6 top_ks                 i32
 *   7 seq_seeds              u64, passed as a dtype 6 byte view (see above)
 *   8 mtp_info_write_slots   i32
 *
 * The nine tensors of a group must share one row count (`src_req_cnt`,
 * `padding_req_cnt`, `dst_req_cnt`); seq_seeds carries 8 * req_cnt bytes.
 * Row mapping, for every field:
 *
 *   dst[r] = src[r]                 for r <  src_req_cnt
 *   dst[r] = padding[r - src_req_cnt] for src_req_cnt <= r < dst_req_cnt
 *
 * `has_driver_inputs` is the factory flag: when 0 only field 0 is copied (the
 * follower ranks receive the other eight from the driver inside the graph), so
 * fields 1..8 are neither read nor written and their descriptors may be null.
 * When 1 all nine fields are copied and all nine descriptors of all three groups
 * are required.
 *
 * Bounds: src_req_cnt >= 1, dst_req_cnt >= 1, padding_req_cnt >=
 * dst_req_cnt - src_req_cnt (a padding table longer than the tail is normal:
 * upstream passes the full-size padding input). A caller with
 * dst_req_cnt == src_req_cnt needs no padding and may pass null padding
 * descriptors. No element outside [0, dst_req_cnt) of a destination is written,
 * so the tail lanes of the last CTA never reach the caller's buffer.
 *
 * The destination may alias a source group only element-wise; the reference
 * copies forward, one field at a time, which is exactly upstream's per-lane
 * store. (The three groups are distinct buffers upstream.)
 *
 * `stream` is unused by the host reference and is last for that reason.
 *
 * Returns D41F_ERR_SHAPE for a row count disagreement inside a group, for
 * dst_req_cnt > src_req_cnt with a padding group that is too short, and for an
 * empty group; D41F_ERR_INVALID
 * for a null required descriptor, a malformed one or has_driver_inputs outside
 * {0, 1}; D41F_ERR_UNSUPPORTED for a foreign dtype (including a seq_seeds slot
 * that is not dtype 6) or a non-contiguous 1-D tensor.
 */
int32_t d41f_dflash_copy_decode_input(
    const d41f_tensor *src_first_token_positions, const d41f_tensor *src_last_valid_offset,
    const d41f_tensor *src_golden_tokens, const d41f_tensor *src_sample_positions,
    const d41f_tensor *src_temperatures, const d41f_tensor *src_top_ps,
    const d41f_tensor *src_top_ks, const d41f_tensor *src_seq_seeds,
    const d41f_tensor *src_mtp_info_write_slots,
    const d41f_tensor *padding_first_token_positions, const d41f_tensor *padding_last_valid_offset,
    const d41f_tensor *padding_golden_tokens, const d41f_tensor *padding_sample_positions,
    const d41f_tensor *padding_temperatures, const d41f_tensor *padding_top_ps,
    const d41f_tensor *padding_top_ks, const d41f_tensor *padding_seq_seeds,
    const d41f_tensor *padding_mtp_info_write_slots, d41f_tensor *dst_first_token_positions,
    d41f_tensor *dst_last_valid_offset, d41f_tensor *dst_golden_tokens,
    d41f_tensor *dst_sample_positions, d41f_tensor *dst_temperatures, d41f_tensor *dst_top_ps,
    d41f_tensor *dst_top_ks, d41f_tensor *dst_seq_seeds,
    d41f_tensor *dst_mtp_info_write_slots, int32_t has_driver_inputs, void *stream);
int32_t d41f_dflash_copy_decode_input_ref(
    const d41f_tensor *src_first_token_positions, const d41f_tensor *src_last_valid_offset,
    const d41f_tensor *src_golden_tokens, const d41f_tensor *src_sample_positions,
    const d41f_tensor *src_temperatures, const d41f_tensor *src_top_ps,
    const d41f_tensor *src_top_ks, const d41f_tensor *src_seq_seeds,
    const d41f_tensor *src_mtp_info_write_slots,
    const d41f_tensor *padding_first_token_positions, const d41f_tensor *padding_last_valid_offset,
    const d41f_tensor *padding_golden_tokens, const d41f_tensor *padding_sample_positions,
    const d41f_tensor *padding_temperatures, const d41f_tensor *padding_top_ps,
    const d41f_tensor *padding_top_ks, const d41f_tensor *padding_seq_seeds,
    const d41f_tensor *padding_mtp_info_write_slots, d41f_tensor *dst_first_token_positions,
    d41f_tensor *dst_last_valid_offset, d41f_tensor *dst_golden_tokens,
    d41f_tensor *dst_sample_positions, d41f_tensor *dst_temperatures, d41f_tensor *dst_top_ps,
    d41f_tensor *dst_top_ks, d41f_tensor *dst_seq_seeds,
    d41f_tensor *dst_mtp_info_write_slots, int32_t has_driver_inputs, void *stream);

#ifdef __cplusplus
}
#endif
