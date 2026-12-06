/* CUDA experiment: DS41F_INDEXER_NATIVE_BF16=1 selects the fixed DI native
 * BF16 epilogue and RAW weights; the scalar scale gate is unchanged but its
 * legacy fold is bypassed. Unset/empty/0 and d41f_indexer_ref keep the legacy
 * definition below. Invalid switch values refuse before output writes. The
 * experiment retains an FP64 dot narrowed to FP32, not native tensor-core MMA.
 */

/* d41f_abi_indexer.h - the sparse indexer: per-key MQA logits and the
 * per-query top-k selection that drives sparse attention.
 *
 * What the indexer computes, and where each fact was read
 * ------------------------------------------------------
 * The indexer scores every compressed KV token for every query and keeps the
 * best `index_topk` tokens. The arithmetic is a multi-query logit, not a dense
 * attention:
 *
 *   dot_h(q, k_j) = sum_d dequant(q[token, h, d]) * dequant(k[j, d])
 *   s(token, j)   = softmax_scale * head_scale
 *                   * sum_h relu(dot_h(q, k_j)) * weights[token, h]
 *
 * `relu` is applied **per head before the weighted sum**; `weights` is the
 * `weights_proj` output; `softmax_scale = head_dim ** -0.5` and
 * `head_scale = n_heads ** -0.5`, so their product is 1/64 for the model's
 * 32 heads of width 128. Top-k selection is then taken over `s(token, :)` for
 * each query row independently, and sparse attention consumes only those
 * indices.
 *
 * Which projection feeds each operand (DeepInfer 774ce244, the PIN):
 *   - `q`: `q_B` is the indexer's own projection of `q_lora_rank` = 1280 to
 *     `n_heads * head_dim` = 32 * 128 (`mla_attn.py:125-130`). Its input is the
 *     same normalised q-lora row that feeds the main `q_b`
 *     (`mla_attn.py:458-461` in `attn.py`: `q_b_proj(q_a_norm(q_a))`, then the
 *     output is split into main q_b and index q). There is **no q norm on the
 *     indexer query itself** (`use_q_norm = False`, `mla_attn.py:108`) and no
 *     Hadamard on this path (`fused_transform.py:726`: "KProj omits it").
 *   - `k`: `k_proj` maps the compressor's pre-RoPE latent width
 *     `kv_lora_rank + qk_rope_head_dim` = 512 to `head_dim` = 128
 *     (`mla_attn.py:137-142`), then RMSNorm with the checkpoint's
 *     `attn.indexer.k_norm.weight` and `rms_norm_eps` (`mla_attn.py:143-147`,
 *     `compress.py:43-66` `KProject`). The latent is the *compressed* KV, not
 *     the 512-wide main KV.
 *   - `weights`: `weights_proj` is a bias-free linear from `hidden_size` = 5120
 *     to `n_heads` = 32 (`mla_attn.py:131-136`), applied to the current
 *     layer hidden state (`attn.py:364`, `:496-507`).
 * Both index q and index k are RoPE'd on the trailing `rope_dim` = 64 columns
 * (`rope_offset = head_dim - rope_dim = 64`, `index_attn.py:83-85`, `:210-225`,
 * `:158-180`) and then quantised to MXFP4 (E2M1 values, one UE8M0 scale per 32
 * columns) for the cache (`cache_common.py:129-136`, `FP4_INDEX_KV_FORMAT`).
 * In the published V4.1 path the total score factor is folded into the weights:
 * vLLM's FP4 branch computes
 * `weights_out = weights * softmax_scale * head_scale`
 * (`vllm/models/deepseek_v4/common/ops/fused_indexer_q.py:295-355`), and
 * SGLang's `dsv41_sparse.py:253-257` uses the same 1/64 pre-sum factor (a
 * reference audit recorded both sides). DeepInfer's
 * `MQA` stores `self.softmax_scale = head_dim ** -0.5`
 * (`index_attn.py:79`) but does not read it in the forward path that exists in
 * this tree, which is why the scale is an explicit argument here instead of a
 * constant baked into the score: the caller passes the published factors, and
 * the entry folds them in the same order vLLM does.
 *
 * What the vendored DeepGEMM reveals, and what it does not
 * -------------------------------------------------------
 * `vendor/DeepGEMM/README.md:89-108` states the per-key logit exactly:
 *
 *   out_ij = q[i, :, :] @ (kv[j] * kv_sf[j])
 *   out_ij = out_ij.relu() * weights[i, :]
 *   out_ij = out_ij.sum()
 *
 * and `csrc/apis/attention.hpp:67-135` fixes the tensor shapes, the FP4/MXFP8
 * packing, the per-32 UE8M0 scale layout and the 16-byte weight row alignment;
 * `deep_gemm/include/deep_gemm/impls/sm100_mqa_logits.cuh:480-513` shows the
 * reduction itself (`cvt_relu_bf16x2_f32(accum) * weight` then `__hfma2` over
 * heads). The vendored API **does not** reveal any of the following, and they
 * are therefore sourced from the model code above rather than guessed:
 *   - which projections produce q, k and the weights;
 *   - the k RMSNorm, the RoPE window, or the projection of k from the
 *     compressed latent rather than the main KV;
 *   - the 1/64 scale and where it is folded;
 *   - how many indices are selected, whether selection is per query or per
 *     block of queries, and the tie/padding policy.
 *
 * Selection: tokens, not blocks; per query, not per query block
 * -------------------------------------------------------------
 * `index_topk` = 512 (`config.json` fixture; `mla_attn.py:111`) is a count of
 * **compressed KV tokens**, not blocks: `index_attn.py:33-37` names the value
 * `topk_tokens`, and the prefill/decode calls hand it to DeepSelect as
 * `topk(p_sum, self.topk_tokens, ...)` (`index_attn.py:366-376`, `:487-500`).
 * Every query row selects its own 512 tokens; the rows are independent, the
 * projections are replicated, and no cross-rank reduction is needed (SGLang
 * `dsv41_sparse.py:207-209`).
 *
 * The block-granular selection exists only one level up, in the cross-layer
 * candidate path: layer 20 (`candidate_source_layer_id`) reduces each block of
 * `candidate_block_size` = 8 raw tokens to its maximum valid score
 * (`candidate_blocks.py:12-73`) and asks DeepSelect for
 * `candidate_topk_blocks` = 2048 of those blocks
 * (`index_attn.py:184-207`; the counts are in the config fixture). Because
 * layer 20 compresses at ratio 2, its 2048 blocks cover 8192 candidate
 * compressed tokens; layers 24/28/32/36 compress at ratio 1, so their 2048
 * blocks cover 16384 candidates, and each then takes its own 512-token top-k
 * inside that set (`index_attn.py:388-430`). That two-stage path is a separate
 * entry: this header covers the per-query token top-k only, and a future block
 * entry must reproduce the max-reduce and the forced `+inf` on the last valid
 * block.
 *
 * The config fixture lists eight indexer layers
 * (`index_source_layer_ids = [2,8,14,20,24,28,32,36]`); nine layers are blocked
 * in the whole-model driver because layer 1 is blocked by Engram alone and
 * layer 14 by Engram plus its indexer.
 *
 * What this entry is, and is not
 * ------------------------------
 * It starts **after** the projections, norm, RoPE and MXFP4 pack: q and k are
 * the packed index-cache representation, exactly the operands DeepGEMM's MQA
 * logits reads. Norm/RoPE/pack are separate steps, and the pack now exists:
 * `d41f_indexer_mxfp4_pack` (csrc/d41f_abi_indexer_mxfp4.h) produces exactly
 * the q/q_sf/k/k_sf byte layout this header pins, with the norm and the RoPE
 * taken from `d41f_fused_transform`, which still rejects e2m1 because its
 * element-unit strides cannot express a nibble-packed buffer. This entry computes
 * the score matrix and the selected indices; `d41f_indexer_ref` does it on HOST
 * memory and is the written definition of the arithmetic, and
 * `csrc/cuda/w6_indexer_cuda.cu` is the device implementation of the same
 * arithmetic (logits, rectified weighted sum, top-k, `-1` padding) whose
 * acceptance is bit equality with the reference on the same operands. A build
 * that compiles the device translation unit defines `d41f_indexer` there and
 * gets the reference body from this group only; a build without it uses the
 * reference under the production gate. A caller can ask which body a build
 * linked with `d41f_indexer_dispatch_kind`, because a host body used on device
 * buffers fails as a crash, not as a return code. A device binding matches this
 * contract, including the absolute column layout below, rather than wrapping
 * DeepGEMM's compressed logits buffer without remapping.
 *
 * Score layout, a deliberate deviation from the vendor buffer
 * -----------------------------------------------------------
 * DeepGEMM compresses each row's valid span to start at column zero and leaves
 * entries past the span untouched (`csrc/apis/attention.hpp:104-108`). This
 * entry instead writes a stable `[s_q, s_kv]` matrix in **absolute** column
 * coordinates, and every column outside `[cu_seq_len_k_start, cu_seq_len_k_end)`
 * is `-inf` (bits `0xFF80`). Selection consumes only the valid range; the
 * `-inf` fills make a stale or over-wide read deterministic. The scores dtype is
 * bf16, the SM100 MQA logits output dtype (`attention.hpp:76`), and top-k ranks
 * the bf16 values, as DeepSelect does.
 *
 * Tie and padding policy
 * ----------------------
 * Ties are resolved by the lower absolute column index. Upstream DeepSelect
 * does not promise an order among equal scores (its row sort fixes the output
 * order of the selected indices, not which equal candidate wins), so a parity
 * fixture must avoid equal scores; the port pins the deterministic rule here.
 * Output indices are sorted ascending (`sorted_index=True` upstream) and padded
 * with `-1` when a row has fewer than `top_k` valid tokens (`idx_oob_fill_value
 * = -1`, `index_attn.py:373-375`, `:494-500`).
 */
#ifndef D41F_ABI_INDEXER_H
#define D41F_ABI_INDEXER_H

#include <stdint.h>

#include "d41f_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* The model's fixed indexer geometry (`config.json` -> text_config, pinned by
 * `ds41f-model/tests/fixtures/config.json`: index_n_heads 32, index_head_dim
 * 128, index_topk 512). Head width 128 packs to 64 bytes and four UE8M0 scales,
 * one per 32 columns. */
#define D41F_INDEXER_NUM_HEADS 32
#define D41F_INDEXER_HEAD_DIM 128
#define D41F_INDEXER_PACKED_DIM (D41F_INDEXER_HEAD_DIM / 2)
#define D41F_INDEXER_SF_BLOCKS (D41F_INDEXER_HEAD_DIM / 32)
#define D41F_INDEXER_TOP_K 512

/* `head_dim ** -0.5` and `n_heads ** -0.5` as f32; their product is 1/64 to
 * within one ulp (the reference multiplies in the same order as vLLM). */
#define D41F_INDEXER_SOFTMAX_SCALE 0.0883883461356163f
#define D41F_INDEXER_HEAD_SCALE 0.1767766922712326f

/* Tensor contract, strides in elements:
 *
 *   q            [s_q, 32, 64] u8. Two E2M1 values per byte, element 2*i in the
 *                low nibble and 2*i+1 in the high nibble (CUTLASS sub-byte
 *                packing, which is what DeepGEMM's `kPackedFP4` uses, and the
 *                order `d41f_indexer_mxfp4_pack` writes and
 *                csrc/w6_indexer_ops.cpp:205-206 and :229-230 read).
 *                stride[2] == 1, stride[1] == 64, stride[0] >= 32 * 64.
 *   q_sf         [s_q, 32] i32. Four UE8M0 bytes per element, little-endian,
 *                block g = column / 32 in byte g of the word. stride[1] == 1,
 *                stride[0] >= 32.
 *   k            [s_kv, 64] u8, same packing. stride[1] == 1, stride[0] >= 64.
 *   k_sf         [s_kv] i32, same four-byte packing. stride[0] == 1.
 *   weights      [s_q, 32] bf16: the raw `weights_proj` output, which DeepInfer
 *                casts to bf16 before the kernel (`attn.py:505-506`) and which
 *                is the dtype the vendored DeepGEMM accepts on SM100
 *                (`attention.hpp:43-45`). The entry folds `softmax_scale` and
 *                `head_scale` in f32 and rounds the product back to bf16, the
 *                kernel's weight operand; the caller must not pre-scale, or the
 *                factor is applied twice.
 *   cu_seq_len_k_start, cu_seq_len_k_end  [s_q] i32, contiguous. Row r scores
 *                absolute columns [start[r], end[r]) and nothing else.
 *   scores       [s_q, s_kv] bf16, optional (null skips it). stride[1] == 1,
 *                stride[0] >= s_kv.
 *   topk_indices [s_q, top_k] i32, required. stride[1] == 1, stride[0] >= top_k.
 *                Indices are absolute columns, ascending; -1 pads.
 *
 * Scalars: `top_k` is 512 (`D41F_INDEXER_TOP_K`) in the production entry; the
 * reference accepts any positive `top_k` so negatives can select fewer. The
 * production entry pins both scales to the constants above; the reference
 * accepts any positive finite pair so a scale negative runs on the same
 * arithmetic.
 *
 * Rejections (D41F_ERR_INVALID for a null or malformed descriptor / unknown
 * dtype / non-positive extent; D41F_ERR_SHAPE for a wrong shape, stride or
 * alignment; D41F_ERR_UNSUPPORTED for a fixed geometry or scalar the entry does
 * not serve). Every rejection happens before the first output write.
 */
typedef struct d41f_indexer_args {
    const d41f_tensor *q;
    const d41f_tensor *q_sf;
    const d41f_tensor *k;
    const d41f_tensor *k_sf;
    const d41f_tensor *weights;
    const d41f_tensor *cu_seq_len_k_start;
    const d41f_tensor *cu_seq_len_k_end;
    d41f_tensor *scores;      /* optional */
    d41f_tensor *topk_indices;
    int64_t top_k;
    float softmax_scale;
    float head_scale;
} d41f_indexer_args;

/* Geometry the shared gate resolves; written only on D41F_OK. */
typedef struct d41f_indexer_geometry {
    int64_t s_q;
    int64_t n_heads;
    int64_t head_dim;
    int64_t s_kv;
    int64_t top_k;
    int64_t scores_stride;
    int64_t topk_stride;
} d41f_indexer_geometry;

/* The dispatching entry. csrc/cuda/w6_indexer_cuda.cu defines it in a build that
 * compiles that translation unit (`-DD41F_INDEXER_DEVICE=1`), and the launcher
 * runs the shared gate first, so the production tuple is still enforced and every
 * descriptor rejection is still named. In a build without the device unit this is
 * the host reference under the production gate. The gate's *value* checks
 * (`0 <= start <= end <= s_kv`, finite weights, a UE8M0 0xFF scale) stay with the
 * reference and with the caller on the device path: a device entry cannot read
 * device memory on the host, the oracle/caller split this port already applies to
 * `d41f_kv_norm_rope` and `d41f_indexer_mxfp4_pack`. */
int32_t d41f_indexer(const d41f_indexer_args *args, void *stream);

/* Which body of `d41f_indexer` this build linked: 1 = the compiled device
 * launcher, 0 = the host reference (or the named refusal a device build without
 * the translation unit returns). A caller holding device pointers must see 1:
 * the reference reads them on the CPU and the failure is a SIGSEGV. */
int32_t d41f_indexer_dispatch_kind(void);

/* Host oracle: always compiled, never launches. Accepts any positive top_k and
 * any positive finite scale pair, so the negative tests execute the same body.
 * On invalid range data (start > end, end > s_kv, NaN weight, a UE8M0 0xFF
 * scale) it returns D41F_ERR_INVALID naming the row and value. */
int32_t d41f_indexer_ref(const d41f_indexer_args *args, void *stream);

/* Geometry gate: descriptors and fixed scalars only, no device, no tensor data.
 * `oracle_knobs != 0` relaxes top_k and the two scales for the reference; both
 * paths share the rest, so their accept sets cannot drift. */
int32_t d41f_int_indexer_validate(const d41f_indexer_args *args, int32_t oracle_knobs,
                                  d41f_indexer_geometry *geometry);

#ifdef __cplusplus
}
#endif

#endif /* D41F_ABI_INDEXER_H */
