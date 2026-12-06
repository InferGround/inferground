/* d41f_abi_lib.h - library-level ABI entries (vendor libraries behind the ABI).
 *
 * It starts with the block-quantised GEMM entry (before it there was no ABI
 * entry for DeepGEMM's block-quantised GEMM). One group per header, the
 * same rule the operator-family headers follow; d41f_abi.h stays untouched
 * and only gains one `#include` at its end.
 *
 * Recipe. V4.1 quantises both operands in 32x32 blocks over (MN, K) and stores
 * the scale factors as ue8m0 exponents (round_sf=True). DeepGEMM spells that
 * `recipe = (gran_mn_a, gran_mn_b, gran_k) = (1, 32, 32)`:
 *   - A (activations) is per-token, i.e. one scale per (1, 32) block, matching
 *     `tile_kernels.quant.per_token_cast(num_per_channels=32)` at
 *     deepinfer/model_executor/layers/linear.py:19-27;
 *   - B (weights) is per 32x32 block, i.e. one scale per (32, 32) block,
 *     matching the load-time transform at linear.py:70-76 with
 *     `recipe=(1, gran, gran)`;
 *   - the GEMM itself then runs with `recipe=(1, 1, 32)` over the materialised
 *     per-row scale factors (linear.py:165), because the load-time transform has
 *     already broadcast B's block scales onto every one of the 32 rows
 *     (vendor/DeepGEMM/csrc/apis/layout.hpp:48-52).
 * This entry takes the *logical* (pre-broadcast) scale factors and the recipe
 * explicitly, so a caller cannot silently pick a different granularity: the
 * triple is checked against the documented V4.1 recipe and the scale-factor
 * extents are checked against the declared triple. Anything else is
 * D41F_ERR_UNSUPPORTED, never a silent reinterpretation.
 *
 * Tensors (row-major, fp8 is OCP e4m3):
 *   a    [M, K] fp8_e4m3, contiguous, K-major (stride[1] == 1)
 *   sfa  [M, K/32] f32 in {2^e}: one scale per (1, 32) block
 *   b    [N, K] fp8_e4m3, contiguous, K-major
 *   sfb  [N/32, K/32] f32 in {2^e}: one scale per (32, 32) block
 *   d    [M, N] bf16 or f32, N-major (stride[1] == 1); the row stride in bytes
 *        must be a multiple of 32, the alignment linear.py:97-99 asserts for
 *        every V4.1 output. Rows may be padded.
 *   K must be a positive multiple of 32, the scale block width. Narrower vendor
 *        fact: DeepGEMM packs four ue8m0 scales per int32 along K
 *        (vendor/DeepGEMM/csrc/apis/layout.hpp:136 `packed_sf_k =
 *        ceil_div(sf_k, 4)`), so every V4.1 GEMM uses a multiple of 128
 *        (5120, 1792, 1280, 512, 8192). A K that is 32-aligned but not
 *        128-aligned still reaches DeepGEMM, which asserts on shapes it cannot
 *        serve, so it fails loud (D41F_ERR_BACKEND) rather than silently.
 *
 * Scale-factor values are powers of two: `round_sf=True` (linear.py:22) makes
 * V4.1 emit powers of two, and DeepGEMM's ue8m0 pack truncates the mantissa
 * (`bitwise_right_shift(23)` in vendor/DeepGEMM/csrc/jit_kernels/impls/
 * smxx_layout.hpp:112). A non-power-of-two scale is therefore accepted and
 * rounded down to its exponent, exactly as the vendor path does; the host
 * reference keeps the given value, so a parity harness must feed powers of two.
 */
#ifndef D41F_ABI_LIB_H
#define D41F_ABI_LIB_H

#include <stddef.h>
#include <stdint.h>

#include "d41f_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const void *source;
    const void *target;
    int64_t bytes;
} d41f_byte_span;

/* Compare nonempty device spans on the caller stream and return one host flag.
 * The caller owns both allocations until the operation completes. */
int32_t d41f_device_bytes_equal(const d41f_byte_span *spans, size_t count,
                                void *stream, uint8_t *equal);

/* The V4.1 recipe, as DeepGEMM's (gran_mn_a, gran_mn_b, gran_k) triple. */
#define D41F_RECIPE_GRAN_M_A 1
#define D41F_RECIPE_GRAN_N_B 32
#define D41F_RECIPE_GRAN_K 32

/* D = A * B^T through DeepGEMM's block-scaled FP8 kernel
 * (`deep_gemm::gemm::fp8_fp4_gemm_nt`, the same entry V4.1 calls). Implemented
 * by a `_vendor.cpp` translation unit, so only a DS41F_WITH_VENDOR=1 build has
 * it; every other build validates the arguments and then returns
 * D41F_ERR_BACKEND naming why.
 *
 * Returns D41F_OK, D41F_ERR_INVALID (null/negative/overlapping descriptor),
 * D41F_ERR_UNSUPPORTED (dtype or a recipe other than (1, 32, 32)),
 * D41F_ERR_SHAPE (extent, stride, K alignment or scale-factor layout), or
 * D41F_ERR_BACKEND (no vendor backend, or the vendor call threw). On failure
 * `d41f_last_error()` names the argument and the offending value.
 */
int32_t d41f_gemm_fp8_block(const d41f_tensor *a, const d41f_tensor *sfa,
                            const d41f_tensor *b, const d41f_tensor *sfb,
                            d41f_tensor *d,
                            int32_t recipe_gran_m_a, int32_t recipe_gran_n_b,
                            int32_t recipe_gran_k, void *stream);

/* Host oracle: dequantises A and B block-wise to f32, then multiplies. Always
 * compiled (no CUDA, no torch), so the sandbox can pin the numbers and a
 * device run can diff the vendor kernel against it. Accumulates in double.
 */
int32_t d41f_gemm_fp8_block_ref(const d41f_tensor *a, const d41f_tensor *sfa,
                                const d41f_tensor *b, const d41f_tensor *sfb,
                                d41f_tensor *d,
                                int32_t recipe_gran_m_a, int32_t recipe_gran_n_b,
                                int32_t recipe_gran_k, void *stream);

/* ---------------------------------------------------------------------------
 * The q_b GEMM on the reference's per-row weight scale factors.
 *
 * `D = A * B^T` through the same DeepGEMM NT kernel as `d41f_gemm_fp8_block`,
 * but with the weight scale factors in the reference's post-transform form:
 *
 *   a    [M, K] fp8_e4m3, contiguous, K-major;
 *   sfa  [M, K/32] f32 in {2^e}, one per (1, 32) -- unchanged from the block
 *        entry, because the activation cast keeps producing it;
 *   b    [N, K] fp8_e4m3, contiguous, K-major, rows already in the permuted
 *        order the fused MLA entry consumes;
 *   sfb  [N, K/128] int32, packed four ue8m0 bytes per word along K (little
 *        group first), one word row per MN row, MN-major: stride[0] == 1 and
 *        stride[1] >= align_up(N, 4), a multiple of 4;
 *   d    [M, N] bf16 or f32, N-major, row stride a multiple of 32 bytes.
 *
 * The recipe is (gran_mn_a, gran_mn_b, gran_k) = (1, 1, 32). K must be a
 * multiple of 128 so each word covers four 32-value groups. DeepGEMM's pair
 * transform applies the two per-tensor transforms independently
 * (vendor/DeepGEMM/csrc/apis/layout.hpp:60-66): the f32 sfa is packed to int32,
 * the int32 sfb is layout-checked and returned unchanged. That is why a mixed
 * pair is legal and why this is a second entry rather than a mode on the block
 * one: the block entry's published contract is one sfb form and anything else
 * is D41F_ERR_UNSUPPORTED, never a silent reinterpretation.
 *
 * Returns D41F_OK, D41F_ERR_INVALID (null descriptor or data),
 * D41F_ERR_UNSUPPORTED (dtype or a recipe other than (1, 1, 32)),
 * D41F_ERR_SHAPE (extent, stride, K alignment or scale-factor layout), or
 * D41F_ERR_BACKEND (no vendor backend, or the vendor call threw). On failure
 * `d41f_last_error()` names the argument and the offending value.
 */
int32_t d41f_gemm_fp8_block_row_sf(const d41f_tensor *a, const d41f_tensor *sfa,
                                   const d41f_tensor *b, const d41f_tensor *sfb,
                                   d41f_tensor *d,
                                   int32_t recipe_gran_mn_a, int32_t recipe_gran_mn_b,
                                   int32_t recipe_gran_k, void *stream);

/* Host oracle for the per-row entry: dequantises A per token block and B from
 * the packed words, then multiplies, accumulating in double. Always compiled
 * (no CUDA, no torch), so the sandbox can pin the numbers and a device run can diff
 * the vendor kernel against it. */
int32_t d41f_gemm_fp8_block_row_sf_ref(const d41f_tensor *a, const d41f_tensor *sfa,
                                       const d41f_tensor *b, const d41f_tensor *sfb,
                                       d41f_tensor *d,
                                       int32_t recipe_gran_mn_a, int32_t recipe_gran_mn_b,
                                       int32_t recipe_gran_k, void *stream);

/* ---------------------------------------------------------------------------
 * GD7 T1: the block GEMM on activation scale factors that are already packed.
 *
 * WHY IT EXISTS. The block entry above takes `sfa` as a row-major f32 table of
 * exact powers of two. Every producer in the layer already emits the packed
 * ue8m0 byte form (the fused norm's row-major bytes, the einsum's MN-major
 * words), so the port expanded those bytes to f32 on the device
 * (`d41f_expand_sf_ue8m0`) only for DeepGEMM to pack the same exponents back
 * into int32 words on the device
 * (`transpose_and_pack_fp32_into_ue8m0`, one launch per GEMM call). This entry
 * takes the packed words directly: DeepGEMM's INT branch only *checks* their
 * layout and returns them unchanged
 * (vendor/DeepGEMM/csrc/apis/layout.hpp:57-59), so that pack launch disappears.
 *
 * BYTE RELATION, which is why the two paths are bit-identical. For a ue8m0 byte
 * b the expansion writes the f32 bits
 *      0x00 -> 0x00400000 (2^-127), 0x01..0xfe -> b << 23, 0xff -> 0x7fc00000
 * (csrc/cuda/w5_sf_expand_cuda.cu). DeepGEMM's pack then stores, for the four
 * consecutive K blocks of one word, `packed |= (bits[j] >> 23) << (8*j)`
 * (vendor/DeepGEMM/deep_gemm/include/deep_gemm/impls/smxx_layout.cuh:158-181),
 * i.e. `bits >> 23` — the exponent field, which for b in 0x01..0xfe is exactly
 * b again. The pack is the inverse of the expansion on the domain the vendor
 * accepts, and the vendor's own trap (`(bits & 0x807fffff) == 0`) rejects the
 * two bytes whose expanded form is not a normal power of two (0x00 and 0xff), so
 * on every call that reaches a kernel `pack(expand(b)) == b` and the kernel reads
 * the very bytes this entry is handed. Handing them over therefore *is* the old
 * call, minus two launches.
 *
 * SFB keeps the form its recipe names, because the weight tables are built at
 * load time and the two forms are not interchangeable:
 *   * `recipe_gran_mn_b == 32`: sfb is the block table `[N/32, K/32]` f32, the
 *     same operand `d41f_gemm_fp8_block` takes. DeepGEMM still broadcasts and
 *     packs it (that is the weight-side pack this item does not remove: the
 *     resident set holds no per-row word table for these weights yet).
 *   * `recipe_gran_mn_b == 1`: sfb is the per-row word table `[N, K/128]` int32,
 *     MN-major, the same operand `d41f_gemm_fp8_block_row_sf` takes. Nothing is
 *     packed on either side of the pair; the vendor call launches no transform.
 *
 * `recipe_gran_mn_a` must be 1: a packed table already has one row per MN row,
 * which is what "packed" means, so the reference's logical `(1, 32, 32)` A
 * granularity is carried by the bytes rather than by a broadcast.
 *
 * Tensors:
 *   a    [M, K] fp8_e4m3, contiguous, K-major;
 *   sfa  [M, K/128] int32, MN-major: stride[0] == 1, stride[1] >= align_up(M, 4)
 *        and a multiple of 4 — the layout DeepGEMM checks at
 *        csrc/utils/layout.hpp:120-129. Word w of row t holds the four ue8m0
 *        bytes of K blocks 4w..4w+3, little group first.
 *   b    [N, K] fp8_e4m3, contiguous, K-major;
 *   sfb  as the recipe names it above;
 *   d    [M, N] bf16 or f32, N-major, row stride a multiple of 32 bytes.
 * K must be a multiple of 128, because a word covers four 32-value groups.
 *
 * Returns D41F_OK, D41F_ERR_INVALID (null descriptor/data), D41F_ERR_UNSUPPORTED
 * (dtype or a recipe outside the two forms above), D41F_ERR_SHAPE (extent,
 * stride, K alignment or scale-factor layout), or D41F_ERR_BACKEND (no vendor
 * backend, or the vendor call threw). On failure `d41f_last_error()` names the
 * argument and the offending value.
 */
int32_t d41f_gemm_fp8_block_packed(const d41f_tensor *a, const d41f_tensor *sfa,
                                   const d41f_tensor *b, const d41f_tensor *sfb,
                                   d41f_tensor *d,
                                   int32_t recipe_gran_mn_a, int32_t recipe_gran_mn_b,
                                   int32_t recipe_gran_k, void *stream);

/* Host oracle for the packed entry: expands the words back to their exact f32
 * scales (the same bits `d41f_expand_sf_ue8m0` writes) and runs the block
 * oracle's dequantise-and-multiply, so a device run can diff the vendor kernel
 * against the arithmetic the f32 path performs. Always compiled. */
int32_t d41f_gemm_fp8_block_packed_ref(const d41f_tensor *a, const d41f_tensor *sfa,
                                       const d41f_tensor *b, const d41f_tensor *sfb,
                                       d41f_tensor *d,
                                       int32_t recipe_gran_mn_a, int32_t recipe_gran_mn_b,
                                       int32_t recipe_gran_k, void *stream);

/* ---------------------------------------------------------------------------
 * FlashMLA's two fused entries,
 * `fused_norm_rope_attn_rope_cast_fwd` (prefill) and `..._decode` (decode),
 * from vendor/FlashMLA/csrc/api/fused_norm_rope_attn_rope_cast_fwd.cpp:32 and
 * :190. They are one kernel family: RMSNorm on q, RoPE on q, sparse MLA
 * attention with an optional per-head sink, a *conjugate* RoPE on the last
 * rope_dim dims of the context, then a per-32 fp8 e4m3 cast whose scale factors
 * come back in DeepGEMM's packed-ue8m0, TMA-aligned, col-major layout. The list
 * of vendor `TORCH_CHECK`s in those two functions *is* the contract expressed
 * below; every one of them has a gate and a test.
 *
 * Shape vocabulary: h_q heads, wv_group_size = h_q / n_wv_group heads per WV
 * group, d_qk = d_v = 512, rope_dim = 64, sf granularity 32.
 *
 * Tensors, prefill (fused_norm_rope_attn_rope_cast_fwd):
 *   q               [s_q, h_q, d_qk] bf16. NOT normed, NOT roped, and in the
 *                   *permuted* layout: the h_q*d_qk values of one token are
 *                   ordered (d/16)*h_q*16 + h*16 + (d%16), i.e. 16 dims of
 *                   every head, then the next 16 dims of every head
 *                   (permute_q_b_proj/kernel.cu:3-8, `out_row_idx = ...`; and
 *                   `q.stride(1) == d_qk` at :107). stride[2] == 1, and
 *                   stride[1] == d_qk so only stride[0] may be padded.
 *   kv              [s_kv, 1, d_qk] bf16, the densified SWA window.
 *   indices         [s_q, 1, topk] i32, values in [0, s_kv); negative masks.
 *   attn_sink       [h_q] f32, optional (null = no sink).
 *   topk_length     [s_q] i32, optional (null = every row uses `topk`).
 *   token_positions [s_q] i32, the RoPE position of each query token.
 *   cos_sin_cache   [num_positions, rope_dim] f32, [0, rope_dim/2) = cos,
 *                   [rope_dim/2, rope_dim) = sin (kernel.cuh:561-562).
 *   out_fp8         [s_q, n_wv_group, wv_group_size*d_v] e4m3, contiguous. Per
 *                   token and group the value (h, d) sits at
 *                   (d/32)*32*wv_group_size + (h%wv_group_size)*32 + (d%32).
 *   out_sf          i32 words, shape [s_q, n_wv_group, wv_group_size*d_v/128]
 *                   with stride[0] == 1, stride[2] == align4(s_q) and
 *                   stride[1] == (wv_group_size*d_v/128) * align4(s_q) — the
 *                   exact view the vendor builds at :121-123 and asserts at
 *                   :125, so the caller's buffer is used in place. Byte
 *                   (h%wv_group_size) + (d/32)*wv_group_size of word
 *                   ((h%wv_group_size) + (d/32)*wv_group_size)/4 of that
 *                   (token, group) row holds the ue8m0 exponent of the 32-dim
 *                   block (kernel.cuh:791-793).
 *   lse             [s_q, h_q] f32, optional. The vendor also returns a
 *                   `max_logits` tensor; the prefill kernel does write it
 *                   (kernel.cuh:1011, `real_mi * ln2`, i.e. the max logit in
 *                   natural units, decode does not), but this ABI does not
 *                   carry one yet: nothing in the layer consumes it and adding
 *                   an output is an ABI change, not a wiring detail: a known
 *                   gap until a consumer needs it.
 *
 * Tensors, decode (fused_norm_rope_attn_rope_cast_decode) differ in the KV side:
 *   kv              [num_blocks, page_block_size, 1, bytes_per_token] e4m3,
 *                   bytes_per_token = 528 = 512 quantised dims + 16 ue8m0
 *                   scales, one scale per 32 dims (kv_cache_format.h:5-24);
 *                   the whole block must be contiguous (stride[1] == 528).
 *   indices         [s_q, topk] i32, flattened cache slot ids
 *                   (block*page_block_size + row); values >= num_blocks *
 *                   page_block_size, or negative, are masked.
 *   extra_kv / extra_indices / extra_topk_length: the V4.1-FP4 extra cache
 *                   (FP4 compressed cache). It exists on the layers whose
 *                   `compress_ratios` is non-zero (layer >= 2 here); layers 0/1
 *                   pass all three as null and have no compressed segment.
 *                   The vendor reads the two caches as one concatenated operand:
 *                   the `indices` slots first, then the `extra_indices` slots
 *                   (`kernel.cuh:1605-1615`) - a single softmax over both.
 *                   extra_kv        [num_blocks, 128/ratio, 1, bytes] u8.
 *                                   bytes is 288 for FP4 or 528 for the e4m3
 *                                   layout the SWA cache uses. A 288-byte row
 *                                   is 256 B of packed e2m1 values (two per
 *                                   byte, earlier element in the low nibble,
 *                                   cuda_fp4.h:63-71) followed by 32 B of
 *                                   e4m3 scales, one per 16 values
 *                                   (kv_cache_format.h:5-24). A 528-byte row is
 *                                   512 B e4m3 + 16 B ue8m0, one per 32 dims.
 *                   stride[1] == bytes and stride[0] % bytes ==
 *                                   0, i.e. the page is contiguous; the page is
 *                                   `128 / compress_ratio` tokens, so it is 64
 *                                   at ratio 2 and 128 at ratio 1 - not 128.
 *                                   LAYOUT OWNERSHIP: this header is the one
 *                                   definition of the 288-byte record. The
 *                                   writer (`d41f_fused_transform`'s e2m1 cache
 *                                   branch) must produce exactly these bytes, in
 *                                   this order and nibble order; it does not get
 *                                   to define a second layout. The reader (the
 *                                   fused decode kernel) consumes them. The
 *                                   earlier element of a pair is the low nibble
 *                                   and the later one the high nibble, so byte
 *                                   `i` stores elements `2i` (low) and `2i+1`
 *                                   (high). The scale is e4m3 (not ue8m0) and
 *                                   there are 32 of them, one per 16 values;
 *                                   256 + 32 = 288 B. A 528-byte FP8 row and a
 *                                   288-byte FP4 row cannot share one tensor.
 *                   extra_indices   [s_q, extra_topk] i32, the same flattened
 *                                   slot-id convention as `indices`, over the
 *                                   extra cache's own page geometry.
 *                                   extra_topk may be zero, but the vendor's
 *                                   gather4 groups the boundary at 8 rows, so
 *                                   when extra_kv is 288 B the *main* `indices`
 *                                   width must be a multiple of 8
 *                                   (kernel.cuh:1612).
 *                   extra_topk_length [s_q] i32, optional per-query count over
 *                                   extra_indices (null means extra_topk).
 *                   extra_kv and extra_indices are a pair: one without the
 *                   other is rejected. `extra_topk_length` may only appear with
 *                   the pair. Every one of these checks runs in
 *                   d41f_int_mla_decode_validate, so the host oracle and the
 *                   vendor binding reject the same calls.
 *                   The compressed row is produced by
 *                   `d41f_fused_transform`'s cache branch with cast_fmt e2m1,
 *                   num_per_channels 16, sf_format e4m3 (the same 288-byte
 *                   interleaved record), after the compressor's norm+rope.
 *
 * Scalars. `sm_scale` is the *base* softmax scale: the q-norm denominator is
 * folded into the score multiplier by the kernel (kernel.cuh:909-917), so a
 * reference must multiply logits by sm_scale*log2(e)*rsqrt(||q||^2/d_qk + eps)
 * rather than normalise q. `enable_q_norm == 0` skips that factor. The format
 * and layout flags are explicit arguments and are checked against the only
 * combination the kernel implements (`is_rope_neox_style == 0`,
 * `use_tma_aligned_col_major_sf == 1`, `round_sf == 1`, `use_packed_ue8m0 == 1`,
 * `num_per_channels == 32`, `d_v == 512`, `rope_dim == 64`, `h_q` in {64, 128},
 * h_kv == 1), so a wrong flag is a rejection, never a reinterpretation.
 * ------------------------------------------------------------------------- */

/* Fixed by the SM100 V4.1 kernel; carried here so a caller reads them once. */
#define D41F_MLA_HEAD_DIM 512
#define D41F_MLA_ROPE_DIM 64
#define D41F_MLA_SF_GRAN 32

typedef struct d41f_mla_prefill_fused_args {
    const d41f_tensor *q;
    const d41f_tensor *kv;
    const d41f_tensor *indices;
    const d41f_tensor *attn_sink;     /* optional */
    const d41f_tensor *topk_length;   /* optional */
    const d41f_tensor *token_positions;
    const d41f_tensor *cos_sin_cache;
    d41f_tensor *out_fp8;
    d41f_tensor *out_sf;
    d41f_tensor *lse;                 /* optional */
    float sm_scale;
    float rms_norm_eps;
    int32_t d_v;
    int32_t enable_q_norm;
    int32_t is_rope_neox_style;
    int32_t rope_dim;
    int32_t n_wv_group;
    int32_t num_per_channels;
    int32_t use_tma_aligned_col_major_sf;
    int32_t round_sf;
    int32_t use_packed_ue8m0;
} d41f_mla_prefill_fused_args;

typedef struct d41f_mla_decode_fused_args {
    const d41f_tensor *q;
    const d41f_tensor *kv;
    const d41f_tensor *indices;
    const d41f_tensor *attn_sink;          /* optional */
    const d41f_tensor *topk_length;        /* optional */
    const d41f_tensor *extra_kv;           /* optional; FP4 pair: null or 288/528-B rows */
    const d41f_tensor *extra_indices;      /* optional; FP4 pair with extra_kv */
    const d41f_tensor *extra_topk_length;  /* optional; per-query count over extra_indices */
    const d41f_tensor *token_positions;
    const d41f_tensor *cos_sin_cache;
    d41f_tensor *out_fp8;
    d41f_tensor *out_sf;
    d41f_tensor *lse;                      /* optional */
    float sm_scale;
    float rms_norm_eps;
    int32_t d_v;
    int32_t enable_q_norm;
    int32_t is_rope_neox_style;
    int32_t rope_dim;
    int32_t n_wv_group;
    int32_t num_per_channels;
    int32_t use_tma_aligned_col_major_sf;
    int32_t round_sf;
    int32_t use_packed_ue8m0;
} d41f_mla_decode_fused_args;

/* Fused prefill entry. Vendor build: calls
 * `fused_norm_rope_attn_rope_cast_fwd` through from_blob on the caller's
 * stream. Any other build: validates, then D41F_ERR_BACKEND.
 * Returns D41F_OK, D41F_ERR_INVALID, D41F_ERR_UNSUPPORTED, D41F_ERR_SHAPE or
 * D41F_ERR_BACKEND, with d41f_last_error() naming the argument and the value. */
const char *d41f_mla_original_owner(uint64_t *prefill, uint64_t *decode, uint64_t *sparse_without_lengths);
int32_t d41f_mla_prefill_fused(const d41f_mla_prefill_fused_args *args, void *stream);

/* Eager only: output descriptors borrow the original ATen allocations until
 * the matching handle is released on the same device and stream. Caller output
 * pointers must be null. */
int32_t d41f_mla_prefill_fused_owned(const d41f_mla_prefill_fused_args *args,
                                     void *stream, d41f_tensor outputs[3],
                                     uint64_t *handle);
int32_t d41f_mla_prefill_release_owned(uint64_t handle, void *stream);

/* Host oracle for the same call: f32/f64 arithmetic, no CUDA, no torch. It
 * reproduces the norm fold, both RoPEs, the sink and the fp8+sf cast. It does
 * not reproduce the MMA and split-block summation order (it accumulates in
 * double), the tensor core's fp8 saturation corner (unreachable once the scale
 * factor is right), or the max_logits output, which the vendor allocates and
 * never writes.
 */
int32_t d41f_mla_prefill_fused_ref(const d41f_mla_prefill_fused_args *args, void *stream);

/* Fused decode entry, same outputs; the KV comes from the paged
 * quantised cache instead of a dense bf16 window. */
int32_t d41f_mla_decode_fused(const d41f_mla_decode_fused_args *args, void *stream);
/* Model-private same-stream Torch capture bridge. Output descriptors borrow the
 * original ATen allocation until the matching handle is released. The legacy
 * output pointers must be null. An unrequested LSE descriptor is zeroed. */
int32_t d41f_mla_decode_fused_owned(const d41f_mla_decode_fused_args *args,
                                   void *stream, int32_t retain_lse,
                                   d41f_tensor outputs[3], uint64_t *handle);
int32_t d41f_mla_decode_release_owned(uint64_t handle, void *stream);

int32_t d41f_mla_decode_fused_ref(const d41f_mla_decode_fused_args *args, void *stream);
/* i64 is not in d41f_abi.h's dtype table (it stops at u8): the vendor's top-k
 * index tensor is int64 (`torch::kInt64`, csrc/apis/mega_gate.hpp:212), so the
 * library header extends the space by one value rather than narrowing the
 * vendor's contract. Only the MoE entries accept it. */
#define D41F_DTYPE_I64 7

/* Two ABI conventions the MoE entries share with the vendor's 1-D optional
 * vectors (`mask`, `bias`, `logical_count`): this ABI spells a length-N vector
 * as an [N, 1] 2-D descriptor, so the shared 2-D gate (last stride 1, row stride
 * covering the extent) applies unchanged. The vendor's own 1-D shape is noted
 * per field. */

/* ------------------------------------------------------------------------- *
 * The fused MoE gate, the fused MoE and the
 * symmetric buffer they share.
 *
 * Upstream: vendor/DeepGEMM/csrc/apis/mega_gate.hpp (bf16_mega_gate) and
 * csrc/apis/mega_moe.hpp (fp8_fp4_mega_moe / bf16_mega_moe), called from
 * deepinfer/model_executor/layers/mlp.py:398 and :549-559.
 *
 * The symmetric buffer is the failure mode this group exists to make
 * impossible: the MoE kernel receives a single raw byte range plus one base
 * pointer per rank, and every sub-tensor (activations, scale factors, top-k
 * indices, weights, ring buffers, signals) is carved out of it by arithmetic
 * inside the kernel. A buffer that is too small, or whose geometry disagrees
 * with the call, therefore does not fail as an allocation error -- it silently
 * reads and writes the wrong bytes, and the symptom surfaces as a GEMM
 * precision problem. So the handle below carries the geometry it was allocated
 * for, and `d41f_mega_moe` compares every geometry field against it before the
 * kernel is reached.
 * ------------------------------------------------------------------------- */

/* SM count of the SKU the buffer is sized for. The vendor reads this from the
 * live device (`get_num_sms_for_mega_moe`, heuristics/mega_moe.hpp:67); it is
 * an explicit input here so that the size formula is a pure host function and
 * can be pinned without a GPU. B200 = 148. A mismatch against the device the
 * kernel actually runs on changes the ring capacity, so the on-device parity
 * test re-derives the size with the device value and compares. */
#define D41F_MOE_SMS_B200 148

/* Buffer geometry. `num_experts` is the TOTAL expert count across ranks
 * (num_experts_per_rank * num_ranks); the vendor asserts
 * `num_experts % num_ranks == 0`.
 *
 * with_sf = 1 selects the MXFP8 path (fp8 activations and weights, ue8m0/int32
 * scale factors packed 4-per-int32), with_sf = 0 the BF16 path. It changes the
 * element width of every activation buffer AND whether the SF buffers exist at
 * all, i.e. it changes the byte count; the handle records it so a buffer
 * allocated for one path cannot be handed to the other. */
typedef struct d41f_sym_buffer_config {
    int32_t num_ranks;
    int32_t num_experts;
    int32_t num_max_tokens_per_rank;
    int32_t num_topk;
    int32_t hidden;
    int32_t intermediate_hidden;
    int32_t num_shared_experts;
    int32_t num_sms;
    int32_t with_sf;
} d41f_sym_buffer_config;

/* POD handle. No torch type crosses the ABI: `base` is a device pointer and
 * `num_bytes` is the exact byte count the vendor size function returns.
 *
 * Ownership: `base` is allocated by `d41f_sym_buffer_create` (cudaMalloc, 256-byte
 * aligned) and released only by `d41f_sym_buffer_destroy`. The caller owns the
 * handle struct itself (it may live on the stack) but must not free `base` by
 * any other route. `config` is the geometry it was created with and is never
 * written after create; `is_allocated` is 1 between create and destroy.
 *
 * All zero bytes means "not allocated" and is the only value `destroy` accepts
 * as a no-op. */
typedef struct d41f_sym_buffer {
    void *base;
    int64_t num_bytes;
    d41f_sym_buffer_config config;
    int32_t is_allocated;
} d41f_sym_buffer;

/* Exact byte count `create` would allocate for `config`. Pure host arithmetic:
 * no CUDA, no torch, no device. A port of
 * deep_gemm::mega::get_symm_buffer_size_for_mega_moe
 * (csrc/apis/mega_moe.hpp:36-92) and deep_gemm::layout::MegaMoEBuffer::
 * get_num_bytes (deep_gemm/include/deep_gemm/layout/mega_moe.cuh:345-456).
 * The on-device parity test pins this port against the vendor header.
 *
 * Returns D41F_OK, D41F_ERR_INVALID (null config/out), D41F_ERR_UNSUPPORTED
 * (with_sf outside {0,1}), or D41F_ERR_SHAPE (an extent that the vendor layout
 * cannot serve: non-positive, num_experts not divisible by num_ranks, hidden or
 * 2*intermediate_hidden not a multiple of 256, hidden/intermediate_hidden not a
 * multiple of 128 on the with_sf path, shared intermediate not 128-aligned).
 * On failure nothing is written. */
int32_t d41f_sym_buffer_size(const d41f_sym_buffer_config *config, int64_t *num_bytes,
                             void *stream);

/* Size + allocate. On D41F_OK `out` holds a live handle. On any failure `out` is
 * left exactly as the caller passed it (nothing written): the size is computed
 * and validated first, and cudaMalloc is only attempted once it succeeded. */
int32_t d41f_sym_buffer_create(const d41f_sym_buffer_config *config, d41f_sym_buffer *out,
                               void *stream);

/* Release `base` and zero the handle. A zeroed handle is a no-op success, so a
 * caller may destroy twice. Returns D41F_ERR_INVALID if `base` is null while
 * `is_allocated` says otherwise (a handle that was never created by
 * `d41f_sym_buffer_create`). */
int32_t d41f_sym_buffer_destroy(d41f_sym_buffer *buffer, void *stream);

/* Where the four input tensors live INSIDE the symmetric buffer.
 *
 * The MoE kernel does not read the caller's `x` / `x_sf` / `topk_idx` /
 * `topk_weights` descriptors: it slices those buffers out of `sym_buffer->base`
 * itself (csrc/apis/mega_moe.hpp:96-145 `slice_input_buffers`). The caller must
 * therefore write them into the buffer before the call, at exactly these byte
 * offsets. Getting them wrong is another silent-numbers failure, so this entry
 * exposes them instead of leaving the arithmetic to the caller.
 *
 * Offsets are bytes from `d41f_sym_buffer.base`. `sf_offset` is -1 (and
 * `sf_bytes` 0) when the buffer was created with with_sf = 0. Pure host
 * arithmetic: no device, no vendor build.
 */
typedef struct d41f_sym_buffer_inputs {
    int64_t token_offset;
    int64_t token_bytes;
    int64_t sf_offset;
    int64_t sf_bytes;
    int64_t topk_idx_offset;
    int64_t topk_idx_bytes;
    int64_t topk_weights_offset;
    int64_t topk_weights_bytes;
} d41f_sym_buffer_inputs;

int32_t d41f_sym_buffer_input_offsets(const d41f_sym_buffer_config *config,
                                      d41f_sym_buffer_inputs *out, void *stream);

/* Full original vendor shared L1 SF view, owned by the supplied SymBuffer. */
int32_t d41f_original_sym_moe_shared_sf(const d41f_sym_buffer *buffer,
                                       d41f_tensor *out, void *stream);

/* ------------------------------------------------------------------------- *
 * The fused gate. GEMM + sqrtsoftplus + bias + top-k + norm_topk_prob +
 * routed_scaling_factor + EPLB mapping + mask, as the vendor fuses it.
 * ------------------------------------------------------------------------- */

/* Every tensor is optional except x, weight and the two outputs; a null pointer
 * means "absent", exactly like the vendor's std::optional.
 *
 *   x                 [T, H]        bf16, contiguous
 *   weight            [E, H]       bf16, contiguous  (E = number of routed experts)
 *   bias              [E]          f32, optional -- bf16_mega_gate's `bias`,
 *                                  i.e. V4.1's e_score_correction_bias. It is
 *                                  added for RANKING only; the emitted weight is
 *                                  the unbiased score.
 *   mask              [T]          u8 (0/1), optional -- valid_token_mask. A
 *                                  masked-out token still gets a row; the vendor
 *                                  kernel skips it.
 *   to_physical_map   [E + S, dup] i32, optional -- the EPLB logical->physical
 *                                  map. Requires logical_count.
 *   logical_count     [E + S]      i32, optional. Must be present iff
 *                                  to_physical_map is.
 *   topk_idx          [T, K']       i64 out, contiguous; K' = K + S
 *   topk_weights      [T, K']       f32 out, contiguous
 *
 * S = num_shared_experts when shared_as_routed is set, else 0.
 *
 * `norm_topk_prob` is NOT a vendor argument: bf16_mega_gate always normalises
 * the emitted weights over the top-k sum ("the emitted weights are the unbiased
 * scores normalized over the top-k sum", csrc/apis/mega_gate.hpp:55-56). V4.1
 * sets norm_topk_prob=True (mlp.py:164-170 asserts it), so the ported entry
 * only accepts 1 and rejects 0 with D41F_ERR_UNSUPPORTED naming the field. The
 * negative case in the contract is therefore expressed as
 * norm_topk_prob=0 => rejection, and routed_scaling_factor=1.0 => wrong
 * numbers, not a wrong shape.
 */
typedef struct d41f_moe_gate_args {
    const d41f_tensor *x;
    const d41f_tensor *weight;
    const d41f_tensor *bias;
    const d41f_tensor *mask;
    const d41f_tensor *to_physical_map;
    const d41f_tensor *logical_count;
    d41f_tensor *topk_idx;
    d41f_tensor *topk_weights;
    int32_t num_topk;
    int32_t norm_topk_prob;
    int32_t ep_rank;
    int32_t shared_as_routed;
    int32_t num_shared_experts;
    float routed_scaling_factor;
} d41f_moe_gate_args;

/* Dispatches to deep_gemm::mega_gate::bf16_mega_gate. Vendor builds only; the
 * mock build validates and returns D41F_ERR_BACKEND.
 *
 * Returns D41F_OK, D41F_ERR_INVALID (null required pointer), D41F_ERR_SHAPE
 * (extent/stride/contiguity/layout), D41F_ERR_UNSUPPORTED (dtype, top-k range,
 * norm_topk_prob=0, shared_as_routed geometry, non-finite scale) or
 * D41F_ERR_BACKEND. Rejection writes nothing: all four outputs are untouched
 * until the vendor call is entered. */
int32_t d41f_moe_gate(const d41f_moe_gate_args *args, void *stream);
/* d41f_moe_gate for a batch with image rows: image_bias [experts] F32 ranks the
 * rows whose image_mask [tokens] u8 is 1 (DeepInfer's e_score_correction_bias_vl). */
int32_t d41f_moe_gate_image(const d41f_moe_gate_args *args, const d41f_tensor *image_bias,
    const d41f_tensor *image_mask, void *stream);
int32_t d41f_original_moe_eplb_step(d41f_tensor *expert_count, d41f_tensor *window,
    int32_t index, int64_t ep_comm, float *ratio, void *stream);
int32_t d41f_original_moe_gate(const d41f_moe_gate_args *args,
    const d41f_tensor *force_random, const d41f_tensor *image_bias,
    const d41f_tensor *image_mask, void *stream);

/* Host oracle, always compiled: fp32, same formula, host memory only.
 * tanh-free sqrtsoftplus: score = sqrt(softplus(x)) with
 * softplus(x) = log1p(exp(x)); ranking adds bias, the emitted weight is the
 * unbiased score normalised over the selected top-k and multiplied by
 * routed_scaling_factor. Ties keep the lower expert index.
 *
 * It processes EVERY expert of every token (no EPLB remap) so that it stays a
 * reference for the numerics; the vendor's remap and mask handling are
 * documented as the contract's difference. */
int32_t d41f_moe_gate_ref(const d41f_moe_gate_args *args, void *stream);

/* ------------------------------------------------------------------------- *
 * The fused MoE. routed + shared + swiglu + clamp + per-token cast.
 * ------------------------------------------------------------------------- */

typedef struct d41f_mega_moe_args {
    /* Activations. On the with_sf path x is fp8_e4m3 and x_sf is the per-token
     * scale-factor table; on the bf16 path x is bf16 and x_sf must be null. */
    const d41f_tensor *x;
    const d41f_tensor *x_sf;
    const d41f_tensor *topk_idx;     /* [T, K] i64 */
    const d41f_tensor *topk_weights; /* [T, K] f32 */
    const d41f_tensor *l1_weights;   /* [E, 2*I, H]  fp8 or bf16 */
    const d41f_tensor *l2_weights;   /* [E, H, I]    fp8 or bf16 */
    const d41f_tensor *shared_l1_weights; /* [2*S*I, H] optional */
    const d41f_tensor *shared_l2_weights; /* [H, S*I] optional */
    d41f_tensor *y;                  /* [T, H] bf16 out */
    /* The buffer. Must have been created for exactly this geometry, same rank,
     * same expert count, same top-k, same hidden sizes, same with_sf. */
    const d41f_sym_buffer *sym_buffer;
    /* Base address of the symmetric buffer on EVERY rank, indexed by rank_idx:
     * sym_buffer_ptrs[i] is the device address of rank i's buffer. The kernel
     * dereferences peers through this array, so it is not redundant with
     * sym_buffer->base -- it is the whole cross-rank contract.
     *
     * Invariants the entry enforces before dispatch:
     *   - num_sym_ranks == sym_buffer->config.num_ranks;
     *   - sym_buffer_ptrs is non-null;
     *   - sym_buffer_ptrs[rank_idx] == (int64_t)(intptr_t)sym_buffer->base.
     * The last one is what makes the failure mode impossible: a buffer whose
     * local base is not the one the kernel is told about would have the kernel
     * write the wrong range, and the symptom would look like a GEMM precision
     * problem rather than an addressing one. */
    const int64_t *sym_buffer_ptrs;
    int32_t num_sym_ranks;
    int32_t rank_idx;
    int32_t num_experts;   /* total across ranks, as in d41f_sym_buffer_config */
    int32_t num_topk;
    /* SwiGLU clamp: the vendor passes std::nullopt for "no clamp" and asserts
     * `activation_clamp >= 0` otherwise. A negative value here means absent. */
    float activation_clamp;
    int32_t fast_math;
} d41f_mega_moe_args;

/* Dispatches to deep_gemm::mega::fp8_fp4_mega_moe (with_sf) or bf16_mega_moe.
 * Vendor builds only; the mock build validates and returns D41F_ERR_BACKEND.
 *
 * The recipe is fixed to the vendor's only accepted triple, (1, 1, 32)
 * (mega_moe.hpp asserts `rm == 1 and rn == 1 and rk == 32`), and the activation
 * name to "swiglu" (it asserts `activation == "swiglu"`). Neither is an input:
 * accepting them would allow only values that are then rejected.
 *
 * Returns D41F_OK, D41F_ERR_INVALID (null pointer, or an unallocated handle),
 * D41F_ERR_SHAPE (a geometry that disagrees with the handle's, an extent the
 * vendor cannot serve, or a row count above num_max_tokens_per_rank) or
 * D41F_ERR_BACKEND. Rejection writes nothing; the kernel writes into
 * `sym_buffer->base` and `y` only after every check passed. */
int32_t d41f_mega_moe(const d41f_mega_moe_args *args, void *stream);

/* Host oracle, always compiled. Routed experts only for the experts the gate
 * selected (topk_idx), weighted by topk_weights, plus the shared expert when
 * present, swiglu with the optional clamp, then a per-token cast to bf16.
 * Accumulates in double; the activation is evaluated in double as well so the
 * oracle is not a source of tolerance. */
int32_t d41f_mega_moe_ref(const d41f_mega_moe_args *args, void *stream);

/* ------------------------------------------------------------------------- *
 * The weight scale factors. This layout is the contract.
 *
 * Source of truth: `d41f_int_sym_buffer_validate`'s sibling
 * `MegaMoeWeightSf` in models/dsv41f/b200x8/ds41f-weights/src/moe_layout.rs, which is a port of the vendor's
 * `check_sf_layout` (vendor/DeepGEMM/csrc/utils/layout.hpp:102-131) called with
 * (gran_mn, gran_k) = (1, 32) and `tma_stride_check = true` from
 * csrc/apis/mega_moe.hpp:200-205.
 *
 * One int32 word holds FOUR ue8m0 exponents, one per 32-value K group
 * (`gran_k * 4` = 128 values), so the last extent is k/128, not k/32.
 *
 * ROUTED weight scale factors are 3-D, `ndim == 3`:
 *   l1_weights_sf  shape [E, 2*I,  H/128]   stride [pitch*sf_k, 1, pitch]
 *   l2_weights_sf  shape [E,  H,    I/128]  stride [pitch*sf_k, 1, pitch]
 * with
 *   mn    = the weight's N extent (2*I for L1, H for L2),
 *   sf_k  = k/128  (H/128 for L1, I/128 for L2),
 *   pitch = stride[2] >= align(mn, 4) and pitch % 4 == 0,
 *   stride[0] == stride[2] * shape[2]   (exactly, not >=).
 *
 * SHARED weight scale factors are 2-D, `ndim == 2` -- the vendor passes
 * num_groups = std::nullopt for them, and check_sf_layout then asserts
 * `sf.dim() == num_groups + 2 == 2`:
 *   shared_l1_weights_sf  shape [2*S*I, H/128]    stride [1, pitch]
 *   shared_l2_weights_sf  shape [H,     S*I/128]  stride [1, pitch]
 *
 * The asymmetry (3-D routed, 2-D shared) is the vendor's, not an ABI choice;
 * it is written down here because getting it backwards produces a tensor the
 * kernel reads at the wrong stride, i.e. wrong numbers with no failure.
 *
 * TWO STRIDES ARE MN-MAJOR, i.e. stride[1] == 1 while stride[2] == pitch. That
 * is deliberate: TMA loads the scale factors MN-major, and `check_sf_layout`
 * asserts `stride(-2) == 1 or mn == 1`. A caller that hands a plain contiguous
 * [E, mn, sf_k] tensor (stride [mn*sf_k, sf_k, 1]) is REJECTED, because the
 * kernel would then read a transposed table.
 *
 * The MN direction is additionally interleaved by the UTCCP atom,
 *   p(m) = (m & 31) * 4 + ((m >> 5) & 3),
 * which is a *permutation of the words within a row* and therefore invisible to
 * every stride check: the validator cannot see it, so it is stated here and
 * pinned by the weight loader's invariants (dsv41f-weights/src/moe_layout.rs)
 * instead of being re-derived at this boundary.
 * ------------------------------------------------------------------------- */

/* k values covered by one int32 scale word (gran_k * 4). */
#define D41F_MOE_SF_K_VALUES_PER_WORD 128

/* ------------------------------------------------------------------------- *
 * Packed FP4 expert weights (the checkpoint's routed experts).
 *
 * The V4.1 checkpoint stores the routed experts as packed FP4:
 * `experts.E.w1.weight` is I8 `[I, H/2]` and `w1.scale` is per-row F8E8M0
 * `[I, H/32]` (ds41f-cli/src/audit.rs:385-393). The shared expert is FP8 with
 * 32x32 block scales instead, so the two weight kinds differ in BOTH dtype and
 * row-scale arrangement; `d41f_mega_moe_fp8` takes either.
 *
 * A packed weight is declared with `d41f_tensor.dtype = D41F_DTYPE_FP4` (value 4,
 * from d41f_abi.h) and an I8 payload:
 *
 *   l1_weights  [E, 2*I, H/2]  D41F_DTYPE_FP4, contiguous, K-major
 *   l2_weights  [E, H, I/2]    D41F_DTYPE_FP4, contiguous, K-major
 *
 * i.e. the LAST extent is halved and the K extent is the only one packed. Under
 * `D41F_DTYPE_FP8_E4M3` the same tensors are [E, 2*I, H] and [E, H, I]. The
 * vendor reads the packing off the scalar type: DeepGEMM spells "packed FP4" as
 * `constexpr auto kPackedFP4 = torch::kInt8` (vendor/DeepGEMM/csrc/utils/math.hpp:11)
 * and doubles the last extent to get the logical K
 * (csrc/utils/layout.hpp:57-63 get_logical_shape). A packed tensor with an
 * FP8 label, or an FP8 tensor with an FP4 label, is rejected rather than
 * reinterpreted -- the two differ by a factor of two in K, so a silent
 * reinterpretation would read half the weights.
 *
 * NIBBLE ORDER, pinned rather than re-derived (the weight loader already
 * settled this chain): within a payload byte the LOW nibble is the EARLIER k element.
 * vendor/TileLang/include/tl_templates/cuda/cuda_fp4.h:63-71 --
 * `fp4_e2_2_t::x()` returns `__x & 0x0F` and is commented "first fp4", while
 * `y()` returns `(__x >> 4) & 0x0F`, "second fp4", over `__nv_fp4x2_e2m1`.
 * So element k=2j is the low nibble of byte j and element k=2j+1 is the high
 * nibble. e2m1 decodes as sign(1) exponent(2, bias 1) mantissa(1): the finite
 * magnitudes are 0, 0.5, 1, 1.5, 2, 3, 4, 6.
 *
 * The nibble order is the one thing here that no stride or shape check can
 * confirm, so the on-device parity test measures it: it compares the kernel
 * against the oracle under both orders and prints
 * `MOE_SF nibble rule: low-first=<d> high-first=<d> chosen=<rule>`.
 *
 * Weight scale factors are the SAME for both dtypes: ue8m0, gran_k = 32,
 * `[E, mn, k/128]` int32, MN-major (the vendor passes the identical
 * check_sf_layout call for either, csrc/apis/mega_moe.hpp:200-205). Only the
 * weight payload's extent and dtype change.
 * ------------------------------------------------------------------------- */

/* The scale factors for one fp8/fp4 MoE call, plus the BLOCK_M the call uses.
 *
 * A SEPARATE struct, and a separate entry (d41f_mega_moe_fp8), for one reason:
 * d41f_mega_moe_args is mirrored by hand in other translation units
 * (ds41f-cli/src/layer0.rs declares its own #[repr(C)] copy), so growing it
 * silently reinterprets every field past the insertion point in already-built
 * callers. Keeping the validated bf16 struct byte-identical is worth one extra
 * entry point.
 *
 * All four tensors are required: the routed pair always, the shared pair
 * whenever the symmetric buffer carries shared experts (and absent otherwise).
 * The layout is the "weight scale factors" block above. */
typedef struct d41f_moe_weight_sf {
    const d41f_tensor *l1_weights_sf;        /* [E, 2*I, H/128] int32, 3-D */
    const d41f_tensor *l2_weights_sf;        /* [E, H, I/128]   int32, 3-D */
    const d41f_tensor *shared_l1_weights_sf; /* [2*S*I, H/128]  int32, 2-D */
    const d41f_tensor *shared_l2_weights_sf; /* [H, S*I/128]    int32, 2-D */
    /* The MoE kernel's BLOCK_M for this call. NOT free: it must equal
     * d41f_moe_block_m(...) for (num_ranks, num_experts,
     * num_max_tokens_per_rank, num_tokens, num_topk). It is an input rather than
     * an internal detail because `d41f_norm`'s `shared_sf_block_m` has to be the
     * SAME number: the shared scale-factor pages in the symmetric buffer are
     * addressed with BLOCK_M, so a norm that pages at 128 while the MoE reads at
     * 256 reads the wrong scale factors -- silently, and it surfaces as a
     * precision problem. Carrying the value makes the two sides comparable
     * instead of hoping they agree; d41f_mega_moe_fp8 recomputes it and rejects
     * any other value. */
    int32_t block_m;
} d41f_moe_weight_sf;

typedef struct d41f_moe_block_m_args {
    int32_t num_ranks;
    int32_t num_experts;              /* total across ranks */
    int32_t num_max_tokens_per_rank;
    int32_t num_topk;
    int32_t num_tokens;               /* the ACTUAL token count of the call */
    int32_t with_sf;                  /* selects the MXFP8FP4 heuristic path */
} d41f_moe_block_m_args;

/* The MoE kernel's BLOCK_M, as `deep_gemm::mega::get_block_m_for_mega_moe`
 * (csrc/apis/mega_moe.hpp:21-31, arithmetic in
 * csrc/jit_kernels/heuristics/mega_moe.hpp:88-110) computes it.
 *
 * This is the single source of truth for BOTH sides of the joint contract:
 * `d41f_mega_moe` recomputes it and rejects a mismatching `block_m`, and
 * `d41f_norm` calls this entry for its `shared_sf_block_m` rather than
 * reimplementing the heuristic. Pure host arithmetic, no device, no vendor build.
 *
 * Returns D41F_OK, D41F_ERR_INVALID (null pointer), D41F_ERR_SHAPE (a geometry
 * the vendor heuristic cannot serve) or D41F_ERR_UNSUPPORTED (with_sf outside
 * {0,1}). */
int32_t d41f_moe_block_m(const d41f_moe_block_m_args *args, int32_t *block_m, void *stream);

/* The fp8/fp4 fused MoE: same call as d41f_mega_moe plus the weight scale factors.
 * `args->sym_buffer` must have been created with with_sf = 1; d41f_mega_moe
 * itself refuses that buffer and names this entry, so the two never disagree
 * about which path a buffer belongs to.
 *
 * Returns D41F_OK, D41F_ERR_INVALID (null pointer, unallocated handle, or a
 * scale factor on the wrong side), D41F_ERR_SHAPE (any extent/stride,
 * including a scale-factor table that is not MN-major, or a block_m the
 * heuristic does not derive), D41F_ERR_UNSUPPORTED (a dtype the vendor cannot
 * take) or D41F_ERR_BACKEND. Rejection writes nothing. */
int32_t d41f_mega_moe_fp8(const d41f_mega_moe_args *args, const d41f_moe_weight_sf *weight_sf,
                          void *stream);

/* Same original kernel, after checking caller operands already alias all four
 * symmetric input views in the active model graph. No input staging copies. */
int32_t d41f_mega_moe_fp8_original_inputs(const d41f_mega_moe_args *args,
    const d41f_moe_weight_sf *weight_sf, const d41f_tensor *shared_sf,
    const d41f_tensor *expert_count, void *stream);
int32_t d41f_mega_moe_fp8_direct_inputs(const d41f_mega_moe_args *args,
                                       const d41f_moe_weight_sf *weight_sf, void *stream);

/* Host oracle for the fp8/fp4 path: dequantises the activations and both weight
 * matrices with the given scale factors, then runs the same routed + shared +
 * swiglu + clamp + cast as d41f_mega_moe_ref. Same arithmetic, so a parity
 * harness compares the kernel against it with the documented tolerance. */
int32_t d41f_mega_moe_fp8_ref(const d41f_mega_moe_args *args,
                              const d41f_moe_weight_sf *weight_sf, void *stream);

/* ------------------------------------------------------------------------- *
 * The standalone MXFP8 activation cast.
 *
 * Why it exists: the block GEMM takes A as fp8_e4m3 plus one ue8m0 block
 * scale per (1, 32), but the only casts in the pinned vendor tree are folded
 * inside fused kernels (FlashMLA's `fused_norm_rope_attn_rope_cast_*`, the
 * mega-MoE epilogue). The layer driver therefore had no legal first operand and
 * kept a private stopgap (`ds41f-cli/src/layer0.rs::cast_f32_to_mxfp8`,
 * now removed). This entry is that cast, with the conventions explicit.
 *
 * Arithmetic (all of it pinned to the upstream per-token cast,
 * linear.py:17-25 -> quant.py::ue8m0_exp_scale):
 *   for each row i and each 32-wide block b of that row
 *     amax  = max |src[i, 32b .. 32b+32)|                 (f32, over the stored
 *                                                          dtype's values)
 *     amax  = max(amax, 1e-4)                             (zero-block floor)
 *     E     = ceil(log2(amax / 448))                      (exact integer, the
 *                                                          (bits-1)>>23 macro)
 *     q     = cast_elem(src[i, j] * 2^-E)                 (e4m3, saturate 448)
 *     dequantised value = e4m3_to_f32(q) * 2^E
 * `2^-E` is the multiplier and `2^E` the scale, so the block scale is the
 * *dequantisation* factor: `src ~= fp8 * sf`, exactly the pair the block GEMM consumes.
 *
 * Parameters, all explicit (a caller cannot get a silent default):
 *   src           [rows, cols] f32 or bf16, row-major, last stride 1. The row
 *                 stride may carry a pad. bf16 input is read exactly, so the
 *                 amax is the one the vendor's bf16 activation would produce;
 *                 an f32 input is quantised as f32 and its scale can differ by
 *                 one exponent from the same values rounded to bf16 first.
 *   dst           [rows, cols] fp8_e4m3, contiguous, last stride 1 and row
 *                 stride == cols. This is the layout the block GEMM requires of its `a`
 *                 operand, so `dst` and `sf` can be handed to
 *                 `d41f_gemm_fp8_block` unchanged (a test does exactly that).
 *   sf            [rows, cols / block_k], dtype selected by `sf_packing`:
 *                 f32 (`D41F_SF_WORDS_F32`) = one dequantisation scale per
 *                 (1, block_k) block, the shape the block GEMM calls `sfa`; u8
 *                 (`D41F_SF_PACKED_UE8M0`) = one ue8m0 byte, the exponent of
 *                 that scale plus 127. Contiguous, last stride 1.
 *   block_k       must be `D41F_CAST_BLOCK_K` (32). The V4.1 granularity is a
 *                 constant of the recipe (linear.py:13-14), not a tunable: it is
 *                 an argument so a caller cannot *forget* it, and any other
 *                 value is rejected instead of reinterpreted.
 *   round_sf      `D41F_SF_ROUND_POW2` (1): the scale is rounded up to the next
 *                 power of two, `2^ceil(log2(amax/448))`. This is what V4.1
 *                 passes (`round_sf=True`, linear.py:22) and the only form
 *                 ue8m0 can carry. `D41F_SF_ROUND_EXACT` (0): the exact scale
 *                 `amax/448` is emitted, which is in general NOT a power of two.
 *                 A non-power-of-two scale is therefore not rejected on the f32
 *                 path: it is emitted verbatim, and the caller owns the fact
 *                 that `d41f_gemm_fp8_block`'s vendor path will truncate it to
 *                 its exponent (the truncation the block GEMM's header
 *                 documents). On the packed path it IS rejected up front with
 *                 D41F_ERR_UNSUPPORTED: a ue8m0 byte cannot represent it, and
 *                 emitting a rounded byte next to an unrounded f32 word would
 *                 make the two outputs disagree about what the block scale is.
 *   elem_rounding `D41F_ELEM_ROUND_RNE` (1): nearest, ties to even; this is the
 *                 vendor conversion (`__NV_SATFINITE`, RNE), and the only mode
 *                 V4.1 uses. `D41F_ELEM_ROUND_RTZ` (0): truncate toward zero on
 *                 the e4m3 grid, for callers that need the other convention; it
 *                 changes values (a test pins one element where it does).
 *   sf_packing    `D41F_SF_WORDS_F32` (0) or `D41F_SF_PACKED_UE8M0` (1), and it
 *                 must agree with the `sf` descriptor's dtype, so a descriptor
 *                 cannot be read under the other convention.
 *
 * Host-only, and honestly so: the pinned vendor tree has no standalone cast
 * entry to bind (DeepGEMM's per-token cast lives in its Python/TileLang layer,
 * which is not vendored; `csrc/apis/` exposes GEMMs, the MoE family and the
 * layout transforms, and the cast only appears folded inside those kernels). So
 * `d41f_cast_fp8_block` is implemented by the always-compiled host reference,
 * not by a vendor translation unit; `d41f_cast_fp8_block_ref` is the same
 * function under the naming convention the other library groups use, so a future
 * device implementation can take over the dispatching symbol without changing
 * a caller. Both read and write HOST memory: a device pointer is not a legal
 * argument to either in this revision.
 *
 * Returns D41F_OK, D41F_ERR_INVALID (null descriptor or null data),
 * D41F_ERR_UNSUPPORTED (dtype outside the table above, a block_k other than 32,
 * a rounding/packing word outside the table, or packed scales with an exact
 * non-power-of-two scale) or D41F_ERR_SHAPE (rank, extents, strides, cols not a
 * multiple of block_k, sf extents). On failure nothing is written and
 * `d41f_last_error()` names the argument and the offending value.
 *
 * No accumulation happens here, so this entry is bit-exact by construction: the
 * host reference and any future device kernel must produce the same bytes, and
 * the tests compare bytes, not tolerances.
 * ------------------------------------------------------------------------- */

/* The scale-factor block width of the V4.1 recipe (linear.py:13-14). */
#define D41F_CAST_BLOCK_K 32

/* `round_sf`: how the per-block scale is chosen. */
#define D41F_SF_ROUND_EXACT 0 /* sf = amax / 448, arbitrary f32, f32 words only */
#define D41F_SF_ROUND_POW2 1  /* sf = 2^ceil(log2(amax/448)), the ue8m0 rule */

/* `elem_rounding`: how a scaled magnitude lands on the e4m3 grid. */
#define D41F_ELEM_ROUND_RTZ 0 /* toward zero */
#define D41F_ELEM_ROUND_RNE 1 /* nearest, ties to even; the vendor conversion */

/* `sf_packing`: how the block scales cross back. */
#define D41F_SF_WORDS_F32 0    /* one f32 per block; the block GEMM's sfa shape */
#define D41F_SF_PACKED_UE8M0 1 /* one u8 per block: exponent(sf) + 127 */

int32_t d41f_cast_fp8_block(const d41f_tensor *src, d41f_tensor *dst, d41f_tensor *sf,
                            int32_t block_k, int32_t round_sf, int32_t elem_rounding,
                            int32_t sf_packing, void *stream);

/* The same arithmetic, under the host-oracle name. Identical to the dispatching
 * symbol in this revision (there is no vendor cast to dispatch to); it exists so
 * a device implementation can take over `d41f_cast_fp8_block` later while the
 * host path keeps its name. */
int32_t d41f_cast_fp8_block_ref(const d41f_tensor *src, d41f_tensor *dst, d41f_tensor *sf,
                                int32_t block_k, int32_t round_sf, int32_t elem_rounding,
                                int32_t sf_packing, void *stream);

/* ===========================================================================
 * The device-side ue8m0 -> f32 scale-table expansion.
 *
 * WHY IT EXISTS. The fused normalisation (`d41f_norm`, variant 12/13) and
 * the einsum (`d41f_fp8_einsum`) emit their block scales in the packed ue8m0
 * byte form the reference produces, because that is the form the reference's own kernels
 * consume. The layer's block GEMM, however, takes `sfa` as a row-major f32
 * table of 2^(e-127) values; DeepGEMM then packs those f32 scales back into
 * ue8m0 words on the device (`vendor/DeepGEMM/csrc/apis/layout.hpp:48-50` ->
 * `get_mn_major_tma_aligned_packed_ue8m0_tensor`). The port reproduced that
 * round trip on the host: read the packed bytes back, expand them to f32, upload
 * the f32 table, and let the GEMM pack it again. The representation change is
 * real, so the table cannot simply be aliased; the copy is not, so the change
 * belongs on the device.
 *
 * This entry performs exactly the host conversion the drivers used to perform,
 * on device memory, so the descriptor the GEMM consumes is byte-identical to the
 * old uploaded table and no arithmetic moves. The mapping is total and exact:
 *   byte 0x00            -> 2^-127, the one subnormal value (bits 0x00400000)
 *   bytes 0x01..0xfe     -> 2^(b-127), bits b << 23 (every one is exact)
 *   byte 0xff            -> NaN, bits 0x7fc00000 (the ue8m0 sentinel; the port's
 *                           host conversion maps it to `f32::NAN` and this entry
 *                           reproduces those bits, so the table stays identical)
 * No rounding, no arithmetic, no accumulation: this is a format change, so the
 * host reference and the device kernel must agree bit for bit and the tests
 * compare bytes.
 *
 * TWO SOURCE LAYOUTS, because the two producers in the step differ:
 *   * `D41F_DTYPE_U8`, `src [rows, 4*words]` contiguous, row stride `4*words`.
 *     This is the fused normalisation's row-major packed scale table (s3/s5,
 *     s8/s10 and the FFN norm); one byte per 32-value K block.
 *   * `D41F_DTYPE_I32`, `src [rows, words]` with any non-negative element
 *     strides. This is the einsum's `sfd` / FlashMLA's `out_sf`, whose storage
 *     span is the kernel's column-major `[word][token]` view; four ue8m0 bytes
 *     per word, little endian, one word per four consecutive K blocks. The
 *     drivers used to gather the logical words on the host and expand them byte
 *     by byte; this entry addresses the same logical words through the
 *     descriptor's strides and performs the same expansion, so the column-major
 *     storage is never copied or transposed.
 *
 * `dst` is always `[rows, 4*words]` f32, contiguous, row stride `4*words`: the
 * exact shape the block GEMM calls `sfa`.
 *
 * Returns D41F_OK, D41F_ERR_INVALID (null descriptor/data, negative stride),
 * D41F_ERR_UNSUPPORTED (a source dtype other than u8/i32) or D41F_ERR_SHAPE
 * (rank, extents, dst dtype/strides, or a u8 source that is not contiguous). On
 * failure nothing is written and `d41f_last_error()` names the argument and the
 * value.
 *
 * DEVICE BODY. `csrc/cuda/w5_sf_expand_cuda.cu` defines the dispatching symbol
 * when DS41F_WITH_CUDA_OPS=1; the always-compiled `d41f_lib_ops.cpp` supplies
 * the host reference and the fallback definition for host/mock builds. The
 * argument gate is one function (`d41f_int_sf_expand_validate`) shared by both,
 * so a rejection is identical on either path.
 * ------------------------------------------------------------------------- */

int32_t d41f_expand_sf_ue8m0(const d41f_tensor *src, d41f_tensor *dst, void *stream);

/* The same conversion, under the host-oracle name. It reads and writes HOST
 * memory; a device pointer is not a legal argument. */
int32_t d41f_expand_sf_ue8m0_ref(const d41f_tensor *src, d41f_tensor *dst, void *stream);

/* Argument gate shared by the host reference and the CUDA launcher. On success
 * `*rows` and `*words` hold the logical extents the conversion walks. */
extern "C" int32_t d41f_int_sf_expand_validate(const d41f_tensor *src, const d41f_tensor *dst,
                                               int64_t *rows, int64_t *words);

/* ===========================================================================
 * GD7 T1: the packed-scale companion of the expansion above.
 *
 * `d41f_expand_sf_ue8m0` re-spells the norm's row-major ue8m0 bytes as the f32
 * table the block GEMM's `sfa` used to be. `d41f_gemm_fp8_block_packed` takes the
 * MN-major int32 word table instead, and this entry produces exactly that table
 * from the same bytes: four consecutive ue8m0 bytes of one token become one
 * little-endian word, and word w of token t lands at element
 * `w * align_up(rows, 4) + t` of the destination span (the vendor's TMA-aligned
 * MN-major layout, csrc/utils/layout.hpp:120-129).
 *
 * The byte relation to the f32 path is exact and is the reason the GEMM output
 * does not move: for every byte b the vendor accepts, the expansion writes
 * `b << 23` and the vendor's pack reads back `(b << 23) >> 23 == b`, so this
 * entry's word is the word DeepGEMM would have computed itself. Bytes 0x00 and
 * 0xff are copied verbatim as well; their f32 forms are not normal powers of two
 * and the vendor's pack trap would have rejected them, so no call that reaches a
 * kernel depends on those two cases.
 *
 *   src  D41F_DTYPE_U8, [rows, words*4], contiguous, one ue8m0 byte per
 *        32-value K block of each row (the fused norm's row-major table);
 *   dst  D41F_DTYPE_I32, [rows, words], stride[0] == 1, stride[1] >=
 *        align_up(rows, 4) and a multiple of 4 (the packed GEMM's `sfa`).
 *
 * Returns D41F_OK, D41F_ERR_INVALID (null descriptor/data), D41F_ERR_UNSUPPORTED
 * (a source dtype other than u8) or D41F_ERR_SHAPE (rank, extents, strides, a
 * non-contiguous source, or a source whose last extent is not a multiple of 4).
 *
 * DEVICE BODY. `csrc/cuda/w7_pack_sf_cuda.cu` defines the dispatching symbol when
 * DS41F_WITH_CUDA_OPS=1; `d41f_lib_ops.cpp` supplies the host reference and the
 * fallback definition for host/mock builds. The argument gate
 * (`d41f_int_sf_pack_validate`) is shared by both, so a rejection is identical on
 * either path.
 * ------------------------------------------------------------------------- */

int32_t d41f_pack_sf_ue8m0(const d41f_tensor *src, d41f_tensor *dst, void *stream);

/* The same conversion, under the host-oracle name. Reads and writes HOST memory. */
int32_t d41f_pack_sf_ue8m0_ref(const d41f_tensor *src, d41f_tensor *dst, void *stream);

/* Argument gate shared by the host reference and the CUDA launcher. On success
 * `*rows` and `*words` hold the logical extents the conversion walks. */
extern "C" int32_t d41f_int_sf_pack_validate(const d41f_tensor *src, const d41f_tensor *dst,
                                             int64_t *rows, int64_t *words);

/* ===========================================================================
 * Vision: the biased bf16 GEMM, and the missing aligner activation.
 *
 * Two entries the vision tower needs and the ABI did not have.
 *
 * 1. d41f_gemm_nt_bf16_bias -- the bf16 GEMM of d41f_abi.h:81 plus an optional
 *    bias, because upstream sends every *biased* projection through
 *    `torch.addmm(bias, x, w.T)` and only the un-biased ones through
 *    `deep_gemm.bf16_gemm_nt`:
 *
 *      deepinfer/model_executor/models/vision_encoder/vit.py:37-51 `_linear`
 *        :39-40  bias is not None -> torch.addmm(bias, x, w.T)
 *        :41-47  else           -> deep_gemm.bf16_gemm_nt
 *      call sites: patch embed vit.py:76 (F.linear with its bias), qkv
 *                  vit.py:100, attn proj vit.py:123, and the two aligner
 *                  layers mlp_projector.py:17 and :22 (nn.Linear, bias=True).
 *
 *    EPILOGUE ORDER, and where it comes from. The bias is added to the f32
 *    accumulator and the *sum* is rounded to bf16 once:
 *
 *      d[i, j] = bf16_rne( f32_sum_k(a[i, k] * b[j, k]) + f32(bias[j]) )
 *
 *    Evidence, in the order it was checked:
 *      a. Upstream materialises no f32 intermediate: bias, x and w.T are all
 *         bf16 and torch.addmm returns bf16, so the only conversion in the
 *         expression is the final one and the bias is an input to that single
 *         reduction.
 *      b. ATen carries a fused bias GEMM for exactly this shape, and it keeps
 *         alpha in the *opmath* type with a bf16 bias and a bf16 result:
 *         `ATen/cuda/CUDABlas.h:94 gemm_and_bias(...)` (opmath_type<Dtype>
 *         alpha_val, const Dtype* bias, Dtype* result_ptr). The bias lands in
 *         the cuBLASLt epilogue on the 32-bit accumulator, before the store
 *         converts to the output type; there is no bf16 product to add it to
 *         afterwards.
 *      c. The original note on this gap says a separate bias add would cost
 *         "one more bf16 rounding", which is only true of the fused order.
 *      d. The order is then pinned by a red test rather than by convention:
 *         `bias_is_added_before_the_bf16_rounding` in src/d41f_lib.rs uses a
 *         GEMM whose exact f32 sum sits on a bf16 tie, where adding the bias to
 *         the *rounded* output gives 1.0 and the fused order gives 1.0078125.
 *         An implementation that rounds first cannot pass that test and
 *         `bias_null_forwards_to_the_plain_gemm` at the same time.
 *
 *    Shapes and layout: a [M, K] bf16, b [N, K] bf16, bias [N] bf16 or NULL,
 *    d [M, N] bf16. Both operands are K-major and contiguous (stride[1] == 1,
 *    stride[0] == the row extent) and d is N-major with tight rows (stride[1]
 *    == 1, stride[0] == N), which is what the vision tower holds: torch.addmm
 *    returns a fresh contiguous result (vit.py:40), and the no-bias path's
 *    padded-row trick (vit.py:42-46) is not part of this entry.
 *
 *    bias == NULL is not "a bias of zeros": it IS the existing entry. The
 *    dispatching symbol forwards to d41f_gemm_nt_bf16 verbatim, so its output
 *    is byte-for-byte that entry's output by construction rather than by a
 *    parallel path that happens to agree.
 *
 *    TWO SOURCES, chosen by `bias`, and the choice mirrors upstream's own split
 *    (vit.py:39-47):
 *
 *      bias == NULL -> d41f_gemm_nt_bf16, i.e. DeepGEMM's bf16_gemm_nt.
 *      bias != NULL -> at::addmm(bias, a, b.T), the same call upstream makes at
 *                      vit.py:40, i.e. cuBLASLt with the BIAS epilogue: f32
 *                      accumulation, bias on the accumulator, one cast to bf16.
 *
 *    Why the bias path is not DeepGEMM: the pinned tree has no bias epilogue.
 *    `vendor/DeepGEMM/csrc/apis/epilogue_class.hpp` registers Identity / Alpha /
 *    FP8CastWithClamp / BF16StochasticRounding only; its cuBLASLt wrapper
 *    (`csrc/jit_kernels/impls/smxx_cublaslt.hpp`, `call_cublaslt_api`) sets
 *    neither CUBLASLT_MATMUL_DESC_BIAS_POINTER nor CUBLASLT_EPILOGUE_BIAS; and
 *    `bf16_gemm_nt`'s `c` argument is a full [M, N] accumulate matrix, not a
 *    broadcast per-column bias. ATen's fused path, on the other hand, is exactly
 *    the shape here: `ATen/cuda/CUDABlas.h:94 gemm_and_bias` takes alpha in the
 *    opmath type with a bf16 bias and a bf16 result.
 *
 *    KNOWN TWO-SOURCE DIFFERENCE, stated on purpose: the two paths do not share
 *    a summation order, so for the same (M, N, K) their bf16 outputs are NOT
 *    guaranteed to agree. Two on-device tests bound this:
 *    `cuda_parity_bf16_gemm_bias_zero_matches_the_null_bias_path` (bias == 0
 *    must be byte-for-byte the NULL path) and
 *    `cuda_parity_bf16_gemm_bias_nonzero_matches_the_host_reference` (bias != 0
 *    against the oracle, one bf16 output quantum).
 *
 *    Returns D41F_OK, D41F_ERR_INVALID (a null a/b/d, or null data),
 *    D41F_ERR_UNSUPPORTED (a dtype outside the table) or D41F_ERR_SHAPE (rank,
 *    extents, strides or bias length). On failure nothing is written and
 *    d41f_last_error() names the argument and the offending value. In a build
 *    without a device backend, a non-NULL bias reports D41F_ERR_BACKEND: the
 *    host arithmetic lives in d41f_gemm_nt_bf16_bias_ref, not in the
 *    dispatching symbol.
 * ------------------------------------------------------------------------- */

int32_t d41f_gemm_nt_bf16_bias(const d41f_tensor *a, const d41f_tensor *b,
                               const d41f_tensor *bias, d41f_tensor *d, void *stream);

/* The host oracle for the same contract: a double-precision reduction over K
 * (so the oracle does not round where the kernel accumulates in f32), then the
 * bias, then one round-to-nearest-even to bf16. Runs anywhere, needs no CUDA
 * and no torch, and is what the sandbox tests and the on-device parity test compare
 * against. Reads and writes HOST memory. */
int32_t d41f_gemm_nt_bf16_bias_ref(const d41f_tensor *a, const d41f_tensor *b,
                                   const d41f_tensor *bias, d41f_tensor *d, void *stream);

/* ---------------------------------------------------------------------------
 * d41f_gelu -- the aligner's activation.
 *
 * THE VARIANT. Upstream is `nn.GELU()` with the module default
 * `approximate='none'` (mlp_projector.py:19 in the depth loop and :21 for the
 * last layer; MlpProjector.layers is nn.Sequential(Linear, GELU), depth == 2
 * for V4.1, so exactly one GELU runs, at index 1). `nn.GELU()` defaults to
 * approximate='none', i.e. the *erf* form, not the tanh approximation:
 *
 *     y = 0.5 * x * (1 + erf(x / sqrt(2)))
 *
 * The formula is written out because the two forms differ by up to ~3e-4 in
 * absolute value around |x| ~ 2, which is far below one bf16 ulp there
 * (~8e-3) but not below it for every input: the test
 * `the_erf_and_tanh_variants_differ_on_the_bf16_grid` counts the bf16 inputs in
 * [-8, 8] where the two *rounded* results actually differ, so "the wrong
 * variant" is a measurable red instead of a claim.
 *
 * ARITHMETIC: the input is decoded exactly to f32 (bf16 -> f32 is exact), the
 * formula is evaluated in f32 in the operation order PyTorch's GELU kernel
 * uses for a bf16 tensor (opmath_type<BFloat16> == float; calc_gelu computes
 * x * 0.5 * (1 + erf(x * M_SQRT1_2)) with the f32 erf), and the result is
 * rounded to bf16 once, nearest even.
 *
 * IN-PLACE OR NOT: out of place. y is a separate buffer and x->data == y->data
 * is rejected with D41F_ERR_INVALID. Reasons: (a) upstream nn.GELU() is out of
 * place, so accepting an alias would be a different memory contract than the
 * one being ported; (b) the device path materialises an f32 temporary, so
 * aliasing would work in one build and not the other; (c) the aligner feeds
 * the next Linear immediately, so the output buffer exists anyway
 * (mlp_projector.py:19-22).
 *
 * Shapes: x and y have the same shape (rank 1..4), both bf16, both contiguous
 * (stride[i] == the product of the following extents, last stride 1). The
 * aligner's tensors are nn.Linear outputs, which are contiguous; a padded row
 * stride is rejected rather than silently ignored.
 *
 * Returns D41F_OK, D41F_ERR_INVALID (null descriptor or data, aliased buffers),
 * D41F_ERR_UNSUPPORTED (a dtype other than bf16) or D41F_ERR_SHAPE (rank,
 * extent or stride). d41f_gelu_ref is the host oracle for the same contract.
 * ------------------------------------------------------------------------- */

int32_t d41f_gelu(const d41f_tensor *x, d41f_tensor *y, void *stream);
int32_t d41f_gelu_ref(const d41f_tensor *x, d41f_tensor *y, void *stream);

/* ---------------------------------------------------------------------------
 * The mHC prenorm GEMM, `tf32_hc_prenorm_gemm`.
 *
 * WHY IT EXISTS. `d41f_mhc_reduce_partials_and_rmsnorm` (d41f_abi_mhc.h)
 * consumes the split-K partial sums of one GEMM plus one per-token sum of
 * squares. Nothing in the ABI produced them, so the mHC pre chain could not get
 * past `expand_to_mhc`. Upstream produces them with
 * `deep_gemm.tf32_hc_prenorm_gemm` (deepinfer mhc_ops.py:105-118), bound here:
 * vendor/DeepGEMM/csrc/apis/hyperconnection.hpp:10-51, which dispatches to
 * csrc/jit_kernels/impls/sm90_tf32_hc_prenorm_gemm.hpp or
 * .../sm100_tf32_hc_prenorm_gemm.hpp.
 *
 * THE OPERANDS, in upstream's roles:
 *   a   [tokens, k] bf16, K-major (stride[1] == 1). The expanded trunk flattened
 *       back to one row per token: `a[t, :]` holds the `hc_mult * hidden` = 20480
 *       values of token t (mhc_ops.py expands [n, H] to [n, 4, H] and the GEMM
 *       reads it as [n, 4*H]). Rows may be padded (stride[0] >= k).
 *   fn  [cols, k] f32, K-major. The norm weight folded into the mix matrix
 *       (`fn` upstream, shape (hc_mult*3, hc_mult*H) = (24, 20480)); rows may be
 *       padded. `cols` is the vendor's `n`.
 *
 * THE OUTPUTS, and why they are parameters rather than assumptions:
 *   out_mul_splitted  f32, one partial sum per (split, token, fn row):
 *                     out[s, t, c] = sum_{kk in split s} a[t, kk] * fn[c, kk]
 *   sqrsum_splitted   f32, one sum of squares per (split, token):
 *                     sqr[s, t] = sum_{kk in split s} a[t, kk]^2
 * The mHC consumer reads `out_mul_splitted [16, n, 1, 24]` and
 * `sqrsum_splitted [16, n, 1]` and sums the splits itself (d41f_abi_mhc.h). The split count and the rank of those two
 * descriptors therefore travel as EXPLICIT arguments:
 *
 *   num_splits     the number of partials written, S. Validated against
 *                  out_mul_splitted->shape[0] and sqrsum_splitted->shape[0], so
 *                  a caller cannot declare 16 and hand over 8 buffers.
 *   splits_layout  which spelling of the same bytes is in use:
 *                    D41F_HC_SPLITS_LAYOUT_SMN   partials [S, tokens, cols],
 *                                                sqrsum [S, tokens]
 *                    D41F_HC_SPLITS_LAYOUT_SM1N  partials [S, tokens, 1, cols],
 *                                                sqrsum [S, tokens, 1]
 *                  SM1N is the mHC consumer's spelling; the middle extent must
 *                  be exactly 1. The vendor takes rank 3 / rank 2 only
 *                  (`get_shape<3>(d)`, `get_shape<2>(sqr_sum)`), so the vendor
 *                  binding folds SM1N onto SMN over the same pointer.
 *
 * THE K PARTITION. Split s owns one block of an even partition of K into
 * `num_splits` runs of D41F_HC_PRENORM_K_BLOCK = 64 elements (the vendor's
 * `block_k`):
 *
 *   blocks_per_split = (k / 64) / num_splits;  split s covers
 *   [s * blocks_per_split * 64, (s + 1) * blocks_per_split * 64)
 *
 * This is NARROWER than the vendor kernel, which spreads a remainder over the
 * first few splits (`kNumKBlocksPerSplit` + `kRemainKBlocks` in the .cuh). The
 * entry rejects a K that does not divide evenly, because a remainder partition
 * makes a partial's magnitude depend on its index while the consumer's epilogue
 * only ever adds the partials up; an uneven split would be a silent change of
 * the summation tree. k = 20480 with S = 16 gives 20 blocks per split, the V4.1
 * case. (`(k/64) % S == 0` implies `k % S == 0`, so this rule rejects every K
 * the plainer "K divisible by the split count" rule would, and more.)
 *
 * WHAT THE CONSUMER DOES WITH THEM (the cross-entry property; this entry stops
 * at the partials):
 *
 *   out[t, c] = (sum_s out[s, t, c]) * rsqrt(sum_s sqr[s, t] / 20480 + 1e-20)
 *
 * i.e. the RMSNorm is over the whole 4-path trunk and the norm weight is
 * already inside `fn`. `sqr` is the sum of squares of A widened to f32, not of
 * the f32 `fn` operand.
 *
 * ARITHMETIC. The multiply is a tf32 tensor-core multiply: `fn` (f32) is an
 * unconverted TMA feed into the MMA, so the tensor core uses only its top 19
 * bits, i.e. `fn` is TRUNCATED to a 10-bit mantissa (not rounded: nothing in the
 * vendor path applies a `cvt.rn.tf32.f32`). `a` is bf16, whose 8 mantissa bits
 * are already representable in tf32, so it is exact -- the quantization is
 * `fn`-only. The host oracle models exactly this; a caller comparing against a plain f64 dot
 * will see the quantization noise (4.5e-3 relative on the V4.1 fixture, measured
 * on the device), which is the entry's arithmetic, not an error.
 *
 * OTHER GATES (all before the first write):
 *   - a bf16, fn f32, both outputs f32 (the vendor asserts exactly that);
 *   - cols > 0, cols % 8 == 0, cols <= 32 -- the intersection of sm90's
 *     `n <= 32` and sm100's `n <= 128` asserts. V4.1 needs 24;
 *   - k > 0, k % 64 == 0, (k/64) % num_splits == 0, num_splits >= 1, tokens > 0;
 *   - the two outputs are fully contiguous (row stride == cols, split stride ==
 *     tokens * cols), which is what the mHC consumer's [16, n, 1, 24] is; the
 *     vendor additionally requires a contiguous batch (`major_check`).
 *
 * RETURNS D41F_OK, D41F_ERR_INVALID (null descriptor or data),
 * D41F_ERR_UNSUPPORTED (dtype, or a splits_layout other than the two above),
 * D41F_ERR_SHAPE (rank, extent, stride, cols or the K partition), or
 * D41F_ERR_BACKEND (no vendor backend in this build, or the vendor call threw).
 * On failure nothing is written and d41f_last_error() names the argument.
 * ------------------------------------------------------------------------- */

/* The vendor's `block_k`: the granularity of the K partition above. */
#define D41F_HC_PRENORM_K_BLOCK 64

/* The split count `d41f_mhc_reduce_partials_and_rmsnorm` bakes in
 * (d41f_abi_mhc.h: `out_mul_splitted [16, n, 1, 24]`). A caller on the mHC path
 * must pass this; any other value produces partials the reduce entry cannot
 * read, and it says so with a shape error naming out_mul_splitted. */
#define D41F_HC_PRENORM_MHC_SPLITS 16

/* Layout tags for `splits_layout`; see the block comment above. */
#define D41F_HC_SPLITS_LAYOUT_SMN 0
#define D41F_HC_SPLITS_LAYOUT_SM1N 1

/* How the f32 `fn` operand is quantized to tf32 before the multiply. The entry
 * itself always does what the hardware does with an unconverted operand --
 * truncate the low 13 mantissa bits -- and `d41f_hc_prenorm_gemm_ref` models
 * exactly that. The two tags exist for the diagnostic oracle
 * `d41f_int_hc_prenorm_gemm_ref_rounding`, so a device run can report which rule
 * the device applies instead of asserting one. */
#define D41F_HC_TF32_TRUNCATE 0
#define D41F_HC_TF32_ROUND_NEAREST 1

int32_t d41f_hc_prenorm_gemm(const d41f_tensor *a, const d41f_tensor *fn,
                             d41f_tensor *out_mul_splitted, d41f_tensor *sqrsum_splitted,
                             int32_t num_splits, int32_t splits_layout, void *stream);

/* Host oracle: same contract, including the tf32 quantization of `fn`, double
 * accumulation within each split and one f32 rounding per partial, so the oracle
 * is never the source of a tolerance. Runs anywhere (no CUDA, no torch) and is
 * what the sandbox tests and the on-device parity test compare against. Reads and
 * writes HOST memory.
 *
 * The quantization is truncation of the low 13 mantissa bits, because that is
 * what the vendor path performs: the kernels TMA-copy the f32 `fn` into shared
 * memory unconverted and feed it to the tf32 MMA, whose operand ignores those
 * bits. Without it the oracle would be a
 * different arithmetic and would disagree with the kernel by the quantization
 * noise -- 4.5e-3 relative on the V4.1 fixture, measured on
 * the device. */
int32_t d41f_hc_prenorm_gemm_ref(const d41f_tensor *a, const d41f_tensor *fn,
                                 d41f_tensor *out_mul_splitted, d41f_tensor *sqrsum_splitted,
                                 int32_t num_splits, int32_t splits_layout, void *stream);

/* ---------------------------------------------------------------------------
 * The WV einsum, `deep_gemm.fp8_einsum("bhr,hdr->bhd")`.
 *
 * WHY IT EXISTS. The layer's attention output is `context` [tokens, h_q, 512]
 * and the next step contracts it with the WV weight into the value vector that
 * the output projection consumes:
 *
 *   deepinfer/model_executor/models/v4_modules/attn.py:191-225
 *     :215-221  deep_gemm.fp8_einsum("bhr,hdr->bhd",
 *                                    (context_fp8, context_sf),
 *                                    (wv_weight, wv_weight.sf),
 *                                    wv, recipe=(1, 1, gran))
 *     :204-212  wv is the FP8 `(wv_fp8, wv_sf)` pair when
 *               use_fp8_einsum_output, else one bf16 tensor
 *     :152-156  wv -> out_proj
 *   Vendor: vendor/DeepGEMM/csrc/apis/einsum.hpp:251-299 (fp8_einsum) and
 *   :180-246 (fp8_bmm).
 *
 * THE THREE EXTENTS, and the trap in the names. The vendor's `bhr,hdr->bhd`
 * has h = the number of *WV groups*, not the number of attention heads:
 *
 *   b = tokens, h = n_wv_group (8 for layer 0), d = o_head_dim (1024),
 *   r = wv_group_size * d_v = (h_q / n_wv_group) * 512 = 4096.
 *
 * One r-block of group g covers the wv_group_size heads assigned to g, each
 * with d_v dims, in the order the weight permutation produces
 * (attn.py:144-147, permute_wv_proj). The A operand is exactly the fused
 * attention's output viewed as [tokens, n_wv_group, wv_group_size * d_v];
 * in particular A's r extent is 4096, NOT h_q * d_v = 32768 and NOT 512.
 *
 * THE A OPERAND IS THE FUSED FLASHMLA OUTPUT, verbatim. d41f_mla_prefill_fused
 * emits out_fp8 [s_q, n_wv_group, wv_group_size*d_v] contiguous and out_sf as
 * an int32 view with strides (1, words*align4(s_q), align4(s_q)) (see the FlashMLA
 * block comment above). This entry accepts exactly those descriptors, so the
 * two entries chain without a copy or a re-layout. A test does that chain
 * (einsum_ref_consumes_the_mla_prefill_output).
 *
 * SCALE FACTORS: int32, packed four ue8m0 bytes per word, little endian, one
 * byte per 32 consecutive r values. This is what the two producers emit:
 *   sfa  FlashMLA's out_sf, transposed view, NOT contiguous:
 *        [b, h, words], words = r / 128, stride[0] == 1,
 *        stride[1] == words * stride[2], stride[2] >= align4(b) and a multiple
 *        of 4. The packed byte order is the one the kernel writes
 *        (kernel.cuh:791-793): chunk index within the group's 4096 dims.
 *   sfb  the WV weight's transformed scale factors
 *        (attn.py:136-143, deep_gemm.transform_sf_into_required_layout with
 *        recipe=(1,1,32), is_sfa=False): [h, d, words], MN-major TMA aligned,
 *        stride[1] == 1, stride[2] >= align4(d) and a multiple of 4,
 *        stride[0] == stride[2] * words.
 * Both are the KERNEL-READY form: DeepGEMM's fp8_bmm transforms an int32
 * gran_mn=1, gran_k=32 SF by checking the layout and returning it unchanged
 * (csrc/apis/layout.hpp:64-66 -> utils/layout.hpp:103-131), so no repack runs.
 * A caller that only has f32 per-row scales is not served here: the f32 branch
 * of that transform packs the words itself, and this ABI deliberately takes the
 * post-transform form the layer's producers actually hold.
 *
 * THE OUTPUT is the FP8 pair, because that is the branch layer 0 takes:
 * `use_fp8_einsum_output = PLATFORM.is_gpu and gran == 32 and
 * einsum_out_clamp_value is None` (attn.py:136, :204) holds on B200 with the
 * V4.1 checkpoint (gran = 32, no clamp), and step S13's output is the fp8
 * result. The vendor's plain bf16/f32 D branch is not exposed: it is a
 * different epilogue and a different consumer, not a flag on this one.
 *   d    [b, h, d] e4m3, contiguous (d.stride(0) == h*d is what the vendor
 *        asserts as `d_tensor.stride(0) == n`; n = d here).
 *   sfd  [b, h*d/128] int32, stride[0] == 1, stride[1] >= align4(b) and a
 *        multiple of 4. This is one per-token cast of d.flatten(1, 2)
 *        (deep_gemm/include/deep_gemm/epilogue/operators.cuh:205-218), i.e. one
 *        ue8m0 byte per 32 consecutive elements of the flattened (h, d) row.
 *
 * ARITHMETIC OF THE OUTPUT CAST (this is not a plain fp8 store, so the oracle
 * models it step by step):
 *   1. the f32 accumulator is rounded to bf16, nearest even, once
 *      (epilogue/operators.cuh:158-160 `cast_into_bf16x2` = __float22bfloat162_rn);
 *   2. per 32-group amax is taken over those bf16 values;
 *   3. the ue8m0 exponent is `2^ceil(log2(amax / 448))`, floored at 2^-22 for a
 *      zero block (math.cuh:120-145, the kMantissaBits=7 branch);
 *   4. each bf16 value is multiplied by that power of two and converted to
 *      e4m3 with __NV_SATFINITE (RNE, saturating at 448).
 * A model that quantises the f32 accumulator directly differs from the kernel by
 * up to one bf16 quantum per element, which is above the e4m3 step for small
 * elements; the reference reproduces step 1 because of that.
 *
 * LAYOUT is an explicit argument because the vendor expression dispatches on it.
 * Only D41F_EINSUM_LAYOUT_BHR_HDR_BHD is served; the other two vendor
 * expressions are named tags that are REJECTED (D41F_ERR_UNSUPPORTED quoting the
 * expression), so a caller cannot silently get a different arrangement -- e.g.
 * "bhd,hdr->bhr" has the same tensors but contracts over d instead of r.
 *
 * RECIPE. The vendor's scale-factor transform gets one (gran_mn, gran_k) pair
 * for both operands. The layer's operands are post-transform int32 at
 * gran_mn = 1 and gran_k = 32 on both sides, so the only accepted triple is
 * (1, 1, 32); anything else is D41F_ERR_UNSUPPORTED naming the triple. It is an
 * explicit argument for the same reason as in d41f_gemm_fp8_block: a caller
 * must not be able to pick a granularity that the kernel would reinterpret.
 *
 * Returns D41F_OK, D41F_ERR_INVALID (null/aliased descriptor or null data),
 * D41F_ERR_UNSUPPORTED (dtype, layout tag, recipe, or a scale-factor dtype the
 * vendor cannot read), D41F_ERR_SHAPE (extent, stride, alignment, or the
 * r/d divisibility the packed layout needs), or D41F_ERR_BACKEND (no vendor
 * backend in this build, or the vendor call threw). On failure nothing is
 * written and d41f_last_error() names the argument and the offending value.
 * ------------------------------------------------------------------------- */

/* Layout tags: the vendor expression. Only the first is implemented. */
#define D41F_EINSUM_LAYOUT_BHR_HDR_BHD 0 /* b,h,r x h,d,r -> b,h,d; the layer's */
#define D41F_EINSUM_LAYOUT_BMK_BNK_MN 1  /* b,m,k x b,n,k -> m,n; rejected */
#define D41F_EINSUM_LAYOUT_BHD_HDR_BHR 2 /* b,h,d x h,d,r -> b,h,r; rejected */

typedef struct d41f_fp8_einsum_args {
    const d41f_tensor *a;   /* [b, h, r] fp8_e4m3, contiguous */
    const d41f_tensor *sfa; /* [b, h, r/128] int32, packed ue8m0, col-major */
    const d41f_tensor *b;   /* [h, d, r] fp8_e4m3, contiguous */
    const d41f_tensor *sfb; /* [h, d, r/128] int32, packed ue8m0, MN-major */
    d41f_tensor *d;         /* [b, h, d] fp8_e4m3 out, contiguous */
    d41f_tensor *sfd;       /* [b, h*d/128] int32 out, packed ue8m0 */
    int32_t layout;         /* D41F_EINSUM_LAYOUT_* */
    int32_t recipe_gran_mn_a;
    int32_t recipe_gran_mn_b;
    int32_t recipe_gran_k;
} d41f_fp8_einsum_args;

/* Dispatches to deep_gemm::einsum::fp8_einsum. Vendor builds only: the mock
 * build validates, then reports D41F_ERR_BACKEND. */
int32_t d41f_fp8_einsum(const d41f_fp8_einsum_args *args, void *stream);

/* Host oracle, always compiled: dequantise both operands to f64, contract, round
 * to bf16 (the epilogue's first step), then quantise per 32 with the ue8m0 rule
 * above. Reads and writes HOST memory. It differs from the tensor core only in
 * the sum: the kernel accumulates in f32 in its own order, the oracle in double
 * (d41f_lib_ops.cpp states the difference in full). */
int32_t d41f_fp8_einsum_ref(const d41f_fp8_einsum_args *args, void *stream);

#ifdef __cplusplus
} /* extern "C" */

/* Argument gate shared by the host oracle and the vendor binding, so the two
 * cannot drift: one rejects what the other accepts. Implemented in
 * d41f_lib_ops.cpp. On success *m/*n/*k hold the problem size; on failure it
 * has already set the shim's error message and the outputs are unspecified.
 */
extern "C" int32_t d41f_int_block_gemm_validate(const d41f_tensor *a, const d41f_tensor *sfa,
                                                const d41f_tensor *b, const d41f_tensor *sfb,
                                                const d41f_tensor *d,
                                                int32_t recipe_gran_m_a, int32_t recipe_gran_n_b,
                                                int32_t recipe_gran_k,
                                                int64_t *m, int64_t *n, int64_t *k);

/* The per-row-scale GEMM's argument gate. Same rule: the host oracle and the vendor binding call
 * this one function, so a rejection cannot differ between them. It rejects a
 * block table passed as sfb, a row-major [N, words] table, a misaligned or
 * transposed stride, a recipe other than (1, 1, 32), and a K that is not
 * 128-aligned. On success *m/*n/*k hold the problem size. */
extern "C" int32_t d41f_int_block_gemm_row_sf_validate(
    const d41f_tensor *a, const d41f_tensor *sfa, const d41f_tensor *b,
    const d41f_tensor *sfb, const d41f_tensor *d, int32_t recipe_gran_mn_a,
    int32_t recipe_gran_mn_b, int32_t recipe_gran_k, int64_t *m, int64_t *n, int64_t *k);

/* GD7 T1's argument gate. Same rule: the host oracle and the vendor binding call
 * this one function, so a rejection cannot differ between them. It rejects a
 * recipe outside {(1, 32, 32), (1, 1, 32)}, a row-major or misaligned sfa word
 * table, a block table passed as sfb under the (1, 1, 32) recipe (and the
 * reverse), and a K that is not 128-aligned. On success *m/*n/*k hold the
 * problem size. */
extern "C" int32_t d41f_int_block_gemm_packed_validate(
    const d41f_tensor *a, const d41f_tensor *sfa, const d41f_tensor *b,
    const d41f_tensor *sfb, const d41f_tensor *d, int32_t recipe_gran_mn_a,
    int32_t recipe_gran_mn_b, int32_t recipe_gran_k, int64_t *m, int64_t *n, int64_t *k);

/* The MXFP8 cast's argument gate. Same rule as the GEMM's: the host reference and any
 * future device binding call this one function, so a rejection cannot differ
 * between them. It is value-free (descriptors and the three convention words
 * only) and cheap; on success it fills `rows` and `cols` with the problem size. */
extern "C" int32_t d41f_int_cast_fp8_block_validate(const d41f_tensor *src,
                                                    const d41f_tensor *dst,
                                                    const d41f_tensor *sf, int32_t block_k,
                                                    int32_t round_sf, int32_t elem_rounding,
                                                    int32_t sf_packing, int64_t *rows,
                                                    int64_t *cols);

/* Geometry the MLA gate derives for the two fused entries. `kv_slots` is the
 * number of addressable KV rows (prefill: s_kv; decode: num_blocks *
 * page_block_size); `aligned_tokens` is align4(s_q), the stride the packed
 * scale-factor transaction is laid out with. */
typedef struct d41f_mla_geometry {
    int64_t s_q;
    int64_t h_q;
    int64_t topk;
    int64_t kv_slots;
    int64_t n_wv_group;
    int64_t wv_group_size;
    int64_t aligned_tokens;
} d41f_mla_geometry;

extern "C" int32_t d41f_int_mla_prefill_validate(const d41f_mla_prefill_fused_args *args,
                                                 d41f_mla_geometry *geometry);
extern "C" int32_t d41f_int_mla_prefill_validate_inputs(
    const d41f_mla_prefill_fused_args *args, d41f_mla_geometry *geometry);
extern "C" int32_t d41f_int_mla_decode_validate(const d41f_mla_decode_fused_args *args,
                                                d41f_mla_geometry *geometry);
extern "C" int32_t d41f_int_mla_decode_validate_inputs(
    const d41f_mla_decode_fused_args *args, d41f_mla_geometry *geometry);
extern "C" int32_t d41f_int_mla_validate_outputs(
    const d41f_tensor *fp8, const d41f_tensor *sf, const d41f_tensor *lse,
    const d41f_mla_geometry *geometry);
/* Shared gates for the MoE entries. Same rule: the host oracle and the vendor
 * binding call the same function, so a rejection is identical on both paths.
 *
 * `d41f_int_sym_buffer_validate` checks the geometry against the vendor layout
 * constraints and yields the byte count. It does not allocate and needs no
 * device.
 *
 * `d41f_int_moe_gate_validate` / `d41f_int_mega_moe_validate` fill the out
 * parameters with the problem size on success. On failure they have already set
 * the error message.
 */
extern "C" int32_t d41f_int_sym_buffer_validate(const d41f_sym_buffer_config *config,
                                                int64_t *num_bytes);

extern "C" int32_t d41f_int_moe_gate_validate(const d41f_moe_gate_args *args, int64_t *num_tokens,
                                              int64_t *hidden, int64_t *num_experts,
                                              int64_t *num_physical_topk);

extern "C" int32_t d41f_int_mega_moe_validate(const d41f_mega_moe_args *args, int64_t *num_tokens,
                                              int64_t *hidden, int64_t *intermediate_hidden,
                                              int64_t *num_experts_per_rank);

/* The fp8/fp4 gate: the same checks as d41f_int_mega_moe_validate plus the weight
 * scale-factor layout and the joint BLOCK_M check. Implemented in
 * d41f_lib_ops.cpp and called by both the vendor binding and the oracle. */
extern "C" int32_t d41f_int_mega_moe_fp8_validate(const d41f_mega_moe_args *args,
                                                  const d41f_moe_weight_sf *weight_sf,
                                                  int64_t *num_tokens, int64_t *hidden,
                                                  int64_t *intermediate_hidden,
                                                  int64_t *num_experts_per_rank);

/* The two gates of the biased bf16 GEMM and the GELU entry. Same rule as the ones above: the host oracle, the mock stub
 * and the vendor binding call the same function, so the accept set cannot differ
 * between builds. Both are value-free (descriptors only) and cheap.
 *
 * `d41f_int_bf16_gemm_bias_validate` fills m/n/k on success; `bias` may be NULL.
 * `d41f_int_gelu_validate` fills the element count. On failure each has already
 * set the shim's error message and the outputs are unspecified. */
extern "C" int32_t d41f_int_bf16_gemm_bias_validate(const d41f_tensor *a, const d41f_tensor *b,
                                                    const d41f_tensor *bias, const d41f_tensor *d,
                                                    int64_t *m, int64_t *n, int64_t *k);

extern "C" int32_t d41f_int_gelu_validate(const d41f_tensor *x, const d41f_tensor *y,
                                          int64_t *count);

/* The prenorm GEMM's argument gate. Same rule as the ones above: the host oracle and the
 * vendor binding call this one function, so the accept set cannot differ
 * between builds. It self-tests the two convention arguments first (layout tag,
 * then the split count), then every descriptor, and only then the K partition.
 * On success it fills tokens/cols/depth with the problem size; on failure it has
 * already set the shim's error message and the outputs are unspecified. */
extern "C" int32_t d41f_int_hc_prenorm_gemm_validate(
    const d41f_tensor *a, const d41f_tensor *fn, const d41f_tensor *out_mul_splitted,
    const d41f_tensor *sqrsum_splitted, int32_t num_splits, int32_t splits_layout,
    int64_t *tokens, int64_t *cols, int64_t *depth);

/* DIAGNOSTIC, not part of the entry's contract: the same oracle with the tf32
 * conversion rule selected explicitly (D41F_HC_TF32_TRUNCATE is what
 * `d41f_hc_prenorm_gemm_ref` uses). The on-device parity test computes both and
 * reports which one the device matches, which is how the rule gets settled
 * without a second device run; production code calls the `_ref` entry. */
extern "C" int32_t d41f_int_hc_prenorm_gemm_ref_rounding(
    const d41f_tensor *a, const d41f_tensor *fn, d41f_tensor *out_mul_splitted,
    d41f_tensor *sqrsum_splitted, int32_t num_splits, int32_t splits_layout,
    int32_t tf32_rounding, void *stream);

/* The einsum's argument gate. Same rule as the gates above: the host oracle and the
 * vendor binding call this one function, so the accept set cannot differ between
 * builds. On success it fills tokens / n_wv_group / out_dim / contract_dim; on
 * failure it has already set the shim's error message and the outputs are
 * unspecified. */
extern "C" int32_t d41f_int_fp8_einsum_validate(const d41f_fp8_einsum_args *args,
                                                int64_t *tokens, int64_t *n_wv_group,
                                                int64_t *out_dim, int64_t *contract_dim);
#endif

#endif /* D41F_ABI_LIB_H */
