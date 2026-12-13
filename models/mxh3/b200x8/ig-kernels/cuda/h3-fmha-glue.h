/* H3 FMHA glue: the extern "C" surface over this line's OWN vendored
 * trtllm-gen FMHA closure (models/mxh3/b200x8/ig-kernels/cuda/fmha-kernels/), authored
 * by the mxh3 line. It is not a copy of any other model line's glue: the shape
 * it drives is H3's own (PackedQkv + Dense + Context, varlen via cu_seqlens),
 * which is the shape the P3.1 probe validated on the B200 in broker job
 * 20260922-221919-0078 (VERDICT: PASS).
 *
 * The closure's own entry points are C++ (tensorrt_llm::kernels::
 * TllmGenFmhaRunner); the prebuilt archives export no unmangled symbol, so this
 * translation unit is the boundary: it owns the C++ -> C ABI conversion and the
 * three driving rules the probe paid for with real failures (see the .cpp).
 *
 * Two levels are exposed:
 *   * the low-level runner surface (create / is_supported / run) over
 *     Mxh3FmhaParams, for an on-machine driver that wants bf16 device pointers;
 *   * the high-level f32 driver (mxh3_fmha_attention_f32) the Rust switch in
 *     model/src/dit/attention.rs calls, which owns the device plumbing, and the
 *     kernel-faithful host reference (mxh3_fmha_reference_f32) it is judged
 *     against.
 */

#ifndef MXH3_FMHA_GLUE_H
#define MXH3_FMHA_GLUE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Data_type codes (tensorrt_llm/kernels/multiHeadAttentionCommon.h):
 * 1 = FP16, 2 = FP32, 6 = BF16, 8 = E4M3. */
#define MXH3_FMHA_DTYPE_FP16 1
#define MXH3_FMHA_DTYPE_FP32 2
#define MXH3_FMHA_DTYPE_BF16 6

/* Attention mask codes (P6.1 step 3). The closure family carries Dense (non-causal,
 * what the DiT uses) and Causal (what the text tower uses) at H128 on kSM_100; this glue
 * accepts exactly those two and REFUSES anything else by name rather than substituting a
 * mask the caller did not ask for -- the P3.2-p defect was precisely a silently wrong
 * attention configuration. */
#define MXH3_FMHA_MASK_DENSE 0
#define MXH3_FMHA_MASK_CAUSAL 1

/* The PackedQkv runner configuration this line drives.
 *
 * Pointers are DEVICE pointers. Layout follows the closure contract,
 * fmhaRunnerParams.h:116-118:
 *   qkv  [sum_seq, heads_q + 2 * heads_kv, head_dim_qk] bf16
 *   o    [sum_seq, heads_q, head_dim_v] bf16
 *   cum_seq_lens_q / cum_seq_lens_kv  [batch + 1] int32
 *   seq_lens_kv                       [batch] int32
 * All four length buffers are mandatory: the closure forwards the KV ones to
 * the kernel verbatim with no PackedQkv fallback (fmhaKernels.h:970-972). */
typedef struct Mxh3FmhaParams {
    void const* qkv;
    void* o;
    int32_t const* cum_seq_lens_q;
    int32_t const* cum_seq_lens_kv;
    int32_t const* seq_lens_kv;
    int32_t batch;
    int32_t heads_q;
    int32_t heads_kv;
    int32_t head_dim_qk;
    int32_t head_dim_v;
    int32_t max_seq_q;
    int32_t max_seq_kv;
    int32_t sum_seq_q;
    int32_t sum_seq_kv;
    float scale_q;
    /* MXH3_FMHA_MASK_*; 0 (dense) is the H3 DiT's mask and the default every existing
     * caller gets. */
    int32_t mask_type;
    void* stream;
} Mxh3FmhaParams;

/* Construct / destroy the runner. All four dtypes are BF16 for H3. Returns
 * NULL on construction failure. */
void* mxh3_fmha_create(int32_t dtype_q, int32_t dtype_k, int32_t dtype_v, int32_t dtype_out);
void mxh3_fmha_destroy(void* runner);

/* Return codes of the driving entry points:
 *    1 = ran (or, for is_supported, a cubin matches),
 *    0 = refused: invalid arguments or no cubin matches the configuration,
 *   -1 = the closure was attempted and failed at the device boundary. */
int mxh3_fmha_is_supported(void* runner, Mxh3FmhaParams const* params);
int mxh3_fmha_run(void* runner, Mxh3FmhaParams const* params);

/* High-level driver: f32 host q/k/v of shape [rows, heads, head_dim] row-major,
 * a varlen cu_seqlens table of num_seqs + 1 i64 offsets starting at 0 and ending
 * at rows, and the C++ args.scale (1/sqrt(head_dim) for plain H3 attention).
 * On success (return 1) `out` holds [rows, heads, head_dim] f32, converted from
 * the closure's BF16 output. Returns 0 (refused / unsupported geometry) or -1
 * (run failure); a NUL-terminated reason is written to `info` when non-NULL. */
int mxh3_fmha_attention_f32(float const* q, float const* k, float const* v, int32_t rows,
    int32_t heads, int32_t head_dim, int64_t const* cu_seqlens, int32_t num_seqs,
    float scale_q, int32_t mask_type, float* out, char* info, size_t info_len);

/* Device-pointer driver (P6.1 step 4a increment 5): the caller already holds the closure's
 * PackedQkv layout on the device, so nothing is packed and nothing is copied. `qkv` is
 * `[sum_seq_q, heads_q + 2 * heads_kv, head_dim_qk]` bf16 and `o` is
 * `[sum_seq_q, heads_q, head_dim_v]` bf16; the three length tables are int32 device
 * pointers laid out as the Mxh3FmhaParams contract above. `stream` is the CUDA stream the
 * caller wants the work ordered on and may be NULL, which means the default stream; the
 * Rust side passes the ops context's stream via mxh3_ops_stream(). Return convention is
 * the same as the other entries: 1 ran, 0 unsupported/refused (a named reason in `info`),
 * -1 failed. `mask_type` and the geometry are validated by the shared fill_params rules
 * BEFORE any CUDA call, so an unknown mask is refused by name rather than substituted. */
int mxh3_fmha_attention_bf16_packed(
    void* stream, void const* qkv, void* o,
    int32_t const* cum_seq_lens_q, int32_t const* cum_seq_lens_kv, int32_t const* seq_lens_kv,
    int32_t batch, int32_t heads_q, int32_t heads_kv,
    int32_t head_dim_qk, int32_t head_dim_v,
    int32_t max_seq_q, int32_t max_seq_kv, int32_t sum_seq_q, int32_t sum_seq_kv,
    float scale_q, int32_t mask_type, char* info, int info_len);

/* Kernel-faithful host reference for the same geometry. It is NOT a textbook
 * fp64 softmax: it reproduces the cubin's staging exactly (P is the
 * UNNORMALISED exp2 value rounded to BF16 round-to-nearest, the denominator
 * sums the PRE-rounding f32 values, and the output stays f32). See the .cpp and
 * reports/mxh3/p3.1-fmha-h128/cubin-precision-analysis.md. */
void mxh3_fmha_reference_f32(float const* q, float const* k, float const* v, int32_t rows,
    int32_t heads, int32_t head_dim, int64_t const* cu_seqlens, int32_t num_seqs,
    float scale_q, float* out);

/* The same kernel-faithful reference WITH an explicit mask (P6.1 step 6). The Causal self-test
 * needs it: a dense-only reference measures the mask, not the closure. Returns 1 when it ran,
 * 0 when `mask_type` is one it has no semantics for. */
int mxh3_fmha_reference_mask_f32(float const* q, float const* k, float const* v, int32_t rows,
    int32_t heads, int32_t head_dim, int64_t const* cu_seqlens, int32_t num_seqs,
    float scale_q, int32_t mask_type, float* out);

/* On-machine numeric gate: fills the P3.1 probe's Case A shape (2 documents of
 * 128 and 64 tokens), runs the closure and compares against
 * mxh3_fmha_reference_f32 with kAtol = 1e-5. heads / head_dim <= 0 select the
 * probe's 56 / 128. Returns 1 on PASS, 0 otherwise; writes the measured max_abs
 * to out_max_abs (when non-NULL) and a summary to `info`. */
int mxh3_fmha_selftest(int32_t heads, int32_t head_dim, float* out_max_abs, char* info,
    size_t info_len);

/* The same self-test for an explicit mask. `mxh3_fmha_selftest` is exactly this with
 * MXH3_FMHA_MASK_DENSE, so the P3.2-p gate it backs is unchanged; the machine step uses this
 * one to run BOTH masks, because the closure's causal cubins are a separate configuration
 * from the dense ones the DiT gate proved. The bound is PER (head_dim, mask): 128/Dense keeps
 * its measured 1e-5, 128/Causal its measured 1e-3, and 64/Dense its own (P6.2 step 3a,
 * currently a labelled PROVISIONAL placeholder); a pair with no configured bound is REFUSED
 * by name rather than judged against another configuration's tolerance. */
int mxh3_fmha_selftest_mask(int32_t heads, int32_t head_dim, int32_t mask_type,
    float* out_max_abs, char* info, size_t info_len);

/* P6.2 step 3a: the same gate plus the measured distribution -- how many of the compared
 * elements exceeded the per-(head_dim, mask) bound (`out_over_atol`) out of how many were
 * compared (`out_elements`). The `(64, Dense)` machine arm uses this so the lease log carries
 * the reproducibility table, not only a pass/fail. Additive: the entry above is unchanged.
 * `info` carries the same summary string, with ` PROVISIONAL_BOUND` appended when the pair
 * has only a placeholder bound. Return convention is identical to `mxh3_fmha_selftest_mask`. */
int mxh3_fmha_selftest_mask_report(int32_t heads, int32_t head_dim, int32_t mask_type,
    float* out_max_abs, uint64_t* out_over_atol, uint64_t* out_elements,
    char* info, size_t info_len);

#ifdef __cplusplus
}
#endif

#endif /* MXH3_FMHA_GLUE_H */
