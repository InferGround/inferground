/* dense_lt_cabi.h - cuBLASLt fp8 (e4m3) dense GEMM C ABI for the R=8 batch
 * lane. SO-4 implementation, default OFF behind IG_DENSE_LT=1.
 *
 * Scope: the batch lane's (t>1) dense projections that the SO-4 bench measured
 * on the device (a measured run): q_a, kv, q_b, o_a x8 banks, o_b,
 * gate, up, down, the fused compressor kv|score and the indexer kv|score +
 * idx_q_b. Weights become e4m3 with one scale per OUTPUT CHANNEL (per N row,
 * computed from that row's amax over all k at load; the q8_0 source is decoded
 * on device, no host round trip of the tensor); the activation is quantized
 * per call with a fixed per-tensor scale; the GEMM is fp8 x fp8, fp32
 * accumulate, bf16 out, M x N x K with an explicit A row stride and D row
 * stride so the banked o_a projections need one GEMM per bank. Because the
 * weight scale is per row, it cannot ride in the GEMM's scalar alpha: the
 * GEMM's alpha carries the activation dequantization only, and
 * `ig_dense_lt_post_scale` multiplies the bf16 output by the row factor in
 * place before any consumer reads it.
 *
 * Capture contract: every allocation (device buffers, cuBLASLt workspace,
 * descriptors, heuristic algo) happens in `ig_dense_lt_quant_w` /
 * `ig_dense_lt_warm`, i.e. at load and OUTSIDE any recorded region. The
 * per-call path (`ig_dense_lt_quant_act`, `ig_dense_lt_gemm`,
 * `ig_dense_lt_post_scale`) performs no allocation, no stream sync and no
 * environment read; `ig_dense_lt_gemm` refuses (nonzero) for a shape that was
 * not warmed instead of allocating inside a capture.
 *
 * All work is issued on the CUDA per-thread default stream, the engine's
 * compute stream (the TU is compiled with --default-stream=per-thread like the
 * rest of ig_kernels).
 *
 * W0 addition (default OFF behind IG_DENSE_INT8=1, see the second half of this
 * header): a plain int8 (s8 x s8 -> s32) entry for exactly the three legacy
 * q8_0 projections the bench measured as worth it (kv_a / idx_kv / idx_sc). It
 * shares this TU, so it is compiled whenever the build-time switch IG_DENSE_LT=1
 * is on and links the same cuBLASLt; the runtime switch is independent, so the
 * lease A/B arms share one binary and differ by one environment variable.
 *
 * S-Fr3 addition (default OFF behind IG_DENSE_BF16=1, see the third section):
 * the vLLM route for the same four legacy projections -- q8_0 dequantized to
 * bf16 at load, ONE bf16 x bf16 -> f32 cuBLASLt GEMM per call, no epilogue.
 * Same build switch (IG_DENSE_LT=1), same TU, independent runtime switch.
 *
 * English-only code (gate: scripts/check-code-english.sh).
 */
#ifndef DSV4_DENSE_LT_CABI_H
#define DSV4_DENSE_LT_CABI_H

#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

/* Return codes. 0 = success. */
#define DS_LT_OK 0
#define DS_LT_ERR_ARG 1          /* null pointer / zero extent / bad stride */
#define DS_LT_ERR_SHAPE 2        /* shape refused by the shared predicate */
#define DS_LT_ERR_UNAVAILABLE 3  /* no cuBLASLt header, or cc < 8.9 */
#define DS_LT_ERR_PLAN 4         /* shape not warmed (never allocate in capture) */
#define DS_LT_ERR_ALGO 5         /* no heuristic algo within the workspace */
#define DS_LT_ERR_LT 6           /* cuBLASLt call failed */
#define DS_LT_ERR_CUDA 7         /* CUDA call failed */
#define DS_LT_ERR_CAPTURE 8      /* load-only entry called inside a capture */
#define DS_LT_ERR_NONFINITE 9    /* weight tensor had NaN/Inf */
#define DS_LT_ERR_NUMERIC 10     /* device numeric gate over the rel-RMS band */

/* 1 when this binary can serve the path: built with cuBLASLt and the current
 * device is sm_89 or newer. Cached after the first call; never throws. */
int ig_dense_lt_available(void);

/* Current device compute capability as major*10 + minor, or 0 when no device
 * is visible. */
int ig_dense_lt_arch(void);

/* Last failure text on this thread (never null; empty after a success). */
const char* ig_dense_lt_last_error(void);

/* Report of one per-output-channel weight quantization pass. `scale_min` /
 * `scale_max` are the dequantization factors (amax_row/448-ish, one per output
 * channel), `rel_rms` the whole-tensor quantize/dequantize error on the real
 * tensor and `rel_rms_worst_row` the worst single row (the row-level number is
 * the one a single-scale quantization inflates first). */
typedef struct ig_dense_lt_wq_stats {
    float rel_rms;
    float rel_rms_worst_row;
    float scale_min;
    float scale_max;
    unsigned long long saturated; /* elements whose |x*enc| exceeded 448 */
    unsigned int rows;            /* = n: one scale per output channel */
    unsigned int k;
    unsigned int worst_row; /* row index of rel_rms_worst_row */
} ig_dense_lt_wq_stats;

/* One-time per-output-channel weight quantization: q8_0 [n][k] -> e4m3 [n][k]
 * with one dequantization factor per output row (row amax over all k; 1.0 for
 * an all-zero row). `scale_dev` must address n f32 device elements: the
 * epilogue reads that array, so it stays resident. Also accumulates the
 * quantize/dequantize rel-RMS and the saturated-element count over the real
 * tensor; the host test pins the same computation. Synchronizes the compute
 * stream (load-time only; refused when the stream is capturing). Returns
 * DS_LT_ERR_NONFINITE when the source contains NaN/Inf (the engine then keeps
 * the legacy path for that tensor). */
int ig_dense_lt_quant_w(void* wq_out, const void* w_q8_0, unsigned int k,
                        unsigned int n, void* scale_dev,
                        ig_dense_lt_wq_stats* stats);

/* Activation quantization: f32 [rows][k] row-major -> e4m3 with the caller's
 * fixed per-tensor scale. Stream-ordered, allocation-free, capture-safe. */
int ig_dense_lt_quant_act(void* aq_out, const void* a_f32, unsigned int rows,
                          unsigned int k, float scale);

/* Post-scale epilogue: for every (i, j) in [0, rows) x [0, n) of a bf16
 * [rows][ldd] row-major buffer, d[i][j] = bf16(f32(d[i][j]) * w_scale[j]) in
 * place. `w_scale` is the n-element per-output-channel array
 * ig_dense_lt_quant_w produced (banked o_a passes the stacked 8*rank array
 * with n = ldd = 8*rank, one launch for all eight banks). The padding columns
 * [n, ldd) are never touched. One kernel, same stream, no allocation, no sync:
 * capture-safe, and it must be issued before the consumer reads the output. */
int ig_dense_lt_post_scale(void* d_bf16, const void* w_scale, unsigned int rows,
                           unsigned int n, unsigned int ldd);

/* Resolve descriptors + heuristic algorithm + workspace for one shape.
 * Idempotent, host-only apart from the one-time cuBLASLt handle/workspace
 * allocation; refused while the stream is capturing. Must be called for every
 * (m, n, k, lda, ldd) the recorded region will issue. */
int ig_dense_lt_warm(uint32_t m, uint32_t n, uint32_t k, uint32_t lda,
                     uint32_t ldd);

/* The GEMM: D[m][n] bf16 (row stride ldd) = alpha * A[m][k] fp8 (row stride
 * lda) * B[n][k] fp8 (row-major, ld=k), fp32 accumulate. beta = 0: C/D are the
 * same buffer and C is never read. alpha carries the ACTIVATION dequantization
 * only; the per-output-channel weight factor is applied by
 * ig_dense_lt_post_scale, which the caller must issue before consuming D.
 * Warm-only: a missing plan is an error. */
int ig_dense_lt_gemm(void* d_bf16, const void* a_fp8, const void* b_fp8,
                     uint32_t m, uint32_t n, uint32_t k, uint32_t lda,
                     uint32_t ldd, float alpha);

/* Cache accounting for the load-time report. */
int ig_dense_lt_plan_count(void);
uint64_t ig_dense_lt_cache_bytes(void);

/* Replay the bench's descriptor derivation / in-bounds simulation, the e4m3 +
 * q8_0 quantization reference, the per-output-channel scale reference and the
 * post-scale epilogue layout on the host. CPU-only: touches no device and
 * needs no GPU, so the sandbox can gate the build before a lease. Returns 0
 * when every check passes, otherwise the number of failures. */
int ig_dense_lt_selftest(int verbose);

/* Device numeric gate: for each of the real projection shapes, quantize a
 * deterministic payload per output channel, run the ABI end to end (GEMM +
 * post-scale epilogue) and require the rel-RMS against a host fp64 reference
 * over the dequantized operands to stay under 2e-2 (the bench's gate). The
 * per-shape line also reports the weight quantization rel-RMS, the error
 * against the un-quantized payload and whether the epilogue reproduced
 * f32(bf16_out)*scale bit for bit (the layout check). With `verbose` it prints
 * one line per shape. Returns 0 on pass. GPU only. */
int ig_dense_lt_device_gate(int verbose);

/* Per-shape rel-RMS measured by the last `ig_dense_lt_device_gate` (0 when it
 * did not run). Read-only accounting for the report. */
float ig_dense_lt_device_gate_rel_rms(void);

/* ==========================================================================
 * W0 (IG_DENSE_INT8=1, default OFF): plain int8 (s8 x s8 -> s32) cuBLASLt GEMM
 * for the three legacy q8_0 projections of the R=8 batch lane
 * (kv_a [512,4096], idx_kv [256,4096], idx_sc [256,4096]).
 *
 * The bench (bench/so4pp-mmq-bench.cu, arm `lt8`, a measured run)
 * measured these three at ~12.8 us per call against 37.1 us for the shipped
 * tiled DP4A kernel and 23.6/26.6 us for the frozen MMQ; idx_proj [64,4096]
 * gains nothing and is NOT served.
 *
 * Lossy by construction: the q8_0 per-32 block scales cannot be expressed by a
 * single int8 GEMM, so each weight is re-quantized ONCE AT LOAD into a plain
 * int8 code with one dequantization factor per OUTPUT CHANNEL (per-row by
 * default; the host reference measures 0.86-0.87% weight rel-RMS on the three
 * served shapes versus 2.04-2.07% for a single tensor factor, and 1.1-1.3%
 * end-to-end against the same GEMM's f32 result). The activation is quantized
 * per call with one per-tensor factor derived on the device from that call's own
 * amax (0.92-0.95% rel-RMS on a unit-RMS tile). The GEMM's alpha is the integer
 * 1; `a_scale * w_scale[j]` is applied by the epilogue that converts the s32
 * accumulator to f32. Because the format is lossy, this path is NOT
 * bit-identical to the q8_0 kernel: the drift gate (top-1 >= 0.95, distinct
 * tokens >= 80%, max|dlogit| <= 2.4736) is the acceptance criterion, not a
 * bitwise comparison.
 *
 * Capture contract (identical to the fp8 path): every allocation (device
 * buffers, s32 staging scratch, the activation amax partials, the cuBLASLt
 * workspace, descriptors, heuristic algo) happens in `ig_dense_lt_i8_quant_w` /
 * `ig_dense_lt_i8_warm` / `ensure_lt_locked`, i.e. at load and OUTSIDE any
 * recorded region. `ig_dense_lt_i8_quant_act` and `ig_dense_lt_i8_gemm`
 * allocate nothing, never synchronize and never read the environment, so both
 * are safe inside a captured region.
 * ========================================================================== */

/* Weight-scale policies accepted by `ig_dense_lt_i8_quant_w` (mirrors
 * ig_lt::kI8WeightModePerTensor / kI8WeightModePerRow). The shipped policy is
 * per-row; per-tensor exists so the load path can report both numbers on the
 * real tensors from one conversion routine. */
#define DS_LT_I8_PER_TENSOR 0
#define DS_LT_I8_PER_ROW 1

/* 1 when this binary can serve the int8 path: built with cuBLASLt and the
 * current device has int8 tensor cores (sm_75 or newer). Cached; never throws. */
int ig_dense_lt_i8_available(void);

/* The minimum compute capability `ig_dense_lt_i8_available` requires (75), so a
 * refusal line can name the requirement without duplicating the constant. */
int ig_dense_lt_i8_min_arch(void);

/* Report of one int8 weight conversion pass. `w_dequant` is the per-tensor
 * factor (mode 0) or the mean per-row factor (mode 1); `w_dequant_min`/`max`
 * are the factor range the epilogue array holds (equal in per-tensor mode).
 * `rel_rms` is the whole-tensor quantize/dequantize error against the decoded
 * q8_0 payload, `rel_rms_worst_row` the worst single output channel -- the
 * figure a single tensor scale inflates first. The Rust mirror is ig-kernels'
 * `I8WqStats`; both sides pin the layout. */
typedef struct ig_dense_lt_i8_stats {
    float rel_rms;
    float rel_rms_worst_row;
    float w_dequant;
    float w_dequant_min;
    float w_dequant_max;
    unsigned long long saturated;
    unsigned int mode; /* 0 = per-tensor, 1 = per-row */
    unsigned int rows; /* = n: one factor per output channel */
    unsigned int k;
    unsigned int worst_row;
} ig_dense_lt_i8_stats;

/* One-time int8 weight conversion: q8_0 [n][k] -> int8 [n][k] (one signed code
 * per weight, row-major, ld = k) with `mode`'s dequantization factors written to
 * `scale_dev` (n f32 device elements; per-tensor mode writes the same factor n
 * times so the epilogue has ONE addressing rule). The q8_0 source is decoded on
 * the device, so no host round trip of the tensor happens. Synchronizes the
 * compute stream (load time only; refused while the stream is capturing).
 * Returns DS_LT_ERR_NONFINITE when the source contains NaN/Inf, and
 * DS_LT_ERR_ARG for a bad mode. */
int ig_dense_lt_i8_quant_w(void* wi8_out, const void* w_q8_0, unsigned int k,
                           unsigned int n, void* scale_dev, unsigned int mode,
                           ig_dense_lt_i8_stats* stats);

/* Activation quantization, per call: f32 [rows][k] row-major -> int8 with ONE
 * factor derived from this tile's own amax on the device (two stream-ordered
 * launches: partial maxima, then re-reduce + encode + quantize). `scale_dev[0]`
 * receives the DEQUANTIZATION factor (the exact reciprocal of the encoder the
 * codes were produced with) because that is the value the epilogue multiplies
 * by -- never the encoder. Allocation-free, no synchronization,
 * deterministic (the reduction is a max), so it is capture-safe and a replayed
 * graph re-derives it from the replayed data. Requires the int8 partials buffer,
 * which `ig_dense_lt_i8_warm` owns. */
int ig_dense_lt_i8_quant_act(void* ai8_out, const void* a_f32, unsigned int rows,
                             unsigned int k, void* scale_dev);

/* Resolve the int8 descriptors + heuristic algorithm for one shape and grow the
 * s32 staging scratch to hold m*n int32. Idempotent; refused inside a capture.
 * Must be called for every (m, n, k, lda, ldd) the recorded region will issue. */
int ig_dense_lt_i8_warm(uint32_t m, uint32_t n, uint32_t k, uint32_t lda,
                        uint32_t ldd);

/* The int8 GEMM + fused epilogue:
 *   s32 [m][n]        = A int8 [m][k] (row stride lda) * B int8 [n][k] (ld = k)
 *   d_f32 [m][ldd]    = s32 * (a_scale[0] * w_scale[j])   (one kernel)
 * The s32 intermediate is ABI-owned scratch (sized by warm), C/D are the same
 * cuBLASLt buffer with beta = 0, and the epilogue never writes columns
 * [n, ldd). Two stream-ordered launches, allocation-free, no sync: capture-safe.
 * `a_scale` addresses one f32 device element (written by quant_act) and
 * `w_scale` n f32 device elements (written by quant_w). Warm-only: a missing
 * plan is an error instead of an allocation inside a capture. */
int ig_dense_lt_i8_gemm(void* d_f32, const void* a_i8, const void* b_i8, uint32_t m,
                        uint32_t n, uint32_t k, uint32_t lda, uint32_t ldd,
                        const void* a_scale, const void* w_scale);

/* int8 cache accounting for the load-time report. */
int ig_dense_lt_i8_plan_count(void);
uint64_t ig_dense_lt_i8_cache_bytes(void);

/* Device numeric gate for the int8 path, per real served shape: build a q8_0
 * payload, convert it both ways, quantize a synthetic activation tile, run the
 * ABI end to end and check (a) the wire against the host fp64 reference built
 * from the bytes the device consumed (< 1e-5: the s32 dot is exact, so this is
 * float-rounding sized), (b) the format against the un-quantized payload
 * (< 3e-2: the int8 floor the drift gate must accept) and (c) that
 * `scale_dev[0]` holds the host-derived DEQUANT factor of the staged tile's amax
 * -- the wire check multiplies by whatever that slot holds, so it is blind to a
 * wrong direction there. With `verbose` it prints, per shape, the weight rel-RMS
 * of both policies, a IG_LT_I8_GATE_PROBE line with the tile amax, derived
 * encoder, published slot, first code and first output vs both references, and
 * the per-shape worst-row figure. Returns 0 on pass. GPU only. */
int ig_dense_lt_i8_device_gate(int verbose);

/* Worst format rel-RMS measured by the last `ig_dense_lt_i8_device_gate`. */
float ig_dense_lt_i8_device_gate_rel_rms(void);

/* ==========================================================================
 * S-Fr3 (IG_DENSE_BF16=1, default OFF): bf16 x bf16 -> f32 cuBLASLt GEMM for
 * the four legacy q8_0 projections of the R=8 batch lane
 * (kv_a [512,4096], idx_kv [256,4096], idx_sc [256,4096], idx_proj [64,4096]).
 *
 * Why this route. The four sites ship the 16-token tiled DP4A kernel
 * (`matmul_q8_0_preqn`) at ~37 us per launch while vLLM's dense default is bf16
 * weights + cuBLASLt; the bench arms measured MMQ at 23.6-26.7 us (frozen) and
 * int8 cuBLASLt at 12.8 us (W0, frozen after an A/B regression caused by its
 * two quantization launches plus the epilogue). This entry is the unmeasured
 * vLLM route: ONE GEMM launch per site, no quantization launch of its own
 * weights, no epilogue (the output is f32, which is what those four
 * destinations already are) and exactly one extra launch per layer for the
 * activation cast, which all four sites share.
 *
 * Lossy by one bf16 round: the q8_0 container is dequantized to bf16 at load
 * (2 B/param, measured against the container's own f32 decode) and the
 * activation tile is cast per call, so this path is NOT bitwise against the
 * q8_0 kernel. The drift gate (top-1 >= 0.95, distinct tokens >= 80%,
 * max|dlogit| <= 2.4736) is the acceptance criterion.
 *
 * Stage-2 W5-L1 (`IG_DENSE_BF16_T1=1`): the same entry serves the long cell's
 * t==1 single-token decode lane at m == 1, against the same load-time caches
 * and with the same per-element formula (the shape gate already admits
 * m in [1,16]; nvjet has an M=1 tile). Prefill and m > 16 stay on the legacy
 * kernel, and the engine warms the m == 1 plan only when the sub-switch is
 * armed, so the call site can never reach an unwarmed plan.
 *
 * Capture contract (identical to the other two entries): the weight conversion,
 * the plan cache, the cuBLASLt workspace and the heuristic algo all happen at
 * load time in `ig_dense_lt_bf16_quant_w` / `ig_dense_lt_bf16_cast_w` /
 * `ig_dense_lt_bf16_warm` / `ensure_lt_locked`. `ig_dense_lt_bf16_cast_act`
 * and `ig_dense_lt_bf16_gemm` allocate nothing, never synchronize and never
 * read the environment, so both are safe inside a captured region; a GEMM for
 * an unwarmed shape is an error instead of an allocation inside a capture.
 * ========================================================================== */

/* 1 when this binary can serve the bf16 path: built with cuBLASLt and the
 * current device has bf16 tensor cores (sm_80 or newer). Cached; never throws. */
int ig_dense_lt_bf16_available(void);

/* The minimum compute capability `ig_dense_lt_bf16_available` requires (80), so
 * a refusal line can name the requirement without duplicating the constant. */
int ig_dense_lt_bf16_min_arch(void);

/* The conversion ceiling the load path enforces on a real tensor (2.6e-3
 * rel-RMS, see kBF16WeightQuantCeilingRelRms). Exported so the engine's refusal
 * line and the ABI's own checks quote ONE value instead of two that can drift. */
float ig_dense_lt_bf16_weight_ceiling(void);

/* Report of one bf16 conversion pass, measured against the tensor the device
 * consumed: the q8_0 container's own f32 decode (quant_w) or the f32 tensor
 * itself (cast_w). `rel_rms` is the whole-tensor round error, `max_abs_err` its
 * worst absolute element, `worst_row`/`rel_rms_worst_row` the worst output
 * channel. The Rust mirror is ig-kernels' `Bf16WqStats`; both sides pin the
 * layout. */
typedef struct ig_dense_lt_bf16_stats {
    float rel_rms;
    float rel_rms_worst_row;
    float max_abs_err;
    unsigned long long nonfinite; /* source elements that were NaN/Inf */
    unsigned int rows;            /* = n: one stat row per output channel */
    unsigned int k;
    unsigned int worst_row;
} ig_dense_lt_bf16_stats;

/* One-time conversion of a q8_0 container: q8_0 [n][k] -> bf16 [n][k]
 * (round-nearest-even, row-major, ld = k, 2 B per weight). The q8_0 source is
 * decoded ON THE DEVICE (no host round trip of the tensor). Synchronizes the
 * compute stream (load time only; refused while the stream is capturing).
 * Returns DS_LT_ERR_NONFINITE when the source contains NaN/Inf. */
int ig_dense_lt_bf16_quant_w(void* wbf16_out, const void* w_q8_0, unsigned int k,
                             unsigned int n, ig_dense_lt_bf16_stats* stats);

/* One-time conversion of an f32 weight tensor: f32 [n][k] row-major -> bf16
 * [n][k]. This is the entry the engine's idx_proj site uses: that weight is
 * resident as f32, not as a q8_0 container, so its cache is a plain bf16 cast
 * and its statistics are measured against the f32 tensor. Same sync/refusal
 * contract as quant_w. */
int ig_dense_lt_bf16_cast_w(void* wbf16_out, const void* w_f32, unsigned int k,
                            unsigned int n, ig_dense_lt_bf16_stats* stats);

/* Per-call activation cast: f32 [rows][k] row-major -> bf16 [rows][k]. One
 * launch, allocation-free, no sync, deterministic elementwise: capture-safe and
 * replay-stable. */
int ig_dense_lt_bf16_cast_act(void* a_bf16, const void* a_f32, unsigned int rows,
                              unsigned int k);

/* Stage-2 W5-L2: split one f32 row [n0 + n1] into two destination buffers
 * (d0[0..n0), d1[0..n1)) with ONE launch. The merged q_a+kv, idx_kv+idx_sc and
 * gate+up GEMMs write one contiguous row and then split it into the buffers the
 * legacy launches wrote; a single kernel keeps the merge at +1 launch per group
 * instead of two memcpy calls. Elementwise, deterministic, allocation-free and
 * sync-free: capture-safe and replay-stable. */
int ig_dense_lt_bf16_split2(void* d0, void* d1, const void* src, uint32_t n0,
                            uint32_t n1);

/* Resolve the bf16 descriptors + heuristic algorithm for one shape. Idempotent,
 * host-only apart from the one-time cuBLASLt handle/workspace allocation;
 * refused while the stream is capturing. Must be called for every
 * (m, n, k, lda, ldd) the recorded region will issue. */
int ig_dense_lt_bf16_warm(uint32_t m, uint32_t n, uint32_t k, uint32_t lda,
                          uint32_t ldd);

/* The GEMM: D f32 [m][ldd] (row stride ldd) = A bf16 [m][k] (row stride lda) *
 * B bf16 [n][k] (row-major, ld = k), CUBLAS_COMPUTE_32F, beta = 0 (C/D are the
 * same buffer and C is never read), alpha = 1 -- there is NO scale anywhere in
 * this entry (the q8_0 block scales are already folded into the bf16 values),
 * which is why it needs no epilogue and no alpha argument. ONE launch.
 * Warm-only: a missing plan is an error. */
int ig_dense_lt_bf16_gemm(void* d_f32, const void* a_bf16, const void* b_bf16,
                          uint32_t m, uint32_t n, uint32_t k, uint32_t lda,
                          uint32_t ldd);

/* Pro TP8 head: BF16 [m,7168] by BF16 [16160,7168] transposed, with FP32
 * accumulation rounded to BF16 [m,16160]. m is in [1,256]. Warm and launch
 * on the owner thread; GEMM enqueues on the per-thread stream. */
int ig_dense_lt_pro_head_warm(uint32_t m);
int ig_dense_lt_pro_head_gemm(void* d_bf16, const void* a_bf16,
                              const void* b_bf16, uint32_t m);

/* bf16 cache accounting for the load-time report. */
int ig_dense_lt_bf16_plan_count(void);
uint64_t ig_dense_lt_bf16_cache_bytes(void);

/* Device numeric gate for the bf16 path, per served shape (all four). Builds a
 * real q8_0 container from a deterministic payload, converts it with the ABI,
 * casts the activation tile with the ABI, runs the GEMM and checks
 *   (a) the WIRE -- the device output against an fp64 GEMM of the bf16 operands
 *       read back from the device (< 1e-4: f32 accumulation only), and
 *   (b) the FORMAT -- the same output against an fp64 GEMM of the container's
 *       f32 decode (< 5e-3: the bf16 conversion floor the drift gate accepts),
 * and for idx_proj additionally the f32 -> bf16 cast entry (that site's real
 * dtype). With `verbose` it prints one line per shape with both rel-RMS values,
 * the weight conversion rel-RMS, the worst row and max abs error. Returns 0 on
 * pass. GPU only. */
int ig_dense_lt_bf16_device_gate(int verbose);

/* Worst format rel-RMS measured by the last `ig_dense_lt_bf16_device_gate`. */
float ig_dense_lt_bf16_device_gate_rel_rms(void);

#ifdef __cplusplus
}
#endif

#endif /* DSV4_DENSE_LT_CABI_H */
