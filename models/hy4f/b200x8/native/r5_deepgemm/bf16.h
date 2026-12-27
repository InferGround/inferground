// SPDX-License-Identifier: Apache-2.0
// Hy4f's BF16 GEMMs under batch_invariant: host wrappers of DeepGEMM 0.2.2's deterministic BF16
// kernels (DeepGEMM's own SM100 kernels: persistent grid, fixed block_k, no split-K).
//   head and router: bf16_gemm_nt with use_deterministic_algorithms
//     (true), FP32 out, the arm A4 the M-invariance step proved invariant and bitwise equal to the
//     competitor at every M;
//   the indexer projection and the projections served at the checkpoint's BF16: the same kernel with a
//     BF16 D, for n = 160 (wk and weights_proj; measured invariant in the rows on one GPU) and for
//     the other shapes of HY4F_BF16_OUT_SHAPES (each needs its own M-invariance proof), which run with
//     batch_invariant on or off;
//   the absorbed bmm: einsum "bhr,hdr->bhd" on the
//     engine's layouts with use_cublaslt false (DeepGEMM's sm100_bf16_bhr_hdr_bhd).
// Host code only: the kernels are DeepGEMM's, loaded from the deepgemm group's cache.
#ifndef HY4F_BF16_H
#define HY4F_BF16_H

#include <stdint.h>

#include "tvm_ffi_c_api.h"

#ifndef HY4F_CAPACITY_ROWS
#define HY4F_CAPACITY_ROWS 64
#endif

/* The two shapes (N, K) the deepgemm group's cache holds for FP32-out BF16 (manifest shapes.bf16_gemm_nk). */
#define HY4F_BF16_K 3072
#define HY4F_BF16_HEAD_N 120832
#define HY4F_BF16_ROUTER_N 512
/* Hy4f BF16-out shapes (manifest shapes.bf16o_gemm_nk):
 * - Compressed Indexer: query_projection (2048 x 1024), token_key (128 x 3072), key_value/gate (256 x 3072),
 *   head_weight (16 x 3072), fused indexer key+weight (400 x 3072)
 * - Attention: q_a+kv_a (1600 x 3072), q_a (1024 x 3072), kv_a (576 x 3072),
 *   DSA q_b (8192 x 1024), SWA q_b (16384 x 1024),
 *   DSA linear_gate (8192 x 3072), SWA linear_gate (16384 x 3072),
 *   DSA o_proj (3072 x 8192), SWA o_proj (3072 x 16384)
 * - Dense L0 & DFly2 MLP: dense gate/up (13824 x 3072; fused 27648 x 3072), dense down (3072 x 13824),
 *   dfly gate/up (9216 x 3072; fused 18432 x 3072), dfly down (3072 x 9216)
 * - LatentMoE: routed_down (1536 x 3072), routed_up (3072 x 1536),
 *   shared gate+up (3072 x 3072), shared down (3072 x 1536)
 * - Engram: fused 4 key_projs + 1 value_proj (15360 x 1536), single key/value proj (3072 x 1536) */
#define HY4F_BF16_INDEX_N 400
#define HY4F_BF16_INDEX_QUERY_N 2048
#define HY4F_BF16_INDEX_QUERY_K 1024
#define HY4F_BF16_QKV_A_N 1600
#define HY4F_BF16_DSA_QUERY_B_N 8192
#define HY4F_BF16_SWA_QUERY_B_N 16384
#define HY4F_BF16_QUERY_B_K 1024
#define HY4F_BF16_DSA_ATTENTION_GATE_N 8192
#define HY4F_BF16_SWA_ATTENTION_GATE_N 16384
#define HY4F_BF16_ATTENTION_OUT_N 3072
#define HY4F_BF16_DSA_ATTENTION_OUT_K 8192
#define HY4F_BF16_SWA_ATTENTION_OUT_K 16384
#define HY4F_BF16_DENSE_GATE_UP_N 13824
#define HY4F_BF16_DENSE_GATE_UP_FUSED_N 27648
#define HY4F_BF16_DENSE_DOWN_N 3072
#define HY4F_BF16_DENSE_DOWN_K 13824
#define HY4F_BF16_DFLY_GATE_UP_N 9216
#define HY4F_BF16_DFLY_GATE_UP_FUSED_N 18432
#define HY4F_BF16_DFLY_DOWN_K 9216
#define HY4F_BF16_SHARED_GATE_UP_N 3072
#define HY4F_BF16_SHARED_DOWN_N 3072
#define HY4F_BF16_SHARED_DOWN_K 1536
#define HY4F_BF16_LATENT_DOWN_N 1536
#define HY4F_BF16_ENGRAM_FUSED_N 15360
#define HY4F_BF16_ENGRAM_K 1536
/* Every accepted BF16-out (n, k), as the rows of an int64_t [][2] initializer. */
#define HY4F_BF16_OUT_SHAPES                                                                                  \
    {HY4F_BF16_INDEX_N, HY4F_BF16_K}, {128, HY4F_BF16_K}, {256, HY4F_BF16_K}, {16, HY4F_BF16_K},              \
        {HY4F_BF16_INDEX_QUERY_N, HY4F_BF16_INDEX_QUERY_K},                                                   \
        {HY4F_BF16_QKV_A_N, HY4F_BF16_K}, {1024, HY4F_BF16_K}, {576, HY4F_BF16_K},                            \
        {HY4F_BF16_DSA_QUERY_B_N, HY4F_BF16_QUERY_B_K}, {HY4F_BF16_SWA_QUERY_B_N, HY4F_BF16_QUERY_B_K},       \
        {HY4F_BF16_DSA_ATTENTION_GATE_N, HY4F_BF16_K}, {HY4F_BF16_SWA_ATTENTION_GATE_N, HY4F_BF16_K},         \
        {HY4F_BF16_ATTENTION_OUT_N, HY4F_BF16_DSA_ATTENTION_OUT_K},                                           \
        {HY4F_BF16_ATTENTION_OUT_N, HY4F_BF16_SWA_ATTENTION_OUT_K},                                           \
        {HY4F_BF16_DENSE_GATE_UP_N, HY4F_BF16_K}, {HY4F_BF16_DENSE_GATE_UP_FUSED_N, HY4F_BF16_K},             \
        {HY4F_BF16_DENSE_DOWN_N, HY4F_BF16_DENSE_DOWN_K},                                                     \
        {HY4F_BF16_DFLY_GATE_UP_N, HY4F_BF16_K}, {HY4F_BF16_DFLY_GATE_UP_FUSED_N, HY4F_BF16_K},               \
        {HY4F_BF16_DENSE_DOWN_N, HY4F_BF16_DFLY_DOWN_K},                                                      \
        {HY4F_BF16_SHARED_GATE_UP_N, HY4F_BF16_K}, {HY4F_BF16_SHARED_DOWN_N, HY4F_BF16_SHARED_DOWN_K},        \
        {HY4F_BF16_LATENT_DOWN_N, HY4F_BF16_K}, {HY4F_BF16_ENGRAM_FUSED_N, HY4F_BF16_ENGRAM_K}

/* The one lowered DeepGEMM SM count a BF16-out GEMM may run at: the device's 148 SMs less the 64 the MoE
 * combine takes on its communication stream while a shared expert's projections run beside it (the moe
 * manifest's extend_combine_overlap_sms). Only a shared expert's two shapes (the fused gate and up,
 * HY4F_BF16_SHARED_GATE_UP_N by HY4F_BF16_K, and the down, HY4F_BF16_SHARED_DOWN_N by HY4F_BF16_SHARED_DOWN_K) run
 * at it: the deepgemm group's cache holds their kernels at both counts, and DeepGEMM's deterministic BF16 GEMM
 * (no split-K) gives the same bits at both. */
#define HY4F_BF16_SHARED_OVERLAP_SMS 84

/* The absorbed bmm (manifest shapes.bhr_hdr_bhd): 32 heads (DSA) or 64 heads (SWA). */
#define HY4F_BF16_HEADS 64
#define HY4F_BF16_DSA_HEADS 32
#define HY4F_BF16_SWA_HEADS 64

#ifdef __cplusplus
extern "C" {
#endif

int hy4f_bf16_capacity_rows(void);

/* D[m, n] FP32 = A[m, k] BF16 x B[n, k]^T BF16, all contiguous row-major (A and B K-major), on the
 * device's current C10 stream: bf16_gemm_nt(a, b, d, c = None, compiled_dims = "", alpha = None). m in
 * 1..HY4F_CAPACITY_ROWS, (n, k) one of the two shapes, 16-byte aligned pointers. -1001 refused. */
int hy4f_bf16_gemm_nt(TVMFFISafeCallType gemm, int device, const void *a, const void *b, void *d, int64_t m,
                     int64_t n, int64_t k);

/* The same with a BF16 D: D[m, n] BF16 = A[m, k] BF16 x B[n, k]^T BF16, (n, k) one of HY4F_BF16_OUT_SHAPES
 * (the indexer projection and layer 0's projections at the checkpoint's BF16). -1001 refused. */
int hy4f_bf16_gemm_nt_bf16(TVMFFISafeCallType gemm, int device, const void *a, const void *b, void *d, int64_t m,
                          int64_t n, int64_t k);

/* The absorbed bmm of `rows` tokens: einsum("bhr,hdr->bhd", A, B, D, c = None, use_cublaslt = false).
 *   value_path 0 (query): A [rows, 64, 192] the q_nope part of the token-major query [rows, 64, 256]
 *     (strides {64 * 256, 256, 1}); B the key bank [64, 512, 192]; D the head-major output
 *     [64, rows, 512], passed as [rows, 64, 512] with strides {512, rows * 512, 1};
 *   value_path 1 (value): A the token-major latent [rows, 64, 512]; B the value bank [64, 256, 512];
 *     D the token-major output [rows, 64, 256].
 * The same memory hy4f_capacity_absorb_bmm reads and writes. rows in 1..HY4F_CAPACITY_ROWS, 16-byte
 * aligned pointers. -1001 refused. */
int hy4f_bf16_absorb_einsum(TVMFFISafeCallType einsum, int device, int value_path, const void *input,
                           const void *bank, void *output, int64_t rows);
int hy4f_bf16_absorb_einsum_heads(TVMFFISafeCallType einsum, int device, int value_path, int64_t heads,
                                 const void *input, const void *bank, void *output, int64_t rows);

/* use_deterministic_algorithms(true), then get_deterministic_algorithms() must read back true.
 * Process-wide in DeepGEMM; of the entries the engine calls, only bf16_gemm_* read it. */
int hy4f_bf16_deterministic(TVMFFISafeCallType use, TVMFFISafeCallType get);

/* DeepGEMM's current SM count (get_num_sms()) into *sms. */
int hy4f_bf16_num_sms(TVMFFISafeCallType get_num_sms, int64_t *sms);

/* The SM-count rule of hy4f_bf16_gemm_nt_bf16_on_stream, for DeepGEMM's current count `sms` on a device of
 * `device_sms` SMs: 0 when the two are equal, or when sms is HY4F_BF16_SHARED_OVERLAP_SMS and (n, k) is a shared
 * expert's fused gate and up or its down; -1005 otherwise. */
int hy4f_bf16_out_sms_rule(int64_t sms, int64_t device_sms, int64_t n, int64_t k);

/* hy4f_bf16_gemm_nt on `stream` (set as the device's current C10 stream around the call, restored
 * after), refused (-1005) unless DeepGEMM's SM count is the device's: DeepGEMM builds the SM count into
 * its kernels, and the cache holds the head's and the router's at the device's count only. */
int hy4f_bf16_gemm_nt_on_stream(TVMFFISafeCallType gemm, TVMFFISafeCallType get_num_sms, void *stream, int device,
                               const void *a, const void *b, void *d, int64_t m, int64_t n, int64_t k);

/* hy4f_bf16_gemm_nt_bf16 on `stream`, refused (-1005) unless hy4f_bf16_out_sms_rule admits DeepGEMM's SM count
 * for (n, k): a shared expert's two shapes run at the device's count or at HY4F_BF16_SHARED_OVERLAP_SMS (the
 * engine lowers it around the shared MLP it runs beside the MoE combine), every other shape at the device's
 * count only. hy4f_bf16_absorb_einsum on `stream`, with hy4f_bf16_gemm_nt_on_stream's rule. */
int hy4f_bf16_gemm_nt_bf16_on_stream(TVMFFISafeCallType gemm, TVMFFISafeCallType get_num_sms, void *stream,
                                    int device, const void *a, const void *b, void *d, int64_t m, int64_t n,
                                    int64_t k);
int hy4f_bf16_absorb_einsum_on_stream(TVMFFISafeCallType einsum, TVMFFISafeCallType get_num_sms, void *stream,
                                     int device, int value_path, const void *input, const void *bank, void *output,
                                     int64_t rows);
int hy4f_bf16_absorb_einsum_heads_on_stream(TVMFFISafeCallType einsum, TVMFFISafeCallType get_num_sms, void *stream,
                                           int device, int value_path, int64_t heads, const void *input,
                                           const void *bank, void *output, int64_t rows);

/* The end of weight loading: the libtorch caching allocator returns its cached, unused blocks to the driver
 * (emptyCache); *reserved_before and *reserved_after are its reserved bytes on `device` around the call.
 * -1001 refused, -1007 the allocator threw (no device state, for one). bf16_stream.cc. */
int hy4f_bf16_empty_cache(int device, int64_t *reserved_before, int64_t *reserved_after);

/* After the cache is returned: the libtorch caching allocator takes a large segment of `large_bytes` (more than
 * 1 MiB: the large pool) and `small_bytes` in 1 MiB small-pool blocks (a whole number of them, at most 64; two
 * to a 2 MiB small segment) on `stream`, which must belong to `device`, and frees them all at once, so they stay
 * cached on that stream for the tensors later allocated there (DeepEP's per-round tensors on the rank stream).
 * *reserved_before and *reserved_after are its reserved bytes on `device` around the call. -1001 refused,
 * -1007 the allocator threw (out of memory, for one): whatever was taken before is freed again, so nothing is
 * held outside the cache. bf16_stream.cc. */
int hy4f_bf16_reserve_cache(int device, void *stream, int64_t large_bytes, int64_t small_bytes,
                           int64_t *reserved_before, int64_t *reserved_after);

/* The libtorch caching allocator's counters on `device`, over all its pools: reserved bytes (segments held from
 * the driver, in use or cached) and allocated bytes (live blocks), each current and its peak since the process
 * start or the last hy4f_bf16_reset_cache_peaks. Reads only. -1001 refused, -1007 the allocator threw (no device
 * state, for one). bf16_stream.cc. */
int hy4f_bf16_cache_stats(int device, int64_t *reserved_current, int64_t *reserved_peak, int64_t *allocated_current,
                         int64_t *allocated_peak);

/* The allocator's peaks on `device` restart from its current values; called once, at the end of startup after
 * the reserve, so the peaks hy4f_bf16_cache_stats reads cover serving, not the weight load. -1001 refused, -1007
 * the allocator threw. bf16_stream.cc. */
int hy4f_bf16_reset_cache_peaks(int device);

#ifdef __cplusplus
}
#endif

#endif
