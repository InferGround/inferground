/* d41f_abi.h - C ABI between Rust and the C++ shim.
 * Subsystem rules: Rust crates call the C++ shim only through the C ABI in ds41f-shim/csrc/d41f_abi.h (POD types and opaque handles, an explicit stream on every call, errors as an int32 code plus a thread-local message, no exceptions across it).
 * Rules: POD only; no exceptions across the boundary; explicit stream.
 */
#ifndef D41F_ABI_H
#define D41F_ABI_H

#include <stddef.h>
#include <stdint.h>

#define D41F_ABI_VERSION 10u

/* Status codes. Every entry returns one of these; no exceptions cross the ABI. */
#define D41F_OK 0
#define D41F_ERR_INVALID (-1)
#define D41F_ERR_UNSUPPORTED (-2)
#define D41F_ERR_SHAPE (-3)
#define D41F_ERR_BACKEND (-4)

typedef struct d41f_tensor {
    void *data;
    int64_t shape[4];
    int64_t stride[4]; /* in elements, not bytes */
    int32_t ndim;
    int32_t dtype;
} d41f_tensor;

/* dtypes: 0 = f32, 1 = bf16, 2 = fp8_e4m3, 3 = fp8_e5m2, 4 = fp4, 5 = i32,
 * 6 = u8 used as bool (0/1). Upstream marks these tensors `T.bool`, which is one
 * byte, and the engine allocates the buffers, so keeping the width matches the
 * layouts the kernels and the runtime already agree on. */
#define D41F_DTYPE_F32 0
#define D41F_DTYPE_BF16 1
#define D41F_DTYPE_FP8_E4M3 2
#define D41F_DTYPE_FP8_E5M2 3
#define D41F_DTYPE_FP4 4
#define D41F_DTYPE_I32 5
#define D41F_DTYPE_U8 6
#ifdef __cplusplus
extern "C" {
#endif

uint32_t d41f_abi_version(void);
size_t d41f_abi_sizeof_tensor(void);
const char *d41f_backend_name(void);
const char *d41f_last_error(void);

/* Returns D41F_OK when the descriptor is well formed. */
int32_t d41f_check_tensor(const d41f_tensor *tensor);

/* D = A * B^T with A[M,K], B[N,K], D[M,N], all f32 and row-major.
 * Mirrors DeepGEMM gemm_nt layout; the mock backend computes on the host. */
int32_t d41f_gemm_nt_f32(const d41f_tensor *a, const d41f_tensor *b, d41f_tensor *d, void *stream);

/* Top-k over a 1-D f32 score vector. Ties keep the lower index (deterministic). */
int32_t d41f_topk_f32(const d41f_tensor *scores, d41f_tensor *values, d41f_tensor *indices,
                      int32_t k, void *stream);

/* Sparse MLA decode (FlashMLA sparse_decode_fwd shape contract).
 * q[b, s_q, h_q, d_qk], kv[num_blocks, page_block_size, h_k, bytes_per_token],
 * indices[b, s_q, topk], out[b, s_q, h_q, d_v].
 * Null optional pointers mean "absent". The mock build validates and reports
 * D41F_ERR_BACKEND: real math needs the CUDA backend. */
typedef struct d41f_mla_decode_args {
    const d41f_tensor *q;
    const d41f_tensor *kv;
    const d41f_tensor *indices;
    const d41f_tensor *topk_length; /* optional */
    const d41f_tensor *attn_sink;   /* optional */
    d41f_tensor *out;
    d41f_tensor *softmax_lse; /* optional */
    int32_t d_v;
    float sm_scale;
    int32_t batch_invariant;
} d41f_mla_decode_args;

int32_t d41f_mla_decode(const d41f_mla_decode_args *args, void *stream);

/* BF16-input GEMM-NT through DeepGEMM; d may be BF16 or FP32.
 * Implemented by the vendor translation unit
 * (DS41F_WITH_VENDOR=1); the mock build returns D41F_ERR_BACKEND. */
int32_t d41f_gemm_nt_bf16(const d41f_tensor *a, const d41f_tensor *b, d41f_tensor *d,
                          void *stream);
/* The same GEMM with M left to run time (DeepGEMM compiled_dims "nk", the DeepInfer profile's
 * choice): one kernel per N, K and tile configuration instead of one per row count, for callers
 * whose row count varies with the load (packed prefill). Same mock behaviour. */
int32_t d41f_gemm_nt_bf16_dynamic_m(const d41f_tensor *a, const d41f_tensor *b, d41f_tensor *d,
                                    void *stream);

/* Opaque owner of the verified original head cubin in the current CUDA context. */
int32_t d41f_native_head_load(const void *cubin, int32_t exemplar_rows, void **owner);
int32_t d41f_native_head_launch(const void *owner, const d41f_tensor *a, const d41f_tensor *b,
                                d41f_tensor *d, void *stream);
/* The same launch with K taken from A (256 or 5120) and a row-strided FP32 D. */
int32_t d41f_native_head_launch_strided(const void *owner, const d41f_tensor *a, const d41f_tensor *b,
                                        d41f_tensor *d, void *stream);
void d41f_native_head_destroy(void *owner);

/* Original M1024 N1056 K5120 merged projection; host launch glue only. */
/* True only when original init selected MK alignment 256 and PDL before any forward. */
uint32_t d41f_original_dg_profile_active(void);
int32_t d41f_original_current_hidden_projection(const d41f_tensor *a, const d41f_tensor *b,
    d41f_tensor *d, void *stream);
int32_t d41f_native_prefill_projection_load(const void *cubin, void **owner);
int32_t d41f_native_prefill_projection_launch(const void *owner, const d41f_tensor *a,
    const d41f_tensor *b, d41f_tensor *d, void *stream);
void d41f_native_prefill_projection_destroy(void *owner);

/* Experimental shifted Mega mHC at the FFN boundary; caller owns every tensor.
 * Inputs[9]: x, residual, old_pre, old_post, old_comb, fn, scale, base, norm_weight.
 * Outputs[8]: residual, new_pre, new_post, new_comb, norm_bf16, norm_fp8,
 * routed_sf, full_shared_sf_storage. See the model contract for exact shapes.
 * The native implementation refuses CUDA graph capture in this first stage. */
int32_t d41f_mega_mhc_ffn_validate(const d41f_tensor* const* inputs, int32_t num_inputs,
    d41f_tensor* const* outputs, int32_t num_outputs,
    float hc_norm_eps, float rmsnorm_eps, int32_t block_m);
int32_t d41f_mega_mhc_ffn(const d41f_tensor* const* inputs, int32_t num_inputs,
    d41f_tensor* const* outputs, int32_t num_outputs,
    float hc_norm_eps, float rmsnorm_eps, int32_t block_m, void* stream);

/* Generic native shifted bridge: 8 outputs retain the FFN contract above.
 * With 7 outputs, block_m must be zero and output[6] is the complete GEMM SF
 * allocation [align_up(tokens,4),40], I32, stride [1,align_up(tokens,4)].
 * The wrapper narrows that allocation to logical tokens without losing storage. */
int32_t d41f_mega_mhc_bridge_validate(const d41f_tensor* const* inputs, int32_t num_inputs,
    d41f_tensor* const* outputs, int32_t num_outputs,
    float hc_norm_eps, float rmsnorm_eps, int32_t block_m);
int32_t d41f_mega_mhc_bridge(const d41f_tensor* const* inputs, int32_t num_inputs,
    d41f_tensor* const* outputs, int32_t num_outputs,
    float hc_norm_eps, float rmsnorm_eps, int32_t block_m, void* stream);

/* The bridge's split-K bounds: DeepGEMM's mega mHC reduces the hidden dimension in
 * BLOCK_K-wide K blocks and supports at most kNumMaxSplits splits (layout/mega_mhc.cuh);
 * the vendor build checks both values against the vendored constants. */
#define D41F_MEGA_MHC_BLOCK_K 64
#define D41F_MEGA_MHC_MAX_SPLITS 64
/* D41F_OK when num_splits is a usable fixed split count for this hidden size:
 * 1 <= num_splits <= min(D41F_MEGA_MHC_MAX_SPLITS, hidden / D41F_MEGA_MHC_BLOCK_K).
 * Otherwise an error code, with the reason in d41f_last_error(). */
int32_t d41f_mega_mhc_splits_validate(int32_t num_splits, int32_t hidden);
/* d41f_mega_mhc_bridge (7 or 8 outputs, same contract) with the split count fixed by
 * the caller. d41f_mega_mhc_bridge lets DeepGEMM pick it per call from the row count,
 * so a row's result depends on how many rows share the call; a fixed count gives every
 * call the same reduction order. num_splits must pass d41f_mega_mhc_splits_validate. */
int32_t d41f_mega_mhc_bridge_fixed_splits(const d41f_tensor* const* inputs, int32_t num_inputs,
    d41f_tensor* const* outputs, int32_t num_outputs,
    float hc_norm_eps, float rmsnorm_eps, int32_t block_m, int32_t num_splits, void* stream);

/* Plain RoPE cache: CUDA F32 [rows,64], contiguous COS half then SIN half.
 * Pinned DeepInfer CUDA arange/pow/outer/polar producer, mscale=1.
 * Caller owns output. This experimental producer refuses graph capture. */
int32_t d41f_rope_cache_base_validate(const d41f_tensor* output, double base);
int32_t d41f_rope_cache_base(d41f_tensor* output, double base, void* stream);

/* Fixed-checkpoint native YaRN cache: caller-owned contiguous F32 [rows,64].
 * base160000/factor16/beta32,1/original65536, mscale1; eager initialization only. */
int32_t d41f_rope_cache_yarn_validate(const d41f_tensor* output, double base, double factor,
    double beta_fast, double beta_slow, double original_max);
int32_t d41f_rope_cache_yarn(d41f_tensor* output, double base, double factor,
    double beta_fast, double beta_slow, double original_max, void* stream);

/* Backend bring-up. Upstream DeepGEMM initialises its JIT runtime from Python
 * (deep_gemm/__init__.py -> init_jit); the Python layer is not part of this
 * port, so the caller owns that step.
 *
 * Every path is optional: a null field falls back to the DS41F_* environment
 * variable named in the comment, and then to a build-time default. Kept as POD
 * strings so the Rust side owns the lifetime; the shim copies what it needs.
 */
typedef struct d41f_backend_config {
    const char *cache_dir;       /* JIT kernel cache root. DS41F_JIT_CACHE_DIR */
    const char *deep_gemm_root;  /* dir holding include/deep_gemm. DS41F_DEEPGEMM_ROOT */
    const char *cutlass_include; /* CUTLASS include dir. DS41F_CUTLASS_DIR */
    const char *cuda_home;       /* CUDA toolkit root. DS41F_CUDA_HOME */
    /* Non-zero forbids DeepGEMM's cuBLASLt fast path, so the JIT-compiled
     * kernels run. Bit-reproducible and split-K free, which is what the parity
     * harness needs; production decode may leave this at zero. */
    int32_t deterministic_algorithms;
} d41f_backend_config;

/* Idempotent; safe to call from several initialisers. Returns D41F_OK,
 * D41F_ERR_INVALID on a malformed config, or D41F_ERR_BACKEND when the JIT
 * runtime refuses to come up (the reason lands in d41f_last_error). */
int32_t d41f_backend_init(const d41f_backend_config *config);

/* 1 once d41f_backend_init has succeeded, else 0. */
uint32_t d41f_backend_ready(void);

/* Loads every committed DeepGEMM JIT instance under the cache roots
 * (DG_JIT_CACHE_DIR, the writable root first) into the process's JIT runtime,
 * keyed as the runtime looks instances up, so no cubin is loaded mid-run. Call
 * after d41f_backend_init, before the first launch. `loaded` counts the
 * instances loaded, `present` those the runtime already held, `failed` the
 * entries whose cubin did not load (skipped; the first reason lands in
 * d41f_last_error). D41F_ERR_INVALID before the backend is ready. */
int32_t d41f_dg_jit_preload(uint64_t *loaded, uint64_t *present, uint64_t *failed);


#ifdef __cplusplus
}
#endif

/* The ported operator families live in their own headers (one group per family). */
#include "d41f_abi_w4.h"

/* Generated-kernel groups (one header per group). */
#include "d41f_abi_mhc.h"

/* Library entries (calls into the vendored libraries, not generated kernels). */
#include "d41f_abi_lib.h"

/* The kv-side norm+rope entry that feeds d41f_mla_prefill_fused. */
#include "d41f_abi_kvnorm.h"


/* The vision tower's varlen non-causal attention (16 heads x 64 dims bf16). */
#include "d41f_abi_vision_attn.h"
/* The vision tower's 2-D rotary and SwiGLU. */
#include "d41f_abi_vision_ops.h"

/* The sparse indexer (MQA logits and the per-query token top-k). */
#include "d41f_abi_indexer.h"

/* The greedy decode's logits-row top-2, computed where the row is. */
#include "d41f_abi_top2.h"

/* The q_b weight/scale row permutation on the device (FlashMLA's q_b layout recipe). */
#include "d41f_abi_permute.h"

/* The bf16 -> f32 widening where the bytes are (the compressor rows). */
#include "d41f_abi_bf16cast.h"

/* The device top-k for the candidate chain (the block and token selects). */
#include "d41f_abi_topk_dev.h"

/* One decode row's whole candidate chain, device-side. */
#include "d41f_abi_candidate_chain.h"

/* The prefill attention operand assembly, device-side (the fallback
 * entry for the unexported window=128 / topk=512 / stride=640 tuple). */
#include "d41f_abi_prefill_attn.h"

#endif
