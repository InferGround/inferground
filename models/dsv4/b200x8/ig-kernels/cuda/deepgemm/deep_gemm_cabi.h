/* S1 W-D: C ABI shell around the vendored DeepGEMM SM100 FP8/FP4 GEMM.
 *
 * This header is the only surface the Rust FFI (ig-kernels) and the selftest
 * driver use. It deliberately avoids torch: tensors cross as plain
 * (pointer, dtype, sizes, strides) records. The implementation includes
 * DeepGEMM host launcher headers through the minimal torch shim under
 * torch_shim/, so no libtorch and no Python interpreter are linked.
 *
 * English-only code (gate: scripts/check-code-english.sh).
 */
#ifndef DEEP_GEMM_CABI_H
#define DEEP_GEMM_CABI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DG_OK 0
#define DG_ERR_ARG 1
#define DG_ERR_RUNTIME 2

/* Element kinds accepted by the launcher. FP4 is the official packed E2M1
 * container (two FP4 values per byte, low nibble first). */
typedef enum {
    DG_DTYPE_F8_E4M3 = 0,
    DG_DTYPE_FP4 = 1,
    DG_DTYPE_INT32 = 2,
    DG_DTYPE_BF16 = 3,
    DG_DTYPE_F32 = 4,
} dg_dtype;

/* One device buffer. sizes/strides are in logical elements of dtype; packed
 * FP4 and packed-SF tensors pass the physical strides DeepGEMM needs (for
 * example a [G, n, k] logical FP4 tensor has row stride k/2 bytes). */
typedef struct {
    void* data;
    int64_t sizes[3];
    int64_t strides[3];
    int32_t ndim;
    int32_t dtype;
} dg_tensor;

/* One-time JIT bootstrap. package_root must be an absolute directory whose
 * include/ holds deep_gemm/, cutlass/ and cute/ (the installed DeepGEMM
 * include layout). DS_GEMM_CACHE, when set, becomes the DeepJIT disk cache
 * (JIT_CACHE_DIR). Returns DG_OK or an error code; dg_last_error() details. */
int dg_init(const char* package_root);

/* SM100 masked/contiguous m-grouped launcher M/K alignment (128). Callers
 * must pad M to a multiple of this; m < alignment overruns the flattened 2D
 * TMA store (upstream DeepGEMM issue #15). */
int dg_mk_alignment(void);

/* Last error message on this thread (never NULL; empty after success). */
const char* dg_last_error(void);

/* SM100 1D1D block-scale GEMM.
 *
 *   masked == 0: dense NT. A[M,K], SFA, B[N,K], SFB, D[M,N]; num_groups = 1.
 *   masked == 1: m-grouped masked. A[G,m,K], SFA, B[G,n,K], SFB, D[G,m,n]
 *                and masked_m[G] int32 (valid rows per group).
 *
 * Dtypes select the MMA kind: E4M3 x E4M3, E2M1 x E2M1 (MXF4), or a mixed
 * E4M3 x E2M1 pair. SF tensors are int32 packed UE8M0 (gran_k_a, gran_k_b).
 * stream is a cudaStream_t as void*; NULL selects the per-thread stream. */
int dg_gemm_1d1d(const dg_tensor* a, const dg_tensor* sfa,
                 const dg_tensor* b, const dg_tensor* sfb,
                 const dg_tensor* d, const dg_tensor* masked_m,
                 int32_t num_groups, int32_t m, int32_t n, int32_t k,
                 int32_t expected_m, int32_t gran_k_a, int32_t gran_k_b,
                 int32_t masked, void* stream);

/* SM100 m-grouped contiguous block-scale GEMM (the vLLM/SGLang MoE main path).
 *
 *   A[M,K] E4M3, SFA, B[G,N,K] MXFP4/E4M3, SFB, D[M,N], m_indices[M] int32.
 *   m_indices maps each row to its group; padding rows carry -1 and are
 *   skipped by the scheduler (a whole BLOCK_M whose first row is -1 is
 *   dropped). Rows are laid out group by group, each group starting on a
 *   dg_mk_alignment() boundary, so m must be a multiple of that alignment.
 *   A-SF is the compact [M, ceil(k/(gran_k_a*4))] int32 UE8M0 layout with
 *   row stride 1 and word stride M. Stream semantics match dg_gemm_1d1d. */
int dg_gemm_contiguous_1d1d(const dg_tensor* a, const dg_tensor* sfa,
                            const dg_tensor* b, const dg_tensor* sfb,
                            const dg_tensor* d, const dg_tensor* m_indices,
                            int32_t num_groups, int32_t m, int32_t n, int32_t k,
                            int32_t gran_k_a, int32_t gran_k_b, void* stream);

/* Device functional gate: builds synthetic FP8 / MXFP4 / FP8xFP4 cases,
 * runs the SM100 launcher, and compares against a host fp32 dequant
 * reference. Returns 0 when every case is within tolerance, 1 otherwise.
 * verbose > 0 prints one JSON line per case. Requires a CUDA device. */
int dg_selftest(int32_t verbose);

#ifdef __cplusplus
}
#endif

#endif  /* DEEP_GEMM_CABI_H */
