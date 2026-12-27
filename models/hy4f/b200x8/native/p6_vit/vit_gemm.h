/* cuBLASLt BF16 GEMMs of Hy4f's vision tower (P6), stated row-major:
 *
 *   D[b][r, j] = sum_k X[b][r, k] * W[b][j, k]  (+ bias[j])  (+ C[b][r, j] when beta_one)
 *
 * for r < rows, j < n, k < cols_k, b < batch; X, W, C, D BF16, row strides ldx, ldw, ldc, ldd and
 * batch strides stride_* in elements; float accumulation and one rounding of the whole sum into D
 * (cuBLASLt's BIAS epilogue adds the bias in the epilogue, before the conversion to BF16). C may
 * be D (in place) with ldc == ldd and stride_c == stride_d. This is cuBLAS's column-major
 * D^T = W * X^T with m = n, n = rows, k = cols_k, A = W (transposed), B = X.
 *
 * A plan (hy4f_vit_gemm_plan) fixes the descriptor and the algorithm (the first heuristic result
 * with split-K reductions excluded, so that a fixed shape always runs the same algorithm and
 * gives the same bits); hy4f_vit_gemm_run only binds pointers. Every pointer must be 256-byte
 * aligned (cuBLASLt's default alignment preference, which the heuristic assumes).
 *
 * Entries return 0, a negative HY4F_VIT_GEMM_* code, or the positive cublasStatus_t.
 */
#ifndef HY4F_VIT_GEMM_H
#define HY4F_VIT_GEMM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    HY4F_VIT_GEMM_EINVAL = -1, /* null pointer, bad sizes or strides */
    HY4F_VIT_GEMM_EALIGN = -2, /* a pointer not 256-byte aligned */
    HY4F_VIT_GEMM_ENOALGO = -3, /* the heuristic returned no algorithm */
    HY4F_VIT_GEMM_ENOMEM = -4, /* host allocation failed */
};

struct hy4f_vit_gemm_desc {
    int32_t rows;
    int32_t n;
    int32_t cols_k;
    int32_t batch;
    int64_t ldx, ldw, ldc, ldd;
    int64_t stride_x, stride_w, stride_c, stride_d;
    int32_t beta_one; /* 0: D = X W^T (+ bias); 1: D = X W^T (+ bias) + C */
    int32_t bias;     /* 1: add the BF16 vector bias[n] */
};

/* What the heuristic chose (cuBLASLt's algorithm configuration attributes), for run logs. */
struct hy4f_vit_gemm_algo_info {
    int32_t algo_id;
    int32_t tile_id;
    int32_t splitk_num;
    int32_t reduction_scheme;
    int32_t cta_swizzling;
    int32_t custom_option;
    int32_t stages_id;
    int32_t inner_shape_id;
    int32_t cluster_shape_id;
    int32_t heuristic_results;
    uint64_t workspace_bytes;
    float waves_count;
};

typedef struct hy4f_vit_gemm_plan hy4f_vit_gemm_plan;

/* cublasLtCreate; the workspace (device, 256-byte aligned) serves every plan of this handle. */
int hy4f_vit_gemm_open(void *workspace, size_t workspace_bytes, void **handle);
int hy4f_vit_gemm_close(void *handle);
/* The algorithm is chosen for these pointers' alignment; `bias` must be the pointer (or one with
 * the same 256-byte alignment) the runs will pass. */
int hy4f_vit_gemm_plan_create(void *handle, const struct hy4f_vit_gemm_desc *desc, const void *bias,
                             hy4f_vit_gemm_plan **plan, struct hy4f_vit_gemm_algo_info *info);
void hy4f_vit_gemm_plan_destroy(hy4f_vit_gemm_plan *plan);
/* c may be NULL when the plan's beta_one is 0; bias may be NULL when its bias is 0. */
int hy4f_vit_gemm_run(void *handle, hy4f_vit_gemm_plan *plan, const void *x, const void *w,
                     const void *c, void *d, const void *bias, void *stream);
/* cublasLtGetVersion and cublasLtGetCudartVersion. */
int hy4f_vit_gemm_versions(uint64_t *cublaslt, uint64_t *cudart);

#ifdef __cplusplus
}
#endif

#endif
