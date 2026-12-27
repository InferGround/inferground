/* cuBLASLt BF16 GEMMs of Hy4f's vision tower (P6); see vit_gemm.h for the row-major contract.
 *
 * The reference (vLLM 5790aa81, UnquantizedLinearMethod -> F.linear) runs these layers as cuBLAS
 * BF16 GEMMs too; here bias, residual and position embedding are fused into one epilogue:
 * D = alpha * op(A) op(B) + beta * C, then the BIAS epilogue, one rounding.
 */
#include "vit_gemm.h"

#include <cublasLt.h>
#include <stdlib.h>
#include <string.h>

#define ALIGN 256u

struct hy4f_vit_gemm_lt {
    cublasLtHandle_t lt;
    void *workspace;
    size_t workspace_bytes;
};

struct hy4f_vit_gemm_plan {
    struct hy4f_vit_gemm_desc desc;
    cublasLtMatmulDesc_t op;
    cublasLtMatrixLayout_t a, b, d;
    cublasLtMatmulAlgo_t algo;
};

static int aligned(const void *p) { return ((uintptr_t)p % ALIGN) == 0; }

int hy4f_vit_gemm_open(void *workspace, size_t workspace_bytes, void **handle) {
    if (!handle || (workspace_bytes && !workspace) || !aligned(workspace)) return HY4F_VIT_GEMM_EINVAL;
    *handle = NULL;
    struct hy4f_vit_gemm_lt *h = calloc(1, sizeof(*h));
    if (!h) return HY4F_VIT_GEMM_ENOMEM;
    cublasStatus_t s = cublasLtCreate(&h->lt);
    if (s != CUBLAS_STATUS_SUCCESS) {
        free(h);
        return (int)s;
    }
    h->workspace = workspace;
    h->workspace_bytes = workspace_bytes;
    *handle = h;
    return 0;
}

int hy4f_vit_gemm_close(void *handle) {
    struct hy4f_vit_gemm_lt *h = handle;
    if (!h) return HY4F_VIT_GEMM_EINVAL;
    cublasStatus_t s = cublasLtDestroy(h->lt);
    free(h);
    return (int)s;
}

static int valid(const struct hy4f_vit_gemm_desc *d) {
    if (d->rows < 1 || d->n < 1 || d->cols_k < 1 || d->batch < 1) return 0;
    if (d->ldx < d->cols_k || d->ldw < d->cols_k || d->ldd < d->n) return 0;
    if (d->stride_x < 0 || d->stride_w < 0 || d->stride_c < 0 || d->stride_d < 0) return 0;
    if (d->beta_one != 0 && d->beta_one != 1) return 0;
    if (d->bias != 0 && d->bias != 1) return 0;
    /* C shares D's layout object (cuBLASLt's in-place rule needs it when C is D). */
    if (d->beta_one && (d->ldc != d->ldd || d->stride_c != d->stride_d)) return 0;
    return 1;
}

static cublasStatus_t layout(cublasLtMatrixLayout_t *out, uint64_t rows, uint64_t cols, int64_t ld,
                             int32_t batch, int64_t stride) {
    cublasStatus_t s = cublasLtMatrixLayoutCreate(out, CUDA_R_16BF, rows, cols, ld);
    if (s != CUBLAS_STATUS_SUCCESS || batch == 1) return s;
    s = cublasLtMatrixLayoutSetAttribute(*out, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch));
    if (s == CUBLAS_STATUS_SUCCESS)
        s = cublasLtMatrixLayoutSetAttribute(*out, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride,
                                             sizeof(stride));
    return s;
}

static int32_t config(const cublasLtMatmulAlgo_t *algo, cublasLtMatmulAlgoConfigAttributes_t attr) {
    size_t need = 0;
    if (cublasLtMatmulAlgoConfigGetAttribute(algo, attr, NULL, 0, &need) != CUBLAS_STATUS_SUCCESS ||
        need == 0 || need > sizeof(uint64_t))
        return -1;
    unsigned char raw[sizeof(uint64_t)] = {0};
    size_t written = 0;
    if (cublasLtMatmulAlgoConfigGetAttribute(algo, attr, raw, need, &written) != CUBLAS_STATUS_SUCCESS)
        return -1;
    uint8_t v8;
    uint16_t v16;
    uint32_t v32;
    uint64_t v64;
    switch (written) {
    case 1: memcpy(&v8, raw, 1); return (int32_t)v8;
    case 2: memcpy(&v16, raw, 2); return (int32_t)v16;
    case 4: memcpy(&v32, raw, 4); return (int32_t)v32;
    default: memcpy(&v64, raw, 8); return (int32_t)v64;
    }
}

void hy4f_vit_gemm_plan_destroy(hy4f_vit_gemm_plan *p) {
    if (!p) return;
    if (p->a) cublasLtMatrixLayoutDestroy(p->a);
    if (p->b) cublasLtMatrixLayoutDestroy(p->b);
    if (p->d) cublasLtMatrixLayoutDestroy(p->d);
    if (p->op) cublasLtMatmulDescDestroy(p->op);
    free(p);
}

int hy4f_vit_gemm_plan_create(void *handle, const struct hy4f_vit_gemm_desc *desc, const void *bias,
                             hy4f_vit_gemm_plan **plan, struct hy4f_vit_gemm_algo_info *info) {
    struct hy4f_vit_gemm_lt *h = handle;
    if (!h || !desc || !plan || !info || !valid(desc) || (desc->bias && !bias)) return HY4F_VIT_GEMM_EINVAL;
    if (desc->bias && !aligned(bias)) return HY4F_VIT_GEMM_EALIGN;
    *plan = NULL;
    memset(info, 0, sizeof(*info));
    hy4f_vit_gemm_plan *p = calloc(1, sizeof(*p));
    if (!p) return HY4F_VIT_GEMM_ENOMEM;
    p->desc = *desc;
    cublasStatus_t s = cublasLtMatmulDescCreate(&p->op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    const cublasLtEpilogue_t epilogue = desc->bias ? CUBLASLT_EPILOGUE_BIAS : CUBLASLT_EPILOGUE_DEFAULT;
    const int32_t bias_type = CUDA_R_16BF;
    if (s == CUBLAS_STATUS_SUCCESS)
        s = cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
    if (s == CUBLAS_STATUS_SUCCESS)
        s = cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
    if (s == CUBLAS_STATUS_SUCCESS)
        s = cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue));
    if (s == CUBLAS_STATUS_SUCCESS && desc->bias) {
        s = cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bias_type,
                                           sizeof(bias_type));
        if (s == CUBLAS_STATUS_SUCCESS)
            s = cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias));
    }
    /* Stored shapes (column-major): A = W is cols_k x n (transposed by op), B = X is
     * cols_k x rows, C and D are n x rows. */
    if (s == CUBLAS_STATUS_SUCCESS)
        s = layout(&p->a, (uint64_t)desc->cols_k, (uint64_t)desc->n, desc->ldw, desc->batch, desc->stride_w);
    if (s == CUBLAS_STATUS_SUCCESS)
        s = layout(&p->b, (uint64_t)desc->cols_k, (uint64_t)desc->rows, desc->ldx, desc->batch, desc->stride_x);
    if (s == CUBLAS_STATUS_SUCCESS)
        s = layout(&p->d, (uint64_t)desc->n, (uint64_t)desc->rows, desc->ldd, desc->batch, desc->stride_d);
    cublasLtMatmulPreference_t pref = NULL;
    if (s == CUBLAS_STATUS_SUCCESS) s = cublasLtMatmulPreferenceCreate(&pref);
    const uint64_t ws = h->workspace_bytes;
    /* No split-K: one dot-product sequence per output, the same algorithm for a fixed shape. */
    const uint32_t reduction = CUBLASLT_REDUCTION_SCHEME_NONE;
    const uint32_t alignment = ALIGN;
    if (s == CUBLAS_STATUS_SUCCESS)
        s = cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
    if (s == CUBLAS_STATUS_SUCCESS)
        s = cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &reduction,
                                                 sizeof(reduction));
    const cublasLtMatmulPreferenceAttributes_t aligns[] = {
        CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES,
        CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES};
    for (size_t i = 0; s == CUBLAS_STATUS_SUCCESS && i < sizeof(aligns) / sizeof(aligns[0]); ++i)
        s = cublasLtMatmulPreferenceSetAttribute(pref, aligns[i], &alignment, sizeof(alignment));
    cublasLtMatmulHeuristicResult_t results[8];
    int count = 0;
    memset(results, 0, sizeof(results));
    if (s == CUBLAS_STATUS_SUCCESS)
        s = cublasLtMatmulAlgoGetHeuristic(h->lt, p->op, p->a, p->b, p->d, p->d, pref, 8, results, &count);
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (s != CUBLAS_STATUS_SUCCESS) {
        hy4f_vit_gemm_plan_destroy(p);
        return (int)s;
    }
    if (count < 1 || results[0].state != CUBLAS_STATUS_SUCCESS || results[0].workspaceSize > ws ||
        config(&results[0].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM) > 1) {
        hy4f_vit_gemm_plan_destroy(p);
        return HY4F_VIT_GEMM_ENOALGO;
    }
    p->algo = results[0].algo;
    info->heuristic_results = count;
    info->workspace_bytes = results[0].workspaceSize;
    info->waves_count = results[0].wavesCount;
    info->algo_id = config(&p->algo, CUBLASLT_ALGO_CONFIG_ID);
    info->tile_id = config(&p->algo, CUBLASLT_ALGO_CONFIG_TILE_ID);
    info->splitk_num = config(&p->algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM);
    info->reduction_scheme = config(&p->algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME);
    info->cta_swizzling = config(&p->algo, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING);
    info->custom_option = config(&p->algo, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION);
    info->stages_id = config(&p->algo, CUBLASLT_ALGO_CONFIG_STAGES_ID);
    info->inner_shape_id = config(&p->algo, CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID);
    info->cluster_shape_id = config(&p->algo, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID);
    *plan = p;
    return 0;
}

int hy4f_vit_gemm_run(void *handle, hy4f_vit_gemm_plan *p, const void *x, const void *w, const void *c,
                     void *d, const void *bias, void *stream) {
    struct hy4f_vit_gemm_lt *h = handle;
    if (!h || !p || !x || !w || !d || !stream || (p->desc.beta_one && !c) || (p->desc.bias && !bias))
        return HY4F_VIT_GEMM_EINVAL;
    if (!aligned(x) || !aligned(w) || !aligned(d) || (p->desc.beta_one && !aligned(c)) ||
        (p->desc.bias && !aligned(bias)))
        return HY4F_VIT_GEMM_EALIGN;
    if (p->desc.bias) {
        cublasStatus_t s =
            cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias));
        if (s != CUBLAS_STATUS_SUCCESS) return (int)s;
    }
    const float alpha = 1.0f, beta = p->desc.beta_one ? 1.0f : 0.0f;
    return (int)cublasLtMatmul(h->lt, p->op, &alpha, w, p->a, x, p->b, &beta, p->desc.beta_one ? c : d, p->d, d,
                               p->d, &p->algo, h->workspace, h->workspace_bytes, (cudaStream_t)stream);
}

int hy4f_vit_gemm_versions(uint64_t *cublaslt, uint64_t *cudart) {
    if (!cublaslt || !cudart) return HY4F_VIT_GEMM_EINVAL;
    *cublaslt = (uint64_t)cublasLtGetVersion();
    *cudart = (uint64_t)cublasLtGetCudartVersion();
    return 0;
}
