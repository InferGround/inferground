// SPDX-License-Identifier: Apache-2.0
// Host test of vit_gemm.c against a stand-in cuBLASLt (no GPU, no cuBLAS library): the stand-in
// records every descriptor, layout and preference attribute and evaluates cublasLtMatmul with
// cuBLAS's documented column-major semantics, D = alpha * op(A) op(B) + beta * C, then the bias
// epilogue (bias[i] added to row i of D), in double, rounded once to BF16. Each case is one of the
// GEMM shapes the vision tower runs (vit_gemm.h states them row-major) at a small size; the
// result of the recorded call must equal, bit for bit, the row-major formula of vit_gemm.h
// computed directly here with the same summation order. The merger cases also compare the two
// accumulated GEMMs over the (ky, kx, c)-reordered weight with the 2x2 convolution over the
// checkpoint's (c, ky, kx) order.
//
// Built and run by the vit native build (models/hy4f/b200x8/hy4f-serve/tools/build-vit.py) before it links
// libhy4f_vit.so:
//   cc -std=c11 -O2 -Wall -Wextra -Werror -I<cuda>/include -I<p6_vit> vit_gemm_test.c -o vit_gemm_test
// Prints HY4F_VIT_GEMM_ABI PASS cases=N.
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vit_gemm.c"

// ---------------------------------------------------------------- BF16 helpers

static uint16_t to_bf16(double v) {
    float f = (float)v;
    uint32_t u;
    memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t)(u >> 16);
}

static double from_bf16(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

// Rounding a double straight to BF16 (as the GPU epilogue does with its float accumulator) can
// differ from going through float for values near a tie; the stand-in and the direct formula use
// the same helper, so the comparison is exact either way.

// ---------------------------------------------------------------- stand-in cuBLASLt

struct fake_layout {
    int32_t type;
    uint64_t rows, cols;
    int64_t ld;
    int32_t batch;
    int64_t stride;
};
_Static_assert(sizeof(struct fake_layout) <= sizeof(cublasLtMatrixLayoutOpaque_t), "layout size");

struct fake_desc {
    int32_t compute, scale;
    int32_t transa, transb, epilogue, bias_type;
    const void *bias;
    int bias_set;
};
_Static_assert(sizeof(struct fake_desc) <= sizeof(cublasLtMatmulDescOpaque_t), "desc size");

struct fake_pref {
    uint64_t workspace;
    uint32_t reduction;
    uint32_t align[4];
    int reduction_set;
};
_Static_assert(sizeof(struct fake_pref) <= sizeof(cublasLtMatmulPreferenceOpaque_t), "pref size");

static int handles, layouts_live, descs_live, prefs_live, heuristic_calls, matmul_calls;
static uint64_t last_heuristic_workspace;

#define AS(type, p) ((struct type *)(void *)(p))

cublasStatus_t cublasLtCreate(cublasLtHandle_t *h) {
    static int token;
    *h = (cublasLtHandle_t)(void *)&token;
    ++handles;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtDestroy(cublasLtHandle_t h) {
    (void)h;
    --handles;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatrixLayoutCreate(cublasLtMatrixLayout_t *out, cudaDataType type, uint64_t rows,
                                          uint64_t cols, int64_t ld) {
    cublasLtMatrixLayoutOpaque_t *o = calloc(1, sizeof(*o));
    struct fake_layout *l = AS(fake_layout, o);
    l->type = (int32_t)type;
    l->rows = rows;
    l->cols = cols;
    l->ld = ld;
    l->batch = 1;
    l->stride = 0;
    *out = o;
    ++layouts_live;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatrixLayoutDestroy(cublasLtMatrixLayout_t l) {
    free(l);
    --layouts_live;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatrixLayoutSetAttribute(cublasLtMatrixLayout_t o, cublasLtMatrixLayoutAttribute_t attr,
                                                const void *buf, size_t size) {
    struct fake_layout *l = AS(fake_layout, o);
    if (attr == CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT && size == 4) {
        memcpy(&l->batch, buf, 4);
    } else if (attr == CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET && size == 8) {
        memcpy(&l->stride, buf, 8);
    } else {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulDescCreate(cublasLtMatmulDesc_t *out, cublasComputeType_t compute, cudaDataType scale) {
    cublasLtMatmulDescOpaque_t *o = calloc(1, sizeof(*o));
    struct fake_desc *d = AS(fake_desc, o);
    d->compute = (int32_t)compute;
    d->scale = (int32_t)scale;
    d->transa = d->transb = CUBLAS_OP_N;
    d->epilogue = CUBLASLT_EPILOGUE_DEFAULT;
    d->bias_type = -1;
    *out = o;
    ++descs_live;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulDescDestroy(cublasLtMatmulDesc_t d) {
    free(d);
    --descs_live;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulDescSetAttribute(cublasLtMatmulDesc_t o, cublasLtMatmulDescAttributes_t attr,
                                              const void *buf, size_t size) {
    struct fake_desc *d = AS(fake_desc, o);
    switch (attr) {
    case CUBLASLT_MATMUL_DESC_TRANSA: assert(size == 4); memcpy(&d->transa, buf, 4); break;
    case CUBLASLT_MATMUL_DESC_TRANSB: assert(size == 4); memcpy(&d->transb, buf, 4); break;
    case CUBLASLT_MATMUL_DESC_EPILOGUE: assert(size == 4); memcpy(&d->epilogue, buf, 4); break;
    case CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE: assert(size == 4); memcpy(&d->bias_type, buf, 4); break;
    case CUBLASLT_MATMUL_DESC_BIAS_POINTER:
        assert(size == sizeof(void *));
        memcpy(&d->bias, buf, sizeof(void *));
        d->bias_set = 1;
        break;
    default: return CUBLAS_STATUS_INVALID_VALUE;
    }
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulPreferenceCreate(cublasLtMatmulPreference_t *out) {
    cublasLtMatmulPreferenceOpaque_t *o = calloc(1, sizeof(*o));
    *out = o;
    ++prefs_live;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulPreferenceDestroy(cublasLtMatmulPreference_t p) {
    free(p);
    --prefs_live;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulPreferenceSetAttribute(cublasLtMatmulPreference_t o,
                                                    cublasLtMatmulPreferenceAttributes_t attr, const void *buf,
                                                    size_t size) {
    struct fake_pref *p = AS(fake_pref, o);
    switch (attr) {
    case CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES: assert(size == 8); memcpy(&p->workspace, buf, 8); break;
    case CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK:
        assert(size == 4);
        memcpy(&p->reduction, buf, 4);
        p->reduction_set = 1;
        break;
    case CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES: memcpy(&p->align[0], buf, 4); break;
    case CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES: memcpy(&p->align[1], buf, 4); break;
    case CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES: memcpy(&p->align[2], buf, 4); break;
    case CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES: memcpy(&p->align[3], buf, 4); break;
    default: return CUBLAS_STATUS_INVALID_VALUE;
    }
    return CUBLAS_STATUS_SUCCESS;
}

static void check_desc_and_layouts(cublasLtMatmulDesc_t op, cublasLtMatrixLayout_t a, cublasLtMatrixLayout_t b,
                                   cublasLtMatrixLayout_t c, cublasLtMatrixLayout_t d) {
    struct fake_desc *o = AS(fake_desc, op);
    assert(o->compute == CUBLAS_COMPUTE_32F && o->scale == CUDA_R_32F);
    assert(o->transa == CUBLAS_OP_T && o->transb == CUBLAS_OP_N);
    if (o->epilogue == CUBLASLT_EPILOGUE_BIAS) assert(o->bias_type == CUDA_R_16BF && o->bias_set);
    else assert(o->epilogue == CUBLASLT_EPILOGUE_DEFAULT);
    struct fake_layout *la = AS(fake_layout, a), *lb = AS(fake_layout, b), *lc = AS(fake_layout, c),
                       *ld = AS(fake_layout, d);
    assert(la->type == CUDA_R_16BF && lb->type == CUDA_R_16BF && lc->type == CUDA_R_16BF && ld->type == CUDA_R_16BF);
    // C and D share one layout (the in-place rule), A is k x m, B is k x n, D is m x n.
    assert(c == d);
    assert(la->rows == lb->rows && la->cols == ld->rows && lb->cols == ld->cols);
    assert(la->batch == lb->batch && lb->batch == ld->batch);
}

cublasStatus_t cublasLtMatmulAlgoGetHeuristic(cublasLtHandle_t h, cublasLtMatmulDesc_t op, cublasLtMatrixLayout_t a,
                                              cublasLtMatrixLayout_t b, cublasLtMatrixLayout_t c,
                                              cublasLtMatrixLayout_t d, cublasLtMatmulPreference_t pref, int requested,
                                              cublasLtMatmulHeuristicResult_t *results, int *count) {
    (void)h;
    check_desc_and_layouts(op, a, b, c, d);
    struct fake_pref *p = AS(fake_pref, pref);
    assert(p->reduction_set && p->reduction == CUBLASLT_REDUCTION_SCHEME_NONE);
    for (int i = 0; i < 4; ++i) assert(p->align[i] == 256);
    assert(requested >= 1);
    last_heuristic_workspace = p->workspace;
    memset(&results[0], 0, sizeof(results[0]));
    results[0].algo.data[0] = 0x1234;
    results[0].state = CUBLAS_STATUS_SUCCESS;
    results[0].workspaceSize = 0;
    results[0].wavesCount = 1.0f;
    *count = 1;
    ++heuristic_calls;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulAlgoConfigGetAttribute(const cublasLtMatmulAlgo_t *algo,
                                                    cublasLtMatmulAlgoConfigAttributes_t attr, void *buf, size_t size,
                                                    size_t *written) {
    assert(algo->data[0] == 0x1234);
    const size_t need = (attr == CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID || attr == CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID)
                            ? 2
                            : 4;
    if (written) *written = need;
    if (size == 0) return CUBLAS_STATUS_SUCCESS;
    if (size != need) return CUBLAS_STATUS_INVALID_VALUE;
    // Distinct values per attribute; split-K 1 (the plan refuses an algorithm with split-K).
    const uint32_t v = attr == CUBLASLT_ALGO_CONFIG_SPLITK_NUM ? 1u : 10u + (uint32_t)attr;
    memcpy(buf, &v, need);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmul(cublasLtHandle_t h, cublasLtMatmulDesc_t op, const void *alpha, const void *A,
                              cublasLtMatrixLayout_t a, const void *B, cublasLtMatrixLayout_t b, const void *beta,
                              const void *C, cublasLtMatrixLayout_t c, void *D, cublasLtMatrixLayout_t d,
                              const cublasLtMatmulAlgo_t *algo, void *ws, size_t ws_bytes, cudaStream_t stream) {
    (void)h;
    (void)ws;
    (void)stream;
    check_desc_and_layouts(op, a, b, c, d);
    assert(algo && algo->data[0] == 0x1234);
    assert(ws_bytes == last_heuristic_workspace);
    struct fake_desc *o = AS(fake_desc, op);
    struct fake_layout *la = AS(fake_layout, a), *lb = AS(fake_layout, b), *lc = AS(fake_layout, c),
                       *ld = AS(fake_layout, d);
    const double al = *(const float *)alpha, be = *(const float *)beta;
    const uint16_t *pa = A, *pb = B, *pc = C, *bias = o->epilogue == CUBLASLT_EPILOGUE_BIAS ? o->bias : NULL;
    uint16_t *pd = D;
    const uint64_t m = ld->rows, n = ld->cols, k = la->rows;
    for (int32_t batch = 0; batch < ld->batch; ++batch) {
        const uint16_t *ab = pa + batch * la->stride, *bb = pb + batch * lb->stride;
        const uint16_t *cb = pc + batch * lc->stride;
        uint16_t *db = pd + batch * ld->stride;
        // Read every C element of this batch before writing any D element (C may be D).
        double *acc = calloc(m * n, sizeof(double));
        for (uint64_t j = 0; j < n; ++j) {
            for (uint64_t i = 0; i < m; ++i) {
                double s = 0.0;
                // op(A) = A^T: op(A)[i, l] = A[l + i * lda]; op(B)[l, j] = B[l + j * ldb].
                for (uint64_t l = 0; l < k; ++l)
                    s += from_bf16(ab[l + i * (uint64_t)la->ld]) * from_bf16(bb[l + j * (uint64_t)lb->ld]);
                double v = al * s;
                if (be != 0.0) v += be * from_bf16(cb[i + j * (uint64_t)lc->ld]);
                if (bias) v += from_bf16(bias[i]);
                acc[i + j * m] = v;
            }
        }
        for (uint64_t j = 0; j < n; ++j)
            for (uint64_t i = 0; i < m; ++i) db[i + j * (uint64_t)ld->ld] = to_bf16(acc[i + j * m]);
        free(acc);
    }
    ++matmul_calls;
    return CUBLAS_STATUS_SUCCESS;
}

size_t cublasLtGetVersion(void) { return 130100; }
size_t cublasLtGetCudartVersion(void) { return 13000; }

// ---------------------------------------------------------------- test data

static uint64_t rng = 0x9e3779b97f4a7c15ull;

static double uniform(void) {
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return (double)(rng >> 11) / 9007199254740992.0 * 2.0 - 1.0;
}

static uint16_t *buffer(size_t elems) {
    size_t bytes = (elems * 2 + 255) / 256 * 256;
    uint16_t *p = aligned_alloc(256, bytes);
    assert(p);
    for (size_t i = 0; i < bytes / 2; ++i) p[i] = to_bf16(uniform());
    return p;
}

static int cases;

// Row-major reference of vit_gemm.h for one batch: D[r, j] = sum_k X[r, k] W[j, k] + bias[j] + C[r, j].
static void reference(const struct hy4f_vit_gemm_desc *g, const uint16_t *x, const uint16_t *w, const uint16_t *c,
                      uint16_t *d, const uint16_t *bias) {
    for (int32_t b = 0; b < g->batch; ++b) {
        double *acc = calloc((size_t)g->rows * g->n, sizeof(double));
        for (int32_t r = 0; r < g->rows; ++r) {
            for (int32_t j = 0; j < g->n; ++j) {
                double s = 0.0;
                for (int32_t k = 0; k < g->cols_k; ++k)
                    s += from_bf16(x[b * g->stride_x + r * g->ldx + k]) * from_bf16(w[b * g->stride_w + j * g->ldw + k]);
                double v = s;
                if (g->beta_one) v += from_bf16(c[b * g->stride_c + r * g->ldc + j]);
                if (g->bias) v += from_bf16(bias[j]);
                acc[(size_t)r * g->n + j] = v;
            }
        }
        for (int32_t r = 0; r < g->rows; ++r)
            for (int32_t j = 0; j < g->n; ++j) d[b * g->stride_d + r * g->ldd + j] = to_bf16(acc[(size_t)r * g->n + j]);
        free(acc);
    }
}

static void run_case(const char *name, void *lt, const struct hy4f_vit_gemm_desc *g, const uint16_t *x,
                     const uint16_t *w, uint16_t *c, uint16_t *d, const uint16_t *bias, size_t d_elems,
                     int in_place) {
    // Expected: the reference applied to a copy of D (and of C when C is D).
    uint16_t *want = malloc(d_elems * 2);
    memcpy(want, d, d_elems * 2);
    uint16_t *c_ref = c;
    uint16_t *c_copy = NULL;
    if (in_place) {
        c_copy = malloc(d_elems * 2);
        memcpy(c_copy, d, d_elems * 2);
        c_ref = c_copy;
    }
    reference(g, x, w, c_ref, want, bias);
    hy4f_vit_gemm_plan *plan = NULL;
    struct hy4f_vit_gemm_algo_info info;
    int rc = hy4f_vit_gemm_plan_create(lt, g, bias, &plan, &info);
    if (rc) {
        printf("HY4F_VIT_GEMM_ABI FAIL %s: plan rc=%d\n", name, rc);
        exit(1);
    }
    assert(info.algo_id == 10 + CUBLASLT_ALGO_CONFIG_ID && info.cluster_shape_id == 10 + CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID);
    assert(info.heuristic_results == 1);
    rc = hy4f_vit_gemm_run(lt, plan, x, w, in_place ? d : c, d, bias, (void *)1);
    if (rc) {
        printf("HY4F_VIT_GEMM_ABI FAIL %s: run rc=%d\n", name, rc);
        exit(1);
    }
    for (size_t i = 0; i < d_elems; ++i) {
        if (d[i] != want[i]) {
            printf("HY4F_VIT_GEMM_ABI FAIL %s: element %zu is %04x, row-major formula %04x\n", name, i, d[i], want[i]);
            exit(1);
        }
    }
    hy4f_vit_gemm_plan_destroy(plan);
    free(want);
    free(c_copy);
    ++cases;
}

static struct hy4f_vit_gemm_desc plain(int32_t rows, int32_t n, int32_t k) {
    struct hy4f_vit_gemm_desc g;
    memset(&g, 0, sizeof(g));
    g.rows = rows;
    g.n = n;
    g.cols_k = k;
    g.batch = 1;
    g.ldx = k;
    g.ldw = k;
    g.ldc = n;
    g.ldd = n;
    return g;
}

int main(void) {
    void *lt = NULL;
    assert(hy4f_vit_gemm_open(NULL, 0, &lt) == 0 && handles == 1);
    // Refusals before any cuBLASLt call.
    {
        struct hy4f_vit_gemm_desc g = plain(4, 8, 8);
        hy4f_vit_gemm_plan *p = NULL;
        struct hy4f_vit_gemm_algo_info info;
        g.ldx = 4;
        assert(hy4f_vit_gemm_plan_create(lt, &g, NULL, &p, &info) == HY4F_VIT_GEMM_EINVAL);
        g = plain(4, 8, 8);
        g.beta_one = 1;
        g.ldc = 16;
        assert(hy4f_vit_gemm_plan_create(lt, &g, NULL, &p, &info) == HY4F_VIT_GEMM_EINVAL);
        g = plain(4, 8, 8);
        g.bias = 1;
        assert(hy4f_vit_gemm_plan_create(lt, &g, (const void *)(uintptr_t)0x1002, &p, &info) == HY4F_VIT_GEMM_EALIGN);
        assert(heuristic_calls == 0);
    }
    // 1. q/k/v (padded packed weights): D = X W^T + bias.
    {
        struct hy4f_vit_gemm_desc g = plain(7, 24, 16);
        g.bias = 1;
        uint16_t *x = buffer(7 * 16), *w = buffer(24 * 16), *d = buffer(7 * 24), *bias = buffer(24);
        run_case("qkv_bias", lt, &g, x, w, NULL, d, bias, 7 * 24, 0);
    }
    // 2. o_proj / fc2 with the residual in place: x = attn W^T + bias + x.
    {
        struct hy4f_vit_gemm_desc g = plain(9, 16, 32);
        g.bias = 1;
        g.beta_one = 1;
        uint16_t *x = buffer(9 * 32), *w = buffer(16 * 32), *d = buffer(9 * 16), *bias = buffer(16);
        run_case("residual_in_place", lt, &g, x, w, d, d, bias, 9 * 16, 1);
    }
    // 3. patch embedding: D = X W^T + bias + C (C the position embedding, another buffer).
    {
        struct hy4f_vit_gemm_desc g = plain(5, 16, 24);
        g.bias = 1;
        g.beta_one = 1;
        uint16_t *x = buffer(5 * 24), *w = buffer(16 * 24), *c = buffer(5 * 16), *d = buffer(5 * 16),
                 *bias = buffer(16);
        run_case("patch_pos", lt, &g, x, w, c, d, bias, 5 * 16, 0);
    }
    // 4. fc1 into the first half of a [rows, 2n] buffer whose second half holds BF16 1.0.
    {
        const int32_t rows = 6, n = 16, k = 8;
        struct hy4f_vit_gemm_desc g = plain(rows, n, k);
        g.bias = 1;
        g.ldd = 2 * n;
        uint16_t *x = buffer(rows * k), *w = buffer(n * k), *d = buffer(rows * 2 * n), *bias = buffer(n);
        for (int32_t r = 0; r < rows; ++r)
            for (int32_t j = n; j < 2 * n; ++j) d[r * 2 * n + j] = 0x3f80;
        run_case("fc1_strided", lt, &g, x, w, NULL, d, bias, (size_t)rows * 2 * n, 0);
        for (int32_t r = 0; r < rows; ++r)
            for (int32_t j = n; j < 2 * n; ++j) assert(d[r * 2 * n + j] == 0x3f80);
    }
    // 5. merger 2x2 convolution as two strided-batched GEMMs over the (ky, kx, c) weight, against
    //    the convolution over the checkpoint's (c, ky, kx) order.
    {
        const int32_t hp = 4, wp = 6, ch = 128, m = 8;  // patches hp x wp, ch channels, m outputs
        const int32_t rows_i = hp / 2, cols_j = wp / 2, ldd = 2 * m;
        uint16_t *tower = buffer((size_t)hp * wp * ch);
        uint16_t *conv = buffer((size_t)m * ch * 4);  // [m][c][ky][kx]
        uint16_t *wr = buffer((size_t)m * 4 * ch);    // [m][(ky * 2 + kx) * ch + c]
        uint16_t *bias = buffer(m);
        for (int32_t o = 0; o < m; ++o)
            for (int32_t c = 0; c < ch; ++c)
                for (int32_t ky = 0; ky < 2; ++ky)
                    for (int32_t kx = 0; kx < 2; ++kx)
                        wr[(size_t)o * 4 * ch + (ky * 2 + kx) * ch + c] = conv[(size_t)o * ch * 4 + c * 4 + ky * 2 + kx];
        uint16_t *d = buffer((size_t)rows_i * cols_j * ldd);
        struct hy4f_vit_gemm_desc g;
        memset(&g, 0, sizeof(g));
        g.rows = cols_j;
        g.n = m;
        g.cols_k = 2 * ch;
        g.batch = rows_i;
        g.ldx = 2 * ch;
        g.stride_x = 2 * (int64_t)wp * ch;
        g.ldw = 4 * ch;
        g.stride_w = 0;
        g.ldc = g.ldd = ldd;
        g.stride_c = g.stride_d = (int64_t)cols_j * ldd;
        g.bias = 1;
        run_case("merger_conv_ky0", lt, &g, tower, wr, NULL, d, bias, (size_t)rows_i * cols_j * ldd, 0);
        g.bias = 0;
        g.beta_one = 1;
        run_case("merger_conv_ky1", lt, &g, tower + (size_t)wp * ch, wr + 2 * ch, d, d, NULL,
                 (size_t)rows_i * cols_j * ldd, 1);
        // The two GEMMs against the convolution: the same up to the BF16 rounding of the first
        // partial sum s0 (bias and the ky = 0 terms; the second GEMM reads it back) and of the
        // result, so |got - s| <= 2^-9 |s0| + 2^-9 |s| (plus a far smaller second-order term).
        double worst = 0.0;
        for (int32_t i = 0; i < rows_i; ++i) {
            for (int32_t j = 0; j < cols_j; ++j) {
                for (int32_t o = 0; o < m; ++o) {
                    double part[2] = {from_bf16(bias[o]), 0.0};
                    for (int32_t c = 0; c < ch; ++c)
                        for (int32_t ky = 0; ky < 2; ++ky)
                            for (int32_t kx = 0; kx < 2; ++kx)
                                part[ky] += from_bf16(tower[((size_t)(2 * i + ky) * wp + 2 * j + kx) * ch + c]) *
                                            from_bf16(conv[(size_t)o * ch * 4 + c * 4 + ky * 2 + kx]);
                    const double s = part[0] + part[1];
                    const double got = from_bf16(d[((size_t)i * cols_j + j) * ldd + o]);
                    const double bound = 0.00390625 * (fabs(part[0]) + fabs(s)) + 1e-30;
                    const double ratio = fabs(got - s) / bound;
                    if (ratio > worst) worst = ratio;
                }
            }
        }
        if (worst > 1.0) {
            printf("HY4F_VIT_GEMM_ABI FAIL merger_conv: error %.3g times the rounding bound against the convolution\n",
                   worst);
            return 1;
        }
    }
    // 6. merger 1x1 convolution: batched over merged rows into a buffer with a gap (the newline
    //    column) after each row; the gap must stay untouched.
    {
        const int32_t rows_i = 3, cols_j = 4, m = 16, o = 8;
        uint16_t *x = buffer((size_t)rows_i * cols_j * m), *w = buffer((size_t)o * m), *bias = buffer(o);
        uint16_t *d = buffer((size_t)rows_i * (cols_j + 1) * o);
        uint16_t *before = malloc((size_t)rows_i * (cols_j + 1) * o * 2);
        memcpy(before, d, (size_t)rows_i * (cols_j + 1) * o * 2);
        struct hy4f_vit_gemm_desc g;
        memset(&g, 0, sizeof(g));
        g.rows = cols_j;
        g.n = o;
        g.cols_k = m;
        g.batch = rows_i;
        g.ldx = m;
        g.stride_x = (int64_t)cols_j * m;
        g.ldw = m;
        g.ldc = g.ldd = o;
        g.stride_c = g.stride_d = (int64_t)(cols_j + 1) * o;
        g.bias = 1;
        run_case("merger_conv2_gap", lt, &g, x, w, NULL, d, bias, (size_t)rows_i * (cols_j + 1) * o, 0);
        for (int32_t i = 0; i < rows_i; ++i)
            for (int32_t e = 0; e < o; ++e) {
                const size_t at = ((size_t)i * (cols_j + 1) + cols_j) * o + e;
                assert(d[at] == before[at]);
            }
        free(before);
    }
    uint64_t v1 = 0, v2 = 0;
    assert(hy4f_vit_gemm_versions(&v1, &v2) == 0 && v1 == 130100 && v2 == 13000);
    assert(hy4f_vit_gemm_close(lt) == 0 && handles == 0);
    assert(layouts_live == 0 && descs_live == 0 && prefs_live == 0);
    assert(matmul_calls == cases && heuristic_calls == cases);
    printf("HY4F_VIT_GEMM_ABI PASS cases=%d\n", cases);
    return 0;
}
