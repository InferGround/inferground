// SPDX-License-Identifier: Apache-2.0
// Host test of head.c's three GEMM entries against a stand-in cuBLAS that records every call
// (no GPU, no cuBLAS library). Hy4f (P2 head group): head_mm writes FP32 logits over the 120832
// vocabulary; router_mm (256 experts, FP32 scores) and dsa_k_mm (160 indexer columns, BF16) keep
// the derivation baseline's arguments. Built and run by the internal build script with the
// library's row bound (-DHY4_CAPACITY_ROWS=4096) before it builds libhead.so.
#include <assert.h>
#include <stdio.h>
#include <string.h>

#include "head.c"

struct gemm_call {
    cublasHandle_t handle;
    cublasOperation_t transa, transb;
    int m, n, k;
    float alpha, beta;
    const void *a, *b;
    void *c;
    cudaDataType_t atype, btype, ctype;
    int lda, ldb, ldc;
    cublasComputeType_t compute;
    cublasGemmAlgo_t algo;
};

static struct gemm_call last;
static int gemm_calls;
static int device = 3;

cublasStatus_t cublasGemmEx(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
                            int m, int n, int k, const void *alpha, const void *A, cudaDataType_t Atype,
                            int lda, const void *B, cudaDataType_t Btype, int ldb, const void *beta, void *C,
                            cudaDataType_t Ctype, int ldc, cublasComputeType_t computeType,
                            cublasGemmAlgo_t algo) {
    last = (struct gemm_call){handle, transa, transb, m, n, k, *(const float *)alpha, *(const float *)beta,
                              A, B, C, Atype, Btype, Ctype, lda, ldb, ldc, computeType, algo};
    ++gemm_calls;
    return CUBLAS_STATUS_SUCCESS;
}

static int handles;
cublasStatus_t cublasCreate_v2(cublasHandle_t *handle) { *handle = (cublasHandle_t)(uintptr_t)0x40; ++handles; return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasDestroy_v2(cublasHandle_t handle) { assert(handle); --handles; return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasSetStream_v2(cublasHandle_t handle, cudaStream_t stream) { (void)handle; (void)stream; return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasSetWorkspace_v2(cublasHandle_t handle, void *ws, size_t bytes) { (void)handle; (void)ws; (void)bytes; return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasSetMathMode(cublasHandle_t handle, cublasMath_t mode) { (void)handle; assert(mode == CUBLAS_DEFAULT_MATH); return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasSetPointerMode_v2(cublasHandle_t handle, cublasPointerMode_t mode) { (void)handle; assert(mode == CUBLAS_POINTER_MODE_HOST); return CUBLAS_STATUS_SUCCESS; }
cudaError_t cudaGetDevice(int *out) { *out = device; return cudaSuccess; }

static void expect(int m, int n, int k, cudaDataType_t ctype, int ldc, const void *w, const void *x, void *y) {
    assert(last.transa == CUBLAS_OP_T && last.transb == CUBLAS_OP_N);
    assert(last.m == m && last.n == n && last.k == k);
    assert(last.alpha == 1.0f && last.beta == 0.0f);
    assert(last.a == w && last.b == x && last.c == y);
    assert(last.atype == CUDA_R_16BF && last.btype == CUDA_R_16BF && last.ctype == ctype);
    assert(last.lda == 6144 && last.ldb == 6144 && last.ldc == ldc);
    assert(last.compute == CUBLAS_COMPUTE_32F && last.algo == CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

int main(void) {
    void *const w = (void *)(uintptr_t)0x1000, *const x = (void *)(uintptr_t)0x2000;
    void *const y = (void *)(uintptr_t)0x3000, *const ws = (void *)(uintptr_t)0x10000;
    cudaStream_t stream = (cudaStream_t)(uintptr_t)0x80;
    cublasHandle_t h = NULL;
    assert(r5_cublas_capacity_rows() == HY4F_CAPACITY_ROWS);
    assert(r5_cublas_head_open(3, stream, ws, WORKSPACE, &h) == 0 && h && handles == 1);
    cublasHandle_t refused = h;
    assert(r5_cublas_head_open(2, stream, ws, WORKSPACE, &refused) == -1002 && !refused);
    assert(r5_cublas_head_open(3, stream, ws, WORKSPACE - 256, &refused) == -1001 && handles == 1);

    // The head: Hy4f's vocabulary and FP32 logits, 1 to 8 rows a call.
    for (int rows = 1; rows <= 8; ++rows) {
        assert(r5_cublas_head_mm(h, w, x, y, rows) == 0);
        expect(120832, rows, 6144, CUDA_R_32F, 120832, w, x, y);
    }
    int calls = gemm_calls;
    assert(r5_cublas_head_mm(h, w, x, y, 0) == -1001 && r5_cublas_head_mm(h, w, x, y, 9) == -1001);
    assert(r5_cublas_head_mm(h, (char *)w + 8, x, y, 1) == -1001);
    assert(gemm_calls == calls);

    // The router GEMM: unchanged (256 experts, FP32 scores, 17 to HY4F_CAPACITY_ROWS rows).
    assert(r5_cublas_router_mm(h, w, x, y, 17) == 0);
    expect(256, 17, 6144, CUDA_R_32F, 256, w, x, y);
    assert(r5_cublas_router_mm(h, w, x, y, HY4F_CAPACITY_ROWS) == 0);
    expect(256, HY4F_CAPACITY_ROWS, 6144, CUDA_R_32F, 256, w, x, y);
    calls = gemm_calls;
    assert(r5_cublas_router_mm(h, w, x, y, 16) == -1001);
    assert(r5_cublas_router_mm(h, w, x, y, HY4F_CAPACITY_ROWS + 1) == -1001);
    assert(gemm_calls == calls);

    // The indexer K projection: unchanged (wk 128 + weights_proj 32 = 160 columns, BF16).
    assert(r5_cublas_dsa_k_mm(h, w, x, y, 1) == 0);
    expect(160, 1, 6144, CUDA_R_16BF, 160, w, x, y);
    assert(r5_cublas_dsa_k_mm(h, w, x, y, HY4F_CAPACITY_ROWS) == 0);
    expect(160, HY4F_CAPACITY_ROWS, 6144, CUDA_R_16BF, 160, w, x, y);
    calls = gemm_calls;
    assert(r5_cublas_dsa_k_mm(h, w, x, y, 0) == -1001);
    assert(r5_cublas_dsa_k_mm(h, w, x, y, HY4F_CAPACITY_ROWS + 1) == -1001);
    assert(gemm_calls == calls);

    assert(r5_cublas_head_close(h) == 0 && handles == 0);
    assert(r5_cublas_head_close(NULL) == -1001);
    puts("HY4F_CUBLAS_HEAD_ABI PASS");
    return 0;
}
