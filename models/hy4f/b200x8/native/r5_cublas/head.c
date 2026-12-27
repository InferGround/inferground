
#ifndef HY4F_CAPACITY_ROWS
#define HY4F_CAPACITY_ROWS 64
#endif
int r5_cublas_capacity_rows(void) { return HY4F_CAPACITY_ROWS; }
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <cublas_v2.h>

/* Hy4f (head group): vocabulary 120832; the head writes FP32 logits, as the
 * competitor's FP32 head does (SGLang LogitsProcessor with enable_lm_head_fp32: BF16 hidden and
 * BF16 weight, torch.mm with out_dtype float32, i.e. FP32 accumulation and FP32 output). The
 * router and indexer-K entries below are unchanged from the derivation baseline. */
enum { HIDDEN = 3072, VOCAB = 120832, WORKSPACE = 32 * 1024 * 1024 };

int r5_cublas_head_open(int rank, cudaStream_t stream, void *workspace,
                        size_t workspace_bytes, cublasHandle_t *out) {
    if (rank < 0 || rank >= 8 || !stream || !workspace || !out
        || (uintptr_t)workspace % 256 || workspace_bytes != WORKSPACE) return -1001;
    *out = NULL;
    int current = -1;
    if (cudaGetDevice(&current) != cudaSuccess || current != rank) return -1002;
    cublasHandle_t handle = NULL;
    cublasStatus_t status = cublasCreate(&handle);
    if (status != CUBLAS_STATUS_SUCCESS) return status;
    status = cublasSetStream(handle, stream);
    if (status == CUBLAS_STATUS_SUCCESS)
        status = cublasSetWorkspace(handle, workspace, workspace_bytes);
    if (status == CUBLAS_STATUS_SUCCESS)
        status = cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH);
    if (status == CUBLAS_STATUS_SUCCESS)
        status = cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_HOST);
    if (status != CUBLAS_STATUS_SUCCESS) {
        if (cublasDestroy(handle) != CUBLAS_STATUS_SUCCESS) abort();
        return status;
    }
    *out = handle;
    return 0;
}

int r5_cublas_head_mm(cublasHandle_t handle, const void *weight,
                      const void *input, void *output, int rows) {
    if (!handle || !weight || !input || !output || rows < 1 || rows > 8
        || (uintptr_t)weight % 16 || (uintptr_t)input % 16 || (uintptr_t)output % 16)
        return -1001;
    const float alpha = 1.0f, beta = 0.0f;
    // Row-major [rows, HIDDEN] BF16 times transposed [VOCAB, HIDDEN] BF16, FP32 logits.
    // cuBLAS sees the transposed result as column-major [VOCAB, rows].
    return cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, VOCAB, rows, HIDDEN,
                        &alpha, weight, CUDA_R_16BF, HIDDEN, input, CUDA_R_16BF, HIDDEN,
                        &beta, output, CUDA_R_32F, VOCAB, CUBLAS_COMPUTE_32F,
                        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

int r5_cublas_head_close(cublasHandle_t handle) {
    return handle ? (int)cublasDestroy(handle) : -1001;
}


int r5_cublas_router_mm(cublasHandle_t handle, const void *weight,
                        const void *input, void *output, int rows) {
    enum { EXPERTS = 512 };
    if (!handle || !weight || !input || !output || rows < 17 || rows > HY4F_CAPACITY_ROWS
        || (uintptr_t)weight % 16 || (uintptr_t)input % 16 || (uintptr_t)output % 16)
        return -1001;
    const float alpha = 1.0f, beta = 0.0f;
    return cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, EXPERTS, rows, HIDDEN,
                        &alpha, weight, CUDA_R_16BF, HIDDEN, input, CUDA_R_16BF, HIDDEN,
                        &beta, output, CUDA_R_32F, EXPERTS, CUBLAS_COMPUTE_32F,
                        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

int r5_cublas_dsa_k_mm(cublasHandle_t handle, const void* weights,
                               const void* input, void* output, int rows) {
    enum { projected = 400 };
    if (!handle || !weights || !input || !output || rows < 1 || rows > HY4F_CAPACITY_ROWS
        || (uintptr_t)weights % 16 || (uintptr_t)input % 16 || (uintptr_t)output % 16)
        return -1001;
    const float alpha = 1.0f;
    const float beta = 0.0f;
    return cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, projected, rows, HIDDEN,
                        &alpha, weights, CUDA_R_16BF, HIDDEN, input, CUDA_R_16BF, HIDDEN,
                        &beta, output, CUDA_R_16BF, projected, CUBLAS_COMPUTE_32F,
                        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

/* General BF16 GEMM (row-major D[m, n] = alpha * A[m, k] * B[n, k]^T + beta * D[m, n])
 * for LatentMoE up_proj (beta = 1 onto shared_out), Engram fused 5x3072 projection, etc. */
int r5_cublas_bf16_gemm_nt(cublasHandle_t handle, const void *weight, const void *input,
                           void *output, int m, int n, int k, float beta) {
    if (!handle || !weight || !input || !output || m < 1 || n < 1 || k < 1
        || (uintptr_t)weight % 16 || (uintptr_t)input % 16 || (uintptr_t)output % 16)
        return -1001;
    const float alpha = 1.0f;
    return cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k,
                        &alpha, weight, CUDA_R_16BF, k, input, CUDA_R_16BF, k,
                        &beta, output, CUDA_R_16BF, n, CUBLAS_COMPUTE_32F,
                        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}
