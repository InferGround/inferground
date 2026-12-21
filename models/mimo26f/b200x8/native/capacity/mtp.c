/*
 * GLM-5.3 MTP (layer 78) input projection for the capacity path, and a batched LM
 * head.
 *
 * eh_proj: output[rows, 6144] = input[rows, 12288] x weight[6144, 12288]^T, BF16 in and
 * out with FP32 accumulation, the same cuBLAS GEMM shape the LM head uses. The input is
 * cat(enorm(embedding), hnorm(hidden)) per row, embedding half first.
 */
/* Rows of one call: 1,024, or the build's -DIG_MIMO26F_CAPACITY_ROWS (4,096 in the capacity build). */
#ifndef IG_MIMO26F_CAPACITY_ROWS
#define IG_MIMO26F_CAPACITY_ROWS 1024
#endif
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <cublas_v2.h>

/* Rows of one batched LM head call: 96 (32 requests x 3 verify rows with two drafts), or the
 * build's -DIG_MIMO26F_MTP_HEAD_ROWS (128 for three drafts). */
#ifndef IG_MIMO26F_MTP_HEAD_ROWS
#define IG_MIMO26F_MTP_HEAD_ROWS 96
#endif
enum { HIDDEN = 6144, INPUT = 2 * HIDDEN, ROWS = IG_MIMO26F_CAPACITY_ROWS, VOCAB = 154880,
       HEAD_ROWS = IG_MIMO26F_MTP_HEAD_ROWS, WORKSPACE = 32 * 1024 * 1024 };

int mimo26f_mtp_capacity_rows(void) { return ROWS; }
#if IG_MIMO26F_MTP_HEAD_ROWS != 96
/* Only a leaf built for another head bound exports it; without the symbol the bound is 96. */
int mimo26f_mtp_head_rows(void) { return HEAD_ROWS; }
#endif

int mimo26f_mtp_open(int rank, cudaStream_t stream, void *workspace, size_t workspace_bytes,
                   cublasHandle_t *out) {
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

int mimo26f_mtp_eh_proj(cublasHandle_t handle, const void *weight, const void *input,
                      void *output, int rows) {
    if (!handle || !weight || !input || !output || rows < 1 || rows > ROWS
        || (uintptr_t)weight % 16 || (uintptr_t)input % 16 || (uintptr_t)output % 16)
        return -1001;
    const float alpha = 1.0f, beta = 0.0f;
    // Row-major [rows, INPUT] times transposed [HIDDEN, INPUT]; cuBLAS sees the
    // row-major result as column-major [HIDDEN, rows].
    return cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, HIDDEN, rows, INPUT,
                        &alpha, weight, CUDA_R_16BF, INPUT, input, CUDA_R_16BF, INPUT,
                        &beta, output, CUDA_R_16BF, HIDDEN, CUBLAS_COMPUTE_32F,
                        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

/*
 * LM head over up to HEAD_ROWS rows in one call (a verify request's bonus row and its
 * drafts): output[rows, VOCAB] = input[rows, HIDDEN] x
 * weight[VOCAB, HIDDEN]^T, BF16 in and out, FP32 accumulation. The same GEMM as the
 * qualified head leaf's `r5_cublas_head_mm`, which takes at most 8 rows and so reads the
 * 1.9 GB weight once per 8 rows.
 */
int mimo26f_mtp_head_mm(cublasHandle_t handle, const void *weight, const void *input,
                      void *output, int rows) {
    if (!handle || !weight || !input || !output || rows < 1 || rows > HEAD_ROWS
        || (uintptr_t)weight % 16 || (uintptr_t)input % 16 || (uintptr_t)output % 16)
        return -1001;
    const float alpha = 1.0f, beta = 0.0f;
    return cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, VOCAB, rows, HIDDEN,
                        &alpha, weight, CUDA_R_16BF, HIDDEN, input, CUDA_R_16BF, HIDDEN,
                        &beta, output, CUDA_R_16BF, VOCAB, CUBLAS_COMPUTE_32F,
                        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

int mimo26f_mtp_close(cublasHandle_t handle) {
    return handle ? (int)cublasDestroy(handle) : -1001;
}
