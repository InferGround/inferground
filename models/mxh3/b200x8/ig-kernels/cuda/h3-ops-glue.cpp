/*
 * H3 device primitives + the two GEMMs + the two boundary casts (P6.1 steps 2a-2e and 4a of
 * the device path).
 *
 * Provenance, stated the way this line requires it. The upstream SHIPPED device forward
 * (`scripts/mxh3/upstream/cpp/minimax_h3_device.cpp:149-165`, the `LinearDev` helper)
 * computes every linear as `vt::MatmulBT` plus a rank-1 row-broadcast `vt::Add`. `MatmulBT`
 * is the upstream runtime's TN GEMM with an fp32 accumulator; this file is the H3 line's own
 * equivalent, built directly on cuBLASLt, which is the general-purpose library the P6.0
 * GPU compute-path selection decision approved.
 *
 * WHAT THIS FILE IS NOT
 *   * It is not a fused GEMM: the bias is deliberately added by `add_row_broadcast_*`, a
 *     separate op, because upstream adds it separately and the P6.1 design keeps
 *     "GEMM wrong" and "row-broadcast wrong" separable.
 *   * The f32 GEMM (`mxh3_ops_gemm_f32`) is the SAME algorithm with `CUDA_R_32F` layouts,
 *     not a second implementation: design increment 3 needs it because the four
 *     fp32 islands must not be rounded to bf16.
 *   * It holds no model knowledge: shapes, strides and the device index come from the caller.
 *   * It never silently degrades: every failure returns non-zero AND writes a named message
 *     into the caller's `info` buffer, so a missing device is a named refusal, not zeros.
 *
 * LAYOUT. cuBLAS is column-major; the model is row-major. For row-major
 * `C[m,n] = A[m,k] * B[n,k]^T` (the `MatmulBT` shape: A is [rows,in], B is [out,in]) the
 * standard mapping is to hand cuBLAS the two operands SWAPPED with the stored layouts
 * below: A-operand = B (stored column-major [k,n], ld=k) with TRANSA=T, B-operand = A
 * (stored column-major [k,m], ld=k) with TRANSB=N, and C stored column-major [n,m], ld=n.
 * The host side is judged against `mxh3_engine::dit::adaln::linear`, which computes exactly
 * this shape, so a transposition mistake is a numeric failure rather than a silent success.
 *
 * Only compiled where a CUDA toolchain is reachable and the `cuda-ops` feature is on;
 * `build.rs` decides that, and `src/ops.rs` declares the ABI unconditionally under the same
 * feature so the boundary still type-checks on a CUDA-free host.
 */

#include <cuda_runtime.h>
#include <cublasLt.h>

#include <cstdio>
#include <string>

namespace {

void set_info(char* info, int info_len, const std::string& text) {
    if (info == nullptr || info_len <= 0) {
        return;
    }
    std::snprintf(info, static_cast<size_t>(info_len), "%s", text.c_str());
}

std::string cuda_error(cudaError_t result) {
    return std::string(cudaGetErrorString(result));
}

/// cuBLAS status names, so an error message never says "status 7".
std::string cublas_error(cublasStatus_t status) {
    switch (status) {
        case CUBLAS_STATUS_SUCCESS: return "SUCCESS";
        case CUBLAS_STATUS_NOT_INITIALIZED: return "NOT_INITIALIZED";
        case CUBLAS_STATUS_ALLOC_FAILED: return "ALLOC_FAILED";
        case CUBLAS_STATUS_INVALID_VALUE: return "INVALID_VALUE";
        case CUBLAS_STATUS_ARCH_MISMATCH: return "ARCH_MISMATCH";
        case CUBLAS_STATUS_EXECUTION_FAILED: return "EXECUTION_FAILED";
        case CUBLAS_STATUS_INTERNAL_ERROR: return "INTERNAL_ERROR";
        case CUBLAS_STATUS_NOT_SUPPORTED: return "NOT_SUPPORTED";
        case CUBLAS_STATUS_LICENSE_ERROR: return "LICENSE_ERROR";
        default: return "status " + std::to_string(static_cast<int>(status));
    }
}

/// Everything one device context owns. Opaque to Rust.
/// The workspace `cublasLtMatmul` is handed, sized to the maximum the heuristic preferences
/// advertise. Passing `nullptr, 0` while the preference allows 32 MiB lets the heuristic
/// return an algorithm that NEEDS workspace, and the launch then fails with
/// `CUBLAS_STATUS_INVALID_VALUE` -- which is what the first real-machine run hit
/// (`reports/mxh3/p6.1-single-card-cuda/logs/step6c-first-machine-run.log`, job
/// 20260926-204423-0130). The mature minimal cuBLASLt example (llm.c `train_gpt2_fp32.cu`)
/// allocates exactly this buffer and passes it to every call.
constexpr size_t kLtWorkspaceBytes = 32u * 1024u * 1024u;

struct OpsContext {
    int device = -1;
    cudaStream_t stream = nullptr;
    cublasLtHandle_t handle = nullptr;
    void* lt_workspace = nullptr;
    size_t lt_workspace_bytes = 0;
};

}  // namespace

/// Describe whatever the CUDA runtime already has pending, for a FAILED cuBLASLt call.
///
/// Why this exists. The whole device path runs asynchronously on one stream, and
/// `cublasLtMatmul` consults the stream's error state. So an ILLEGAL ADDRESS raised by an
/// EARLIER kernel can surface here as `CUBLAS_STATUS_EXECUTION_FAILED` -- which reads like "the
/// GEMM is broken" when the real culprit is two ops upstream. That is exactly the
/// mis-attribution this lane keeps paying for, so a failed GEMM now reports the CUDA-level
/// state too instead of guessing. `cudaGetLastError` both returns and CLEARS the thread's last
/// error, so this is called once, on the failure path only.
static std::string pending_cuda_diagnosis(cudaStream_t stream) {
    cudaError_t const pending = cudaGetLastError();
    if (pending == cudaSuccess) {
        return " no pending CUDA error on this thread (so the failure is cuBLASLt's own)";
    }
    std::string text = std::string(" PENDING CUDA ERROR: ") + cudaGetErrorString(pending)
        + " -- an EARLIER asynchronous operation on this stream is the likely culprit, not this "
          "GEMM";
    // An illegal-access style error is STICKY for the context: confirm it at a sync point so
    // the report says whether the stream itself is unusable.
    cudaError_t const sync = cudaStreamSynchronize(stream);
    if (sync != cudaSuccess) {
        text += std::string("; stream sync also failed: ") + cudaGetErrorString(sync);
    }
    return text;
}

/// The device TU (`cuda/h3-ops-kernels.cu`, compiled by nvcc) owns the kernels; this host TU
/// owns the context and the stream, and is the only side the Rust crate binds.
extern "C" int mxh3_rms_norm_launch_f32(void* stream, const float* x, const float* w, float* out,
                                         long long rows, long long width, double eps, int fp64_accum,
                                         char* info, int info_len);
extern "C" int mxh3_rms_norm_launch_bf16(void* stream, const void* x, const void* w, void* out,
                                          long long rows, long long width, double eps, int fp64_accum,
                                          char* info, int info_len);
extern "C" int mxh3_layer_norm_launch_bf16(void* stream, const void* x, const void* w, const void* b,
                                           void* out, long long rows, long long width, double eps,
                                           int fp64_accum, char* info, int info_len);
extern "C" int mxh3_rope_launch_f32(void* stream, float* out, const float* x, const float* cos_tab,
                                     const float* sin_tab, long long rows, long long heads,
                                     long long head_dim, long long rot_dim, char* info, int info_len);
extern "C" int mxh3_rope_launch_bf16(void* stream, void* out, const void* x, const float* cos_tab,
                                     const float* sin_tab, long long rows, long long heads,
                                     long long head_dim, long long rot_dim, char* info, int info_len);
extern "C" int mxh3_per_head_norm_strided_launch_bf16(void* stream, const void* x, const void* w, void* out,
                                                      long long rows, long long heads, long long head_dim,
                                                      long long head_stride, long long row_stride, double eps,
                                                      int fp64_accum, char* info, int info_len);
extern "C" int mxh3_rope_strided_launch_bf16(void* stream, void* out, const void* x, const float* cos_tab,
                                             const float* sin_tab, long long rows, long long heads,
                                             long long head_dim, long long rot_dim, long long head_stride,
                                             long long row_stride, char* info, int info_len);
extern "C" int mxh3_silu_launch_f32(void* stream, float* out, const float* x, long long count, char* info, int info_len);
extern "C" int mxh3_silu_launch_bf16(void* stream, void* out, const void* x, long long count, char* info, int info_len);
extern "C" int mxh3_silu_and_mul_launch_f32(void* stream, float* out, const float* x, long long rows, long long ffn, char* info, int info_len);
extern "C" int mxh3_silu_and_mul_launch_bf16(void* stream, void* out, const void* x, long long rows, long long ffn, char* info, int info_len);
extern "C" int mxh3_modulate_scale_shift_launch_f32(void* stream, float* x, const float* scale, const float* shift,
                                                    const long long* indices, long long rows, long long width,
                                                    char* info, int info_len);
extern "C" int mxh3_modulate_scale_shift_launch_bf16(void* stream, void* x, const void* scale, const void* shift,
                                                     const long long* indices, long long rows, long long width,
                                                     char* info, int info_len);
extern "C" int mxh3_modulate_gate_launch_f32(void* stream, float* residual, const float* gate, const float* other,
                                             const long long* indices, long long rows, long long width,
                                             char* info, int info_len);
extern "C" int mxh3_modulate_gate_launch_bf16(void* stream, void* residual, const void* gate, const void* other,
                                              const long long* indices, long long rows, long long width,
                                              char* info, int info_len);
extern "C" int mxh3_row_gather_launch_f32(void* stream, float* out, const float* x, const long long* rows_idx,
                                            long long count, long long width, char* info, int info_len);
extern "C" int mxh3_row_gather_launch_bf16(void* stream, void* out, const void* x, const long long* rows_idx,
                                           long long count, long long width, char* info, int info_len);
extern "C" int mxh3_row_mask_zero_launch_f32(void* stream, float* x, const long long* keep, long long rows,
                                             long long width, char* info, int info_len);
extern "C" int mxh3_row_mask_zero_launch_bf16(void* stream, void* x, const long long* keep, long long rows,
                                              long long width, char* info, int info_len);
extern "C" int mxh3_add_launch_f32(void* stream, float* out, const float* a, const float* b, long long count,
                                   char* info, int info_len);
extern "C" int mxh3_add_launch_bf16(void* stream, void* out, const void* a, const void* b, long long count,
                                    char* info, int info_len);
extern "C" int mxh3_add_row_broadcast_launch_f32(void* stream, float* out, const float* x, const float* bias,
                                                 long long rows, long long width, char* info, int info_len);
extern "C" int mxh3_add_row_broadcast_launch_bf16(void* stream, void* out, const void* x, const void* bias,
                                                  long long rows, long long width, char* info, int info_len);
extern "C" int mxh3_cast_f32_bf16_launch(void* stream, void* out, const float* x, long long count,
                                         char* info, int info_len);
extern "C" int mxh3_cast_bf16_f32_launch(void* stream, float* out, const void* x, long long count,
                                         char* info, int info_len);

extern "C" {

/// How many CUDA devices this host can see. `-1` (with `info` set) means the probe failed.
int mxh3_ops_device_count(char* info, int info_len) {
    int count = 0;
    cudaError_t status = cudaGetDeviceCount(&count);
    if (status != cudaSuccess) {
        set_info(info, info_len, "mxh3_ops_device_count: " + cuda_error(status));
        return -1;
    }
    return count;
}

/// Create the context for `device`: sets the device, makes a non-blocking stream and a
/// cuBLASLt handle. Returns null (with `info` set) on any failure.
void* mxh3_ops_open(int device, char* info, int info_len) {
    if (device < 0) {
        set_info(info, info_len, "mxh3_ops_open: negative device index");
        return nullptr;
    }
    cudaError_t status = cudaSetDevice(device);
    if (status != cudaSuccess) {
        set_info(info, info_len, "mxh3_ops_open: cudaSetDevice: " + cuda_error(status));
        return nullptr;
    }
    OpsContext* ctx = new (std::nothrow) OpsContext();
    if (ctx == nullptr) {
        set_info(info, info_len, "mxh3_ops_open: out of host memory");
        return nullptr;
    }
    ctx->device = device;
    status = cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking);
    if (status != cudaSuccess) {
        set_info(info, info_len, "mxh3_ops_open: cudaStreamCreate: " + cuda_error(status));
        delete ctx;
        return nullptr;
    }
    cublasStatus_t cstatus = cublasLtCreate(&ctx->handle);
    if (cstatus != CUBLAS_STATUS_SUCCESS) {
        set_info(info, info_len, "mxh3_ops_open: cublasLtCreate: " + cublas_error(cstatus));
        cudaStreamDestroy(ctx->stream);
        delete ctx;
        return nullptr;
    }
    ctx->lt_workspace_bytes = kLtWorkspaceBytes;
    status = cudaMalloc(&ctx->lt_workspace, ctx->lt_workspace_bytes);
    if (status != cudaSuccess) {
        set_info(info, info_len, "mxh3_ops_open: cudaMalloc(lt workspace): " + cuda_error(status));
        cublasLtDestroy(ctx->handle);
        cudaStreamDestroy(ctx->stream);
        delete ctx;
        return nullptr;
    }
    return ctx;
}

void mxh3_ops_close(void* opaque) {
    OpsContext* ctx = static_cast<OpsContext*>(opaque);
    if (ctx == nullptr) {
        return;
    }
    if (ctx->lt_workspace != nullptr) {
        cudaFree(ctx->lt_workspace);
        ctx->lt_workspace = nullptr;
    }
    if (ctx->handle != nullptr) {
        cublasLtDestroy(ctx->handle);
    }
    if (ctx->stream != nullptr) {
        cudaStreamDestroy(ctx->stream);
    }
    delete ctx;
}

/// Allocate `bytes` on the context's device. Returns null (with `info` set) on failure.
void* mxh3_ops_alloc(void* opaque, long long bytes, char* info, int info_len) {
    OpsContext* ctx = static_cast<OpsContext*>(opaque);
    if (ctx == nullptr) {
        set_info(info, info_len, "mxh3_ops_alloc: null context");
        return nullptr;
    }
    if (bytes <= 0) {
        set_info(info, info_len, "mxh3_ops_alloc: byte count must be positive");
        return nullptr;
    }
    void* ptr = nullptr;
    cudaError_t status = cudaMalloc(&ptr, static_cast<size_t>(bytes));
    if (status != cudaSuccess) {
        set_info(info, info_len, "mxh3_ops_alloc: cudaMalloc(" + std::to_string(bytes) + "): " + cuda_error(status));
        return nullptr;
    }
    return ptr;
}

void mxh3_ops_free(void* opaque, void* ptr) {
    (void)opaque;
    if (ptr != nullptr) {
        cudaFree(ptr);
    }
}

/// Host -> device copy on the context's stream. The copy is ordered, not synchronised.
int mxh3_ops_upload(void* opaque, void* dst, const void* src, long long bytes, char* info, int info_len) {
    OpsContext* ctx = static_cast<OpsContext*>(opaque);
    if (ctx == nullptr || dst == nullptr || src == nullptr) {
        set_info(info, info_len, "mxh3_ops_upload: null context or pointer");
        return 1;
    }
    cudaError_t status = cudaMemcpyAsync(dst, src, static_cast<size_t>(bytes), cudaMemcpyHostToDevice, ctx->stream);
    if (status != cudaSuccess) {
        set_info(info, info_len, "mxh3_ops_upload: " + cuda_error(status));
        return 1;
    }
    return 0;
}

/// Device -> host copy on the context's stream. Callers must `mxh3_ops_sync` before reading.
int mxh3_ops_download(void* opaque, void* dst, const void* src, long long bytes, char* info, int info_len) {
    OpsContext* ctx = static_cast<OpsContext*>(opaque);
    if (ctx == nullptr || dst == nullptr || src == nullptr) {
        set_info(info, info_len, "mxh3_ops_download: null context or pointer");
        return 1;
    }
    cudaError_t status = cudaMemcpyAsync(dst, src, static_cast<size_t>(bytes), cudaMemcpyDeviceToHost, ctx->stream);
    if (status != cudaSuccess) {
        set_info(info, info_len, "mxh3_ops_download: " + cuda_error(status));
        return 1;
    }
    return 0;
}

int mxh3_ops_sync(void* opaque, char* info, int info_len) {
    OpsContext* ctx = static_cast<OpsContext*>(opaque);
    if (ctx == nullptr) {
        set_info(info, info_len, "mxh3_ops_sync: null context");
        return 1;
    }
    cudaError_t status = cudaStreamSynchronize(ctx->stream);
    if (status != cudaSuccess) {
        set_info(info, info_len, "mxh3_ops_sync: " + cuda_error(status));
        return 1;
    }
    return 0;
}

/// The context's stream as an opaque handle, so the Rust side can hand the SAME stream to
/// the FMHA device-pointer entry (`mxh3_fmha_attention_bf16_packed`). A null context yields
/// a null stream, which that entry reads as "the default stream", matching how the ops glue
/// itself treats a null stream handle.
void* mxh3_ops_stream(void* opaque) {
    OpsContext* ctx = static_cast<OpsContext*>(opaque);
    if (ctx == nullptr) {
        return nullptr;
    }
    return ctx->stream;
}

/// `(free, total)` device memory in bytes, for the before/after plus resident
/// weight-byte reconciliation. Returns 0 on success, non-zero with a named reason otherwise.
int mxh3_ops_mem_info(void* opaque, size_t* free_bytes, size_t* total_bytes, char* info, int info_len) {
    OpsContext* ctx = static_cast<OpsContext*>(opaque);
    if (ctx == nullptr) {
        set_info(info, info_len, "mxh3_ops_mem_info: null context");
        return 1;
    }
    if (free_bytes == nullptr || total_bytes == nullptr) {
        set_info(info, info_len, "mxh3_ops_mem_info: null out-pointer");
        return 1;
    }
    size_t free_now = 0;
    size_t total_now = 0;
    cudaError_t status = cudaMemGetInfo(&free_now, &total_now);
    if (status != cudaSuccess) {
        set_info(info, info_len, "mxh3_ops_mem_info: cudaMemGetInfo: " + cuda_error(status));
        return 1;
    }
    *free_bytes = free_now;
    *total_bytes = total_now;
    return 0;
}

/// `C[rows,out] = A[rows,in] * B[out,in]^T` in bf16 with an fp32 accumulator.
///
/// `a`, `b`, `c` are device pointers; `c` may alias neither operand. No bias here: upstream
/// adds it as a separate row-broadcast op, and so does this line (P6.1 design).
int mxh3_ops_gemm_bf16(void* opaque,
                       const void* a,
                       const void* b,
                       void* c,
                       long long rows,
                       long long in_features,
                       long long out_features,
                       char* info,
                       int info_len) {
    OpsContext* ctx = static_cast<OpsContext*>(opaque);
    if (ctx == nullptr || a == nullptr || b == nullptr || c == nullptr) {
        set_info(info, info_len, "mxh3_ops_gemm_bf16: null context or pointer");
        return 1;
    }
    if (rows <= 0 || in_features <= 0 || out_features <= 0) {
        set_info(info, info_len, "mxh3_ops_gemm_bf16: rows/in_features/out_features must be positive");
        return 1;
    }
    const long long m = rows;
    const long long k = in_features;
    const long long n = out_features;

    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t weight_desc = nullptr;
    cublasLtMatrixLayout_t input_desc = nullptr;
    cublasLtMatrixLayout_t c_desc = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    cublasStatus_t status = cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    if (status != CUBLAS_STATUS_SUCCESS) {
        set_info(info, info_len, "mxh3_ops_gemm_bf16: MatmulDescCreate: " + cublas_error(status));
        return 1;
    }
    cublasOperation_t trans_a = CUBLAS_OP_T;  // the B operand, stored [k,n] with ld=k
    cublasOperation_t trans_b = CUBLAS_OP_N;  // the A operand, stored [k,m] with ld=k
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a));
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b));

    status = cublasLtMatrixLayoutCreate(&weight_desc, CUDA_R_16BF, k, n, k);
    if (status == CUBLAS_STATUS_SUCCESS) {
        status = cublasLtMatrixLayoutCreate(&input_desc, CUDA_R_16BF, k, m, k);
    }
    if (status == CUBLAS_STATUS_SUCCESS) {
        status = cublasLtMatrixLayoutCreate(&c_desc, CUDA_R_16BF, n, m, n);
    }
    if (status != CUBLAS_STATUS_SUCCESS) {
        set_info(info, info_len, "mxh3_ops_gemm_bf16: MatrixLayoutCreate: " + cublas_error(status));
        if (weight_desc != nullptr) cublasLtMatrixLayoutDestroy(weight_desc);
        if (input_desc != nullptr) cublasLtMatrixLayoutDestroy(input_desc);
        if (c_desc != nullptr) cublasLtMatrixLayoutDestroy(c_desc);
        cublasLtMatmulDescDestroy(op);
        return 1;
    }

    // Ask for a heuristic algorithm; on failure fall back to cuBLASLt's default (nullptrs),
    // which is slower but still correct. A heuristic miss must not become a numeric failure.
    cublasLtMatmulAlgo_t algo;
    bool have_algo = false;
    cublasStatus_t heuristic_status = CUBLAS_STATUS_NOT_INITIALIZED;
    int heuristic_returned = 0;
    size_t heuristic_workspace = 0;
    const size_t workspace_bytes = ctx->lt_workspace_bytes;
    if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
        cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_bytes, sizeof(workspace_bytes));
        cublasLtMatmulHeuristicResult_t result;
        heuristic_status = cublasLtMatmulAlgoGetHeuristic(
            ctx->handle, op, weight_desc, input_desc, c_desc, c_desc, pref, 1, &result, &heuristic_returned);
        // `returned > 0` is NOT sufficient: each entry also carries a `state`, and an algorithm
        // whose state is not success is not usable. Using it produces CUBLAS_STATUS_INVALID_VALUE.
        if (heuristic_status == CUBLAS_STATUS_SUCCESS && heuristic_returned > 0 &&
            result.state == CUBLAS_STATUS_SUCCESS) {
            algo = result.algo;
            heuristic_workspace = result.workspaceSize;
            have_algo = true;
        }
    }

    float alpha = 1.0f;
    float beta = 0.0f;
    // POINTER ORDER -- read this before changing it. cuBLAS's A operand is the WEIGHT, which is
    // the function's parameter `b`; cuBLAS's B operand is the INPUT, which is parameter `a`.
    // The descriptors are named after what they DESCRIBE, not after the slot they fill:
    // `weight_desc` is `[k,n]` (the weight, TRANSA=T) and `input_desc` is `[k,m]` (the input,
    // TRANSB=N), so the weight goes in the A slot with `weight_desc` and the input in the B
    // slot with `input_desc`.
    //
    // This is NOT the obvious reading, and getting it wrong is silent in a specific way: the
    // swapped order makes cuBLAS read `k*n` elements from the INPUT buffer, i.e. OUT OF RANGE.
    // It was verified twice -- once numerically off-machine (a small emulation of exactly what
    // the descriptors make cuBLAS read: the original order reproduces `X @ W.T` with max|diff|=0,
    // the swapped order reads past the buffer) and once on the card, where the swapped order
    // turned into CUBLAS_STATUS_EXECUTION_FAILED (job 20260926-225642-5981). The header comment
    // above says the same thing in the old, slot-centric wording: "A-operand = B".
    status = cublasLtMatmul(ctx->handle,
                            op,
                            &alpha,
                            b,
                            weight_desc,
                            a,
                            input_desc,
                            &beta,
                            c,
                            c_desc,
                            c,
                            c_desc,
                            have_algo ? &algo : nullptr,
                            ctx->lt_workspace,
                            ctx->lt_workspace_bytes,
                            ctx->stream);
    // The heuristic's algorithm is a SUGGESTION, not a guarantee, and this file has promised
    // all along that "a heuristic miss must not become a numeric failure": if the chosen
    // algorithm cannot execute, cuBLASLt's own default gets one chance. This is a SAFETY NET,
    // not a diagnosis -- the real-machine CUBLAS_STATUS_EXECUTION_FAILED that prompted it was
    // later traced to a WRONG POINTER ORDER in this file (the A/B slots were swapped, so cuBLAS
    // read out of range), which is fixed above. Keep the retry: it costs one call on a path
    // that has already failed, and the alternative is losing a whole lease to an algorithm
    // choice. It never hides the recovery -- see the stderr notice below.
    cublasStatus_t const heuristic_attempt = status;
    if (status != CUBLAS_STATUS_SUCCESS && have_algo) {
        status = cublasLtMatmul(ctx->handle,
                                op,
                                &alpha,
                                b,
                                weight_desc,
                                a,
                                input_desc,
                                &beta,
                                c,
                                c_desc,
                                c,
                                c_desc,
                                nullptr,
                                ctx->lt_workspace,
                                ctx->lt_workspace_bytes,
                                ctx->stream);
        if (status == CUBLAS_STATUS_SUCCESS) {
            // The caller only reads `info` on failure, so a recovered call is announced on
            // stderr instead of vanishing: a silent recovery would hide that the heuristic's
            // pick is unusable for this shape.
            std::fprintf(stderr,
                "%s: heuristic algorithm failed (%s); the DEFAULT algorithm succeeded\n",
                "mxh3_ops_gemm_bf16", cublas_error(heuristic_attempt).c_str());
        }
    }
    if (status != CUBLAS_STATUS_SUCCESS) {
        set_info(info, info_len,
            "mxh3_ops_gemm_bf16: cublasLtMatmul: " + cublas_error(status) + " (rows=" + std::to_string(rows) +
            " in=" + std::to_string(in_features) + " out=" + std::to_string(out_features) +
            " have_algo=" + (have_algo ? "1" : "0") +
            " heuristic=" + cublas_error(heuristic_status) +
            " returned=" + std::to_string(heuristic_returned) +
            " algo_ws=" + std::to_string(heuristic_workspace) + ")" +
            pending_cuda_diagnosis(ctx->stream));
    }
    if (pref != nullptr) cublasLtMatmulPreferenceDestroy(pref);
    cublasLtMatrixLayoutDestroy(weight_desc);
    cublasLtMatrixLayoutDestroy(input_desc);
    cublasLtMatrixLayoutDestroy(c_desc);
    cublasLtMatmulDescDestroy(op);
    return status == CUBLAS_STATUS_SUCCESS ? 0 : 1;
}

/// `C[rows,out] = A[rows,in] * B[out,in]^T` in f32 with an f32 accumulator: the SAME TN
/// mapping and driving code as `mxh3_ops_gemm_bf16`, only every operand layout is
/// `CUDA_R_32F`. Design increment 3 needs it for the four fp32 islands
/// (`video_patch_proj` / `audio_patch_proj` / `video_out` / `audio_out`), whose weights must
/// not be rounded to bf16.
int mxh3_ops_gemm_f32(void* opaque,
                      const float* a,
                      const float* b,
                      float* c,
                      long long rows,
                      long long in_features,
                      long long out_features,
                      char* info,
                      int info_len) {
    OpsContext* ctx = static_cast<OpsContext*>(opaque);
    if (ctx == nullptr || a == nullptr || b == nullptr || c == nullptr) {
        set_info(info, info_len, "mxh3_ops_gemm_f32: null context or pointer");
        return 1;
    }
    if (rows <= 0 || in_features <= 0 || out_features <= 0) {
        set_info(info, info_len, "mxh3_ops_gemm_f32: rows/in_features/out_features must be positive");
        return 1;
    }
    const long long m = rows;
    const long long k = in_features;
    const long long n = out_features;

    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t weight_desc = nullptr;
    cublasLtMatrixLayout_t input_desc = nullptr;
    cublasLtMatrixLayout_t c_desc = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    cublasStatus_t status = cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    if (status != CUBLAS_STATUS_SUCCESS) {
        set_info(info, info_len, "mxh3_ops_gemm_f32: MatmulDescCreate: " + cublas_error(status));
        return 1;
    }
    cublasOperation_t trans_a = CUBLAS_OP_T;  // the B operand, stored [k,n] with ld=k
    cublasOperation_t trans_b = CUBLAS_OP_N;  // the A operand, stored [k,m] with ld=k
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a));
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b));

    status = cublasLtMatrixLayoutCreate(&weight_desc, CUDA_R_32F, k, n, k);
    if (status == CUBLAS_STATUS_SUCCESS) {
        status = cublasLtMatrixLayoutCreate(&input_desc, CUDA_R_32F, k, m, k);
    }
    if (status == CUBLAS_STATUS_SUCCESS) {
        status = cublasLtMatrixLayoutCreate(&c_desc, CUDA_R_32F, n, m, n);
    }
    if (status != CUBLAS_STATUS_SUCCESS) {
        set_info(info, info_len, "mxh3_ops_gemm_f32: MatrixLayoutCreate: " + cublas_error(status));
        if (weight_desc != nullptr) cublasLtMatrixLayoutDestroy(weight_desc);
        if (input_desc != nullptr) cublasLtMatrixLayoutDestroy(input_desc);
        if (c_desc != nullptr) cublasLtMatrixLayoutDestroy(c_desc);
        cublasLtMatmulDescDestroy(op);
        return 1;
    }

    // Same heuristic-or-default policy as the bf16 GEMM: a heuristic miss must not become
    // a numeric failure.
    // Same heuristic-or-default policy as the bf16 GEMM, and the same two lessons the first
    // real-machine run taught (see that function's comment): check the heuristic's `state`, and
    // hand over a REAL workspace rather than advertising one and passing `nullptr, 0`.
    cublasLtMatmulAlgo_t algo;
    bool have_algo = false;
    cublasStatus_t heuristic_status = CUBLAS_STATUS_NOT_INITIALIZED;
    int heuristic_returned = 0;
    size_t heuristic_workspace = 0;
    const size_t workspace_bytes = ctx->lt_workspace_bytes;
    if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
        cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_bytes, sizeof(workspace_bytes));
        cublasLtMatmulHeuristicResult_t result;
        heuristic_status = cublasLtMatmulAlgoGetHeuristic(
            ctx->handle, op, weight_desc, input_desc, c_desc, c_desc, pref, 1, &result, &heuristic_returned);
        if (heuristic_status == CUBLAS_STATUS_SUCCESS && heuristic_returned > 0 &&
            result.state == CUBLAS_STATUS_SUCCESS) {
            algo = result.algo;
            heuristic_workspace = result.workspaceSize;
            have_algo = true;
        }
    }

    float alpha = 1.0f;
    float beta = 0.0f;
    // Same pointer order as the bf16 GEMM: A slot = the WEIGHT (parameter `b`) with
    // `weight_desc`; B slot = the INPUT (parameter `a`) with `input_desc`. See that function's
    // comment for why the obvious reading is wrong and how it was verified.
    status = cublasLtMatmul(ctx->handle,
                            op,
                            &alpha,
                            b,
                            weight_desc,
                            a,
                            input_desc,
                            &beta,
                            c,
                            c_desc,
                            c,
                            c_desc,
                            have_algo ? &algo : nullptr,
                            ctx->lt_workspace,
                            ctx->lt_workspace_bytes,
                            ctx->stream);
    // The heuristic's algorithm is a SUGGESTION, not a guarantee, and this file has promised
    // all along that "a heuristic miss must not become a numeric failure": if the chosen
    // algorithm cannot execute, cuBLASLt's own default gets one chance. This is a SAFETY NET,
    // not a diagnosis -- the real-machine CUBLAS_STATUS_EXECUTION_FAILED that prompted it was
    // later traced to a WRONG POINTER ORDER in this file (the A/B slots were swapped, so cuBLAS
    // read out of range), which is fixed above. Keep the retry: it costs one call on a path
    // that has already failed, and the alternative is losing a whole lease to an algorithm
    // choice. It never hides the recovery -- see the stderr notice below.
    cublasStatus_t const heuristic_attempt = status;
    if (status != CUBLAS_STATUS_SUCCESS && have_algo) {
        status = cublasLtMatmul(ctx->handle,
                                op,
                                &alpha,
                                b,
                                weight_desc,
                                a,
                                input_desc,
                                &beta,
                                c,
                                c_desc,
                                c,
                                c_desc,
                                nullptr,
                                ctx->lt_workspace,
                                ctx->lt_workspace_bytes,
                                ctx->stream);
        if (status == CUBLAS_STATUS_SUCCESS) {
            // The caller only reads `info` on failure, so a recovered call is announced on
            // stderr instead of vanishing: a silent recovery would hide that the heuristic's
            // pick is unusable for this shape.
            std::fprintf(stderr,
                "%s: heuristic algorithm failed (%s); the DEFAULT algorithm succeeded\n",
                "mxh3_ops_gemm_f32", cublas_error(heuristic_attempt).c_str());
        }
    }
    if (status != CUBLAS_STATUS_SUCCESS) {
        set_info(info, info_len,
            "mxh3_ops_gemm_f32: cublasLtMatmul: " + cublas_error(status) + " (rows=" + std::to_string(rows) +
            " in=" + std::to_string(in_features) + " out=" + std::to_string(out_features) +
            " have_algo=" + (have_algo ? "1" : "0") +
            " heuristic=" + cublas_error(heuristic_status) +
            " returned=" + std::to_string(heuristic_returned) +
            " algo_ws=" + std::to_string(heuristic_workspace) + ")" +
            pending_cuda_diagnosis(ctx->stream));
    }
    if (pref != nullptr) cublasLtMatmulPreferenceDestroy(pref);
    cublasLtMatrixLayoutDestroy(weight_desc);
    cublasLtMatrixLayoutDestroy(input_desc);
    cublasLtMatrixLayoutDestroy(c_desc);
    cublasLtMatmulDescDestroy(op);
    return status == CUBLAS_STATUS_SUCCESS ? 0 : 1;
}

/// `out[rows,width] = x * rsqrt(mean(x^2)+eps) * weight`, f32, on the context's stream.
///
/// `fp64_accum != 0` is the host reference's fp64 variance (the separable reduction arm);
/// `0` is the f32 reduction the upstream device path uses.
int mxh3_ops_rms_norm_f32(void* opaque,
                          const float* x,
                          const float* weight,
                          float* out,
                          long long rows,
                          long long width,
                          double eps,
                          int fp64_accum,
                          char* info,
                          int info_len) {
    OpsContext* ctx = static_cast<OpsContext*>(opaque);
    if (ctx == nullptr) {
        set_info(info, info_len, "mxh3_ops_rms_norm_f32: null context");
        return 1;
    }
    return mxh3_rms_norm_launch_f32(ctx->stream, x, weight, out, rows, width, eps, fp64_accum, info, info_len);
}

/// The bf16 production shape of the same op: bf16 in/out, f32 accumulation.
int mxh3_ops_rms_norm_bf16(void* opaque,
                           const void* x,
                           const void* weight,
                           void* out,
                           long long rows,
                           long long width,
                           double eps,
                           int fp64_accum,
                           char* info,
                           int info_len) {
    OpsContext* ctx = static_cast<OpsContext*>(opaque);
    if (ctx == nullptr) {
        set_info(info, info_len, "mxh3_ops_rms_norm_bf16: null context");
        return 1;
    }
    return mxh3_rms_norm_launch_bf16(ctx->stream, x, weight, out, rows, width, eps, fp64_accum, info, info_len);
}

/// `out[rows,width] = ((x - mean) * rsqrt(var + eps)) * weight + bias`, bf16 in/out, on the
/// context's stream. The variance is the BIASED one (`/ width`). `fp64_accum != 0` is the
/// fp64 mean/variance all three host `layer_norm_last_dim` baselines share; `0` is
/// `encoder::vision`'s `f32_accumulate` band.
int mxh3_ops_layer_norm_bf16(void* opaque,
                             void* out,
                             const void* x,
                             const void* weight,
                             const void* bias,
                             long long rows,
                             long long width,
                             double eps,
                             int fp64_accum,
                             char* info,
                             int info_len) {
    OpsContext* ctx = static_cast<OpsContext*>(opaque);
    if (ctx == nullptr) {
        set_info(info, info_len, "mxh3_ops_layer_norm_bf16: null context");
        return 1;
    }
    return mxh3_layer_norm_launch_bf16(ctx->stream, x, weight, bias, out, rows, width, eps, fp64_accum, info, info_len);
}

/// `out = rope_from_cache(x)`: NeoX `rotate_half` over a precomputed `[rows, rot_dim]`
/// cos/sin cache, f32. The cache is BUILT ON THE HOST with the same `f32` libm the host
/// reference uses, so this kernel contains no transcendentals and the comparison against
/// `dit::rope::apply_rope` isolates the epilogue instead of libm differences.
int mxh3_ops_rope_f32(void* opaque,
                      float* out,
                      const float* x,
                      const float* cos_tab,
                      const float* sin_tab,
                      long long rows,
                      long long heads,
                      long long head_dim,
                      long long rot_dim,
                      char* info,
                      int info_len) {
    OpsContext* ctx = static_cast<OpsContext*>(opaque);
    if (ctx == nullptr) {
        set_info(info, info_len, "mxh3_ops_rope_f32: null context");
        return 1;
    }
    return mxh3_rope_launch_f32(
        ctx->stream, out, x, cos_tab, sin_tab, rows, heads, head_dim, rot_dim, info, info_len);
}

/// The bf16 shape of the same op: bf16 values, f32 cache and arithmetic.
int mxh3_ops_rope_bf16(void* opaque,
                       void* out,
                       const void* x,
                       const float* cos_tab,
                       const float* sin_tab,
                       long long rows,
                       long long heads,
                       long long head_dim,
                       long long rot_dim,
                       char* info,
                       int info_len) {
    OpsContext* ctx = static_cast<OpsContext*>(opaque);
    if (ctx == nullptr) {
        set_info(info, info_len, "mxh3_ops_rope_bf16: null context");
        return 1;
    }
    return mxh3_rope_launch_bf16(
        ctx->stream, out, x, cos_tab, sin_tab, rows, heads, head_dim, rot_dim, info, info_len);
}

/// The STRIDED bf16 per-head q/k norm: the q or k section of the fused
/// PackedQkv buffer is normalised IN PLACE, addressed as
/// `base + row * row_stride + head * head_stride + d`. The Rust wrapper has already refused a
/// non-positive shape, `head_stride < head_dim` and any addressing past the view's end, so
/// this is the stream binding and nothing else.
int mxh3_ops_per_head_norm_strided_bf16(void* opaque,
                                        void* out,
                                        const void* x,
                                        const void* weight,
                                        long long rows,
                                        long long heads,
                                        long long head_dim,
                                        long long head_stride,
                                        long long row_stride,
                                        double eps,
                                        int fp64_accum,
                                        char* info,
                                        int info_len) {
    OpsContext* ctx = static_cast<OpsContext*>(opaque);
    if (ctx == nullptr) {
        set_info(info, info_len, "mxh3_ops_per_head_norm_strided_bf16: null context");
        return 1;
    }
    return mxh3_per_head_norm_strided_launch_bf16(ctx->stream, x, weight, out, rows, heads, head_dim,
                                                  head_stride, row_stride, eps, fp64_accum, info, info_len);
}

/// The STRIDED bf16 RoPE: the q or k section of the fused PackedQkv
/// buffer is rotated IN PLACE, addressed as `base + row * row_stride + head * head_stride + d`.
int mxh3_ops_rope_strided_bf16(void* opaque,
                               void* out,
                               const void* x,
                               const float* cos_tab,
                               const float* sin_tab,
                               long long rows,
                               long long heads,
                               long long head_dim,
                               long long rot_dim,
                               long long head_stride,
                               long long row_stride,
                               char* info,
                               int info_len) {
    OpsContext* ctx = static_cast<OpsContext*>(opaque);
    if (ctx == nullptr) {
        set_info(info, info_len, "mxh3_ops_rope_strided_bf16: null context");
        return 1;
    }
    return mxh3_rope_strided_launch_bf16(ctx->stream, out, x, cos_tab, sin_tab, rows, heads, head_dim,
                                         rot_dim, head_stride, row_stride, info, info_len);
}

/// Elementwise `Silu` (f32).
int mxh3_ops_silu_f32(void* opaque, float* out, const float* x, long long count, char* info, int info_len) {
    OpsContext* ctx = static_cast<OpsContext*>(opaque);
    if (ctx == nullptr) {
        set_info(info, info_len, "mxh3_ops_silu_f32: null context");
        return 1;
    }
    return mxh3_silu_launch_f32(ctx->stream, out, x, count, info, info_len);
}

/// Elementwise `Silu` (bf16 in/out, f32 arithmetic).
int mxh3_ops_silu_bf16(void* opaque, void* out, const void* x, long long count, char* info, int info_len) {
    OpsContext* ctx = static_cast<OpsContext*>(opaque);
    if (ctx == nullptr) {
        set_info(info, info_len, "mxh3_ops_silu_bf16: null context");
        return 1;
    }
    return mxh3_silu_launch_bf16(ctx->stream, out, x, count, info, info_len);
}

/// `silu(gate) * up` over a fused `[rows, 2*ffn]` row (f32).
int mxh3_ops_silu_and_mul_f32(void* opaque, float* out, const float* x, long long rows, long long ffn, char* info, int info_len) {
    OpsContext* ctx = static_cast<OpsContext*>(opaque);
    if (ctx == nullptr) {
        set_info(info, info_len, "mxh3_ops_silu_and_mul_f32: null context");
        return 1;
    }
    return mxh3_silu_and_mul_launch_f32(ctx->stream, out, x, rows, ffn, info, info_len);
}

/// `silu(gate) * up` over a fused `[rows, 2*ffn]` row (bf16).
int mxh3_ops_silu_and_mul_bf16(void* opaque, void* out, const void* x, long long rows, long long ffn, char* info, int info_len) {
    OpsContext* ctx = static_cast<OpsContext*>(opaque);
    if (ctx == nullptr) {
        set_info(info, info_len, "mxh3_ops_silu_and_mul_bf16: null context");
        return 1;
    }
    return mxh3_silu_and_mul_launch_bf16(ctx->stream, out, x, rows, ffn, info, info_len);
}

/// In-place AdaLN scale/shift (f32); `indices` must be pre-validated.
int mxh3_ops_modulate_scale_shift_f32(void* opaque, float* x, const float* scale, const float* shift, const long long* indices, long long rows, long long width, char* info, int info_len) {
    OpsContext* ctx = static_cast<OpsContext*>(opaque);
    if (ctx == nullptr) {
        set_info(info, info_len, "mxh3_ops_modulate_scale_shift_f32: null context");
        return 1;
    }
    return mxh3_modulate_scale_shift_launch_f32(ctx->stream, x, scale, shift, indices, rows, width, info, info_len);
}

/// In-place AdaLN scale/shift (bf16).
int mxh3_ops_modulate_scale_shift_bf16(void* opaque, void* x, const void* scale, const void* shift, const long long* indices, long long rows, long long width, char* info, int info_len) {
    OpsContext* ctx = static_cast<OpsContext*>(opaque);
    if (ctx == nullptr) {
        set_info(info, info_len, "mxh3_ops_modulate_scale_shift_bf16: null context");
        return 1;
    }
    return mxh3_modulate_scale_shift_launch_bf16(ctx->stream, x, scale, shift, indices, rows, width, info, info_len);
}

/// In-place gated residual add (f32).
int mxh3_ops_modulate_gate_f32(void* opaque, float* residual, const float* gate, const float* other, const long long* indices, long long rows, long long width, char* info, int info_len) {
    OpsContext* ctx = static_cast<OpsContext*>(opaque);
    if (ctx == nullptr) {
        set_info(info, info_len, "mxh3_ops_modulate_gate_f32: null context");
        return 1;
    }
    return mxh3_modulate_gate_launch_f32(ctx->stream, residual, gate, other, indices, rows, width, info, info_len);
}

/// In-place gated residual add (bf16).
int mxh3_ops_modulate_gate_bf16(void* opaque, void* residual, const void* gate, const void* other, const long long* indices, long long rows, long long width, char* info, int info_len) {
    OpsContext* ctx = static_cast<OpsContext*>(opaque);
    if (ctx == nullptr) {
        set_info(info, info_len, "mxh3_ops_modulate_gate_bf16: null context");
        return 1;
    }
    return mxh3_modulate_gate_launch_bf16(ctx->stream, residual, gate, other, indices, rows, width, info, info_len);
}

/// Row gather (f32): `out[i, :] = x[rows_idx[i], :]`; `rows_idx` must be pre-validated.
int mxh3_ops_row_gather_f32(void* opaque, float* out, const float* x, const long long* rows_idx, long long count, long long width, char* info, int info_len) {
    OpsContext* ctx = static_cast<OpsContext*>(opaque);
    if (ctx == nullptr) {
        set_info(info, info_len, "mxh3_ops_row_gather_f32: null context");
        return 1;
    }
    return mxh3_row_gather_launch_f32(ctx->stream, out, x, rows_idx, count, width, info, info_len);
}
/// Row gather (bf16).
int mxh3_ops_row_gather_bf16(void* opaque, void* out, const void* x, const long long* rows_idx, long long count, long long width, char* info, int info_len) {
    OpsContext* ctx = static_cast<OpsContext*>(opaque);
    if (ctx == nullptr) {
        set_info(info, info_len, "mxh3_ops_row_gather_bf16: null context");
        return 1;
    }
    return mxh3_row_gather_launch_bf16(ctx->stream, out, x, rows_idx, count, width, info, info_len);
}
/// Final-layer mask zeroing (f32), in place: a row with `keep == 0` becomes exact zeros.
int mxh3_ops_row_mask_zero_f32(void* opaque, float* x, const long long* keep, long long rows, long long width, char* info, int info_len) {
    OpsContext* ctx = static_cast<OpsContext*>(opaque);
    if (ctx == nullptr) {
        set_info(info, info_len, "mxh3_ops_row_mask_zero_f32: null context");
        return 1;
    }
    return mxh3_row_mask_zero_launch_f32(ctx->stream, x, keep, rows, width, info, info_len);
}
/// Final-layer mask zeroing (bf16), in place.
int mxh3_ops_row_mask_zero_bf16(void* opaque, void* x, const long long* keep, long long rows, long long width, char* info, int info_len) {
    OpsContext* ctx = static_cast<OpsContext*>(opaque);
    if (ctx == nullptr) {
        set_info(info, info_len, "mxh3_ops_row_mask_zero_bf16: null context");
        return 1;
    }
    return mxh3_row_mask_zero_launch_bf16(ctx->stream, x, keep, rows, width, info, info_len);
}
/// Plain elementwise add (f32) -- the refiner's ungated residual, not the gated one.
int mxh3_ops_add_f32(void* opaque, float* out, const float* a, const float* b, long long count, char* info, int info_len) {
    OpsContext* ctx = static_cast<OpsContext*>(opaque);
    if (ctx == nullptr) {
        set_info(info, info_len, "mxh3_ops_add_f32: null context");
        return 1;
    }
    return mxh3_add_launch_f32(ctx->stream, out, a, b, count, info, info_len);
}
/// Plain elementwise add (bf16).
int mxh3_ops_add_bf16(void* opaque, void* out, const void* a, const void* b, long long count, char* info, int info_len) {
    OpsContext* ctx = static_cast<OpsContext*>(opaque);
    if (ctx == nullptr) {
        set_info(info, info_len, "mxh3_ops_add_bf16: null context");
        return 1;
    }
    return mxh3_add_launch_bf16(ctx->stream, out, a, b, count, info, info_len);
}
/// Rank-1 row-broadcast bias add (f32): `out[r, i] = x[r, i] + bias[i]`. `out` may alias `x`.
int mxh3_ops_add_row_broadcast_f32(void* opaque, float* out, const float* x, const float* bias, long long rows, long long width, char* info, int info_len) {
    OpsContext* ctx = static_cast<OpsContext*>(opaque);
    if (ctx == nullptr) {
        set_info(info, info_len, "mxh3_ops_add_row_broadcast_f32: null context");
        return 1;
    }
    return mxh3_add_row_broadcast_launch_f32(ctx->stream, out, x, bias, rows, width, info, info_len);
}
/// Rank-1 row-broadcast bias add (bf16): the upstream `vt::Add(d.q, o, o, *bias)` shape.
int mxh3_ops_add_row_broadcast_bf16(void* opaque, void* out, const void* x, const void* bias, long long rows, long long width, char* info, int info_len) {
    OpsContext* ctx = static_cast<OpsContext*>(opaque);
    if (ctx == nullptr) {
        set_info(info, info_len, "mxh3_ops_add_row_broadcast_bf16: null context");
        return 1;
    }
    return mxh3_add_row_broadcast_launch_bf16(ctx->stream, out, x, bias, rows, width, info, info_len);
}
/// f32 -> bf16 boundary cast (round-to-nearest-even).
int mxh3_ops_cast_f32_bf16(void* opaque, void* out, const float* x, long long count, char* info, int info_len) {
    OpsContext* ctx = static_cast<OpsContext*>(opaque);
    if (ctx == nullptr) {
        set_info(info, info_len, "mxh3_ops_cast_f32_bf16: null context");
        return 1;
    }
    return mxh3_cast_f32_bf16_launch(ctx->stream, out, x, count, info, info_len);
}
/// bf16 -> f32 boundary cast (exact widening).
int mxh3_ops_cast_bf16_f32(void* opaque, float* out, const void* x, long long count, char* info, int info_len) {
    OpsContext* ctx = static_cast<OpsContext*>(opaque);
    if (ctx == nullptr) {
        set_info(info, info_len, "mxh3_ops_cast_bf16_f32: null context");
        return 1;
    }
    return mxh3_cast_bf16_f32_launch(ctx->stream, out, x, count, info, info_len);
}
}  // extern "C"
