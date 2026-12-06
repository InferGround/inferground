/* cuda_runtime.h stub (syntax-check only, see scripts/sandbox-verify.sh).
 *
 * The sandbox has no CUDA toolkit, so host-only glue TUs (the
 * cuda/mhc_glue.cu-style files, without any device syntax) can never be
 * compiled there — every type error in them only surfaces on a
 * real-machine lane run (k2v3 rounds 1-2: missing iostream/cmath; k2v4
 * round 1: namespace-alias ordering + const void* to void* + a missing
 * twin argument). This stub provides declarations for exactly the
 * runtime API surface those TUs use so g++ -fsyntax-only can type-check
 * them in the sandbox.
 *
 * -fsyntax-only never links, so bare declarations suffice; the bf16/fp8
 * conversion helpers in cuda_bf16.h/cuda_fp8.h are inline no-op bodies.
 * NOT a semantic model: do not include these in any real build (only
 * ever reach them via -fsyntax-only on host TUs).
 */
#pragma once

#include <cstddef>

typedef enum cudaError {
    cudaSuccess = 0,
    /* Only the capture error codes the route-c0 driver compares against are
     * modelled; numeric values are CUDA 12/13's. */
    cudaErrorStreamCaptureUnsupported = 900,
    cudaErrorStreamCaptureInvalidated = 901,
    cudaErrorStreamCaptureUnjoined = 908,
    cudaErrorStreamCaptureImplicit = 909,
} cudaError_t;

typedef enum cudaStreamCaptureMode {
    cudaStreamCaptureModeGlobal = 0,
    cudaStreamCaptureModeThreadLocal = 1,
    cudaStreamCaptureModeRelaxed = 2,
} cudaStreamCaptureMode;

typedef enum cudaMemcpyKind {
    cudaMemcpyHostToHost = 0,
    cudaMemcpyHostToDevice = 1,
    cudaMemcpyDeviceToHost = 2,
    cudaMemcpyDeviceToDevice = 3,
    cudaMemcpyDefault = 4,
} cudaMemcpyKind;

struct CUstream_st;
typedef struct CUstream_st* cudaStream_t;
struct CUevent_st;
typedef struct CUevent_st* cudaEvent_t;
struct CUgraph_st;
typedef struct CUgraph_st* cudaGraph_t;
struct CUgraphExec_st;
typedef struct CUgraphExec_st* cudaGraphExec_t;

#ifdef __cplusplus
extern "C" {
#endif

cudaError_t cudaGetDevice(int* device);
cudaError_t cudaSetDevice(int device);
cudaError_t cudaGetLastError(void);
const char* cudaGetErrorString(cudaError_t error);
cudaError_t cudaDeviceSynchronize(void);
cudaError_t cudaFree(void* devPtr);
cudaError_t cudaMalloc(void** devPtr, size_t size);
cudaError_t cudaMemcpy(void* dst, const void* src, size_t count,
                       cudaMemcpyKind kind);
cudaError_t cudaMemset(void* devPtr, int value, size_t count);
/* Streams, events and graph capture: the route-c0 smoke driver (C1) surface. */
cudaError_t cudaStreamCreate(cudaStream_t* pStream);
cudaError_t cudaStreamDestroy(cudaStream_t stream);
cudaError_t cudaStreamSynchronize(cudaStream_t stream);
cudaError_t cudaEventCreate(cudaEvent_t* event);
cudaError_t cudaEventDestroy(cudaEvent_t event);
cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream);
cudaError_t cudaEventSynchronize(cudaEvent_t event);
cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t start, cudaEvent_t end);
cudaError_t cudaStreamBeginCapture(cudaStream_t stream, cudaStreamCaptureMode mode);
cudaError_t cudaStreamEndCapture(cudaStream_t stream, cudaGraph_t* pGraph);
/* CUDA 12/13 signature (the removed 5-argument CUDA 11 form must NOT be used). */
cudaError_t cudaGraphInstantiate(cudaGraphExec_t* pGraphExec, cudaGraph_t graph,
                                 unsigned long long flags);
cudaError_t cudaGraphLaunch(cudaGraphExec_t graphExec, cudaStream_t stream);
cudaError_t cudaGraphDestroy(cudaGraph_t graph);
cudaError_t cudaGraphExecDestroy(cudaGraphExec_t graphExec);

#ifdef __cplusplus
}  /* extern "C" */

/* Real cuda_runtime.h wraps the void** C API with this template so
 * cudaMalloc(&d_int_ptr, n) compiles without a cast; mirror it. */
template <class T>
static inline cudaError_t cudaMalloc(T** devPtr, size_t size)
{
    return cudaMalloc(reinterpret_cast<void**>(devPtr), size);
}
#endif
