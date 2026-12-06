// S1 W-D: minimal torch shim -- at::cuda current-stream/handle accessors.
// English-only code (gate: scripts/check-code-english.sh).
#pragma once

#include <c10/cuda/CUDAFunctions.h>
#include <cublasLt.h>
#include <cuda_runtime.h>

namespace at::cuda {

// The C ABI sets this slot before each launch so DeepJIT uses the caller
// stream. It defaults to the per-thread stream, matching the ds kernels.
inline cudaStream_t& current_stream_slot() {
    static cudaStream_t stream = cudaStreamPerThread;
    return stream;
}

inline c10::cuda::CUDAStream getCurrentCUDAStream() {
    return c10::cuda::CUDAStream(c10::cuda::current_device(), current_stream_slot());
}

// Only reached when DG_USE_PYTORCH_CUBLASLT_HANDLE is set, which the W-D C ABI
// never does (the plain cuBLASLt handle is used instead).
inline cublasLtHandle_t getCurrentCUDABlasLtHandle() { return nullptr; }

}  // namespace at::cuda
