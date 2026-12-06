/* ig-idx-topk shim: minimal replacement for upstream TRT-LLM cudaUtils.h.
 *
 * indexerTopK.cu uses exactly one macro from it - sync_check_cuda_error
 * (stream) - at the tail of every invokeIndexerTopK* entry. Upstream
 * semantics (cpp/include/tensorrt_llm/common/cudaUtils.h): sync + sticky-
 * error check only when CUDA_LAUNCH_BLOCKING=1 or a debug build, and
 * never while a CUDA graph capture is active on the stream.
 *
 * ds hardening (TICKET-idx-topk-radix-wide-k): the release no-op is what
 * swallowed the wide-k cudaErrorInvalidValue and turned a rejected launch
 * into a "successful" call over an unwritten output buffer. Two changes:
 *   - always-on visibility: cudaPeekAtLastError() (cheap, does NOT clear
 *     the error, so the caller can still fall back) reports any pending
 *     launch/config error to stderr in every build;
 *   - the upstream synchronizing check stays gated on CUDA_LAUNCH_BLOCKING=1
 *     or the explicit release opt-in IG_IDX_TOPK_CUDA_CHECK=1, so the hot
 *     release path stays async.
 * Upstream: NVIDIA/TensorRT-LLM main
 * cpp/include/tensorrt_llm/common/cudaUtils.h
 */
#pragma once

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

namespace tensorrt_llm::common
{

inline bool syncCheckRequested()
{
    char const* env = std::getenv("CUDA_LAUNCH_BLOCKING");
    if (env != nullptr && env[0] == '1' && env[1] == '\0')
    {
        return true;
    }
    // Explicit opt-in for release selftests / field debugging: turns the
    // check-free release path into a synchronizing, aborting check.
    char const* dsEnv = std::getenv("IG_IDX_TOPK_CUDA_CHECK");
    return dsEnv != nullptr && dsEnv[0] == '1' && dsEnv[1] == '\0';
}

inline void syncAndCheck(cudaStream_t stream, char const* const file, int const line)
{
    // Always-on, cheap visibility: report a pending launch/config error
    // without consuming it (peek), so the ds wrapper can still refuse and
    // fall back to the host selector in release builds.
    cudaError_t const pending = cudaPeekAtLastError();
    if (pending != cudaSuccess)
    {
        std::fprintf(stderr, "[TRTLLM][ERROR] %s:%d cudaPeekAtLastError: %s\n", file, line,
            cudaGetErrorString(pending));
    }

    if (!syncCheckRequested())
    {
        return;
    }
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &status) == cudaSuccess
        && status == cudaStreamCaptureStatusActive)
    {
        return;
    }
    cudaError_t err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess)
    {
        std::fprintf(stderr, "[TRTLLM][ERROR] %s:%d cudaStreamSynchronize: %s\n", file, line,
            cudaGetErrorString(err));
        std::abort();
    }
    if ((err = cudaGetLastError()) != cudaSuccess)
    {
        std::fprintf(stderr, "[TRTLLM][ERROR] %s:%d cudaGetLastError: %s\n", file, line,
            cudaGetErrorString(err));
        std::abort();
    }
}

} // namespace tensorrt_llm::common

#define sync_check_cuda_error(stream) tensorrt_llm::common::syncAndCheck(stream, __FILE__, __LINE__)
