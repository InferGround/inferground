/* ig-fmha shim: minimal replacement for upstream TRT-LLM cudaUtils.h.
 *
 * The fmha-kernels closure uses exactly: getSMVersion (sm121->120 alias kept
 * verbatim), isSM100Family, getDevice, getDeviceMemoryInfo(false), and the
 * TLLM_CUDA_CHECK macro (fmhaReduction.cu / prepareCustomMask.cu /
 * fmhaKernels.h / envUtils.h). Upstream check() is a template keyed on any
 * error-like type; here a plain cudaError_t overload is enough for every
 * call site in the closure (TLLM_CUDA_CHECK argument is always a
 * cudaError_t). Failures throw TllmException through throwRuntimeError,
 * matching upstream instead of the idx-topk print+abort shim, because this
 * tree already has the real exception machinery vendored.
 * Upstream: NVIDIA/TensorRT-LLM main
 * cpp/include/tensorrt_llm/common/cudaUtils.h
 */
#pragma once

#include "tensorrt_llm/common/config.h"
#include "tensorrt_llm/common/stringUtils.h"
#include "tensorrt_llm/common/tllmException.h"

#include <cuda_runtime.h>

#include <optional>
#include <tuple>

TRTLLM_NAMESPACE_BEGIN

namespace common
{

inline void check(cudaError_t err, char const* func, char const* file, int line)
{
    if (err != cudaSuccess)
    {
        throwRuntimeError(file, line,
            fmtstr("[TensorRT-LLM][ERROR] CUDA runtime error in %s: %s", func, cudaGetErrorString(err)).c_str());
    }
}

/// @brief Get the SM version of the current device.
/// @param queryRealSmArch Whether to query the real SM architecture (upstream
/// comment: use real sm arch when doing LUT tuning and the fake one to reuse
/// sm120 code on sm121 devices).
inline int getSMVersion(bool queryRealSmArch = false)
{
    int device{-1};
    check(cudaGetDevice(&device), "cudaGetDevice", __FILE__, __LINE__);
    int sm_major = 0;
    int sm_minor = 0;
    check(cudaDeviceGetAttribute(&sm_major, cudaDevAttrComputeCapabilityMajor, device), "cudaDeviceGetAttribute",
        __FILE__, __LINE__);
    check(cudaDeviceGetAttribute(&sm_minor, cudaDevAttrComputeCapabilityMinor, device), "cudaDeviceGetAttribute",
        __FILE__, __LINE__);
    int sm = sm_major * 10 + sm_minor;
    if (sm == 121 && !queryRealSmArch)
    {
        return 120;
    }
    return sm;
}

inline bool isSM100Family(std::optional<int> sm = std::nullopt)
{
    // Not value_or(): its argument is evaluated eagerly, so an explicit sm
    // would still trigger a device query (which throws with no device present).
    int smVersion = sm.has_value() ? *sm : getSMVersion();
    return smVersion >= 100 && smVersion < 110;
}

inline int getDevice()
{
    int deviceID{0};
    check(cudaGetDevice(&deviceID), "cudaGetDevice", __FILE__, __LINE__);
    return deviceID;
}

/// Get the memory info.
/// \return The free and total amount of memory in bytes
/// (upstream's useUvm branch reports system RAM via sysinfo; every call site
/// in this closure passes false, so only the device branch is provided)
inline std::tuple<size_t, size_t> getDeviceMemoryInfo(bool const useUvm)
{
    (void) useUvm;
    size_t freeDb = 0;
    size_t totalDb = 0;
    check(cudaMemGetInfo(&freeDb, &totalDb), "cudaMemGetInfo", __FILE__, __LINE__);
    return std::make_tuple(freeDb, totalDb);
}

} // namespace common

TRTLLM_NAMESPACE_END

#define TLLM_CUDA_CHECK(stat)                                                                                          \
    do                                                                                                                 \
    {                                                                                                                  \
        tensorrt_llm::common::check((stat), #stat, __FILE__, __LINE__);                                                \
    } while (0)
