/* ig-idx-topk shim: minimal replacement for upstream TRT-LLM envUtils.h.
 *
 * indexerTopK.cu uses exactly one symbol from it - getEnvEnablePDL() - to
 * decide whether the radix kernels launch with the programmatic dependent
 * launch attribute. Upstream resolves it through envUtils.cpp (getSMVersion
 * + std::call_once over TRTLLM_ENABLE_PDL, default enabled on SM >= 90);
 * this shim keeps the same env var and default so behaviour matches a
 * stock TRT-LLM build on our SM100 target. The kernels pair the attribute
 * with in-kernel cudaGridDependencySynchronize(), so PDL stays safe.
 * Upstream: NVIDIA/TensorRT-LLM main
 * cpp/tensorrt_llm/common/envUtils.{h,cpp}
 */
#pragma once

#include <cuda_runtime.h>
#include <cstdlib>
#include <mutex>

namespace tensorrt_llm::common
{

inline bool getEnvEnablePDL()
{
    static std::once_flag flag;
    static bool enablePDL = true;

    std::call_once(flag,
        []()
        {
            int dev = 0, major = 0;
            if (cudaGetDevice(&dev) != cudaSuccess
                || cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess
                || major < 9)
            {
                enablePDL = false;
                return;
            }
            if (char const* env = std::getenv("TRTLLM_ENABLE_PDL"))
            {
                if (env[0] == '1' && env[1] == '\0')
                {
                    enablePDL = true;
                }
                else if (env[0] == '0' && env[1] == '\0')
                {
                    enablePDL = false;
                }
            }
        });
    return enablePDL;
}

} // namespace tensorrt_llm::common
