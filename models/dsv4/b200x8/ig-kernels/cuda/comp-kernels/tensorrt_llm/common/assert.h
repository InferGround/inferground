/* ig-comp-kernels shim: minimal replacement for upstream TRT-LLM assert.h.
 *
 * compressorKernels.cu uses two macros from it: TLLM_CHECK_WITH_INFO (the
 * launch-wrapper argument guards) and TLLM_THROW (the decode dispatcher's
 * "no matching instantiation" bail). Upstream throws TllmException through
 * the logger; this kernel library has no exception machinery, so both print
 * and abort - the glue wrapper pre-validates every constraint so these are
 * unreachable misuse guards, not recoverable states. Upstream:
 * NVIDIA/TensorRT-LLM main cpp/include/tensorrt_llm/common/assert.h
 */
#pragma once

#include <cstdio>
#include <cstdlib>

#define TLLM_CHECK_WITH_INFO(val, fmt, ...)                                              \
    do                                                                                   \
    {                                                                                    \
        if (!(val))                                                                      \
        {                                                                                \
            std::fprintf(stderr, "[TRTLLM][ERROR] %s:%d assert failed: " fmt "\n",       \
                __FILE__, __LINE__, ##__VA_ARGS__);                                      \
            std::abort();                                                                \
        }                                                                                \
    } while (0)

#define TLLM_THROW(fmt, ...)                                                             \
    do                                                                                   \
    {                                                                                    \
        std::fprintf(stderr, "[TRTLLM][ERROR] %s:%d throw: " fmt "\n",                   \
            __FILE__, __LINE__, ##__VA_ARGS__);                                          \
        std::abort();                                                                    \
    } while (0)
