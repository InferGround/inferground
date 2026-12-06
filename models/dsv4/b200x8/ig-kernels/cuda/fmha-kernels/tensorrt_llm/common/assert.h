/* ig-fmha shim: minimal replacement for upstream TRT-LLM assert.h.
 *
 * The fmha-kernels closure (fmhaRunner.cpp, fmhaKernels.h, fmhaReduction.cu,
 * prepareCustomMask.cu) uses TLLM_CHECK and TLLM_CHECK_WITH_INFO. Upstream
 * semantics: throw TllmException through common::throwRuntimeError with the
 * formatted message (fmtstr). Unlike the idx-topk/comp-kernels shims (print +
 * abort, chosen there because those kernels have no exception machinery),
 * this tree already vendors the real tllmException.h/stringUtils.h pair, so
 * the shim keeps the upstream throw behavior verbatim - the glue layer
 * catches across the extern "C" boundary. TLLM_THROW itself comes from
 * tllmException.h (guarded there); TLLM_CHECK_DEBUG* is unused in this
 * closure and intentionally not provided.
 * Upstream: NVIDIA/TensorRT-LLM main
 * cpp/include/tensorrt_llm/common/assert.h
 */
#pragma once

#include "tensorrt_llm/common/config.h"
#include "tensorrt_llm/common/stringUtils.h"
#include "tensorrt_llm/common/tllmException.h"

#if !defined(TLLM_CHECK)
#define TLLM_CHECK(val)                                                                                                \
    do                                                                                                                 \
    {                                                                                                                  \
        static_cast<bool>(val) ? static_cast<void>(0)                                                                   \
                               : tensorrt_llm::common::throwRuntimeError(__FILE__, __LINE__, #val);                     \
    } while (0)
#endif

#if !defined(TLLM_CHECK_WITH_INFO)
#define TLLM_CHECK_WITH_INFO(val, info, ...)                                                                           \
    do                                                                                                                 \
    {                                                                                                                  \
        static_cast<bool>(val) ? static_cast<void>(0)                                                                  \
                               : tensorrt_llm::common::throwRuntimeError(                                              \
                                   __FILE__, __LINE__,                                                                 \
                                   tensorrt_llm::common::fmtstr(info, ##__VA_ARGS__).c_str());                         \
    } while (0)
#endif

// kvCacheIndex.h ctor uses TLLM_CHECK_DEBUG (debug-only upstream); keep the
// check unconditional - it is a two-compare branch on a value already loaded.
#if !defined(TLLM_CHECK_DEBUG)
#define TLLM_CHECK_DEBUG(val) TLLM_CHECK(val)
#endif

#if !defined(TLLM_CHECK_DEBUG_WITH_INFO)
#define TLLM_CHECK_DEBUG_WITH_INFO(val, info, ...) TLLM_CHECK_WITH_INFO(val, info, ##__VA_ARGS__)
#endif
