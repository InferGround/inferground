/* ig-idx-topk shim: minimal replacement for upstream TRT-LLM assert.h.
 *
 * indexerTopK.cu uses exactly one macro from it - TLLM_CHECK_WITH_INFO -
 * at two host-side call sites (SM-count sanity probe, and the deliberate
 * "unsupported regime" abort on the bf16/fp16 wide-row entry; we call the
 * fp32 entry). Upstream throws TllmException through the logger; this
 * kernel library has no exception machinery, so failure prints and
 * aborts - both call sites are impossible/misuse guards, not recoverable
 * states. Upstream: NVIDIA/TensorRT-LLM main
 * cpp/include/tensorrt_llm/common/assert.h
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
