/* ig-fmha shim: minimal replacement for upstream TRT-LLM config.h.
 *
 * Upstream cpp/include/tensorrt_llm/common/config.h provides the
 * TRTLLM_NAMESPACE / TRTLLM_ABI_NAMESPACE macro pair; the rest of that file
 * (ABI policy docs, compiler hints) is irrelevant to the fmha-kernels
 * closure. Values below mirror upstream verbatim so the vendored kernel
 * files stay unmodified. The _v1 ABI namespace matters here: the prebuilt
 * libTrtLlmGenFmhaLib.a objects were compiled with it, and cubinAggregator
 * pins the 87 cubin payload symbols to the same mangled
 * tensorrt_llm::_v1::kernels names, so the shim must not diverge.
 * Upstream: NVIDIA/TensorRT-LLM main
 * cpp/include/tensorrt_llm/common/config.h
 */
#pragma once

#define TRTLLM_ABI_NAMESPACE _v1
#define TRTLLM_ABI_NAMESPACE_BEGIN inline namespace _v1 {
#define TRTLLM_ABI_NAMESPACE_END }

#define TRTLLM_NAMESPACE_BEGIN \
    namespace tensorrt_llm    \
    {                          \
        TRTLLM_ABI_NAMESPACE_BEGIN

#define TRTLLM_NAMESPACE_END \
    TRTLLM_ABI_NAMESPACE_END \
    } /* end namespace tensorrt_llm */
