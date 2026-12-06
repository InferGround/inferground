/* ig-comp-kernels shim: minimal replacement for upstream TRT-LLM config.h.
 *
 * Upstream cpp/include/tensorrt_llm/common/config.h provides the
 * TRTLLM_NAMESPACE / TRTLLM_ABI_NAMESPACE macro pair; the rest of that file
 * (ABI policy docs, compiler hints) is irrelevant to the
 * compressorKernels.cu closure. Values below mirror upstream verbatim so
 * the kernel files stay unmodified. Upstream: NVIDIA/TensorRT-LLM main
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
