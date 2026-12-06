// SPDX-License-Identifier: Apache-2.0
#include "pro_c4_full_cache.h"

#include <cuda.h>
#include <deepseek_v4/fused_norm_rope_v2.cuh>

#include <array>

__attribute__((visibility("hidden")))
int ig_pro_c4_full_reduce(uint32_t head, const DsC4FullBuffers& buffers, cudaStream_t stream);

namespace {
using namespace sglang;
static_assert(sizeof(PlanC) == 16 && alignof(PlanC) == 16);

template <size_t Head>
int store(const DsC4FullBuffers& b, float epsilon, cudaStream_t stream) {
    using Store = FusedNormRopeKernel<float, Head, 64, DS_C4_FULL_PAGE_TOKENS, 0,
                                     false, deepseek_v4::KVLayout::V4, true>;
    static_assert(Store::kPageBytes == (Head == 128 ? 8448 : 37440));
    const FusedNormRopeStoreParams params{
        .input = b.pooled_f32.data,
        .handle = b.plan_c_u8.data,
        .weight = b.norm_f32.data,
        .freqs_cis = static_cast<const float*>(b.rotary_f32.data),
        .out_loc = static_cast<const int64_t*>(b.out_loc_i64.data),
        .kvcache = static_cast<uint8_t*>(b.pages_u8.data),
        .eps = epsilon,
        .compress_ratio = 4,
        .num_tokens = DS_C4_FULL_COMPRESSED,
    };
    cudaLaunchAttribute pdl{};
    pdl.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    pdl.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(Head == 128 ? DS_C4_FULL_COMPRESSED / kNumWarps : DS_C4_FULL_COMPRESSED);
    config.blockDim = dim3(kBlockSize);
    config.stream = stream;
    config.attrs = &pdl;
    config.numAttrs = 1;
    return cudaLaunchKernelEx(&config, Store::template select_kernel<ForwardMode::CompressExtend>(), params);
}

CUresult resident(DsC4FullSpan span, CUcontext context) {
    std::array attributes{CU_POINTER_ATTRIBUTE_CONTEXT, CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
                          CU_POINTER_ATTRIBUTE_RANGE_START_ADDR, CU_POINTER_ATTRIBUTE_RANGE_SIZE};
    CUcontext owner{};
    unsigned int type{};
    CUdeviceptr base{};
    size_t bytes{};
    void* values[]{&owner, &type, &base, &bytes};
    const auto ptr = reinterpret_cast<CUdeviceptr>(span.data);
    const auto status = cuPointerGetAttributes(attributes.size(), attributes.data(), values, ptr);
    if (status != CUDA_SUCCESS) return status;
    return owner == context && type == CU_MEMORYTYPE_DEVICE && ptr >= base &&
                   ptr - base <= bytes && span.bytes <= bytes - (ptr - base)
        ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}
}  // namespace

extern "C" int ds_pro_c4_full_enqueue(
    uint32_t pages, uint32_t head, float epsilon, const DsC4FullBuffers* buffers, int32_t device, void* stream) {
    if (reinterpret_cast<uintptr_t>(stream) <= 1 || device < 0 ||
        ds_pro_c4_full_validate(pages, head, epsilon, buffers) != 0) return cudaErrorInvalidValue;
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    int current{}, stream_device{}, major{}, minor{};
    if (const auto status = cudaGetDevice(&current); status != cudaSuccess) return status;
    if (const auto status = cudaStreamGetDevice(cuda_stream, &stream_device); status != cudaSuccess)
        return status;
    if (device != current || device != stream_device) return cudaErrorInvalidDevice;
    if (const auto status = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
        status != cudaSuccess) return status;
    if (const auto status = cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device);
        status != cudaSuccess) return status;
    if (major != 10 || minor != 0) return cudaErrorNotSupported;

    CUcontext context{};
    if (const auto status = cuCtxGetCurrent(&context); status != CUDA_SUCCESS) return status;
    if (!context) return CUDA_ERROR_INVALID_CONTEXT;
    const auto& b = *buffers;
    const std::array spans{b.joined_f32, b.dummy_ring_f32, b.pooled_f32, b.ape_f32, b.plan_c_u8,
                           b.norm_f32, b.rotary_f32, b.out_loc_i64, b.pages_u8};
    for (auto span : spans) {
        if (const auto status = resident(span, context); status != CUDA_SUCCESS) return status;
    }

    if (const auto status = ig_pro_c4_full_reduce(head, b, cuda_stream); status != cudaSuccess) return status;
    return head == 128 ? store<128>(b, epsilon, cuda_stream) : store<512>(b, epsilon, cuda_stream);
}
