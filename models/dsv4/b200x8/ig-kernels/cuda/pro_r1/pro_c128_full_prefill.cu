// SPDX-License-Identifier: Apache-2.0
#include "pro_c128_full_prefill.h"

#include <cuda.h>
#include <deepseek_v4/fused_norm_rope_v2.cuh>

#include <array>

__attribute__((visibility("hidden")))
int ig_pro_c128_full_reduce(const DsProC128FullBuffers& buffers, cudaStream_t stream);

namespace {
constexpr auto kHead = DS_PRO_C128_FULL_HEAD_DIM;
constexpr auto kCompressed = DS_PRO_C128_FULL_COMPLETIONS;
using Store = sglang::FusedNormRopeKernel<float, kHead, 64, 2, 0, false,
                                        sglang::deepseek_v4::KVLayout::V4, true>;
static_assert(sizeof(sglang::PlanC) == 16 && alignof(sglang::PlanC) == 16);
static_assert(offsetof(sglang::PlanC, seq_len) == 0 && offsetof(sglang::PlanC, ragged_id) == 4);
static_assert(offsetof(sglang::PlanC, buffer_len) == 6 && offsetof(sglang::PlanC, read_page_1) == 12);
static_assert(Store::kPageBytes == DS_PRO_C128_FULL_PAGE_BYTES);

CUresult resident(DsProC128FullSpan span, CUcontext context) {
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

extern "C" int ds_pro_c128_full_enqueue(
    uint32_t pages, float epsilon, const DsProC128FullBuffers* buffers, int32_t device, void* stream) {
    if (reinterpret_cast<uintptr_t>(stream) <= 1 || device < 0 ||
        ds_pro_c128_full_validate(pages, epsilon, buffers) != 0) return cudaErrorInvalidValue;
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
    const std::array spans{b.joined_f32, b.ring_f32, b.pooled_f32, b.ape_f32, b.plan_c_u8,
                           b.norm_f32, b.rotary_f32, b.out_loc_i64, b.pages_u8};
    for (auto span : spans) {
        if (const auto status = resident(span, context); status != CUDA_SUCCESS) return status;
    }

    if (const auto status = ig_pro_c128_full_reduce(b, cuda_stream);
        status != cudaSuccess) return status;

    const sglang::FusedNormRopeStoreParams store{
        .input = b.pooled_f32.data,
        .handle = b.plan_c_u8.data,
        .weight = b.norm_f32.data,
        .freqs_cis = static_cast<const float*>(b.rotary_f32.data),
        .out_loc = static_cast<const int64_t*>(b.out_loc_i64.data),
        .kvcache = static_cast<uint8_t*>(b.pages_u8.data),
        .eps = epsilon,
        .compress_ratio = DS_PRO_C128_FULL_ROWS / DS_PRO_C128_FULL_COMPLETIONS,
        .num_tokens = kCompressed,
    };
    cudaLaunchAttribute pdl{};
    pdl.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    pdl.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(kCompressed);
    config.blockDim = dim3(sglang::kBlockSize);
    config.stream = cuda_stream;
    config.attrs = &pdl;
    config.numAttrs = 1;
    return cudaLaunchKernelEx(&config, Store::select_kernel<sglang::ForwardMode::CompressExtend>(), store);
}
