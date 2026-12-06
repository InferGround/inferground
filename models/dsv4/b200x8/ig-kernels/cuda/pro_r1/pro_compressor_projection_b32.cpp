// SPDX-License-Identifier: Apache-2.0
#include "pro_compressor_projection_b32.h"

#include <ATen/cuda/CUDAGraph.h>
#include <ATen/ops/from_blob.h>
#include <ATen/ops/linear.h>
#include <ATen/ops/mm.h>
#include <c10/core/InferenceMode.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <array>

namespace {
bool resident(DsProB32ProjectionSpan span, CUcontext context) {
    std::array attrs{CU_POINTER_ATTRIBUTE_CONTEXT, CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
                     CU_POINTER_ATTRIBUTE_RANGE_START_ADDR, CU_POINTER_ATTRIBUTE_RANGE_SIZE};
    CUcontext owner{};
    unsigned int type{};
    CUdeviceptr base{};
    size_t bytes{};
    void* values[]{&owner, &type, &base, &bytes};
    const auto ptr = reinterpret_cast<CUdeviceptr>(span.data);
    return cuPointerGetAttributes(attrs.size(), attrs.data(), values, ptr) == CUDA_SUCCESS &&
           owner == context && type == CU_MEMORYTYPE_DEVICE && ptr >= base &&
           ptr - base <= bytes && span.bytes <= bytes - (ptr - base);
}

int enqueue(uint32_t rows, uint32_t columns, const DsProB32ProjectionBuffers* buffers,
            int32_t device, void* raw_stream, bool index_weights) {
    if ((columns == 64) != index_weights || ds_pro_projection_validate_rows(rows, columns, buffers) != 0 ||
        reinterpret_cast<uintptr_t>(raw_stream) <= 2 || device < 0 || device > 7)
        return 1;
    const auto stream = static_cast<cudaStream_t>(raw_stream);
    int current{}, major{}, minor{};
    CUcontext context{}, stream_context{};
    cudaStreamCaptureStatus capture{};
    if (cudaGetDevice(&current) != cudaSuccess || current != device ||
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess ||
        major != 10 || minor != 0 ||
        cuCtxGetCurrent(&context) != CUDA_SUCCESS || !context ||
        cuStreamGetCtx(static_cast<CUstream>(raw_stream), &stream_context) != CUDA_SUCCESS ||
        stream_context != context ||
        cudaStreamIsCapturing(stream, &capture) != cudaSuccess ||
        capture == cudaStreamCaptureStatusInvalidated)
        return 1;

    const auto& b = *buffers;
    if (!resident(b.input_bf16, context) || !resident(b.weight_bf16, context) ||
        !resident(b.output, context))
        return 1;

    try {
        const auto index = static_cast<c10::DeviceIndex>(device);
        const c10::cuda::CUDAStreamGuard guard(c10::cuda::getStreamFromExternal(stream, index));
        if (c10::cuda::getCurrentCUDAStream(index).stream() != stream)
            return 1;
        // ATen's cuBLAS scratch is managed by the pinned runtime. Require
        // Torch graph registration rather than recording on a bare CUDA graph.
        if (capture == cudaStreamCaptureStatusActive) {
            try {
                if (!at::cuda::CUDAGraph::get_currently_capturing_graph())
                    return 3;
            } catch (const c10::Error&) {
                return 3;
            }
        }

        const c10::InferenceMode inference;
        const auto opts = at::TensorOptions().device(c10::Device(c10::DeviceType::CUDA, index));
        const auto bf16 = opts.dtype(at::kBFloat16);
        const auto input = at::from_blob(b.input_bf16.data, {rows, 7168}, bf16);
        const auto weight = at::from_blob(b.weight_bf16.data, {columns, 7168}, bf16);
        const auto output_type = index_weights ? at::kBFloat16 : at::kFloat;
        auto output = at::from_blob(b.output.data, {rows, columns}, opts.dtype(output_type));
        if (index_weights)
            at::linear_out(output, input, weight);
        else
            at::mm_out(output, input, weight.transpose(0, 1), at::kFloat);
        // The exact layout was supplied, so neither out operation may resize.
        return output.const_data_ptr() == b.output.data && output.is_contiguous() &&
               output.numel() == static_cast<int64_t>(rows) * columns && output.scalar_type() == output_type ? 0 : 2;
    } catch (...) {
        return 2;
    }
}
}  // namespace

extern "C" int ds_pro_joined_decode_mm(uint32_t rows, uint32_t columns,
    const DsProB32ProjectionBuffers* buffers, int32_t device, void* stream) {
    return enqueue(rows, columns, buffers, device, stream, false);
}

extern "C" int ds_pro_index_weights_decode(uint32_t rows, uint32_t columns,
    const DsProB32ProjectionBuffers* buffers, int32_t device, void* stream) {
    return enqueue(rows, columns, buffers, device, stream, true);
}

extern "C" int ds_pro_joined_b32_mm(
    uint32_t columns, const DsProB32ProjectionBuffers* buffers, int32_t device, void* stream) {
    return ds_pro_joined_decode_mm(32, columns, buffers, device, stream);
}

extern "C" int ds_pro_index_weights_b32(
    uint32_t columns, const DsProB32ProjectionBuffers* buffers, int32_t device, void* stream) {
    return ds_pro_index_weights_decode(32, columns, buffers, device, stream);
}
