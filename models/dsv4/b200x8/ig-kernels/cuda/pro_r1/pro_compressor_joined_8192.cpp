// SPDX-License-Identifier: Apache-2.0
#include "pro_compressor_joined_8192.h"

#include <ATen/ops/from_blob.h>
#include <ATen/ops/mm.h>
#include <ATen/ops/linear.h>
#include <c10/core/InferenceMode.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <array>
#include <cstdlib>
#include <memory>

namespace {
// R3 9.33, DS_PRO_R3_PREFILL_NO_DRAIN=1 (default off): leave the launches queued on the stream.
bool no_drain() {
    static const bool on = [] {
        const char* value = std::getenv("DS_PRO_R3_PREFILL_NO_DRAIN");
        return value && value[0] == '1' && value[1] == 0;
    }();
    return on;
}
bool resident(DsProJoined8192Span span, CUcontext context) {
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
enum class Role { Joined8192, IndexWeights8192, Rows };

int run_full_projection(uint32_t rows, uint32_t columns, const DsProJoined8192Buffers* buffers,
                        int32_t device, void* raw_stream, Role role) {
    const bool index_weights = role == Role::IndexWeights8192;
    const int invalid = role == Role::Rows ? ds_pro_rows_mm_f32_validate(rows, columns, buffers)
                        : index_weights    ? ds_pro_index_weights_8192_validate(buffers)
                                           : ds_pro_joined_8192_validate(columns, buffers);
    if (invalid != 0 || (role != Role::Rows && rows != 8192) ||
        reinterpret_cast<uintptr_t>(raw_stream) <= 1 || device < 0 || device > 7) return 1;
    const auto stream = static_cast<cudaStream_t>(raw_stream);
    int current{}, stream_device{}, major{}, minor{};
    cudaStreamCaptureStatus capture{};
    CUcontext context{};
    if (cudaGetDevice(&current) != cudaSuccess ||
        cudaStreamGetDevice(stream, &stream_device) != cudaSuccess ||
        current != device || stream_device != device ||
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess ||
        major != 10 || minor != 0 ||
        cudaStreamIsCapturing(stream, &capture) != cudaSuccess || capture != cudaStreamCaptureStatusNone ||
        cuCtxGetCurrent(&context) != CUDA_SUCCESS || !context) return 1;
    const auto& b = *buffers;
    if (!resident(b.input_bf16, context) || !resident(b.weight_bf16, context) ||
        !resident(b.output_f32, context)) return 1;

    std::unique_ptr<at::Tensor> output;
    bool submitted = false;
    auto drain = [&]() {
        if (!submitted || cudaStreamSynchronize(stream) == cudaSuccess) return 0;
        output.release();
        return 3;
    };
    try {
        const auto index = static_cast<c10::DeviceIndex>(device);
        const c10::cuda::CUDAStreamGuard stream_guard(c10::cuda::getStreamFromExternal(stream, index));
        if (c10::cuda::getCurrentCUDAStream(index).stream() != stream) return 1;
        const c10::InferenceMode inference;
        const auto opts = at::TensorOptions().device(c10::Device(c10::DeviceType::CUDA, index)).dtype(at::kBFloat16);
        const auto m = static_cast<int64_t>(rows);
        const auto input = at::from_blob(b.input_bf16.data, {m, 7168}, opts);
        const auto weight = at::from_blob(b.weight_bf16.data, {columns, 7168}, opts);
        if (role == Role::Rows) {
            // Always straight into the caller's output (no temporary);
            // drained unless the prefill layer stays queued (R3 9.33).
            auto direct = at::from_blob(b.output_f32.data, {m, static_cast<int64_t>(columns)},
                                        opts.dtype(at::kFloat));
            submitted = true;
            at::mm_out(direct, input, weight.transpose(0, 1), at::kFloat);
            if (direct.const_data_ptr() != b.output_f32.data || !direct.is_contiguous() ||
                direct.numel() != m * columns) {
                const auto drained = drain();
                return drained == 0 ? 2 : drained;
            }
            return no_drain() ? 0 : drain();
        }
        if (no_drain()) {
            // The same dispatch, written straight into the caller's output: with no Torch
            // temporary and no copy there is nothing to keep alive past this call, so the
            // full prefill layer stays queued behind the kernels the host already launched.
            const auto output_type = index_weights ? at::kBFloat16 : at::kFloat;
            auto direct = at::from_blob(b.output_f32.data, {8192, static_cast<int64_t>(columns)},
                                        opts.dtype(output_type));
            submitted = true;
            if (index_weights) at::linear_out(direct, input, weight);
            else at::mm_out(direct, input, weight.transpose(0, 1), at::kFloat);
            // A blob cannot be resized: another extent would have thrown above.
            if (direct.const_data_ptr() == b.output_f32.data && direct.is_contiguous() &&
                direct.numel() == 8192ll * columns) return 0;
            const auto drained = drain();
            return drained == 0 ? 2 : drained;
        }
        output = std::make_unique<at::Tensor>();
        submitted = true;
        // Same aten::mm.dtype dispatch and weight strides as pinned SGLang.
        *output = index_weights ? at::linear(input, weight)
                                : at::mm(input, weight.transpose(0, 1), at::kFloat);
        const auto output_type = index_weights ? at::kBFloat16 : at::kFloat;
        if (!output->defined() || !output->is_cuda() || !output->is_contiguous() ||
            output->scalar_type() != output_type || output->numel() != 8192ll * columns ||
            cudaMemcpyAsync(b.output_f32.data, output->const_data_ptr(), b.output_f32.bytes,
                            cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
            const auto drained = drain();
            return drained == 0 ? 2 : drained;
        }
        return drain();
    } catch (...) {
        const auto drained = drain();
        return drained == 0 ? 2 : drained;
    }
}
}  // namespace

extern "C" int ds_pro_joined_8192_mm(
    uint32_t columns, const DsProJoined8192Buffers* buffers, int32_t device, void* stream) {
    return run_full_projection(8192, columns, buffers, device, stream, Role::Joined8192);
}

extern "C" int ds_pro_index_weights_8192(
    uint32_t columns, const DsProJoined8192Buffers* buffers, int32_t device, void* stream) {
    if (columns != 64) return 1;
    return run_full_projection(8192, columns, buffers, device, stream, Role::IndexWeights8192);
}

extern "C" int ds_pro_rows_mm_f32(
    uint32_t rows, uint32_t columns, const DsProJoined8192Buffers* buffers, int32_t device, void* stream) {
    return run_full_projection(rows, columns, buffers, device, stream, Role::Rows);
}
