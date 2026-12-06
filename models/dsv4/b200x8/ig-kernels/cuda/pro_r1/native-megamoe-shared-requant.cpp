/* Cold W4A8 shared FP8 requantization for the selected DeepGEMM dense path. */
#include "native-megamoe-weights.h"
#include "native-megamoe-weights-layout.h"

#include <ATen/ATen.h>
#include <ATen/ops/from_blob.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>

#include <cstdio>
#include <limits>
#include <stdexcept>

namespace {
thread_local char error[512];

void check(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}

void check_cuda(cudaError_t code) {
    check(code == cudaSuccess, cudaGetErrorString(code));
}

void resident(ig_mm_weight_buffer buffer, uint64_t bytes, int32_t device) {
    const auto address = reinterpret_cast<uintptr_t>(buffer.data);
    check(address && address % 16 == 0 && buffer.bytes == bytes &&
          bytes <= std::numeric_limits<uintptr_t>::max() - address,
          "Invalid shared FP8 requantization storage");
    cudaPointerAttributes attr{};
    check_cuda(cudaPointerGetAttributes(&attr, buffer.data));
    check(attr.type == cudaMemoryTypeDevice && attr.device == device,
          "Shared FP8 requantization requires local CUDA storage");
}

at::Tensor scale_codes(const at::Tensor& native, int64_t rows, int64_t cols) {
    const auto packed = native.slice(0, 0, rows, 128);
    return at::stack({packed.bitwise_and(255), packed.bitwise_right_shift(8).bitwise_and(255),
                     packed.bitwise_right_shift(16).bitwise_and(255),
                     packed.bitwise_right_shift(24).bitwise_and(255)}, 2)
        .reshape({rows / 128, cols / 128});
}

void requantize(at::Tensor& weight, at::Tensor& native_scale, int64_t rows, int64_t cols) {
    const auto codes = scale_codes(native_scale, rows, cols);
    check(!codes.eq(255).any().item<bool>(), "Shared FP8 scale contains NaN E8M0");
    // Code 0 is 2^-127 in the official float8_e8m0fnu decoder.
    const auto scale_bits = at::where(codes.eq(0), 0x00400000, codes.bitwise_left_shift(23));
    const auto scales = scale_bits.view(at::kFloat);
    const auto fp32 = weight.to(at::kFloat);
    check(at::isfinite(fp32).all().item<bool>(), "Shared weight contains a nonfinite E4M3 code");
    const auto dequant = (fp32 * scales.repeat_interleave(128, 0)
                          .repeat_interleave(128, 1)).to(at::kBFloat16);
    const auto blocks = dequant.view({rows / 128, 128, cols / 128, 128});
    const auto amax = blocks.abs().to(at::kFloat).amax({1, 3}, true).clamp_min(1e-4);
    const auto ratio_bits = (amax / 448.0).view(at::kInt);
    const auto rounded = (ratio_bits.bitwise_right_shift(23).bitwise_and(255)
                          + ratio_bits.bitwise_and(0x7fffff).ne(0).to(at::kInt)).clamp(1, 254);
    const auto new_scale = rounded.bitwise_left_shift(23).view(at::kFloat);
    const auto new_weight = (blocks * new_scale.reciprocal()).to(at::kFloat8_e4m3fn)
        .view({rows, cols});
    const auto words = rounded.reshape({rows / 128, cols / 512, 4});
    const auto packed = words.select(2, 0)
        .bitwise_or(words.select(2, 1).bitwise_left_shift(8))
        .bitwise_or(words.select(2, 2).bitwise_left_shift(16))
        .bitwise_or(words.select(2, 3).bitwise_left_shift(24));
    weight.copy_(new_weight);
    native_scale.copy_(packed.repeat_interleave(128, 0));
}
}  // namespace

extern "C" const char* ds_mm_shared_requant_last_error(void) { return error; }

extern "C" int ds_mm_requant_shared_fp8(int32_t device, int32_t rows, int32_t cols,
                                         ig_mm_weight_buffer weight, ig_mm_weight_buffer scales,
                                         void* cuda_stream) {
    using ig_mm_weight::hidden;
    using ig_mm_weight::intermediate;
    const auto stream = static_cast<cudaStream_t>(cuda_stream);
    bool started = false;
    try {
        check(stream && device >= 0 && ((rows == intermediate && cols == hidden) ||
                                        (rows == hidden && cols == intermediate)),
              "Unsupported shared FP8 requantization geometry");
        int current = -1;
        check_cuda(cudaGetDevice(&current));
        check(current == device, "Select the shared FP8 weight owner before requantization");
        const c10::cuda::CUDAStreamGuard guard(c10::cuda::getStreamFromExternal(
            stream, static_cast<c10::DeviceIndex>(device)));
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusInvalidated;
        check_cuda(cudaStreamIsCapturing(stream, &capture));
        check(capture == cudaStreamCaptureStatusNone, "Shared FP8 requantization is startup-only");
        resident(weight, static_cast<uint64_t>(rows) * cols, device);
        resident(scales, static_cast<uint64_t>(rows) * (cols / 128), device);
        const auto wp = reinterpret_cast<uintptr_t>(weight.data);
        const auto sp = reinterpret_cast<uintptr_t>(scales.data);
        check(wp + weight.bytes <= sp || sp + scales.bytes <= wp,
              "Shared FP8 weights and scales must have distinct backing");
        const auto options = at::TensorOptions().device(at::kCUDA, device);
        auto w = at::from_blob(weight.data, {rows, cols}, options.dtype(at::kFloat8_e4m3fn));
        auto sf = at::from_blob(scales.data, {rows, cols / 512}, {1, rows}, options.dtype(at::kInt));
        started = true;
        requantize(w, sf, rows, cols);
        check_cuda(cudaStreamSynchronize(stream));
        return 0;
    } catch (const std::exception& exception) {
        if (started) cudaStreamSynchronize(stream);
        std::snprintf(error, sizeof(error), "%s", exception.what());
    } catch (...) {
        if (started) cudaStreamSynchronize(stream);
        std::snprintf(error, sizeof(error), "Unexpected shared FP8 requantization failure");
    }
    return 1;
}
