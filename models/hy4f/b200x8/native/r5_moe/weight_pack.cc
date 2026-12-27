#include <ATen/ATen.h>
#include <ATen/ops/amax.h>
#include <ATen/ops/bitwise_and.h>
#include <ATen/ops/bitwise_left_shift.h>
#include <ATen/ops/bitwise_or.h>
#include <ATen/ops/constant_pad_nd.h>
#include <ATen/ops/bitwise_right_shift.h>
#include <ATen/ops/repeat_interleave.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <cstdio>
#include <exception>

namespace {
thread_local char last_error[512];
constexpr int64_t block = 128;
constexpr int64_t word = 4;

int fail(const char *message) {
    std::snprintf(last_error, sizeof(last_error), "%s", message);
    return 1;
}
}  // namespace

extern "C" __attribute__((visibility("default")))
const char *r5_moe_weight_pack_last_error() {
    return last_error;
}

static int pack_weights(int rank, void *raw_stream, int64_t n, int64_t k,
                               void *source, void *source_scales, int scales_are_bf16,
                               void *output, void *packed_scales) {
    if (rank < 0 || rank >= 8 || !raw_stream || !source || !source_scales || !output ||
        !packed_scales || n < 64 || n > 32768 || n % 64 || k < 512 || k > 32768 || k % 512) {
        return fail("Unexpected Hy4f FP8 weight geometry");
    }
    const auto stream = static_cast<cudaStream_t>(raw_stream);
    int device = -1;
    if (cudaStreamGetDevice(stream, &device) != cudaSuccess || device != rank) {
        return fail("Weight preparation requires the rank's CUDA stream");
    }
    try {
        c10::cuda::CUDAStreamGuard guard(c10::cuda::getStreamFromExternal(stream, rank));
        const auto cuda = at::TensorOptions().device(at::Device(at::kCUDA, rank));
        const auto fp8 = cuda.dtype(at::kFloat8_e4m3fn);
        const auto weights = at::from_blob(source, {n, k}, fp8);
        const auto padded_n = (n + block - 1) / block * block;
        const auto scales_raw = at::from_blob(
            source_scales,
            {padded_n / block, k / block},
            cuda.dtype(scales_are_bf16 ? at::kBFloat16 : at::kFloat));
        const auto scales = scales_are_bf16 ? scales_raw.to(at::kFloat) : scales_raw;
        auto repeated = at::repeat_interleave(scales, block, 0);
        repeated = at::repeat_interleave(repeated, block, 1);
        auto values = (weights.to(at::kFloat) * repeated.slice(0, 0, n)).to(at::kBFloat16);
        if (padded_n != n) values = at::constant_pad_nd(values, {0, 0, 0, padded_n - n}, 0);
        const auto tiles = values.view({padded_n / block, block, k / block, block});
        const auto amax = at::amax(tiles.abs().to(at::kFloat), {1, 3}, true).clamp_min(1e-4);
        const auto bits = (amax / 448.0).view(at::kInt);
        auto exponent = at::bitwise_and(at::bitwise_right_shift(bits, 23), 0xff);
        exponent = (exponent + at::bitwise_and(bits, 0x7fffff).ne(0).to(at::kInt)).clamp(1, 254);
        const auto ue8m0 = at::bitwise_left_shift(exponent, 23).view(at::kFloat);
        const auto quantized = (tiles * ue8m0.reciprocal()).to(at::kFloat8_e4m3fn).view({padded_n, k}).slice(0, 0, n);
        auto out = at::from_blob(output, {n, k}, fp8);
        out.copy_(quantized);

        const auto columns = k / block;
        auto per_row = at::repeat_interleave(exponent.view({padded_n / block, columns}), block, 0).slice(0, 0, n);
        auto packed = per_row.slice(1, 0, columns, word);
        for (int64_t i = 1; i < word; ++i) {
            packed = at::bitwise_or(packed,
                at::bitwise_left_shift(per_row.slice(1, i, columns, word), 8 * i));
        }
        auto out_scales = at::from_blob(packed_scales, {columns / word, n}, cuda.dtype(at::kInt));
        out_scales.copy_(packed.transpose(0, 1));
        return 0;
    } catch (const std::exception &error) {
        return fail(error.what());
    } catch (...) {
        return fail("Unexpected expert weight preparation error");
    }
}

extern "C" __attribute__((visibility("default")))
int r5_moe_pack_expert_weights(int rank, void *stream, int64_t n, int64_t k,
                               void *source, void *source_scales, void *output, void *packed_scales) {
    if (!((n == 3072 && k == 1536) || (n == 1536 && k == 1536))) {
        return fail("Unexpected Hy4f LatentMoE expert weight geometry");
    }
    return pack_weights(rank, stream, n, k, source, source_scales, 0, output, packed_scales);
}

extern "C" __attribute__((visibility("default")))
int r5_moe_pack_expert_weights_bf16_scales(int rank, void *stream, int64_t n, int64_t k,
                                           void *source, void *source_scales, void *output, void *packed_scales) {
    if (!((n == 3072 && k == 1536) || (n == 1536 && k == 1536))) {
        return fail("Unexpected Hy4f LatentMoE expert weight geometry");
    }
    return pack_weights(rank, stream, n, k, source, source_scales, 1, output, packed_scales);
}

extern "C" __attribute__((visibility("default")))
int r5_moe_pack_projection_weights(int rank, void *stream, int64_t n, int64_t k,
                                   void *source, void *source_scales, void *output, void *packed_scales) {
    return pack_weights(rank, stream, n, k, source, source_scales, 0, output, packed_scales);
}

extern "C" __attribute__((visibility("default")))
int r5_moe_pack_projection_weights_bf16_scales(int rank, void *stream, int64_t n, int64_t k,
                                               void *source, void *source_scales, void *output, void *packed_scales) {
    return pack_weights(rank, stream, n, k, source, source_scales, 1, output, packed_scales);
}
