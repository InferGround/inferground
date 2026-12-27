#include <ATen/ATen.h>
#include <ATen/ops/bmm.h>
#include <ATen/ops/repeat_interleave.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <cstdio>
#include <exception>
#include <stdexcept>

namespace {
constexpr int64_t heads = 64;
constexpr int64_t qk_nope = 192;
constexpr int64_t value_dim = 256;
constexpr int64_t latent = 512;
constexpr int64_t row_block = 128;
constexpr int64_t stored_rows = heads * (qk_nope + value_dim);
thread_local char last_error[512];
thread_local cudaStream_t compute_stream = nullptr;
thread_local int compute_rank = -1;

int fail(const char *message) {
    std::snprintf(last_error, sizeof(last_error), "%s", message);
    return 1;
}

cudaStream_t checked_stream(int rank, void *raw) {
    int device = -1;
    auto stream = static_cast<cudaStream_t>(raw);
    if (rank < 0 || rank >= 8 || !stream ||
        cudaStreamGetDevice(stream, &device) != cudaSuccess || device != rank) {
        throw std::invalid_argument("Expected a non-default CUDA stream owned by the rank");
    }
    return stream;
}

at::TensorOptions options(int rank, at::ScalarType dtype) {
    return at::TensorOptions().device(at::Device(at::kCUDA, rank)).dtype(dtype);
}
}  // namespace

extern "C" __attribute__((visibility("default")))
const char *r5_mla_absorb_last_error() {
    return last_error;
}

extern "C" __attribute__((visibility("default")))
int r5_mla_prepare_absorb_weights(int rank, void *raw_stream, void *fp8, void *scales,
                                 void *key_bf16, void *value_bf16) {
    if (!fp8 || !scales || !key_bf16 || !value_bf16) return fail("Missing weight buffer");
    try {
        c10::cuda::CUDAStreamGuard guard(c10::cuda::getStreamFromExternal(
            checked_stream(rank, raw_stream), rank));
        auto weight = at::from_blob(fp8, {stored_rows, latent}, options(rank, at::kFloat8_e4m3fn));
        auto scale = at::from_blob(scales, {stored_rows / row_block, latent / row_block},
                                   options(rank, at::kFloat));
        auto repeated = at::repeat_interleave(scale, row_block, -2);
        repeated = at::repeat_interleave(repeated, row_block, -1);
        auto bf16 = (weight.to(at::kFloat) * repeated).to(at::kBFloat16)
                         .view({heads, qk_nope + value_dim, latent});
        auto key = at::from_blob(key_bf16, {heads, latent, qk_nope}, options(rank, at::kBFloat16));
        auto value = at::from_blob(value_bf16, {heads, value_dim, latent}, options(rank, at::kBFloat16));
        key.copy_(bf16.narrow(1, 0, qk_nope).transpose(1, 2));
        value.copy_(bf16.narrow(1, qk_nope, value_dim));
        return 0;
    } catch (const std::exception &error) {
        return fail(error.what());
    } catch (...) {
        return fail("Unexpected absorbed weight preparation error");
    }
}

// Hy4f's kv_b_proj is BF16 in the checkpoint, with no block scale:
// the banks are the same two layout copies as the FP8 preparation's last step, without the
// dequantization. key [heads, latent, qk_nope] and value [heads, value, latent] hold exactly the
// bytes of SGLang's w_kc and w_vc for a BF16 kv_b (DeepseekV2WeightLoaderMixin.post_load_weights:
// w_kc.transpose(1, 2).contiguous(), w_vc.contiguous()).
extern "C" __attribute__((visibility("default")))
int hy4f_mla_prepare_absorb_bf16_heads(int rank, void *raw_stream, int64_t num_heads,
                                       void *weight_bf16, void *key_bf16, void *value_bf16) {
    if (!weight_bf16 || !key_bf16 || !value_bf16) return fail("Missing weight buffer");
    if (num_heads != 32 && num_heads != 64) return fail("Unsupported head count (must be 32 or 64)");
    try {
        c10::cuda::CUDAStreamGuard guard(c10::cuda::getStreamFromExternal(
            checked_stream(rank, raw_stream), rank));
        auto bf16 = at::from_blob(weight_bf16, {num_heads, qk_nope + value_dim, latent},
                                  options(rank, at::kBFloat16));
        auto key = at::from_blob(key_bf16, {num_heads, latent, qk_nope}, options(rank, at::kBFloat16));
        auto value = at::from_blob(value_bf16, {num_heads, value_dim, latent}, options(rank, at::kBFloat16));
        key.copy_(bf16.narrow(1, 0, qk_nope).transpose(1, 2));
        value.copy_(bf16.narrow(1, qk_nope, value_dim));
        return 0;
    } catch (const std::exception &error) {
        return fail(error.what());
    } catch (...) {
        return fail("Unexpected BF16 absorbed weight preparation error");
    }
}

extern "C" __attribute__((visibility("default")))
int hy4f_mla_prepare_absorb_bf16(int rank, void *raw_stream, void *weight_bf16, void *key_bf16,
                                void *value_bf16) {
    return hy4f_mla_prepare_absorb_bf16_heads(rank, raw_stream, heads, weight_bf16, key_bf16, value_bf16);
}

extern "C" __attribute__((visibility("default")))
int r5_mla_bind_compute_stream(int rank, void *raw_stream) {
    try {
        compute_stream = checked_stream(rank, raw_stream);
        compute_rank = rank;
        return 0;
    } catch (const std::exception &error) {
        return fail(error.what());
    } catch (...) {
        return fail("Unexpected compute stream admission error");
    }
}

/* Input is a token-major BF16 view. Weights and output use head-major storage. */
extern "C" __attribute__((visibility("default")))
int r5_mla_absorb_bmm(int rank, void *raw_stream, int value_path, int64_t tokens,
                      void *input, int64_t token_stride, int64_t head_stride,
                      void *weights, void *output) {
    if ((value_path != 0 && value_path != 1) || !input || !weights || !output ||
        tokens <= 0 || tokens > 128) return fail("Invalid absorbed BMM input");
    const int64_t inner = value_path ? latent : qk_nope;
    const int64_t outer = value_path ? value_dim : latent;
    if (head_stride < inner || head_stride > 1024 ||
        token_stride < heads * head_stride || token_stride > heads * 1024) {
        return fail("Unexpected token-major BF16 stride");
    }
    if (raw_stream != compute_stream || rank != compute_rank) {
        return fail("Absorbed BMM requires the stream admitted before capture");
    }
    try {
        c10::cuda::CUDAStreamGuard guard(c10::cuda::getStreamFromExternal(compute_stream, rank));
        const auto bf16 = options(rank, at::kBFloat16);
        const auto q = at::from_blob(input, {heads, tokens, inner},
                                     {head_stride, token_stride, 1}, bf16);
        const auto w = at::from_blob(weights, {heads, inner, outer},
                                     {inner * outer, 1, inner}, bf16);
        auto out = at::from_blob(output, {heads, tokens, outer}, bf16);
        at::bmm_out(out, q, w);
        return 0;
    } catch (const std::exception &error) {
        return fail(error.what());
    } catch (...) {
        return fail("Unexpected absorbed BMM error");
    }
}
