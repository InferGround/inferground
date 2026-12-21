// BF16 storage follows SGLang rope.cuh at 933853a3.
// Preserve the existing MIMO26F separated-RN arithmetic and frozen F32 tables.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {
__device__ void rotate_pair(const __nv_bfloat16 *input, __nv_bfloat16 *output,
                            float cosine, float sine) {
    const float x = __bfloat162float(input[0]);
    const float y = __bfloat162float(input[1]);
    const float a = __fmul_rn(x, cosine);
    const float b = __fmul_rn(y, sine);
    const float c = __fmul_rn(x, sine);
    const float d = __fmul_rn(y, cosine);
    output[0] = __float2bfloat16_rn(__fsub_rn(a, b));
    output[1] = __float2bfloat16_rn(__fadd_rn(c, d));
}

__global__ void key_rope(const __nv_bfloat16 *packed, const float *cosine,
                         const float *sine, const uint32_t *live,
                         uint32_t positions, __nv_bfloat16 *output) {
    const uint32_t pair = threadIdx.x;
    if (pair >= 32) return;
    const uint32_t position = live[1];
    const auto *input = packed + 2560 + pair * 2;
    auto *out = output + pair * 2;
    if (position >= positions || live[2] != position + 1) {
        // Match the legacy no-rotation path before its mandatory final narrowing.
        out[0] = input[0];
        out[1] = input[1];
        return;
    }
    const uint32_t index = position * 64 + pair * 2;
    rotate_pair(input, out, cosine[index], sine[index]);
}

__global__ void query_rope(__nv_bfloat16 *query, const float *cosine,
                           const float *sine, const uint32_t *live, uint32_t positions) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 64 * 32) return;
    const uint32_t position = live[1];
    if (position >= positions || live[2] != position + 1) return;
    const uint32_t head = i / 32;
    const uint32_t pair = i % 32;
    const uint32_t index = position * 64 + pair * 2;
    auto *value = query + head * 256 + 192 + pair * 2;
    rotate_pair(value, value, cosine[index], sine[index]);
}
}  // namespace

extern "C" cudaError_t mimo26f_r7_bf16_key_rope(
    cudaStream_t stream, const __nv_bfloat16 *packed, const float *cosine,
    const float *sine, const uint32_t *live, uint32_t positions, __nv_bfloat16 *output) {
    if (!stream || !packed || !cosine || !sine || !live || !output || !positions || positions > 128)
        return cudaErrorInvalidValue;
    key_rope<<<1, 32, 0, stream>>>(packed, cosine, sine, live, positions, output);
    return cudaPeekAtLastError();
}

extern "C" cudaError_t mimo26f_r7_bf16_query_rope(
    cudaStream_t stream, __nv_bfloat16 *query, const float *cosine,
    const float *sine, const uint32_t *live, uint32_t positions) {
    if (!stream || !query || !cosine || !sine || !live || !positions || positions > 128)
        return cudaErrorInvalidValue;
    query_rope<<<8, 256, 0, stream>>>(query, cosine, sine, live, positions);
    return cudaPeekAtLastError();
}

extern "C" cudaError_t mimo26f_r7_bf16_rope_prepare() {
    cudaFuncAttributes attributes{};
    cudaError_t status = cudaFuncGetAttributes(&attributes,
        reinterpret_cast<const void *>(key_rope));
    if (status != cudaSuccess) return status;
    return cudaFuncGetAttributes(&attributes, reinterpret_cast<const void *>(query_rope));
}
