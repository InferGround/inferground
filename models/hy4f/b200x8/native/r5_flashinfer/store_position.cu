#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstdint>

namespace {
constexpr uint32_t latent = 512;
constexpr uint32_t rope = 64;
constexpr uint32_t row_width = latent + rope;

__global__ void store_hnd_rows(const __nv_bfloat16 *pass, const __nv_bfloat16 *rot,
    const uint32_t *table, uint32_t stride, uint32_t block_tokens, uint32_t blocks,
    uint32_t request, uint32_t first, __nv_bfloat16 *cache, int32_t *invalid) {
    const uint32_t row_index = blockIdx.x;
    const uint32_t position = first + row_index;
    const uint32_t logical = position / block_tokens;
    const uint32_t physical = table[static_cast<uint64_t>(request) * stride + logical];
    if (physical >= blocks) {
        if (threadIdx.x == 0) atomicExch(invalid, 1);
        return;
    }
    const uint64_t slot = static_cast<uint64_t>(physical) * block_tokens + position % block_tokens;
    auto *row = cache + slot * row_width;
    const auto *latent_row = pass + row_index * latent;
    const auto *rope_row = rot + row_index * rope;
    for (uint32_t col = threadIdx.x; col < latent; col += blockDim.x) row[col] = latent_row[col];
    if (threadIdx.x < rope) row[latent + threadIdx.x] = rope_row[threadIdx.x];
}

cudaError_t store(cudaStream_t stream, const __nv_bfloat16 *pass, const __nv_bfloat16 *rot,
    const uint32_t *table, uint32_t stride, uint32_t block_tokens, uint32_t blocks,
    uint32_t request, uint32_t first, uint32_t rows, __nv_bfloat16 *cache, int32_t *invalid) {
    if (!stream || !pass || !rot || !table || !cache || !invalid || !stride ||
        request >= stride || (block_tokens != 32 && block_tokens != 64 && block_tokens != 128) ||
        !blocks || blocks > INT32_MAX / block_tokens || !rows || rows > 128 ||
        first > UINT32_MAX - (rows - 1) || (first + rows - 1) / block_tokens >= stride) {
        return cudaErrorInvalidValue;
    }
    const auto reset = cudaMemsetAsync(invalid, 0, sizeof(*invalid), stream);
    if (reset != cudaSuccess) return reset;
    store_hnd_rows<<<rows, 256, 0, stream>>>(pass, rot, table, stride, block_tokens,
                                            blocks, request, first, cache, invalid);
    return cudaGetLastError();
}
}  // namespace

// The owning rank supplies its request table, whose block order stays unchanged.
extern "C" cudaError_t r5_mla_store_hnd_position(
    cudaStream_t stream, const __nv_bfloat16 *pass, const __nv_bfloat16 *rot,
    const uint32_t *table, uint32_t stride, uint32_t block_tokens, uint32_t blocks,
    uint32_t request, uint32_t position, __nv_bfloat16 *cache, int32_t *invalid) {
    return store(stream, pass, rot, table, stride, block_tokens, blocks, request, position, 1, cache, invalid);
}

// The admitted table maps distinct logical blocks to distinct physical blocks.
extern "C" cudaError_t r5_mla_store_hnd_prefix(
    cudaStream_t stream, const __nv_bfloat16 *pass, const __nv_bfloat16 *rot,
    const uint32_t *table, uint32_t stride, uint32_t block_tokens, uint32_t blocks,
    uint32_t request, uint32_t rows, __nv_bfloat16 *cache, int32_t *invalid) {
    return store(stream, pass, rot, table, stride, block_tokens, blocks, request, 0, rows, cache, invalid);
}

extern "C" cudaError_t r5_mla_sm_count(int device, int *out) {
    if (device < 0 || !out) return cudaErrorInvalidValue;
    return cudaDeviceGetAttribute(out, cudaDevAttrMultiProcessorCount, device);
}
