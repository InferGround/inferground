#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstdint>

namespace {
constexpr uint32_t heads = 64;
constexpr uint32_t source_q = 256;
constexpr uint32_t rope = 64;
constexpr uint32_t latent = 512;
constexpr uint32_t absorbed = latent + rope;
constexpr uint32_t threads = 256;

__global__ void join_query(const __nv_bfloat16 *bmm, const __nv_bfloat16 *query,
                           __nv_bfloat16 *output, uint32_t tokens) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tokens * heads * absorbed) return;
    const uint32_t column = i % absorbed;
    const uint32_t row = i / absorbed;
    const uint32_t token = row / heads;
    const uint32_t head = row % heads;
    if (column < latent) {
        output[i] = bmm[(head * tokens + token) * latent + column];
    } else if (query != nullptr) {
        output[i] = query[row * source_q + source_q - rope + column - latent];
    } else {
        output[i] = __float2bfloat16(0.0f);
    }
}

__global__ void index_sparse_pages(const uint32_t *logical, const uint32_t *table,
                                   uint32_t table_stride, uint32_t page_size, uint32_t blocks,
                                   uint32_t request, uint32_t seq_len, uint32_t valid,
                                   uint32_t width, int32_t *indices, int32_t *length, int32_t *invalid) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0) *length = static_cast<int32_t>(seq_len);
    if (i >= width) return;
    indices[i] = -1;
    if (i >= valid) return;
    const uint32_t pos = logical[i];
    const uint32_t logical_page = pos / page_size;
    if (pos >= seq_len || logical_page >= table_stride) {
        atomicExch(invalid, 1);
        return;
    }
    const uint32_t physical = table[static_cast<uint64_t>(request) * table_stride + logical_page];
    if (physical >= blocks) {
        atomicExch(invalid, 1);
        return;
    }
    indices[i] = static_cast<int32_t>(physical * page_size + pos % page_size);
}
}  // namespace

extern "C" cudaError_t r5_mla_join_query(cudaStream_t stream, const __nv_bfloat16 *bmm,
                                        const __nv_bfloat16 *query, __nv_bfloat16 *output,
                                        uint32_t tokens) {
    if (!stream || !bmm || !output || tokens == 0 || tokens > 128) {
        return cudaErrorInvalidValue;
    }
    const uint32_t count = tokens * heads * absorbed;
    join_query<<<(count + threads - 1) / threads, threads, 0, stream>>>(bmm, query, output, tokens);
    return cudaGetLastError();
}

extern "C" cudaError_t r5_mla_index_sparse_pages(
    cudaStream_t stream, const uint32_t *logical, const uint32_t *table, uint32_t table_stride,
    uint32_t page_size, uint32_t blocks, uint32_t request, uint32_t seq_len, uint32_t valid,
    uint32_t width, int32_t *indices, int32_t *length, int32_t *invalid) {
    if (!stream || !logical || !table || !indices || !length || !invalid || !table_stride ||
        request >= table_stride || (page_size != 32 && page_size != 64 && page_size != 128) || !blocks ||
        blocks > INT32_MAX / page_size || !seq_len || seq_len > INT32_MAX ||
        valid > seq_len || valid > width || !width || width > 2176 || width % 4) {
        return cudaErrorInvalidValue;
    }
    const cudaError_t reset = cudaMemsetAsync(invalid, 0, sizeof(*invalid), stream);
    if (reset != cudaSuccess) return reset;
    index_sparse_pages<<<(width + threads - 1) / threads, threads, 0, stream>>>(
        logical, table, table_stride, page_size, blocks, request, seq_len, valid, width,
        indices, length, invalid);
    return cudaGetLastError();
}
