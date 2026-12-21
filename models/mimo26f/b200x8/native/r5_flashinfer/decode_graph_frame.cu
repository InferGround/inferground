#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <type_traits>
#include "../r7_status_reset.cu"

namespace {
constexpr unsigned hidden = 512;
constexpr unsigned rope = 64;
constexpr unsigned row = hidden + rope;
constexpr unsigned width = 2048;
constexpr unsigned threads = 256;

struct Position {
    uint32_t request;
    uint32_t position;
    uint32_t length;
    uint32_t reserved;
};

__device__ uint32_t physical_slot(const uint32_t *table, uint32_t stride,
                                  uint32_t request, uint32_t block_tokens,
                                  uint32_t pos, uint32_t blocks) {
    const uint32_t physical = table[static_cast<uint64_t>(request) * stride + pos / block_tokens];
    return physical < blocks ? physical * block_tokens + pos % block_tokens : UINT32_MAX;
}

__global__ void write_decode_frame(const Position *live, const uint32_t *table, const uint32_t *logical,
    uint32_t stride, uint32_t block_tokens, uint32_t blocks, uint32_t capacity,
    const __nv_bfloat16 *latent, const __nv_bfloat16 *rot,
    __nv_bfloat16 *cache, int32_t *indices, int32_t *length, int32_t *invalid) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const Position p = *live;
    const bool admitted = p.request < stride && p.position < capacity && p.length == p.position + 1;
    indices[i] = -1;
    if (!admitted) {
        if (i == 0) {
            atomicExch(invalid, 1);
            *length = 0;
        }
        return;
    }
    if (i == 0) *length = static_cast<int32_t>(p.length);
    if (i < p.length) {
        const uint32_t slot = logical[i] < p.length
            ? physical_slot(table, stride, p.request, block_tokens, logical[i], blocks) : UINT32_MAX;
        if (slot == UINT32_MAX) atomicExch(invalid, 1);
        else indices[i] = static_cast<int32_t>(slot);
    }
    if (i < row) {
        const uint32_t slot = physical_slot(table, stride, p.request, block_tokens, p.position, blocks);
        if (slot == UINT32_MAX) atomicExch(invalid, 1);
        else cache[static_cast<uint64_t>(slot) * row + i] = i < hidden ? latent[i] : rot[i - hidden];
    }
}
}  // namespace

// Live position and length are loaded on the capture's bound compute stream.
static cudaError_t r7_decode_graph_frame_impl(bool sm_status_reset,
    cudaStream_t stream, const void *live, const uint32_t *table, const uint32_t *logical,
    uint32_t stride, uint32_t block_tokens, uint32_t blocks, uint32_t capacity,
    const __nv_bfloat16 *latent, const __nv_bfloat16 *rot, __nv_bfloat16 *cache,
    int32_t *indices, int32_t *length, int32_t *invalid) {
    if (!stream || !live || !table || !logical || !latent || !rot || !cache || !indices || !length || !invalid
        || !stride || !blocks || (block_tokens != 32 && block_tokens != 64 && block_tokens != 128)
        || blocks > INT32_MAX / block_tokens || !capacity || capacity > 128
        || (capacity - 1) / block_tokens >= stride) {
        return cudaErrorInvalidValue;
    }
    cudaError_t reset;
    if (sm_status_reset) {
        mimo26f_r7_zero_u32<<<1, 32, 0, stream>>>(reinterpret_cast<uint32_t *>(invalid));
        reset = cudaGetLastError();
    } else {
        reset = cudaMemsetAsync(invalid, 0, sizeof(*invalid), stream);
    }
    if (reset != cudaSuccess) return reset;
    write_decode_frame<<<width / threads, threads, 0, stream>>>(
        static_cast<const Position *>(live), table, logical, stride, block_tokens, blocks, capacity,
        latent, rot, cache, indices, length, invalid);
    return cudaGetLastError();
}

extern "C" cudaError_t r5_mla_decode_graph_frame(
    cudaStream_t stream, const void *live, const uint32_t *table, const uint32_t *logical,
    uint32_t stride, uint32_t block_tokens, uint32_t blocks, uint32_t capacity,
    const __nv_bfloat16 *latent, const __nv_bfloat16 *rot, __nv_bfloat16 *cache,
    int32_t *indices, int32_t *length, int32_t *invalid) {
    return r7_decode_graph_frame_impl(false, stream, live, table, logical, stride, block_tokens, blocks, capacity, latent, rot, cache, indices, length, invalid);
}

extern "C" cudaError_t r7_mla_decode_graph_frame(
    cudaStream_t stream, const void *live, const uint32_t *table, const uint32_t *logical,
    uint32_t stride, uint32_t block_tokens, uint32_t blocks, uint32_t capacity,
    const __nv_bfloat16 *latent, const __nv_bfloat16 *rot, __nv_bfloat16 *cache,
    int32_t *indices, int32_t *length, int32_t *invalid) {
    return r7_decode_graph_frame_impl(true, stream, live, table, logical, stride, block_tokens, blocks, capacity, latent, rot, cache, indices, length, invalid);
}

extern "C" cudaError_t r7_mla_prepare_status_reset() {
    cudaFuncAttributes attributes{};
    return cudaFuncGetAttributes(
        &attributes, reinterpret_cast<const void *>(mimo26f_r7_zero_u32));
}

static_assert(std::is_same<decltype(&r5_mla_decode_graph_frame),
    decltype(&r7_mla_decode_graph_frame)>::value, "MLA status reset must preserve the frame ABI");
