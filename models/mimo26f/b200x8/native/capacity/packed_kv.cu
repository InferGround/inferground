// SPDX-License-Identifier: Apache-2.0
// Packed location scatter adapted from SGLang's set_mla_kv_buffer_kernel.
// Copyright 2023-2026 SGLang Team. See the capacity KV contract for source hashes.
#include <cuda_runtime_api.h>
#include <cstdint>
#include <cstddef>
#include <climits>

namespace {
constexpr uint32_t latent_width = 512;
constexpr uint32_t rope_width = 64;
constexpr uint32_t row_width = latent_width + rope_width;
constexpr uint32_t max_rows = 1024;

struct Extent { uintptr_t begin, end; };
bool extent(const void *pointer, size_t count, size_t element, size_t alignment, Extent *out) {
    const auto address = reinterpret_cast<uintptr_t>(pointer);
    if (!address || address % alignment || count > SIZE_MAX / element) return false;
    const size_t bytes = count * element;
    if (address > UINTPTR_MAX - bytes) return false;
    *out = {address, address + bytes};
    return true;
}
bool overlaps(Extent a, Extent b) { return a.begin < b.end && b.begin < a.end; }

__global__ void validate_locations(const int64_t *locations, uint32_t rows,
                                   uint32_t capacity, uint32_t *status) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    const int64_t location = locations[i];
    if (location < 0 || static_cast<uint64_t>(location) >= capacity) atomicOr(status, 1u);
    for (uint32_t j = 0; j < i; ++j) {
        if (locations[j] == location) { atomicOr(status, 2u); break; }
    }
}

__global__ void scatter_mla(const uint16_t *latent, const uint16_t *rope,
    const int64_t *locations, uint16_t *cache, const uint32_t *status) {
    if (*status) return;
    const uint32_t token = blockIdx.x;
    const uint64_t base = static_cast<uint64_t>(locations[token]) * row_width;
    // Exact bit copies; the input RoPE calculation and BF16 rounding are upstream.
    for (uint32_t col = threadIdx.x; col < row_width; col += blockDim.x) {
        cache[base + col] = col < latent_width
            ? latent[static_cast<uint64_t>(token) * latent_width + col]
            : rope[static_cast<uint64_t>(token) * rope_width + col - latent_width];
    }
}
}  // namespace

extern "C" int mimo26f_capacity_kv_preload() {
    cudaFuncAttributes attributes;
    auto status = cudaFuncGetAttributes(&attributes, validate_locations);
    if (status != cudaSuccess) return static_cast<int>(status);
    return static_cast<int>(cudaFuncGetAttributes(&attributes, scatter_mla));
}

// Status is sticky: the owner initializes it only after the prior stream fence.
// All buffers and this module must survive the final consumer's completion.
extern "C" int mimo26f_capacity_kv_store(void *stream,
    const uint16_t *latent, size_t latent_elements,
    const uint16_t *rope, size_t rope_elements,
    const int64_t *locations, size_t location_elements,
    uint32_t rows, uint16_t *cache, uint32_t cache_tokens, size_t cache_elements,
    uint32_t *status) {
    if (!stream || rows > max_rows) return -1001;
    if (!rows) return 0;
    if (!cache_tokens || cache_tokens > INT32_MAX
        || latent_elements < static_cast<size_t>(rows) * latent_width
        || rope_elements < static_cast<size_t>(rows) * rope_width
        || location_elements < rows
        || cache_elements < static_cast<size_t>(cache_tokens) * row_width) return -1002;
    Extent extents[5];
    if (!extent(latent, latent_elements, 2, 16, &extents[0])
        || !extent(rope, rope_elements, 2, 16, &extents[1])
        || !extent(locations, location_elements, 8, 8, &extents[2])
        || !extent(cache, cache_elements, 2, 16, &extents[3])
        || !extent(status, 1, 4, 4, &extents[4])) return -1003;
    for (uint32_t i = 0; i < 5; ++i) {
        for (uint32_t j = 0; j < i; ++j) {
            if (overlaps(extents[i], extents[j])) return -1004;
        }
    }
    const auto caller_stream = static_cast<cudaStream_t>(stream);
    validate_locations<<<(rows + 255) / 256, 256, 0, caller_stream>>>(
        locations, rows, cache_tokens, status);
    const auto validation = cudaGetLastError();
    if (validation != cudaSuccess) return static_cast<int>(validation);
    scatter_mla<<<rows, 256, 0, caller_stream>>>(latent, rope, locations, cache, status);
    return static_cast<int>(cudaGetLastError());
}
