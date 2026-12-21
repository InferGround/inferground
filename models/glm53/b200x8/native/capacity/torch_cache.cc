// SPDX-License-Identifier: Apache-2.0
// The libtorch caching allocator's cache after weight loading (torch_cache.h).
#include "torch_cache.h"

#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime_api.h>

#include <vector>

namespace {
namespace allocator = c10::cuda::CUDACachingAllocator;
constexpr int refused = -1001, threw = -1007;
constexpr auto block = static_cast<int64_t>(c10::CachingAllocator::kSmallSize);
constexpr auto aggregate = static_cast<size_t>(c10::CachingAllocator::StatType::AGGREGATE);

int64_t held(int device) {
    return allocator::getDeviceStats(static_cast<c10::DeviceIndex>(device)).reserved_bytes[aggregate].current;
}
}  // namespace

extern "C" __attribute__((visibility("default")))
int glm53_torch_cache_return(int device, void *stream, int64_t large_bytes, int64_t small_bytes, int64_t *reserved) {
    if (device < 0 || device >= 8 || !stream || large_bytes <= block || small_bytes <= 0 || small_bytes % block ||
        small_bytes / block > 64 || !reserved) {
        return refused;
    }
    const auto rank_stream = static_cast<cudaStream_t>(stream);
    int stream_device = -1;
    if (cudaStreamGetDevice(rank_stream, &stream_device) != cudaSuccess || stream_device != device) return refused;
    // Every block taken so far, freed again on any failure, so nothing stays allocated outside the cache.
    std::vector<void *> taken;
    try {
        const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
        reserved[0] = held(device);
        allocator::emptyCache();
        reserved[1] = held(device);
        taken.push_back(allocator::raw_alloc_with_stream(static_cast<size_t>(large_bytes), rank_stream));
        for (int64_t i = 0; i < small_bytes / block; ++i) {
            taken.push_back(allocator::raw_alloc_with_stream(static_cast<size_t>(block), rank_stream));
        }
        // Allocated on the stream and freed with no other use recorded, each block goes back to that stream's pool
        // at once: cached, not released (only emptyCache releases).
        while (!taken.empty()) {
            void *pointer = taken.back();
            taken.pop_back();
            allocator::raw_delete(pointer);
        }
        reserved[2] = held(device);
        allocator::resetPeakStats(static_cast<c10::DeviceIndex>(device));
        return 0;
    } catch (...) {
        for (void *pointer : taken) {
            try {
                allocator::raw_delete(pointer);
            } catch (...) {
            }
        }
        return threw;
    }
}

extern "C" __attribute__((visibility("default")))
int glm53_torch_cache_stats(int device, int64_t *values) {
    if (device < 0 || device >= 8 || !values) return refused;
    try {
        const auto stats = allocator::getDeviceStats(static_cast<c10::DeviceIndex>(device));
        values[0] = stats.reserved_bytes[aggregate].current;
        values[1] = stats.reserved_bytes[aggregate].peak;
        values[2] = stats.allocated_bytes[aggregate].current;
        values[3] = stats.allocated_bytes[aggregate].peak;
        return 0;
    } catch (...) {
        return threw;
    }
}
