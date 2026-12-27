// SPDX-License-Identifier: Apache-2.0
// Stream-scoped wrappers for DeepGEMM deterministic BF16 kernels and libtorch caching allocator.
#include <cstdint>
#include <vector>
#include <cuda_runtime_api.h>

#include "bf16.h"
#include "current_stream.h"

#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>

static int sms_ok(TVMFFISafeCallType get_num_sms, int device) {
    int count = 0;
    if (cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device) != cudaSuccess)
        return -1004;
    int64_t sms = 0;
    const int status = glm53f_bf16_num_sms(get_num_sms, &sms);
    if (status) return status;
    return sms == count ? 0 : -1005;
}

extern "C" int glm53f_bf16_gemm_nt_on_stream(TVMFFISafeCallType gemm,
                                             TVMFFISafeCallType get_num_sms, void *stream,
                                             int device, const void *a, const void *b, void *d,
                                             int64_t m, int64_t n, int64_t k) {
    const int status = sms_ok(get_num_sms, device);
    if (status) return status;
    return r5_with_c10_stream(device, static_cast<cudaStream_t>(stream),
                              [&] { return glm53f_bf16_gemm_nt(gemm, device, a, b, d, m, n, k); });
}

extern "C" int glm53f_bf16_gemm_nt_bf16_on_stream(TVMFFISafeCallType gemm,
                                                  TVMFFISafeCallType get_num_sms, void *stream,
                                                  int device, const void *a, const void *b,
                                                  void *d, int64_t m, int64_t n, int64_t k) {
    const int status = sms_ok(get_num_sms, device);
    if (status) return status;
    return r5_with_c10_stream(device, static_cast<cudaStream_t>(stream), [&] {
        return glm53f_bf16_gemm_nt_bf16(gemm, device, a, b, d, m, n, k);
    });
}

extern "C" int glm53f_bf16_absorb_einsum_on_stream(TVMFFISafeCallType einsum,
                                                   TVMFFISafeCallType get_num_sms, void *stream,
                                                   int device, int value_path, const void *input,
                                                   const void *bank, void *output, int64_t rows) {
    const int status = sms_ok(get_num_sms, device);
    if (status) return status;
    return r5_with_c10_stream(device, static_cast<cudaStream_t>(stream), [&] {
        return glm53f_bf16_absorb_einsum(einsum, device, value_path, input, bank, output, rows);
    });
}

extern "C" int glm53f_bf16_empty_cache(int device, int64_t *reserved_before,
                                       int64_t *reserved_after) {
    if (device < 0 || device >= 8 || !reserved_before || !reserved_after) return -1001;
    try {
        const auto aggregate = static_cast<size_t>(c10::CachingAllocator::StatType::AGGREGATE);
        *reserved_before =
            c10::cuda::CUDACachingAllocator::getDeviceStats(device).reserved_bytes[aggregate].current;
        c10::cuda::CUDACachingAllocator::emptyCache();
        *reserved_after =
            c10::cuda::CUDACachingAllocator::getDeviceStats(device).reserved_bytes[aggregate].current;
        return 0;
    } catch (...) {
        return -1007;
    }
}

extern "C" int glm53f_bf16_reserve_cache(int device, void *stream, int64_t large_bytes,
                                         int64_t small_bytes, int64_t *reserved_before,
                                         int64_t *reserved_after) {
    const auto block = static_cast<int64_t>(c10::CachingAllocator::kSmallSize);
    if (device < 0 || device >= 8 || !stream || large_bytes <= block || small_bytes <= 0 ||
        small_bytes % block != 0 || small_bytes / block > 64 || !reserved_before ||
        !reserved_after) {
        return -1001;
    }
    const auto s = static_cast<cudaStream_t>(stream);
    int stream_device = -1;
    if (cudaStreamGetDevice(s, &stream_device) != cudaSuccess || stream_device != device)
        return -1001;
    std::vector<void *> taken;
    try {
        const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
        const auto aggregate = static_cast<size_t>(c10::CachingAllocator::StatType::AGGREGATE);
        *reserved_before =
            c10::cuda::CUDACachingAllocator::getDeviceStats(device).reserved_bytes[aggregate].current;
        taken.push_back(c10::cuda::CUDACachingAllocator::raw_alloc_with_stream(
            static_cast<size_t>(large_bytes), s));
        for (int64_t i = 0; i < small_bytes / block; ++i) {
            taken.push_back(c10::cuda::CUDACachingAllocator::raw_alloc_with_stream(
                static_cast<size_t>(block), s));
        }
        while (!taken.empty()) {
            void *ptr = taken.back();
            taken.pop_back();
            c10::cuda::CUDACachingAllocator::raw_delete(ptr);
        }
        *reserved_after =
            c10::cuda::CUDACachingAllocator::getDeviceStats(device).reserved_bytes[aggregate].current;
        return 0;
    } catch (...) {
        for (void *ptr : taken) {
            try {
                c10::cuda::CUDACachingAllocator::raw_delete(ptr);
            } catch (...) {
            }
        }
        return -1007;
    }
}

extern "C" int glm53f_bf16_cache_stats(int device, int64_t *reserved_current,
                                       int64_t *reserved_peak, int64_t *allocated_current,
                                       int64_t *allocated_peak) {
    if (device < 0 || device >= 8 || !reserved_current || !reserved_peak || !allocated_current ||
        !allocated_peak) {
        return -1001;
    }
    try {
        const auto aggregate = static_cast<size_t>(c10::CachingAllocator::StatType::AGGREGATE);
        const auto stats = c10::cuda::CUDACachingAllocator::getDeviceStats(
            static_cast<c10::DeviceIndex>(device));
        *reserved_current = stats.reserved_bytes[aggregate].current;
        *reserved_peak = stats.reserved_bytes[aggregate].peak;
        *allocated_current = stats.allocated_bytes[aggregate].current;
        *allocated_peak = stats.allocated_bytes[aggregate].peak;
        return 0;
    } catch (...) {
        return -1007;
    }
}

extern "C" int glm53f_bf16_reset_cache_peaks(int device) {
    if (device < 0 || device >= 8) return -1001;
    try {
        c10::cuda::CUDACachingAllocator::resetPeakStats(static_cast<c10::DeviceIndex>(device));
        return 0;
    } catch (...) {
        return -1007;
    }
}
