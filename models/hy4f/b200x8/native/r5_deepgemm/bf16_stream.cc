// SPDX-License-Identifier: Apache-2.0
// DeepGEMM launches on the device's current C10 stream (its kernel launcher reads
// at::cuda::getCurrentCUDAStream()), so the engine's rank stream is made current around every call,
// as for the FP8 dense GEMM (dense_stream.cc). The SM count is checked first (bf16.h).
#include <cstdint>
#include <vector>
#include <cuda_runtime_api.h>

#include "bf16.h"
#include "current_stream.h"

#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>

// DeepGEMM's current SM count and the device's.
static int sm_counts(TVMFFISafeCallType get_num_sms, int device, int64_t *sms, int64_t *device_sms) {
    int count = 0;
    if (cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device) != cudaSuccess) return -1004;
    *device_sms = count;
    return hy4f_bf16_num_sms(get_num_sms, sms);
}

// The SM-count rule of the FP32-out GEMM and the einsum: DeepGEMM's current count must be the device's.
static int sms_ok(TVMFFISafeCallType get_num_sms, int device) {
    int64_t sms = 0, device_sms = 0;
    const int status = sm_counts(get_num_sms, device, &sms, &device_sms);
    if (status) return status;
    return sms == device_sms ? 0 : -1005;
}

// The SM-count rule of the BF16-out GEMM (hy4f_bf16_out_sms_rule): the device's count, or for a shared
// expert's two shapes also HY4F_BF16_SHARED_OVERLAP_SMS.
static int bf16_out_sms_ok(TVMFFISafeCallType get_num_sms, int device, int64_t n, int64_t k) {
    int64_t sms = 0, device_sms = 0;
    const int status = sm_counts(get_num_sms, device, &sms, &device_sms);
    if (status) return status;
    return hy4f_bf16_out_sms_rule(sms, device_sms, n, k);
}

extern "C" int hy4f_bf16_gemm_nt_on_stream(TVMFFISafeCallType gemm, TVMFFISafeCallType get_num_sms, void *stream,
                                          int device, const void *a, const void *b, void *d, int64_t m, int64_t n,
                                          int64_t k) {
    const int status = sms_ok(get_num_sms, device);
    if (status) return status;
    return r5_with_c10_stream(device, static_cast<cudaStream_t>(stream),
                              [&] { return hy4f_bf16_gemm_nt(gemm, device, a, b, d, m, n, k); });
}

extern "C" int hy4f_bf16_gemm_nt_bf16_on_stream(TVMFFISafeCallType gemm, TVMFFISafeCallType get_num_sms,
                                               void *stream, int device, const void *a, const void *b, void *d,
                                               int64_t m, int64_t n, int64_t k) {
    const int status = bf16_out_sms_ok(get_num_sms, device, n, k);
    if (status) return status;
    return r5_with_c10_stream(device, static_cast<cudaStream_t>(stream),
                              [&] { return hy4f_bf16_gemm_nt_bf16(gemm, device, a, b, d, m, n, k); });
}

extern "C" int hy4f_bf16_absorb_einsum_heads_on_stream(TVMFFISafeCallType einsum, TVMFFISafeCallType get_num_sms,
                                                      void *stream, int device, int value_path, int64_t heads,
                                                      const void *input, const void *bank, void *output,
                                                      int64_t rows) {
    const int status = sms_ok(get_num_sms, device);
    if (status) return status;
    return r5_with_c10_stream(device, static_cast<cudaStream_t>(stream), [&] {
        return hy4f_bf16_absorb_einsum_heads(einsum, device, value_path, heads, input, bank, output, rows);
    });
}

extern "C" int hy4f_bf16_absorb_einsum_on_stream(TVMFFISafeCallType einsum, TVMFFISafeCallType get_num_sms,
                                                void *stream, int device, int value_path, const void *input,
                                                const void *bank, void *output, int64_t rows) {
    return hy4f_bf16_absorb_einsum_heads_on_stream(
        einsum, get_num_sms, stream, device, value_path, HY4F_BF16_HEADS, input, bank, output, rows);
}

// The end of weight loading: return the libtorch caching allocator's cached, unused blocks to the
// driver (emptyCache, all of this process's devices), reporting the allocator's reserved bytes on
// `device` before and after. The weight pack's ATen temporaries (native/r5_moe/weight_pack.cc) are
// such blocks once the pack is done; live tensors are untouched.
extern "C" int hy4f_bf16_empty_cache(int device, int64_t *reserved_before, int64_t *reserved_after) {
    if (device < 0 || device >= 8 || !reserved_before || !reserved_after) return -1001;
    try {
        const auto aggregate = static_cast<size_t>(c10::CachingAllocator::StatType::AGGREGATE);
        *reserved_before = c10::cuda::CUDACachingAllocator::getDeviceStats(device).reserved_bytes[aggregate].current;
        c10::cuda::CUDACachingAllocator::emptyCache();
        *reserved_after = c10::cuda::CUDACachingAllocator::getDeviceStats(device).reserved_bytes[aggregate].current;
        return 0;
    } catch (...) {
        return -1007;
    }
}

// After the cache is returned: a reserve for the tensors the engine allocates through the caching allocator
// after startup (DeepEP's per-round tensors, bf16.h). The allocator keeps one pool of blocks per stream and
// reuses a cached block that is large enough by splitting it, so one large segment taken and freed on the rank
// stream serves the receive tensors of every later round on that stream.
extern "C" int hy4f_bf16_reserve_cache(int device, void *stream, int64_t large_bytes, int64_t small_bytes,
                                      int64_t *reserved_before, int64_t *reserved_after) {
    const auto block = static_cast<int64_t>(c10::CachingAllocator::kSmallSize);
    if (device < 0 || device >= 8 || !stream || large_bytes <= block || small_bytes <= 0 || small_bytes % block != 0 ||
        small_bytes / block > 64 || !reserved_before || !reserved_after) {
        return -1001;
    }
    const auto s = static_cast<cudaStream_t>(stream);
    int stream_device = -1;
    if (cudaStreamGetDevice(s, &stream_device) != cudaSuccess || stream_device != device) return -1001;
    // Every block taken so far, freed again on any failure, so nothing stays allocated outside the cache.
    std::vector<void *> taken;
    try {
        const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
        const auto aggregate = static_cast<size_t>(c10::CachingAllocator::StatType::AGGREGATE);
        *reserved_before = c10::cuda::CUDACachingAllocator::getDeviceStats(device).reserved_bytes[aggregate].current;
        taken.push_back(c10::cuda::CUDACachingAllocator::raw_alloc_with_stream(static_cast<size_t>(large_bytes), s));
        for (int64_t i = 0; i < small_bytes / block; ++i) {
            taken.push_back(c10::cuda::CUDACachingAllocator::raw_alloc_with_stream(static_cast<size_t>(block), s));
        }
        // Allocated on `stream` and freed with no other use recorded, each block goes back to that stream's
        // pool at once: cached, not released (only emptyCache releases).
        while (!taken.empty()) {
            void *ptr = taken.back();
            taken.pop_back();
            c10::cuda::CUDACachingAllocator::raw_delete(ptr);
        }
        *reserved_after = c10::cuda::CUDACachingAllocator::getDeviceStats(device).reserved_bytes[aggregate].current;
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

// The allocator's own counters on `device`, over all its pools: reserved bytes (segments held from the driver,
// in use or cached) and allocated bytes (live blocks), each current and its peak. Reads only; changes nothing.
extern "C" int hy4f_bf16_cache_stats(int device, int64_t *reserved_current, int64_t *reserved_peak,
                                    int64_t *allocated_current, int64_t *allocated_peak) {
    if (device < 0 || device >= 8 || !reserved_current || !reserved_peak || !allocated_current || !allocated_peak) {
        return -1001;
    }
    try {
        const auto aggregate = static_cast<size_t>(c10::CachingAllocator::StatType::AGGREGATE);
        const auto stats = c10::cuda::CUDACachingAllocator::getDeviceStats(static_cast<c10::DeviceIndex>(device));
        *reserved_current = stats.reserved_bytes[aggregate].current;
        *reserved_peak = stats.reserved_bytes[aggregate].peak;
        *allocated_current = stats.allocated_bytes[aggregate].current;
        *allocated_peak = stats.allocated_bytes[aggregate].peak;
        return 0;
    } catch (...) {
        return -1007;
    }
}

// The allocator's peaks on `device` restart from its current values (resetPeakStats). The peaks otherwise run
// from the process start, so they would hold the weight load's temporaries that emptyCache returned; called
// once, at the end of startup after the reserve, the peaks read later cover serving only.
extern "C" int hy4f_bf16_reset_cache_peaks(int device) {
    if (device < 0 || device >= 8) return -1001;
    try {
        c10::cuda::CUDACachingAllocator::resetPeakStats(static_cast<c10::DeviceIndex>(device));
        return 0;
    } catch (...) {
        return -1007;
    }
}
