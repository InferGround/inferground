// Adapted from TensorRT-LLM vectorized_copy_impl at
// b7d6e624d1d5d297bbea8d6f4d383ca6e2d46711, as qualified on B200.
// Copyright (c) 2025-2026, NVIDIA CORPORATION. Licensed under Apache-2.0.
// Native uint4 replaces flashinfer::vec_t; admission accepts aligned F32 rows only.
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
namespace {
struct Segment {
    int32_t src_card, src_slot;
    uint64_t src_off;
    int32_t dst_card, dst_slot, pad;
    uint64_t dst_off, bytes;
};
static_assert(sizeof(Segment) == 48 && offsetof(Segment, dst_off) == 32, "SymSeg ABI");
__global__ void mimo26f_r4_parallel_segments_kernel(const Segment* segments, int count,
                                                const uint64_t* pointers) {
    const int i = blockIdx.x;
    if (i >= count) return;
    const Segment segment = segments[i];
    const uint8_t* src = reinterpret_cast<const uint8_t*>(
        pointers[segment.src_card * 4 + segment.src_slot]) + segment.src_off;
    uint8_t* dst = reinterpret_cast<uint8_t*>(
        pointers[segment.dst_card * 4 + segment.dst_slot]) + segment.dst_off;
    for (uint64_t offset = threadIdx.x * 16; offset < segment.bytes; offset += blockDim.x * 16)
        *reinterpret_cast<uint4*>(dst + offset) = *reinterpret_cast<const uint4*>(src + offset);
}
}
extern "C" int mimo26f_r4_parallel_segments(const void* segments, const void* pointers, int count) {
    if (!segments || !pointers || count < 1 || count > 64) return 0;
    mimo26f_r4_parallel_segments_kernel<<<count, 256, 0, cudaStreamPerThread>>>(
        static_cast<const Segment*>(segments), count, static_cast<const uint64_t*>(pointers));
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

// Explicit actual-stream host glue; the original kernel and PTDS entry stay intact.
extern "C" int mimo26f_r4_parallel_segments_on_stream(const void* segments,
    const void* pointers, int count, void* raw_stream) {
    if (!segments || !pointers || count < 1 || count > 64 || !raw_stream) return 0;
    mimo26f_r4_parallel_segments_kernel<<<count, 256, 0, static_cast<cudaStream_t>(raw_stream)>>>(
        static_cast<const Segment*>(segments), count, static_cast<const uint64_t*>(pointers));
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}
