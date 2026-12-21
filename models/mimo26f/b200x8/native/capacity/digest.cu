// Debug-only layer digests for the GLM-5.3 capacity determinism hunt (never in production).
//
// A digest is an order-independent wrapping sum of a mixed hash of every 32-bit word and
// its index, so it is itself deterministic under any thread schedule. Each call adds into
// 17 u64 slots: slot 0 covers the whole buffer and slot 1 + b covers row block b of 16
// equal row ranges, which tells a failing row range apart from a whole-step change.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>

namespace {
constexpr uint32_t kBlocks = 16;
thread_local char diagnostic[160]{};

int fail(int status, const char* operation) {
    std::snprintf(diagnostic, sizeof(diagnostic), "%s status=%d", operation, status);
    return status ? status : -1;
}

__device__ __forceinline__ uint64_t mix(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

__global__ void digest_kernel(const uint32_t* data, uint64_t words_per_row, uint32_t rows,
                              unsigned long long* out) {
    const uint32_t part = blockIdx.y;
    const uint64_t begin = uint64_t(rows) * part / kBlocks * words_per_row;
    const uint64_t end = uint64_t(rows) * (part + 1) / kBlocks * words_per_row;
    uint64_t sum = 0;
    for (uint64_t i = begin + uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < end;
         i += uint64_t(gridDim.x) * blockDim.x) {
        sum += mix(uint64_t(data[i]) ^ mix(i));
    }
    for (int offset = 16; offset; offset >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, offset);
    if ((threadIdx.x & 31) == 0 && sum) {
        atomicAdd(out + 1 + part, static_cast<unsigned long long>(sum));
        atomicAdd(out, static_cast<unsigned long long>(sum));
    }
}
// Fill this block's whole dynamic shared memory with one byte (stale-state experiment).
__global__ void poison_kernel(uint32_t word, uint32_t words) {
    extern __shared__ uint32_t shared[];
    for (uint32_t i = threadIdx.x; i < words; i += blockDim.x) shared[i] = word;
    __syncthreads();
    // Keep the stores observable to the compiler.
    if (shared[threadIdx.x % words] != word) asm volatile("trap;");
}

// Count non-finite BF16 values per row block (slot 0 total, slot 1 + b row block b).
__global__ void nonfinite_kernel(const uint16_t* data, uint64_t values_per_row, uint32_t rows,
                                 unsigned long long* out) {
    const uint32_t part = blockIdx.y;
    const uint64_t begin = uint64_t(rows) * part / kBlocks * values_per_row;
    const uint64_t end = uint64_t(rows) * (part + 1) / kBlocks * values_per_row;
    uint64_t count = 0;
    for (uint64_t i = begin + uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < end;
         i += uint64_t(gridDim.x) * blockDim.x) {
        count += (data[i] & 0x7f80u) == 0x7f80u;
    }
    for (int offset = 16; offset; offset >>= 1) count += __shfl_xor_sync(0xffffffffu, count, offset);
    if ((threadIdx.x & 31) == 0 && count) {
        atomicAdd(out + 1 + part, static_cast<unsigned long long>(count));
        atomicAdd(out, static_cast<unsigned long long>(count));
    }
}
}  // namespace

extern "C" const char* mimo26f_capacity_digest_last_error(void) { return diagnostic; }

// Occupy every SM with blocks that fill their largest dynamic shared memory with `byte`.
extern "C" int mimo26f_capacity_poison_shared(void* stream, uint32_t byte) {
    if (!stream || byte > 0xff) return fail(-1, "invalid poison arguments");
    int device = -1, sms = 0, bytes = 0;
    auto status = cudaGetDevice(&device);
    if (status == cudaSuccess) status = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
    if (status == cudaSuccess)
        status = cudaDeviceGetAttribute(&bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    if (status == cudaSuccess)
        status = cudaFuncSetAttribute(poison_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (status != cudaSuccess) return fail(int(status), "poison setup");
    const uint32_t word = byte * 0x01010101u;
    poison_kernel<<<2 * sms, 1024, size_t(bytes), static_cast<cudaStream_t>(stream)>>>(word, uint32_t(bytes) / 4);
    status = cudaGetLastError();
    return status == cudaSuccess ? 0 : fail(int(status), "poison launch");
}

// Add the non-finite BF16 counts of `rows` equal rows spanning `bytes` at `data` into 17 slots.
extern "C" int mimo26f_capacity_nonfinite_bf16(void* stream, const void* data, uint64_t bytes, uint32_t rows,
                                             void* out) {
    if (!stream || !data || !out || !rows || !bytes || bytes % rows || (bytes / rows) % 2 ||
        reinterpret_cast<uintptr_t>(data) % 2 || reinterpret_cast<uintptr_t>(out) % 8) {
        return fail(-1, "invalid non-finite geometry");
    }
    nonfinite_kernel<<<dim3(64, kBlocks), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint16_t*>(data), bytes / rows / 2, rows, static_cast<unsigned long long*>(out));
    const auto status = cudaGetLastError();
    return status == cudaSuccess ? 0 : fail(int(status), "non-finite launch");
}

extern "C" uint32_t mimo26f_capacity_digest_slots(void) { return 1 + kBlocks; }

// Zero `bytes` of digest slots on the stream.
extern "C" int mimo26f_capacity_digest_clear(void* stream, void* out, uint64_t bytes) {
    if (!stream || !out || bytes % 8) return fail(-1, "invalid digest clear");
    const auto status = cudaMemsetAsync(out, 0, bytes, static_cast<cudaStream_t>(stream));
    return status == cudaSuccess ? 0 : fail(int(status), "digest clear");
}

// Add the digest of `rows` equal rows spanning `bytes` at `data` into 17 slots at `out`.
extern "C" int mimo26f_capacity_digest(void* stream, const void* data, uint64_t bytes, uint32_t rows,
                                     void* out) {
    if (!stream || !data || !out || !rows || !bytes || bytes % rows || (bytes / rows) % 4 ||
        reinterpret_cast<uintptr_t>(data) % 4 || reinterpret_cast<uintptr_t>(out) % 8) {
        return fail(-1, "invalid digest geometry");
    }
    digest_kernel<<<dim3(64, kBlocks), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint32_t*>(data), bytes / rows / 4, rows,
        static_cast<unsigned long long*>(out));
    const auto status = cudaGetLastError();
    return status == cudaSuccess ? 0 : fail(int(status), "digest launch");
}
