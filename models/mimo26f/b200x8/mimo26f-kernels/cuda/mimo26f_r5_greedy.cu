#include <cstddef>
#include <cstdint>
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_segmented_reduce.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <cuda_runtime.h>

namespace {
struct LogitKey {
    const float* logits;

    __host__ __device__ std::uint64_t operator()(std::uint32_t token) const {
        std::uint32_t bits;
        __builtin_memcpy(&bits, logits + token, sizeof(bits));
        // Match the CPU's tie for positive and negative zero.
        if (bits == 0x80000000u) bits = 0;
        const bool invalid = (bits & 0x7f800000u) == 0x7f800000u;
        // Preserve numeric order, rank invalid input first, then prefer lower token IDs.
        const auto ordered = invalid ? 0xffffffffu :
            ((bits & 0x80000000u) ? ~bits : bits ^ 0x80000000u);
        return (std::uint64_t{ordered} << 32) | ~token;
    }
};
// Row-major [rows, vocab] logits flattened; the key of each element is exactly the
// single-row key of its own row, so a per-row maximum equals the single-row reduction.
struct RowKey {
    const float* logits;
    std::uint32_t vocab;

    __host__ __device__ std::uint64_t operator()(std::uint32_t index) const {
        const auto row = index / vocab;
        const auto token = index - row * vocab;
        return LogitKey{logits + std::size_t{row} * vocab}(token);
    }
};
struct RowOffset {
    std::uint32_t vocab;

    __host__ __device__ std::uint32_t operator()(std::uint32_t row) const { return row * vocab; }
};
__global__ void embed_greedy(const std::uint64_t* key, const std::uint16_t* table,
                             float* hidden, unsigned vocabulary, unsigned width) {
    const auto column = blockIdx.x * blockDim.x + threadIdx.x;
    if (column >= width) return;
    const auto value = *key;
    const auto token = ~static_cast<std::uint32_t>(value);
    if ((value >> 32) == 0xffffffffu || token >= vocabulary) {
        hidden[column] = __int_as_float(0x7fc00000);
        return;
    }
    const auto bits = table[std::size_t{token} * width + column];
    hidden[column] = __uint_as_float(std::uint32_t{bits} << 16);
}
}  // namespace

extern "C" int mimo26f_r5_reduce_greedy(cudaStream_t stream, void* workspace,
                                      std::size_t* workspace_bytes, const float* logits,
                                      std::uint64_t* result, int vocab) {
    if (vocab <= 0 || workspace_bytes == nullptr ||
        (workspace != nullptr && (logits == nullptr || result == nullptr))) {
        return cudaErrorInvalidValue;
    }
    const auto keys = thrust::make_transform_iterator(
        thrust::make_counting_iterator(std::uint32_t{0}), LogitKey{logits});
    return cub::DeviceReduce::Max(workspace, *workspace_bytes, keys,
                                  result, vocab, stream);
}

// One segmented reduction over `rows` contiguous logits rows; result[r] is the same
// key mimo26f_r5_reduce_greedy returns for row r alone.
extern "C" int mimo26f_r5_reduce_greedy_rows(cudaStream_t stream, void* workspace,
                                           std::size_t* workspace_bytes, const float* logits,
                                           std::uint64_t* results, int vocab, int rows) {
    if (vocab <= 0 || rows <= 0 || workspace_bytes == nullptr ||
        std::uint64_t(vocab) * std::uint64_t(rows) > 0xffffffffull ||
        (workspace != nullptr && (logits == nullptr || results == nullptr))) {
        return cudaErrorInvalidValue;
    }
    const auto width = static_cast<std::uint32_t>(vocab);
    const auto keys = thrust::make_transform_iterator(
        thrust::make_counting_iterator(std::uint32_t{0}), RowKey{logits, width});
    const auto begins = thrust::make_transform_iterator(
        thrust::make_counting_iterator(std::uint32_t{0}), RowOffset{width});
    return cub::DeviceSegmentedReduce::Max(workspace, *workspace_bytes, keys, results, rows,
                                           begins, begins + 1, stream);
}

extern "C" cudaError_t mimo26f_r5_embed_greedy(
    cudaStream_t stream, const std::uint64_t* key, const std::uint16_t* table,
    float* hidden, unsigned vocabulary, unsigned width) {
    if (!stream || !key || !table || !hidden || !vocabulary || !width) {
        return cudaErrorInvalidValue;
    }
    constexpr unsigned threads = 256;
    embed_greedy<<<1 + (width - 1) / threads, threads, 0, stream>>>(
        key, table, hidden, vocabulary, width);
    return cudaPeekAtLastError();
}
