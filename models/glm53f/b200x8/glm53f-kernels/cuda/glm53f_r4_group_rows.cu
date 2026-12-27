// Adapted from TensorRT-LLM b7d6e624d1d5d297bbea8d6f4d383ca6e2d46711:
// vectorized_copy_impl and common/memoryUtils.cu::cudaD2DcpyConvert.
// Copyright (c) 2025-2026, NVIDIA CORPORATION. Apache-2.0.
// Exact row identities are the validated mod-8 plan's permutation.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace {
// Element-count launch sizing follows llama.cpp b3fa699 cpy_scalar.
// Keep the qualified TRT grid-stride conversion body and its original default.
unsigned compact_cast_grid(size_t values) {
    static const bool enabled = [] {
        const char* mode = std::getenv("GLM53F_R6_COMPACT_CAST_GRID");
        return mode && std::strcmp(mode, "1") == 0;
    }();
    const size_t blocks = (values + 255) / 256;
    return enabled && blocks < 256 ? static_cast<unsigned>(blocks) : 256;
}
__global__ void glm53f_r4_group_copy_kernel(const float4* input, float4* output,
    const uint32_t* map, uint32_t rows, uint32_t vectors) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t source = map[row];
    if (source >= rows) return;
    for (uint32_t col = threadIdx.x; col < vectors; col += blockDim.x)
        output[size_t(row) * vectors + col] = input[size_t(source) * vectors + col];
}
__global__ void glm53f_r4_group_widen_kernel(float* output, const __nv_bfloat16* input, size_t values) {
    for (size_t i = threadIdx.x + size_t(blockIdx.x) * blockDim.x;
         i < values; i += size_t(blockDim.x) * gridDim.x)
        output[i] = __bfloat162float(input[i]);
}
// The same exact conversion with TRT vectorized_copy_impl's 16-byte accesses: eight BF16
// values per load and two float4 stores, so a large widening streams at HBM rate instead
// of the 256-block scalar loop (measured: the verify logits widening ran at ~14% of HBM).
__global__ void glm53f_r4_group_widen8_kernel(float4* output, const uint4* input, size_t vectors) {
    for (size_t i = threadIdx.x + size_t(blockIdx.x) * blockDim.x;
         i < vectors; i += size_t(blockDim.x) * gridDim.x) {
        const uint4 packed = input[i];
        const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
        float values[8];
        for (int w = 0; w < 4; ++w) {
            values[2 * w] = __uint_as_float(words[w] << 16);
            values[2 * w + 1] = __uint_as_float(words[w] & 0xffff0000u);
        }
        output[2 * i] = make_float4(values[0], values[1], values[2], values[3]);
        output[2 * i + 1] = make_float4(values[4], values[5], values[6], values[7]);
    }
}
bool widen8_eligible(const void* input, const void* output, size_t values) {
    return values % 8 == 0 && reinterpret_cast<uintptr_t>(input) % 16 == 0
        && reinterpret_cast<uintptr_t>(output) % 16 == 0;
}
void launch_widen(cudaStream_t stream, const void* input, void* output, size_t values) {
    if (widen8_eligible(input, output, values)) {
        const size_t vectors = values / 8;
        const size_t blocks = (vectors + 255) / 256;
        glm53f_r4_group_widen8_kernel<<<static_cast<unsigned>(blocks < 2368 ? blocks : 2368), 256, 0, stream>>>(
            static_cast<float4*>(output), static_cast<const uint4*>(input), vectors);
        return;
    }
    glm53f_r4_group_widen_kernel<<<compact_cast_grid(values), 256, 0, stream>>>(
        static_cast<float*>(output), static_cast<const __nv_bfloat16*>(input), values);
}
bool caller_stream(cudaStream_t stream) {
    int current = -1, owner = -2;
    unsigned flags = 0;
    return stream && cudaGetDevice(&current) == cudaSuccess
        && cudaStreamGetDevice(stream, &owner) == cudaSuccess && current == owner
        && cudaStreamGetFlags(stream, &flags) == cudaSuccess && (flags & cudaStreamNonBlocking);
}
}
extern "C" int glm53f_r4_group_stream_valid(void* raw_stream) {
    return caller_stream(static_cast<cudaStream_t>(raw_stream)) ? 1 : 0;
}
extern "C" int glm53f_r4_group_copy(void* raw_stream, const void* input, void* output,
    const void* map, uint32_t rows, uint32_t columns) {
    auto stream = static_cast<cudaStream_t>(raw_stream);
    if (!input || !output || !map || !rows || rows > 4096
        || (columns != 2048 && columns != 4096 && columns != 6144) || !caller_stream(stream)) return 0;
    glm53f_r4_group_copy_kernel<<<rows, 256, 0, stream>>>(
        static_cast<const float4*>(input), static_cast<float4*>(output),
        static_cast<const uint32_t*>(map), rows, columns / 4);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}
extern "C" int glm53f_r4_group_widen(void* raw_stream, const void* input, void* output, size_t values) {
    auto stream = static_cast<cudaStream_t>(raw_stream);
    if (!input || !output || !values || values > size_t(4096) * 24576 || !caller_stream(stream)) return 0;
    launch_widen(stream, input, output, values);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

// The Rust owner validates this exact nonblocking stream before capture and
// retains its real allocation owners until every executable and reader retires.
extern "C" int glm53f_r4_group_widen_captured(void* raw_stream, const void* input, void* output, size_t values) {
    auto stream = static_cast<cudaStream_t>(raw_stream);
    if (!stream || !input || !output || !values || values > size_t(4096) * 24576) return 0;
    launch_widen(stream, input, output, values);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

// Bounded tile gather/scatter, following the same selected TRT uint4 copy recipe.
// The original complete permutation and BF16 kernels above remain unchanged.
namespace {
__global__ void glm53f_r4_group_transfer_kernel(const uint4* input, uint4* output,
    const uint32_t* map, uint32_t selected_rows, uint32_t full_rows,
    uint32_t vectors, bool scatter) {
    const uint32_t row = blockIdx.x;
    if (row >= selected_rows) return;
    const uint32_t cell = map[row];
    if (cell >= full_rows) return;
    const size_t source = scatter ? row : cell;
    const size_t destination = scatter ? cell : row;
    for (uint32_t col = threadIdx.x; col < vectors; col += blockDim.x)
        output[destination * vectors + col] = input[source * vectors + col];
}
}
extern "C" int glm53f_r4_group_transfer(void* raw_stream, const void* input, void* output,
    const void* map, uint32_t selected_rows, uint32_t full_rows, uint32_t columns, int scatter) {
    auto stream = static_cast<cudaStream_t>(raw_stream);
    if (!input || !output || !map || !selected_rows || selected_rows > full_rows
        || full_rows > 4096 || (columns != 2048 && columns != 4096 && columns != 6144)
        || (scatter != 0 && scatter != 1) || !caller_stream(stream)) return 0;
    glm53f_r4_group_transfer_kernel<<<selected_rows, 256, 0, stream>>>(
        static_cast<const uint4*>(input), static_cast<uint4*>(output),
        static_cast<const uint32_t*>(map), selected_rows, full_rows, columns / 4, scatter != 0);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

// Embedding rows by device token id: output[row] = table[ids[row]], byte for byte (the
// former per-row device-to-device copies). Rows whose id is not below `vocab` are left
// untouched; the host validates ids before uploading them.
namespace {
__global__ void glm53f_embedding_gather_kernel(const uint4* table, uint4* output,
    const uint32_t* ids, uint32_t rows, uint32_t vocab, uint32_t vectors) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t id = ids[row];
    if (id >= vocab) return;
    for (uint32_t col = threadIdx.x; col < vectors; col += blockDim.x)
        output[size_t(row) * vectors + col] = table[size_t(id) * vectors + col];
}
}
extern "C" int glm53f_embedding_gather(void* raw_stream, const void* table, void* output,
    const void* ids, uint32_t rows, uint32_t vocab, uint32_t row_bytes) {
    auto stream = static_cast<cudaStream_t>(raw_stream);
    if (!stream || !table || !output || !ids || !rows || rows > 8192 || !vocab
        || !row_bytes || row_bytes % 16) return 0;
    glm53f_embedding_gather_kernel<<<rows, 256, 0, stream>>>(
        static_cast<const uint4*>(table), static_cast<uint4*>(output),
        static_cast<const uint32_t*>(ids), rows, vocab, row_bytes / 16);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

// MTP input ids from the greedy keys of this step: `ids[dest[i]] = ~low32(keys[i])`,
// the token the key encodes. No host round trip; an invalid key yields an id the
// embedding gather skips, and the target step reports that key as non-finite.
namespace {
__global__ void glm53f_mtp_patch_ids_kernel(uint32_t* ids, const uint64_t* keys,
    const int32_t* dest, uint32_t count, uint32_t rows, uint32_t vocab) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int32_t row = dest[i];
    if (row < 0 || uint32_t(row) >= rows) return;
    const uint64_t key = keys[i];
    const uint32_t token = ~static_cast<uint32_t>(key);
    ids[row] = ((key >> 32) == 0xffffffffu || token >= vocab) ? vocab : token;
}
}
extern "C" int glm53f_mtp_patch_ids(void* raw_stream, void* ids, const void* keys,
    const void* dest, uint32_t count, uint32_t rows, uint32_t vocab) {
    auto stream = static_cast<cudaStream_t>(raw_stream);
    if (!stream || !ids || !keys || !dest || !count || count > 8192 || !rows || rows > 8192
        || !vocab) return 0;
    glm53f_mtp_patch_ids_kernel<<<(count + 255) / 256, 256, 0, stream>>>(
        static_cast<uint32_t*>(ids), static_cast<const uint64_t*>(keys),
        static_cast<const int32_t*>(dest), count, rows, vocab);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

namespace {
// The routed/shared merge on BF16 operands. Bitwise the same as widening both to
// F32 (exact), `merge_shared` (FMA, then round to BF16) and narrowing the result (exact).
__global__ void glm53f_moe_merge_bf16_kernel(const uint4* routed, const uint4* shared,
    uint4* output, size_t vectors, float scale) {
    for (size_t v = threadIdx.x + size_t(blockIdx.x) * blockDim.x; v < vectors;
         v += size_t(blockDim.x) * gridDim.x) {
        const uint4 r = routed[v], h = shared[v];
        const __nv_bfloat16* rv = reinterpret_cast<const __nv_bfloat16*>(&r);
        const __nv_bfloat16* hv = reinterpret_cast<const __nv_bfloat16*>(&h);
        uint4 o;
        __nv_bfloat16* ov = reinterpret_cast<__nv_bfloat16*>(&o);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            ov[i] = __float2bfloat16_rn(
                __fmaf_rn(__bfloat162float(rv[i]), scale, __bfloat162float(hv[i])));
        }
        output[v] = o;
    }
}
}  // namespace

extern "C" int glm53f_moe_merge_bf16(void* raw_stream, const void* routed, const void* shared,
    void* output, size_t values, float scale) {
    auto stream = static_cast<cudaStream_t>(raw_stream);
    const auto misaligned = [](const void* p) {
        return reinterpret_cast<std::uintptr_t>(p) % 16 != 0;
    };
    if (!stream || !routed || !shared || !output || !values || values % 8
        || misaligned(routed) || misaligned(shared) || misaligned(output)) return 0;
    const size_t vectors = values / 8;
    const size_t blocks = (vectors + 255) / 256;
    glm53f_moe_merge_bf16_kernel<<<unsigned(blocks < 4096 ? blocks : 4096), 256, 0, stream>>>(
        static_cast<const uint4*>(routed), static_cast<const uint4*>(shared),
        static_cast<uint4*>(output), vectors, scale);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

// The same original vector-copy kernel, with the actual stream cold-bound in Rust.
extern "C" int glm53f_r4_group_scatter_captured(void* raw_stream, const void* input,
    void* output, const void* map, uint32_t rows) {
    auto stream = static_cast<cudaStream_t>(raw_stream);
    if (!stream || !input || !output || !map || (rows != 8 && rows != 64)) return 0;
    glm53f_r4_group_transfer_kernel<<<rows, 256, 0, stream>>>(
        static_cast<const uint4*>(input), static_cast<uint4*>(output),
        static_cast<const uint32_t*>(map), rows, rows, 4096 / 4, true);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

namespace {
__global__ void glm53f_r5_dense_split_kernel(const __nv_bfloat16* input, float* first, float* second,
                                             unsigned rows, unsigned left, unsigned right) {
    const unsigned width = left + right;
    const size_t elements = size_t(rows) * width;
    for (size_t i = threadIdx.x + size_t(blockIdx.x) * blockDim.x;
         i < elements; i += size_t(blockDim.x) * gridDim.x) {
        const unsigned row = i / width;
        const unsigned column = i % width;
        if (column < left) {
            first[size_t(row) * left + column] = __bfloat162float(input[i]);
        } else {
            second[size_t(row) * right + column - left] = __bfloat162float(input[i]);
        }
    }
}
}  // namespace

extern "C" int glm53f_r5_dense_split_bf16(void* raw_stream, const void* input,
                                         void* first, void* second,
                                         unsigned rows, unsigned left, unsigned right) {
    if (!raw_stream || !input || !first || !second || !rows || rows > 64
        || !left || !right || left > 16384 || right > 16384) return 0;
    glm53f_r5_dense_split_kernel<<<compact_cast_grid(size_t(rows) * (left + right)), 256, 0,
                                  static_cast<cudaStream_t>(raw_stream)>>>(
        static_cast<const __nv_bfloat16*>(input), static_cast<float*>(first), static_cast<float*>(second),
        rows, left, right);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}
