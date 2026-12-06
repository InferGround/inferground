/*
 * R3 measurement only: reroute every prefill row to six distinct experts of
 * one rank (`first .. first + local`), keeping each expert's token count.
 *
 * With every rank routing to its own experts the fused MoE kernel moves no
 * token over NVLink while its GEMM work stays the same, so the step time it
 * loses against the normal routing is the cross-rank transfer. The model
 * output is wrong by construction; never enable this outside a timing run.
 */
#include <cuda_runtime.h>
#include <cstdint>

static __global__ void pro_r3_local_route(int32_t* __restrict__ ids, uint32_t rows, int32_t first, int32_t local) {
    const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    int32_t* route = ids + (size_t)row * 6;
    const int32_t base = ((route[0] % local) + local) % local;
    #pragma unroll
    for (int32_t slot = 0; slot < 6; ++slot) route[slot] = first + (base + 7 * slot) % local;
}

extern "C" int ig_pro_r3_local_route_on(void* ids, uint32_t rows, int32_t first, int32_t local,
                                        cudaStream_t stream) {
    // 7 is coprime with `local`, so the six targets of a row are distinct.
    if (!ids || !stream || rows == 0 || first < 0 || local < 6 || local % 7 == 0) return 1;
    constexpr uint32_t threads = 256;
    pro_r3_local_route<<<(rows + threads - 1) / threads, threads, 0, stream>>>(
        static_cast<int32_t*>(ids), rows, first, local);
    return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

/*
 * R3 measurement only: copy the expert ids a decode MegaMoE call consumes into
 * a device ring, so the real routing can be replayed offline. The layer-0 call
 * of each step advances the step counter; every call records its rows into
 * ring[(step - 1) % steps][layer] (rows <= kRouteRows, six ids per row) and its
 * row count into ring_rows. It runs inside captured graphs like the MoE call.
 */
constexpr uint32_t kRouteLayers = 64;
constexpr uint32_t kRouteRows = 64;

static __global__ void pro_r3_route_log(const int32_t* __restrict__ ids, uint32_t rows, int32_t* __restrict__ ring,
                                        int32_t* __restrict__ ring_rows, uint32_t* __restrict__ counter,
                                        uint32_t steps, uint32_t layer) {
    __shared__ uint32_t slot;
    if (threadIdx.x == 0) {
        const uint32_t step = layer == 0 ? atomicAdd(counter, 1u) + 1u : atomicAdd(counter, 0u);
        slot = (step == 0 ? 0u : step - 1u) % steps;
        ring_rows[(size_t)slot * kRouteLayers + layer] = (int32_t)rows;
    }
    __syncthreads();
    int32_t* out = ring + ((size_t)slot * kRouteLayers + layer) * kRouteRows * 6;
    for (uint32_t i = threadIdx.x; i < rows * 6; i += blockDim.x) out[i] = ids[i];
}

extern "C" int ig_pro_r3_route_log_on(const void* ids, uint32_t rows, void* ring, void* ring_rows, void* counter,
                                      uint32_t steps, uint32_t layer, cudaStream_t stream) {
    if (!ids || !ring || !ring_rows || !counter || !stream || rows == 0 || rows > kRouteRows || steps == 0
        || layer >= kRouteLayers)
        return 1;
    pro_r3_route_log<<<1, kRouteRows * 6, 0, stream>>>(static_cast<const int32_t*>(ids), rows,
                                                      static_cast<int32_t*>(ring), static_cast<int32_t*>(ring_rows),
                                                      static_cast<uint32_t*>(counter), steps, layer);
    return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

/*
 * R3 measurement only: per-layer expert histogram of a prefill MegaMoE call
 * (rows > kRouteRows), accumulated over the run into hist[layer][384]. Each rank
 * counts its own rows; the global prefill load is the sum over ranks.
 */
constexpr uint32_t kRouteExperts = 384;

static __global__ void pro_r3_route_hist(const int32_t* __restrict__ ids, uint32_t count,
                                         uint32_t* __restrict__ hist) {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        const int32_t expert = ids[i];
        if (expert >= 0 && expert < (int32_t)kRouteExperts) atomicAdd(hist + expert, 1u);
    }
}

extern "C" int ig_pro_r3_route_hist_on(const void* ids, uint32_t rows, void* hist, uint32_t layer,
                                       cudaStream_t stream) {
    if (!ids || !hist || !stream || rows == 0 || layer >= kRouteLayers) return 1;
    const uint32_t count = rows * 6;
    constexpr uint32_t threads = 256;
    const uint32_t blocks = (count + threads - 1) / threads < 256 ? (count + threads - 1) / threads : 256;
    pro_r3_route_hist<<<blocks, threads, 0, stream>>>(static_cast<const int32_t*>(ids), count,
                                                     static_cast<uint32_t*>(hist) + (size_t)layer * kRouteExperts);
    return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

/*
 * R3 expert placement: map the router's logical expert ids to placed physical
 * ids (table[layer][logical], physical / 48 = owning rank) into a separate
 * buffer that the MegaMoE call consumes; masked ids (< 0) pass through.
 */
static __global__ void pro_r3_expert_remap(const int32_t* __restrict__ src, int32_t* __restrict__ dst, uint32_t count,
                                           const int32_t* __restrict__ table) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int32_t expert = src[i];
    dst[i] = (expert >= 0 && expert < (int32_t)kRouteExperts) ? table[expert] : expert;
}

extern "C" int ig_pro_r3_expert_remap_on(const void* src, void* dst, uint32_t rows, const void* table,
                                         uint32_t layer, cudaStream_t stream) {
    if (!src || !dst || !table || !stream || layer >= kRouteLayers) return 1;
    if (rows == 0) return 0;
    const uint32_t count = rows * 6;
    constexpr uint32_t threads = 256;
    pro_r3_expert_remap<<<(count + threads - 1) / threads, threads, 0, stream>>>(
        static_cast<const int32_t*>(src), static_cast<int32_t*>(dst), count,
        static_cast<const int32_t*>(table) + (size_t)layer * kRouteExperts);
    return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

/*
 * R3 online expert balance: a position-weighted checksum of `words` U32 words, added to
 * *out (U64). The ranks compare it before and after an expert's weights move between them;
 * `base` offsets the positions so the pieces of one expert do not cancel.
 */
static __global__ void pro_r3_checksum(const uint32_t* __restrict__ data, uint64_t words, uint64_t base,
                                       unsigned long long* __restrict__ out) {
    __shared__ unsigned long long partial[256];
    unsigned long long local = 0;
    for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < words;
         i += (uint64_t)gridDim.x * blockDim.x)
        local += (unsigned long long)data[i] * (2ull * (base + i) + 1ull);
    partial[threadIdx.x] = local;
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned long long sum = 0;
        for (uint32_t i = 0; i < blockDim.x; ++i) sum += partial[i];
        atomicAdd(out, sum);
    }
}

extern "C" int ig_pro_r3_checksum_on(const void* data, uint64_t bytes, uint64_t base, void* out,
                                     cudaStream_t stream) {
    if (!data || !out || !stream || bytes == 0 || bytes % 4 != 0) return 1;
    const uint64_t words = bytes / 4;
    constexpr uint32_t threads = 256;
    const uint64_t wanted = (words + threads - 1) / threads;
    const uint32_t blocks = wanted < 1024 ? (uint32_t)wanted : 1024u;
    pro_r3_checksum<<<blocks, threads, 0, stream>>>(static_cast<const uint32_t*>(data), words, base,
                                                   static_cast<unsigned long long*>(out));
    return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

/*
 * R3 online expert balance: copy `bytes` (a multiple of eight) with a kernel. Either side
 * may be a peer's MegaMoE workspace mapped into this device's address space, which kernels
 * read and write over NVLink like the MegaMoE dispatch does.
 */
static __global__ void pro_r3_copy_words(uint64_t* __restrict__ dst, const uint64_t* __restrict__ src,
                                         uint64_t words) {
    for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < words;
         i += (uint64_t)gridDim.x * blockDim.x)
        dst[i] = src[i];
}

extern "C" int ig_pro_r3_copy_on(void* dst, const void* src, uint64_t bytes, cudaStream_t stream) {
    if (!dst || !src || !stream || bytes == 0 || bytes % 8 != 0) return 1;
    const uint64_t words = bytes / 8;
    constexpr uint32_t threads = 256;
    const uint64_t wanted = (words + threads - 1) / threads;
    const uint32_t blocks = wanted < 2048 ? (uint32_t)wanted : 2048u;
    pro_r3_copy_words<<<blocks, threads, 0, stream>>>(static_cast<uint64_t*>(dst),
                                                     static_cast<const uint64_t*>(src), words);
    return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

/* R3 online expert balance: zero `bytes` (a multiple of eight) with a kernel (see the copy). */
static __global__ void pro_r3_zero_words(uint64_t* __restrict__ dst, uint64_t words) {
    for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < words;
         i += (uint64_t)gridDim.x * blockDim.x)
        dst[i] = 0;
}

extern "C" int ig_pro_r3_zero_on(void* dst, uint64_t bytes, cudaStream_t stream) {
    if (!dst || !stream || bytes == 0 || bytes % 8 != 0) return 1;
    const uint64_t words = bytes / 8;
    constexpr uint32_t threads = 256;
    const uint64_t wanted = (words + threads - 1) / threads;
    const uint32_t blocks = wanted < 2048 ? (uint32_t)wanted : 2048u;
    pro_r3_zero_words<<<blocks, threads, 0, stream>>>(static_cast<uint64_t*>(dst), words);
    return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

/*
 * R3 online expert balance: swap two disjoint spans of `words` U32 words (a router gate row and
 * its bias follow their expert to its new slot).
 */
static __global__ void pro_r3_swap_words(uint32_t* __restrict__ a, uint32_t* __restrict__ b, uint32_t words) {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < words; i += gridDim.x * blockDim.x) {
        const uint32_t keep = a[i];
        a[i] = b[i];
        b[i] = keep;
    }
}

extern "C" int ig_pro_r3_swap_on(void* a, void* b, uint64_t bytes, cudaStream_t stream) {
    if (!a || !b || !stream || bytes == 0 || bytes % 4 != 0 || bytes / 4 > 0xffffffffull) return 1;
    const uint32_t words = (uint32_t)(bytes / 4);
    constexpr uint32_t threads = 256;
    const uint32_t wanted = (words + threads - 1) / threads;
    pro_r3_swap_words<<<wanted < 64 ? wanted : 64u, threads, 0, stream>>>(
        static_cast<uint32_t*>(a), static_cast<uint32_t*>(b), words);
    return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

/*
 * R3 online expert balance: the position-weighted checksum of every row of a rows x
 * words matrix of U32 words, written to out[row] (U64); one block per row.
 */
static __global__ void pro_r3_row_checksums(const uint32_t* __restrict__ data, uint32_t words,
                                            unsigned long long* __restrict__ out) {
    __shared__ unsigned long long partial[256];
    const uint32_t* row = data + (size_t)blockIdx.x * words;
    unsigned long long local = 0;
    for (uint32_t i = threadIdx.x; i < words; i += blockDim.x) local += (unsigned long long)row[i] * (2ull * i + 1ull);
    partial[threadIdx.x] = local;
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned long long sum = 0;
        for (uint32_t i = 0; i < blockDim.x; ++i) sum += partial[i];
        out[blockIdx.x] = sum;
    }
}

extern "C" int ig_pro_r3_row_checksums_on(const void* data, uint32_t rows, uint32_t words, void* out,
                                          cudaStream_t stream) {
    if (!data || !out || !stream || rows == 0 || words == 0) return 1;
    pro_r3_row_checksums<<<rows, 256, 0, stream>>>(static_cast<const uint32_t*>(data), words,
                                                   static_cast<unsigned long long*>(out));
    return cudaGetLastError() == cudaSuccess ? 0 : 2;
}
