/* GLM-5.3 indexer K row device read: single-row decode and block-table gather
 * (device decode).
 *
 * The encode side is capture-blocking because it does host work per token per
 * full layer; the read side is the same defect with a larger multiplier. The host step
 * loops `for p in 0..t`, reads one 132/260 B row back to the host and decodes it
 * (forward.rs:850-862), i.e. up to 21 * t host round trips per token. This file
 * removes the read-back: `mimo26f_indexer_gather` resolves every position through
 * the block table on device and writes the `[t, 128]` f32 scratch in one launch.
 *
 * Row formats (indexer_k.rs):
 *   * kind 0 = Fp8E4m3Ue8m0: row[0..128) e4m3, row[128..132) f32 UE8M0 scale.
 *   * kind 1 = Bf16UnitScale: row[0..256) bf16, row[256..260) f32 1.0.
 *
 * The E4M3 decode is a bit-field decode, not a table. It is duplicated from
 * cuda/mimo26f_fp8_dequant.cu rather than shared through a header: the kernels are
 * independent translation units and the function is eight lines, so a header
 * would add a build-system surface for no reduction in meaning. The two are
 * identical; keep them that way.
 *
 * For the BF16 kind the payload is exact, so the scale is not applied. The host
 * twin (`decode_row_bf16`) *asserts* the unit scale because it can afford to; a
 * kernel cannot return an error, so the device trusts the paired writer
 * guarantee (`elementwise::fill_f32_device(..., INDEXER_K_BF16_SCALE, 1)`) and
 * documented by `indexer_k::writer_scale_is_consistent`.
 */
#include <cstdint>
#include <cuda_runtime.h>

namespace {

constexpr unsigned kIndexerDim = 128;
constexpr unsigned kThreads = 128;

/* Exact OCP E4M3 decode; 0x7F/0xFF become quiet NaN like the host twin. */
__device__ __forceinline__ float mimo26f_e4m3_to_f32(uint8_t bits) {
    const uint32_t sign = (bits >> 7) & 1u;
    const uint32_t exp = (bits >> 3) & 0xFu;
    const uint32_t man = bits & 0x7u;
    float mag;
    if (exp == 0u) {
        mag = (float)man * 0x1p-9f;
    } else if (exp == 15u && man == 7u) {
        mag = __uint_as_float(0x7fc00000u);
    } else {
        mag = (1.0f + (float)man * 0.125f) * __uint_as_float((exp + 120u) << 23);
    }
    return sign ? -mag : mag;
}

__device__ __forceinline__ float mimo26f_bf16_to_f32(uint16_t bits) {
    return __uint_as_float((uint32_t)bits << 16);
}

__device__ __forceinline__ float mimo26f_load_f32(const unsigned char* p) {
    uint32_t bits = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
                    ((uint32_t)p[3] << 24);
    return __uint_as_float(bits);
}

/* Decode `kIndexerDim` values out of one row into `out`. */
__device__ __forceinline__ void mimo26f_decode_row(const unsigned char* row, float* out,
                                                 uint32_t kind) {
    const uint32_t t = threadIdx.x;
    if (t >= kIndexerDim) {
        return;
    }
    if (kind == 0u) {
        const float scale = mimo26f_load_f32(row + kIndexerDim);
        out[t] = mimo26f_e4m3_to_f32(row[t]) * scale;
    } else {
        const uint16_t bits = (uint16_t)(row[2u * t] | ((uint16_t)row[2u * t + 1u] << 8));
        out[t] = mimo26f_bf16_to_f32(bits);
    }
}

__global__ void mimo26f_indexer_decode_kernel(const unsigned char* __restrict__ row,
                                            float* __restrict__ out, uint32_t kind) {
    mimo26f_decode_row(row, out, kind);
}

__global__ void mimo26f_indexer_gather_kernel(const unsigned char* __restrict__ blocks,
                                            const unsigned* __restrict__ table,
                                            unsigned table_stride, unsigned blocks_count,
                                            unsigned long long block_bytes,
                                            unsigned long long mla_region_bytes,
                                            unsigned row_bytes, unsigned full_layers,
                                            unsigned block_tokens, unsigned req,
                                            unsigned full_index, unsigned rows, unsigned kind,
                                            float* __restrict__ out) {
    const unsigned p = blockIdx.x;
    if (p >= rows) {
        return;
    }
    if (table == nullptr || req >= table_stride) {
        return;
    }
    const unsigned phys = table[(size_t)req * table_stride + p / block_tokens];
    if (phys >= blocks_count) {
        return;
    }
    const unsigned within = p % block_tokens;
    const unsigned char* slot = blocks + (unsigned long long)phys * block_bytes +
                                mla_region_bytes +
                                ((unsigned long long)within * full_layers + full_index) * row_bytes;
    mimo26f_decode_row(slot, out + (size_t)p * kIndexerDim, kind);
}

}  // namespace

extern "C" int mimo26f_indexer_decode(cudaStream_t stream, const unsigned char* row, float* out,
                                    uint32_t kind) {
    if (row == nullptr || out == nullptr || kind > 1u) {
        return 0;
    }
    mimo26f_indexer_decode_kernel<<<1, kThreads, 0, stream>>>(row, out, kind);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int mimo26f_indexer_gather(cudaStream_t stream, const unsigned char* blocks,
                                    const unsigned* table, unsigned table_stride,
                                    unsigned blocks_count, unsigned long long block_bytes,
                                    unsigned long long mla_region_bytes, unsigned row_bytes,
                                    unsigned full_layers, unsigned block_tokens, unsigned req,
                                    unsigned full_index, unsigned rows, unsigned kind, float* out) {
    if (blocks == nullptr || out == nullptr || rows == 0u || row_bytes == 0u || full_layers == 0u ||
        block_tokens == 0u || full_index >= full_layers || kind > 1u) {
        return 0;
    }
    /* gridDim.x cap; a 1M-token context is 10**6 blocks of 128 threads. */
    if (rows > 2147483647u) {
        return 0;
    }
    mimo26f_indexer_gather_kernel<<<rows, kThreads, 0, stream>>>(
        blocks, table, table_stride, blocks_count, block_bytes, mla_region_bytes, row_bytes,
        full_layers, block_tokens, req, full_index, rows, kind, out);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}
