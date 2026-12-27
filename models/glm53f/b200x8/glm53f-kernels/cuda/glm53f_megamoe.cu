// Mega MoE on the verify path: the shared expert's input scales.
//
// DeepGEMM's Mega MoE kernel reads the shared expert's activations from the same symmetric
// buffer rows that mega_moe_pre_dispatch fills for dispatch (`x`), but it reads their UE8M0
// scales from a separate region, paged by BLOCK_M and transposed 4x32 within every 128 rows
// for UTCCP. pre_dispatch writes only the token-major `x_sf`; this kernel copies those words
// into the shared region. It moves data only: no value is changed.
//
//   source       x_sf[token * words + word]
//   destination  shared_sf[word * sf_rows + rows_table[token]]
//
// The row table comes from the host (glm53f_kernels::glm53f::megamoe::shared_sf_rows), so the
// kernel and the host tests use one index function. One warp copies one token.
#include <cstdint>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>

namespace {

constexpr unsigned kWarpsPerBlock = 4;

__device__ __forceinline__ float megamoe_e4m3_to_f32(uint8_t bits) {
    const uint32_t sign = (bits >> 7) & 1u;
    const uint32_t exp = (bits >> 3) & 0xFu;
    const uint32_t man = bits & 0x7u;
    float mag;
    if (exp == 0u) {
        mag = static_cast<float>(man) * 0x1p-9f;
    } else if (exp == 15u && man == 7u) {
        mag = __uint_as_float(0x7fc00000u);
    } else {
        mag = (1.0f + static_cast<float>(man) * 0.125f) * __uint_as_float((exp + 120u) << 23);
    }
    return sign ? -mag : mag;
}

__device__ __forceinline__ uint32_t megamoe_interleaved_src_row(uint32_t dst_row, uint32_t rows) {
    const uint32_t run = dst_row >> 4;
    const uint32_t half = (dst_row >> 3) & 1u;
    const uint32_t i = dst_row & 7u;
    return half * (rows >> 1) + (run << 3) + i;
}

__device__ __forceinline__ uint32_t megamoe_utccp_dst_row(uint32_t logical_row) {
    return (logical_row & ~127u) + (logical_row & 31u) * 4u + ((logical_row >> 5) & 3u);
}

// Requantize one checkpoint block-FP8 matrix (`src_w [rows, cols]` E4M3 + `src_scales [rows/128, cols/128]`
// FP32) directly into SM100 Mega MoE MXFP8 layout: 1x32 UE8M0 scales packed 4-to-u32 in UTCCP row order
// (`[cols/128, rows]`) and E4M3 weights (optionally 8-row gate/up interleaved). One warp handles one
// (dst_row, 128-col word) tile (four 32-element MXFP8 groups).
__global__ __launch_bounds__(kWarpsPerBlock * 32) void pack_mxfp8_1x32_kernel(
    const uint8_t *__restrict__ src_w, const float *__restrict__ src_scales,
    uint8_t *__restrict__ dst_w, uint32_t *__restrict__ dst_mega_scales, uint32_t rows,
    uint32_t cols, int interleave) {
    const uint32_t words = cols >> 7;
    const uint32_t total_warps = rows * words;
    const uint32_t warp_id = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
    if (warp_id >= total_warps) return;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t dst_row = warp_id / words;
    const uint32_t word = warp_id - dst_row * words;
    const uint32_t src_row = interleave ? megamoe_interleaved_src_row(dst_row, rows) : dst_row;

    const float s128 = src_scales[static_cast<size_t>(src_row >> 7) * words + word];
    const uint8_t *src_line = src_w + static_cast<size_t>(src_row) * cols + static_cast<size_t>(word) * 128u;
    uint8_t *dst_line = dst_w + static_cast<size_t>(dst_row) * cols + static_cast<size_t>(word) * 128u;

    uint32_t packed_word = 0u;
#pragma unroll
    for (uint32_t sg = 0u; sg < 4u; ++sg) {
        const uint32_t off = sg * 32u + lane;
        const float val = megamoe_e4m3_to_f32(src_line[off]) * s128;
        float amax = fabsf(val);
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
        }
        const float amax_clamped = fmaxf(amax, 1e-12f);
        // Exact IEEE-754 division and exponent-bit ceiling (immune to --use_fast_math).
        const float ratio = __fdiv_rn(amax_clamped, 448.0f);
        const uint32_t bits = __float_as_uint(ratio);
        int exp = static_cast<int>((bits >> 23) & 0xFFu);
        if ((bits & 0x7FFFFFu) != 0u) {
            exp += 1;
        }
        const uint32_t sb = static_cast<uint32_t>(exp < 1 ? 1 : (exp > 253 ? 253 : exp));
        const float inv_scale = __uint_as_float((254u - sb) << 23);
        const uint8_t q = static_cast<uint8_t>(
            __nv_cvt_float_to_fp8(val * inv_scale, __NV_SATFINITE, __NV_E4M3));
        dst_line[off] = q;
        packed_word |= (sb << (8u * sg));
    }

    if (lane == 0u) {
        const uint32_t utccp_r = megamoe_utccp_dst_row(dst_row);
        dst_mega_scales[static_cast<size_t>(word) * rows + utccp_r] = packed_word;
    }
}

__global__ __launch_bounds__(kWarpsPerBlock * 32) void shared_sf_kernel(
    const int32_t *__restrict__ x_sf, int32_t *__restrict__ shared_sf,
    const uint32_t *__restrict__ rows_table, unsigned tokens, unsigned words,
    unsigned sf_rows) {
    // Programmatic dependent launch: wait for pre_dispatch's writes, and let the Mega MoE
    // kernel start its prologue (it waits for this grid before reading the buffer).
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;");
    const unsigned token = blockIdx.x * kWarpsPerBlock + threadIdx.x / 32;
    if (token >= tokens) return;
    const unsigned lane = threadIdx.x % 32;
    const unsigned row = rows_table[token];
    const int32_t *source = x_sf + static_cast<size_t>(token) * words;
    for (unsigned word = lane; word < words; word += 32)
        shared_sf[static_cast<size_t>(word) * sf_rows + row] = source[word];
}

}  // namespace

extern "C" int glm53f_megamoe_shared_sf(const void *x_sf, void *shared_sf, const void *rows_table,
                                       unsigned tokens, unsigned words, unsigned sf_rows,
                                       void *stream) {
    if (!x_sf || !shared_sf || !rows_table || !stream || tokens == 0 || words == 0 ||
        sf_rows < tokens)
        return cudaErrorInvalidValue;
    cudaLaunchAttribute pdl{};
    pdl.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    pdl.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3((tokens + kWarpsPerBlock - 1) / kWarpsPerBlock);
    config.blockDim = dim3(kWarpsPerBlock * 32);
    config.dynamicSmemBytes = 0;
    config.stream = static_cast<cudaStream_t>(stream);
    config.attrs = &pdl;
    config.numAttrs = 1;
    return cudaLaunchKernelEx(&config, shared_sf_kernel, static_cast<const int32_t *>(x_sf),
                              static_cast<int32_t *>(shared_sf),
                              static_cast<const uint32_t *>(rows_table), tokens, words, sf_rows);
}

extern "C" int glm53f_megamoe_pack_1x32(const void *src_w, const void *src_scales, void *dst_w,
                                        void *dst_mega_scales, unsigned rows, unsigned cols,
                                        int interleave, void *stream) {
    if (!src_w || !src_scales || !dst_w || !dst_mega_scales || !stream || rows == 0 ||
        cols == 0 || (rows % 128u) != 0u || (cols % 128u) != 0u) {
        return cudaErrorInvalidValue;
    }
    const uint32_t total_warps = rows * (cols >> 7);
    const unsigned blocks = (total_warps + kWarpsPerBlock - 1u) / kWarpsPerBlock;
    pack_mxfp8_1x32_kernel<<<blocks, kWarpsPerBlock * 32u, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint8_t *>(src_w), static_cast<const float *>(src_scales),
        static_cast<uint8_t *>(dst_w), static_cast<uint32_t *>(dst_mega_scales), rows, cols,
        interleave ? 1 : 0);
    return static_cast<int>(cudaPeekAtLastError());
}
