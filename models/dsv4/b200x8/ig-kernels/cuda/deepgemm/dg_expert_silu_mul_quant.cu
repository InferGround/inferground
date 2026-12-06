/* ROUTE-E0 stage-2 P2: fused silu-mul-fp8-quant kernel (cell-4 item 5 merge).
 *
 * Mechanism baseline: vLLM persistent_masked_m_silu_mul_quant /
 * silu_mul_fp8_quant_deep_gemm_kernel (Apache-2.0), ported as a plain C ABI
 * kernel compiled by nvcc (no DeepJIT, no torch). Numeric contract (bit-exact
 * against dg_expert_moe_common.h fused_twin on finite inputs):
 *   - silu(gate) in fp32, rounded to bf16; product with up rounded to bf16;
 *   - scale rule = ig_fp8_act_quant.cu fp8_scale_byte (smallest power-of-two
 *     E8M0 with scale >= amax / 448, clamp [0,254], amax <= 0 -> 127) over the
 *     128-row tile of one expert per 128-K-block -- the tile-replicated form
 *     the pinned masked launcher reads for gran_k_a = 128;
 *   - values clipped to [-448, 448] before the E4M3 round (__NV_SATFINITE);
 *   - packed UE8M0 output in the pack_sf word layout (word p*T + t carries the
 *     K-run 4p..4p+3 of token row t, little-endian).
 *
 * Grid is (packed_sf_k, E): one block owns one packed scale word, i.e. four
 * K-tiles of one expert, so every output word is written by exactly one block
 * and needs no atomics. Empty experts (count 0) emit all-zero y_q and byte
 * 127 everywhere, never garbage.
 *
 * English-only code (gate: scripts/check-code-english.sh).
 */
#include "deep_gemm_expert_moe.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace {

constexpr float kE4m3Max = 448.0f;
constexpr int kBlock = 128;
/* DSV4 clamped-silu bounds, identical to ig_kernels.cu ig_glu op 3
 * (DS4_SWIGLU_CLAMP_EXP: gate one-sided to 10, up to +-10). */
constexpr float kActClamp = 10.0f;

/* act_op: 0 = plain silu (swiglu), 3 = deepseek4 clamped silu (the engine's
 * decode activation). Any other op is rejected by the entry point, so a new
 * activation can never be silently mapped onto the wrong formula. */
__device__ __forceinline__ float dg_silu_mul(float g, float u, int act_op) {
    if (act_op == 3) {
        g = fminf(g, kActClamp);
        u = fminf(fmaxf(u, -kActClamp), kActClamp);
    }
    /* silu is rounded to bf16, then multiplied by the (clamped) up branch;
     * the caller rounds the product. This is the fused-twin contract. */
    const float silu = __float2bfloat16_rn(g / (1.0f + __expf(-g)));
    return silu * u;
}

/* Exact ceil(log2(target)) for target > 0 -- verbatim from
 * ig_fp8_act_quant.cu, so the fused quantiser and the engine's standalone
 * quantiser share one scale rule. */
__device__ __forceinline__ int fp8_ceil_log2(float target) {
    const uint32_t bits = __float_as_uint(target);
    const int exp = static_cast<int>((bits >> 23) & 0xFFu);
    const uint32_t mant = bits & 0x7FFFFFu;
    if (exp == 0) {
        const int p = 31 - __clz(mant);
        return (mant == (1u << p)) ? (p - 149) : (p - 148);
    }
    return (mant == 0u) ? (exp - 127) : (exp - 126);
}

__device__ __forceinline__ int fp8_scale_byte(float amax) {
    if (!(amax > 0.0f))
        return 127;
    const float target = __fdiv_rn(amax, kE4m3Max);
    int e = fp8_ceil_log2(target) + 127;
    if (e < 0)
        e = 0;
    if (e > 254)
        e = 254;
    return e;
}

__device__ __forceinline__ float fp8_e8m0_to_f32(int byte) {
    if (byte == 0)
        return __uint_as_float(0x00400000u);   /* 2^-127 subnormal */
    return __uint_as_float(static_cast<uint32_t>(byte) << 23);
}

/* One block = (packed scale word p, expert g): the four K-tiles 4p..4p+3 of
 * expert g. Phase 1 reduces the tile amax over the valid rows, phase 2
 * quantises and writes the fp8 values plus the one packed scale word the
 * block owns. */
__global__ void dg_silu_mul_fp8_quant_kernel(
    const __nv_bfloat16* __restrict__ input, const int* __restrict__ counts,
    uint8_t* __restrict__ y_q, uint32_t* __restrict__ y_s,
    int t, int h, int packed_sf_k, int act_op) {
    const int g = blockIdx.y;
    const int p = blockIdx.x;
    const int tid = threadIdx.x;
    const int sf_k = h / kBlock;
    const int tile_base = p * 4;
    const int tiles = min(4, sf_k - tile_base);
    const int cnt_raw = counts[g];
    const int cnt = min(max(cnt_raw, 0), t);

    uint32_t word = 0;
    for (int j = 0; j < tiles; ++j) {
        const int kt = tile_base + j;
        /* ---- phase 1: tile amax over valid rows ---- */
        float amax = 0.0f;
        for (int idx = tid; idx < cnt * kBlock; idx += blockDim.x) {
            const int r = idx >> 7;
            const int c = idx & (kBlock - 1);
            const __nv_bfloat16 gv = input[((size_t)g * t + r) * 2 * h + kt * kBlock + c];
            const __nv_bfloat16 uv = input[((size_t)g * t + r) * 2 * h + h + kt * kBlock + c];
            const float gf = __bfloat162float(gv);
            const float uf = __bfloat162float(uv);
            const float res = __float2bfloat16_rn(dg_silu_mul(gf, uf, act_op));
            const float a = fabsf(res);
            if (a > amax)
                amax = a;
        }
        __shared__ float sred[kBlock];
        sred[tid] = amax;
        __syncthreads();
        for (int s = kBlock / 2; s > 0; s >>= 1) {
            if (tid < s)
                sred[tid] = fmaxf(sred[tid], sred[tid + s]);
            __syncthreads();
        }
        const int byte = fp8_scale_byte(sred[0]);
        word |= static_cast<uint32_t>(byte) << (j * 8);
        const float scale = fp8_e8m0_to_f32(byte);

        /* ---- phase 2: quantise valid rows, zero the padding rows ---- */
        for (int idx = tid; idx < t * kBlock; idx += blockDim.x) {
            const int r = idx >> 7;
            const int c = idx & (kBlock - 1);
            uint8_t q = 0;
            if (r < cnt) {
                const __nv_bfloat16 gv = input[((size_t)g * t + r) * 2 * h + kt * kBlock + c];
                const __nv_bfloat16 uv = input[((size_t)g * t + r) * 2 * h + h + kt * kBlock + c];
                const float gf = __bfloat162float(gv);
                const float uf = __bfloat162float(uv);
                float res = __float2bfloat16_rn(dg_silu_mul(gf, uf, act_op));
                if (res > kE4m3Max)
                    res = kE4m3Max;
                if (res < -kE4m3Max)
                    res = -kE4m3Max;
                q = __nv_cvt_float_to_fp8(res / scale, __NV_SATFINITE, __NV_E4M3);
            }
            y_q[((size_t)g * t + r) * h + kt * kBlock + c] = q;
        }
    }
    /* The packed word: one writer per (g, p), so no atomics are needed.
     * P-major, exactly dg_expert::pack_sf(mn=t, gran_mn=128): word
     * p*t + r of expert g, i.e. y_s[g*t*packed + p*t + r]. The masked
     * launcher builds its SF TMA descriptor from the tensor's last stride
     * (make_tma_sf_desc: gmem_outer_stride = sfa.stride(-1) must be >= the
     * aligned mn), so a row-major word here would either be rejected by
     * that assert or read every token with another token's scale. */
    for (int r = tid; r < t; r += kBlock)
        y_s[(size_t)g * t * packed_sf_k + (size_t)p * t + r] = word;
}

/* Stage-2 W2 (IG_EXPERT_FUSE_PASS=1): single-pass real-row form of the fused
 * silu-mul-fp8-quant kernel.
 *
 * dg_silu_mul_fp8_quant_kernel evaluates the activation TWICE per element: the
 * tile amax has to be known before any row can be quantised, so phase 1 walks
 * the tile for the exponent and phase 2 walks it again to emit bytes; it also
 * walks all T rows of the tile, of which only `counts[g]` are real. This kernel
 * keeps the tile amax, the per-element formula, the rounding, the scale rule
 * and the packed UE8M0 word byte for byte, and changes only the loop shape:
 *   - the bf16-rounded activation of the valid rows is computed ONCE and cached
 *     in shared memory (128 rows x 128 K values of bf16 = 32 KiB, within the
 *     static shared budget), so the elementwise pass happens once;
 *   - no padded row is read or written (the masked contract leaves them
 *     unconstrained and the engine never reads past masked_m).
 * A count above 128 rows cannot fit the cache and keeps the legacy recompute
 * form: same bytes, only the elementwise pass is repeated.
 */
__global__ void dg_silu_mul_fp8_quant_real_kernel(
    const __nv_bfloat16* __restrict__ input, const int* __restrict__ counts,
    uint8_t* __restrict__ y_q, uint32_t* __restrict__ y_s,
    int t, int h, int packed_sf_k, int act_op) {
    __shared__ float sred[kBlock];
    __shared__ __nv_bfloat16 cache[kBlock][kBlock];
    const int g = blockIdx.y;
    const int p = blockIdx.x;
    const int tid = threadIdx.x;
    const int sf_k = h / kBlock;
    const int tile_base = p * 4;
    const int tiles = min(4, sf_k - tile_base);
    const int cnt_raw = counts[g];
    const int cnt = min(max(cnt_raw, 0), t);
    const bool fused = cnt <= kBlock;

    uint32_t word = 0;
    for (int j = 0; j < tiles; ++j) {
        const int kt = tile_base + j;
        /* ---- phase 1: tile amax over the valid rows ---- */
        float amax = 0.0f;
        if (fused) {
            for (int idx = tid; idx < cnt * kBlock; idx += blockDim.x) {
                const int r = idx >> 7;
                const int c = idx & (kBlock - 1);
                const __nv_bfloat16 gv = input[((size_t)g * t + r) * 2 * h + kt * kBlock + c];
                const __nv_bfloat16 uv =
                    input[((size_t)g * t + r) * 2 * h + h + kt * kBlock + c];
                const __nv_bfloat16 res = __float2bfloat16_rn(
                    dg_silu_mul(__bfloat162float(gv), __bfloat162float(uv), act_op));
                cache[r][c] = res;
                const float a = fabsf(__bfloat162float(res));
                if (a > amax)
                    amax = a;
            }
        } else {
            for (int idx = tid; idx < cnt * kBlock; idx += blockDim.x) {
                const int r = idx >> 7;
                const int c = idx & (kBlock - 1);
                const __nv_bfloat16 gv = input[((size_t)g * t + r) * 2 * h + kt * kBlock + c];
                const __nv_bfloat16 uv =
                    input[((size_t)g * t + r) * 2 * h + h + kt * kBlock + c];
                const float res = __float2bfloat16_rn(
                    dg_silu_mul(__bfloat162float(gv), __bfloat162float(uv), act_op));
                const float a = fabsf(res);
                if (a > amax)
                    amax = a;
            }
        }
        sred[tid] = amax;
        __syncthreads();
        for (int s = kBlock / 2; s > 0; s >>= 1) {
            if (tid < s)
                sred[tid] = fmaxf(sred[tid], sred[tid + s]);
            __syncthreads();
        }
        const int byte = fp8_scale_byte(sred[0]);
        word |= static_cast<uint32_t>(byte) << (j * 8);
        const float scale = fp8_e8m0_to_f32(byte);

        /* ---- phase 2: quantise the valid rows (from the cache when fused) ---- */
        for (int idx = tid; idx < cnt * kBlock; idx += blockDim.x) {
            const int r = idx >> 7;
            const int c = idx & (kBlock - 1);
            float res;
            if (fused) {
                res = __bfloat162float(cache[r][c]);
            } else {
                const __nv_bfloat16 gv =
                    input[((size_t)g * t + r) * 2 * h + kt * kBlock + c];
                const __nv_bfloat16 uv =
                    input[((size_t)g * t + r) * 2 * h + h + kt * kBlock + c];
                res = __float2bfloat16_rn(
                    dg_silu_mul(__bfloat162float(gv), __bfloat162float(uv), act_op));
            }
            if (res > kE4m3Max)
                res = kE4m3Max;
            if (res < -kE4m3Max)
                res = -kE4m3Max;
            y_q[((size_t)g * t + r) * h + kt * kBlock + c] =
                __nv_cvt_float_to_fp8(res / scale, __NV_SATFINITE, __NV_E4M3);
        }
        __syncthreads();
    }
    /* Packed word: one writer per (g, p), the same p-major layout as the legacy
     * kernel, replicated into every row of the expert's T-row tile. */
    for (int r = tid; r < t; r += kBlock)
        y_s[(size_t)g * t * packed_sf_k + (size_t)p * t + r] = word;
}

}  // namespace

extern "C" int dg_expert_fused_silu_mul_quant_real(const void* input,
                                                   const void* tokens_per_expert,
                                                   void* y_q, void* y_s, int32_t e,
                                                   int32_t t, int32_t h, int32_t act_op,
                                                   void* stream) {
    const char* sw = std::getenv("DS_EXPERT_DG");
    if (sw == nullptr || std::strcmp(sw, "1") != 0)
        return DG_ERR_EXPERT_DG_DISABLED;
    if (input == nullptr || tokens_per_expert == nullptr || y_q == nullptr || y_s == nullptr)
        return DG_ERR_ARG;
    if (e < 1 || t < 1 || t % 4 != 0 || h < kBlock || h % kBlock != 0)
        return DG_ERR_ARG;
    if (act_op != 0 && act_op != 3)
        return DG_ERR_ARG;
    const int sf_k = h / kBlock;
    const int packed_sf_k = (sf_k + 3) / 4;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (st == nullptr)
        st = cudaStreamPerThread;
    dim3 grid(packed_sf_k, e);
    dg_silu_mul_fp8_quant_real_kernel<<<grid, kBlock, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(input),
        reinterpret_cast<const int*>(tokens_per_expert), reinterpret_cast<uint8_t*>(y_q),
        reinterpret_cast<uint32_t*>(y_s), t, h, packed_sf_k, act_op);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
        return DG_ERR_RUNTIME;
    return DG_OK;
}

extern "C" int dg_expert_fused_silu_mul_quant(const void* input,
                                              const void* tokens_per_expert, void* y_q,
                                              void* y_s, int32_t e, int32_t t, int32_t h,
                                              int32_t act_op, void* stream) {
    const char* sw = std::getenv("DS_EXPERT_DG");
    if (sw == nullptr || std::strcmp(sw, "1") != 0)
        return DG_ERR_EXPERT_DG_DISABLED;
    if (input == nullptr || tokens_per_expert == nullptr || y_q == nullptr || y_s == nullptr)
        return DG_ERR_ARG;
    if (e < 1 || t < 1 || t % 4 != 0 || h < kBlock || h % kBlock != 0)
        return DG_ERR_ARG;
    if (act_op != 0 && act_op != 3)
        return DG_ERR_ARG;
    /* No cudaFree(nullptr) device probe here: the engine runs this kernel
     * inside the whole-step decode CUDA graph, and a per-call runtime call is
     * one capture-validity question too many. A missing device surfaces as a
     * launch error in cudaGetLastError below anyway. */
    const int sf_k = h / kBlock;
    const int packed_sf_k = (sf_k + 3) / 4;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (st == nullptr)
        st = cudaStreamPerThread;
    dim3 grid(packed_sf_k, e);
    dg_silu_mul_fp8_quant_kernel<<<grid, kBlock, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(input),
        reinterpret_cast<const int*>(tokens_per_expert), reinterpret_cast<uint8_t*>(y_q),
        reinterpret_cast<uint32_t*>(y_s), t, h, packed_sf_k, act_op);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
        return DG_ERR_RUNTIME;
    return DG_OK;
}
