// SiLU(gate) * up followed by the per-token 128-group FP8 quantization with UE8M0
// scales, in one kernel.
//
// Bitwise contract: the result equals the two kernels it replaces, applied in sequence:
//   1. SGLang's act_and_mul (elementwise/activation.cuh, SiLU, kRoundActivation = false),
//      built with -use_fast_math: out = bf16(gate / (1 + expf(-gate)) * up) in fp32;
//   2. SGLang's per_token_group_quant_flat (gemm/per_token_group_quant.cuh, bf16 -> fp8 e4m3,
//      group 128, UE8M0 column-major packed scales): amax over the group's bf16 values (at
//      least 1e-10), scale exponent ceil(log2(amax * (1/448))), values multiplied by the
//      exact power of two in bf16, clipped at 448, converted with saturation.
// The activation is spelled exactly as in activation.cuh and this file is compiled with
// -use_fast_math, as that kernel was; the quantization only uses exact bf16 operations and
// float operations on normal values, so the fast-math flags do not change it.
//
// The gate/up input comes in one of two column orders: gate | up (the gate GEMM of the
// release weights), or gate and up interleaved in runs of 8 columns (weights whose gate/up
// rows were interleaved for DeepGEMM's Mega MoE kernel). Only the columns read differ; the
// arithmetic is the same, so both give the same bytes for the same gate and up values.
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <cstdlib>

namespace {
constexpr unsigned kGroup = 128;
constexpr unsigned kVec = 16;                 // bf16 elements per lane
constexpr unsigned kLanes = kGroup / kVec;    // lanes per quantization group
constexpr unsigned kThreads = 256;
constexpr float kMax = 448.0f;
constexpr float kMaxInv = 1.0f / kMax;

__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }

__device__ __forceinline__ int32_t cast_to_ue8m0(float x) {
    const uint32_t u = __float_as_uint(x);
    return static_cast<int32_t>((u >> 23) & 0xFF) + ((u & 0x7FFFFF) != 0);
}

__device__ __forceinline__ float inv_scale_ue8m0(int32_t exp) {
    return __uint_as_float(static_cast<uint32_t>(127 + 127 - exp) << 23);
}

// The quantization runs on fp32 copies of the bf16 values: the absolute maximum, the
// multiplication by an exact power of two and the clip at 448 are exact on such values and
// give what the packed bf16 operations of the original give (including NaN and infinities:
// `fminf` and `__hmin2` both return the non-NaN operand), and the fp8 conversion of a bf16
// pair goes through fp32 in cuda_fp8 as well. `kFp32Product` (negative control only) skips
// the bf16 rounding of the activation, as SGLang's own fused kernel does.
//
// `kInterleaved`: gate column c sits at 16 * (c / 8) + c % 8 of the input row and up 8 past
// it, instead of at c and width + c. A lane's 16 columns start at a multiple of 16, so its
// four 8-column loads stay aligned uint4 loads either way.
template <bool kFp32Product, bool kInterleaved>
__global__ __launch_bounds__(kThreads) void silu_mul_quant(
    const __nv_bfloat16 *__restrict__ input, uint8_t *__restrict__ output,
    uint8_t *__restrict__ scales, unsigned rows, unsigned width, unsigned pitch) {
    const unsigned groups = width / kGroup;
    const unsigned thread = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned group_id = thread / kLanes;  // (row, group) pairs, row major
    const unsigned lane = thread % kLanes;
    const bool active = group_id < rows * groups;
    const unsigned row = active ? group_id / groups : 0;
    const unsigned group = active ? group_id % groups : 0;
    const unsigned column = group * kGroup + lane * kVec;

    float value[kVec];
    float local = 0.0f;
    if (active) {
        const __nv_bfloat16 *gate =
            input + static_cast<size_t>(row) * 2 * width + (kInterleaved ? 2 * column : column);
        const __nv_bfloat16 *up = gate + (kInterleaved ? 8 : width);
        constexpr unsigned kNext = kInterleaved ? 2 : 1;  // uint4 of the next 8 columns
        uint4 g[2], u[2];
        g[0] = reinterpret_cast<const uint4 *>(gate)[0];
        g[1] = reinterpret_cast<const uint4 *>(gate)[kNext];
        u[0] = reinterpret_cast<const uint4 *>(up)[0];
        u[1] = reinterpret_cast<const uint4 *>(up)[kNext];
        const auto *gv = reinterpret_cast<const __nv_bfloat16 *>(g);
        const auto *uv = reinterpret_cast<const __nv_bfloat16 *>(u);
#pragma unroll
        for (unsigned i = 0; i < kVec; ++i) {
            const float gate_f32 = fminf(__bfloat162float(gv[i]), 10.0f);
            const float up_f32 = fminf(fmaxf(__bfloat162float(uv[i]), -10.0f), 10.0f);
            const float product = silu(gate_f32) * up_f32;
            value[i] = kFp32Product ? product : __bfloat162float(__float2bfloat16(product));
            local = fmaxf(local, fabsf(value[i]));
        }
    } else {
#pragma unroll
        for (unsigned i = 0; i < kVec; ++i) value[i] = 0.0f;
    }

    // Maximum across the group's lanes (exact, order free).
#pragma unroll
    for (unsigned mask = kLanes / 2; mask > 0; mask >>= 1)
        local = fmaxf(local, __shfl_xor_sync(0xffffffffu, local, mask, kLanes));
    const float amax = fmaxf(local, 1e-10f);
    const float raw_scale = amax * kMaxInv;
    const int32_t exp = cast_to_ue8m0(raw_scale);
    const float quant_scale = inv_scale_ue8m0(exp);
    if (!active) return;

    uint4 packed;
    auto *out = reinterpret_cast<__nv_fp8x2_storage_t *>(&packed);
#pragma unroll
    for (unsigned i = 0; i < kVec / 2; ++i) {
        const float2 pair = {fminf(value[2 * i] * quant_scale, kMax),
                             fminf(value[2 * i + 1] * quant_scale, kMax)};
        out[i] = __nv_cvt_float2_to_fp8x2(pair, __NV_SATFINITE, __NV_E4M3);
    }
    *reinterpret_cast<uint4 *>(output + static_cast<size_t>(row) * width + column) = packed;
    if (lane == 0) {
        // int32 [groups / 4][pitch] viewed as bytes: word (group / 4), token row, byte group % 4.
        scales[static_cast<size_t>(group / 4) * pitch * 4 + static_cast<size_t>(row) * 4 + group % 4] =
            static_cast<uint8_t>(exp);
    }
}

bool debug_fp32_product() {
    static const bool enabled = [] {
        const char *value = std::getenv("GLM53F_DEBUG_SILU_QUANT_FP32");
        return value && value[0] == '1' && value[1] == '\0';
    }();
    return enabled;
}
}  // namespace

namespace {
template <bool kInterleaved>
cudaError_t launch(cudaStream_t stream, const void *input, void *output, void *scales,
                   unsigned rows, unsigned width) {
    if (!stream || !input || !output || !scales || !rows || !width || width % 512 ||
        reinterpret_cast<uintptr_t>(input) % 16 || reinterpret_cast<uintptr_t>(output) % 16) {
        return cudaErrorInvalidValue;
    }
    const unsigned pitch = (rows + 3) & ~3u;
    const unsigned long long threads = static_cast<unsigned long long>(rows) * (width / kGroup) * kLanes;
    const unsigned blocks = static_cast<unsigned>((threads + kThreads - 1) / kThreads);
    const auto *in = static_cast<const __nv_bfloat16 *>(input);
    auto *out = static_cast<uint8_t *>(output);
    auto *sf = static_cast<uint8_t *>(scales);
    if (debug_fp32_product()) {
        silu_mul_quant<true, kInterleaved><<<blocks, kThreads, 0, stream>>>(in, out, sf, rows, width, pitch);
    } else {
        silu_mul_quant<false, kInterleaved><<<blocks, kThreads, 0, stream>>>(in, out, sf, rows, width, pitch);
    }
    return cudaGetLastError();
}
}  // namespace

// input: [rows, 2 * width] bf16 (gate | up); output: [rows, width] fp8 e4m3; scales: int32
// [width / 512][pitch] UE8M0, pitch = rows rounded up to 4. width must be a multiple of 512.
extern "C" cudaError_t r10_silu_mul_quant(cudaStream_t stream, const void *input, void *output,
                                          void *scales, unsigned rows, unsigned width) {
    return launch<false>(stream, input, output, scales, rows, width);
}

// As r10_silu_mul_quant, with the input's gate and up columns interleaved in runs of 8.
extern "C" cudaError_t r10_silu_mul_quant_interleaved(cudaStream_t stream, const void *input,
                                                      void *output, void *scales, unsigned rows,
                                                      unsigned width) {
    return launch<true>(stream, input, output, scales, rows, width);
}
