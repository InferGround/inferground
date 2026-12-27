// SPDX-License-Identifier: Apache-2.0
// GLM-5.3-Flash masked 3D SiLU-and-mul with swiglu_limit=10.0 + 128-group UE8M0 FP8 quantization
// for decode MoE (`libactivation_quant.so`, symbol `__tvm_ffi_per_token_group_quant`).
//
// Input:  gate_up [E, M, 2*W] BF16 (gate = 0..W, up = W..2W)
// Output: act_fp8 [E, M, W] FP8 E4M3
//         act_sf  [E, M, W/512] int32 with strides [M*(W/512), 1, M] (UE8M0 column-major packed)
// Mask:   masked_m [E] int32 (rows >= masked_m[e] are skipped)

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime_api.h>
#include <stdint.h>

#include "tvm_ffi_c_api.h"

extern "C" void *TVMFFIEnvGetStream(int32_t device_type, int32_t device_id);

namespace {
constexpr unsigned kGroup = 128;
constexpr unsigned kVec = 16;
constexpr unsigned kLanes = kGroup / kVec;  // 8 lanes per 128-element group
constexpr unsigned kThreads = 256;          // 32 groups per block
constexpr float kMax = 448.0f;
constexpr float kMaxInv = 1.0f / kMax;
constexpr float kSwigluLimit = 10.0f;

__device__ __forceinline__ float silu_f32(float x) { return x / (1.0f + expf(-x)); }

__device__ __forceinline__ int32_t cast_to_ue8m0(float x) {
    const uint32_t u = __float_as_uint(x);
    return static_cast<int32_t>((u >> 23) & 0xFF) + ((u & 0x7FFFFF) != 0);
}

__device__ __forceinline__ float inv_scale_ue8m0(int32_t exp) {
    return __uint_as_float(static_cast<uint32_t>(127 + 127 - exp) << 23);
}

__global__ __launch_bounds__(kThreads) void masked_silu_mul_quant_clamped(
    const __nv_bfloat16 *__restrict__ input,
    uint8_t *__restrict__ output,
    uint8_t *__restrict__ scales,
    const int32_t *__restrict__ masked_m,
    unsigned max_m,
    unsigned width) {
    const unsigned expert = blockIdx.y;
    const unsigned active_rows = static_cast<unsigned>(masked_m[expert]);
    const unsigned groups_per_row = width / kGroup;
    const unsigned thread = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned group_id = thread / kLanes;
    const unsigned lane = thread % kLanes;
    const unsigned row = group_id / groups_per_row;
    const unsigned group = group_id % groups_per_row;
    const bool active = row < active_rows && row < max_m;
    const unsigned column = group * kGroup + lane * kVec;

    float value[kVec];
    float local = 0.0f;
    if (active) {
        const size_t row_base = (static_cast<size_t>(expert) * max_m + row) * (2 * width);
        const __nv_bfloat16 *gate = input + row_base + column;
        const __nv_bfloat16 *up = gate + width;
        uint4 g[2], u[2];
        g[0] = reinterpret_cast<const uint4 *>(gate)[0];
        g[1] = reinterpret_cast<const uint4 *>(gate)[1];
        u[0] = reinterpret_cast<const uint4 *>(up)[0];
        u[1] = reinterpret_cast<const uint4 *>(up)[1];
        const auto *gv = reinterpret_cast<const __nv_bfloat16 *>(g);
        const auto *uv = reinterpret_cast<const __nv_bfloat16 *>(u);
#pragma unroll
        for (unsigned i = 0; i < kVec; ++i) {
            const float gf = fminf(__bfloat162float(gv[i]), kSwigluLimit);
            const float uf = fminf(fmaxf(__bfloat162float(uv[i]), -kSwigluLimit), kSwigluLimit);
            const float prod = silu_f32(gf) * uf;
            value[i] = __bfloat162float(__float2bfloat16(prod));
            local = fmaxf(local, fabsf(value[i]));
        }
    } else {
#pragma unroll
        for (unsigned i = 0; i < kVec; ++i) value[i] = 0.0f;
    }

#pragma unroll
    for (unsigned mask = kLanes / 2; mask > 0; mask >>= 1) {
        local = fmaxf(local, __shfl_xor_sync(0xffffffffu, local, mask, kLanes));
    }
    const float amax = fmaxf(local, 1e-10f);
    const int32_t exp = cast_to_ue8m0(amax * kMaxInv);
    const float quant_scale = inv_scale_ue8m0(exp);
    if (!active) return;

    uint4 packed;
    auto *out = reinterpret_cast<__nv_fp8x2_storage_t *>(&packed);
#pragma unroll
    for (unsigned i = 0; i < kVec / 2; ++i) {
        const float2 pair = {
            fminf(fmaxf(value[2 * i] * quant_scale, -kMax), kMax),
            fminf(fmaxf(value[2 * i + 1] * quant_scale, -kMax), kMax),
        };
        out[i] = __nv_cvt_float2_to_fp8x2(pair, __NV_SATFINITE, __NV_E4M3);
    }
    const size_t out_base = (static_cast<size_t>(expert) * max_m + row) * width + column;
    *reinterpret_cast<uint4 *>(output + out_base) = packed;
    if (lane == 0) {
        const size_t words = groups_per_row / 4;
        const size_t expert_scale_bytes = static_cast<size_t>(expert) * max_m * words * 4;
        const size_t sf_off = expert_scale_bytes +
                              static_cast<size_t>(group / 4) * max_m * 4 +
                              static_cast<size_t>(row) * 4 + (group % 4);
        scales[sf_off] = static_cast<uint8_t>(exp);
    }
}
}  // namespace

extern "C" int __tvm_ffi_per_token_group_quant(
    void * /*handle*/, const TVMFFIAny *args, int32_t num_args, TVMFFIAny * /*result*/) {
    if (!args || num_args != 5) return -1;
    const auto *in = static_cast<const DLTensor *>(args[0].v_ptr);
    const auto *out = static_cast<const DLTensor *>(args[1].v_ptr);
    const auto *sf = static_cast<const DLTensor *>(args[2].v_ptr);
    const auto *mask = static_cast<const DLTensor *>(args[3].v_ptr);
    if (!in || !out || !sf || !mask || in->ndim != 3 || out->ndim != 3) return -2;
    const unsigned experts = static_cast<unsigned>(out->shape[0]);
    const unsigned max_m = static_cast<unsigned>(out->shape[1]);
    const unsigned width = static_cast<unsigned>(out->shape[2]);
    if (width == 0 || (width % 512) != 0 || in->shape[2] != static_cast<int64_t>(2 * width)) {
        return -3;
    }
    void *raw_stream = TVMFFIEnvGetStream(kDLCUDA, in->device.device_id);
    const unsigned total_groups = max_m * (width / kGroup);
    const unsigned groups_per_block = kThreads / kLanes;
    const dim3 grid((total_groups + groups_per_block - 1) / groups_per_block, experts, 1);
    masked_silu_mul_quant_clamped<<<grid, kThreads, 0, static_cast<cudaStream_t>(raw_stream)>>>(
        static_cast<const __nv_bfloat16 *>(in->data),
        static_cast<uint8_t *>(out->data),
        static_cast<uint8_t *>(sf->data),
        static_cast<const int32_t *>(mask->data),
        max_m,
        width);
    return cudaPeekAtLastError() == cudaSuccess ? 0 : -4;
}
