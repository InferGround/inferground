/* ds-fmha shim: minimal stand-in for <cutlass/cutlass.h> + <cutlass/half.h>
 * covering only the host-side surface the fmhaRunner/fmhaKernels closure
 * needs (KernelParams.h's TLLM_ENABLE_CUDA branch pulls these headers for
 * three scalar storage types: cutlass::float_e4m3_t / half_t / bfloat16_t,
 * used as compile-time dtype tags and C-layout struct fields).
 *
 * The full trtllm-gen device headers under trtllm/dev/ also include cutlass,
 * but those are consumed only by the prebuilt libTrtLlmGenFmhaLib.a objects
 * and the cubin payloads - never recompiled from this tree - so the deep
 * cutlass API surface (NumericArrayConverter, arch::NamedBarrier, cute
 * tensors) is not needed here. Layout-faithful scalar types keep the
 * KernelParams struct byte-compatible with what the cubins expect.
 */
#pragma once

#include <cstdint>

namespace cutlass
{

// 8-bit IEEE FP4 (E2M1); storage-only in the host closure.
struct float_e4m3_t
{
    uint8_t storage;
    float_e4m3_t() = default;
    explicit float_e4m3_t(uint8_t s) : storage(s) {}
};

// 16-bit IEEE half; storage-only in the host closure.
struct half_t
{
    uint16_t storage;
    half_t() = default;
    explicit half_t(uint16_t s) : storage(s) {}
    half_t(float f);
    operator float() const;
};

// 16-bit bfloat; storage-only in the host closure.
struct bfloat16_t
{
    uint16_t storage;
    bfloat16_t() = default;
    explicit bfloat16_t(uint16_t s) : storage(s) {}
    bfloat16_t(float f);
    operator float() const;
};

} // namespace cutlass
