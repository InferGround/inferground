/* H3 fmha closure: minimal CUTLASS stand-in for the HOST-side surface.
 *
 * WHY THIS FILE EXISTS (written for the H3 line, not copied from another line)
 *   The upstream trtllm-gen FMHA host closure (fmhaRunner / fmhaKernels /
 *   KernelParams) pulls <cutlass/cutlass.h> and <cutlass/half.h> only for three
 *   scalar storage types used as compile-time dtype tags and C-layout struct
 *   fields: float_e4m3_t, half_t, bfloat16_t. The deep CUTLASS/CUTE device API
 *   (NumericArrayConverter, NamedBarrier, cute tensors, ...) is reached only by
 *   the device-side translation units inside the prebuilt libTrtLlmGen*.a and by
 *   the cubin payloads - neither is recompiled from this tree.
 *
 *   Keeping the three types layout-faithful (single scalar member, no padding)
 *   is what matters: the fields they occupy must stay byte-compatible with what
 *   the cubins expect. Nothing here computes with them.
 *
 *   The H3 line reached this same conclusion independently from the include
 *   contract in KernelParams.h; this file is H3-authored (see PROVENANCE.md).
 */
#pragma once

#include <cstdint>

namespace cutlass
{

// 8-bit FP8 E4M3 storage tag; never computed with on the host path.
struct float_e4m3_t
{
    uint8_t storage;
    float_e4m3_t() = default;
    explicit float_e4m3_t(uint8_t s) : storage(s) {}
};

// 16-bit IEEE half storage tag; conversions are declared only because the
// upstream headers mention them - the host closure never calls them. If a future
// build does call them, implement them explicitly rather than guessing rounding.
struct half_t
{
    uint16_t storage;
    half_t() = default;
    explicit half_t(uint16_t s) : storage(s) {}
    half_t(float f);
    operator float() const;
};

// 16-bit bfloat16 storage tag; same rule as half_t.
struct bfloat16_t
{
    uint16_t storage;
    bfloat16_t() = default;
    explicit bfloat16_t(uint16_t s) : storage(s) {}
    bfloat16_t(float f);
    operator float() const;
};

} // namespace cutlass
