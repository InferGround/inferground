/* cuda_bf16.h stub (syntax-check only, see cuda_runtime.h header note).
 * The conversions are REAL round-to-nearest-even software bf16 (not
 * no-ops): g++ -fsyntax-only never runs them, but the k2v4 sandbox
 * probe links glue TUs against a CPU kernel emulation and needs
 * faithful host-side quantization. */
#pragma once

#include <cstring>

struct __nv_bfloat16 {
    unsigned short __x;
};

struct __nv_bfloat162 {
    __nv_bfloat16 x, y;
};

static inline __nv_bfloat16 __float2bfloat16_rn(float f)
{
    unsigned int u;
    std::memcpy(&u, &f, 4);
    /* round to nearest even on the truncated 16 low bits */
    unsigned int const rounding_bias = 0x7fffu + ((u >> 16) & 1u);
    u += rounding_bias;
    __nv_bfloat16 h;
    h.__x = (unsigned short)(u >> 16);
    return h;
}

static inline float __bfloat162float(__nv_bfloat16 h)
{
    unsigned int const u = (unsigned int)h.__x << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
