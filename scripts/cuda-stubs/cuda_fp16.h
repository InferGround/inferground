/* cuda_fp16.h stub (syntax-check only, see cuda_runtime.h header note).
 * No-op round trips: g++ -fsyntax-only never runs them. */
#pragma once

struct __half {
    unsigned short __x;
};

struct __half2 {
    __half x, y;
};

static inline __half __float2half_rn(float f)
{
    (void)f;
    __half h;
    h.__x = 0;
    return h;
}

static inline float __half2float(__half h)
{
    (void)h;
    return 0.0f;
}
