/* e4m3 (OCP fp8 E4M3FN) KV storage codec -------------------------------
 *
 * One storage codec for every quantized KV row in this kernel library (the
 * gqa / dsa / dsv4 paths all reach it through this header): a row is
 * head_dim e4m3 bytes plus one f32 row scale at the tail, row stride
 * head_dim + 4. The scale factors out of both the qk dot and the V
 * accumulation, so decode is a pure code -> f32 map plus one multiply per
 * row. No fp8 hardware is required: on pre-sm_89 devices the conversion falls
 * back to a portable bit-twiddle inside the CUDA header (Pascal included).
 *
 * Two decoders, one numeric contract:
 *   e4m3_dec_common()  portable bit-twiddle + subnormal branch (reference)
 *   ig_e4m3_dec1/4()   __nv_cvt_fp8x2_to_halfraw2, i.e. cvt.rn.f16x2.e4m3x2
 *                      on sm_89+, two codes per instruction
 * Both return the exact f32 value of the code on every finite code, so the
 * hardware path is bit-identical: every finite e4m3 value (|v| <= 448,
 * smallest subnormal 2^-9) is exactly representable in f16 (3-bit mantissa,
 * exponent in [-9, 8] inside f16's [-24, 15]), and widening f16 -> f32 is
 * exact. The two NaN codes (0x7F/0xFF) are the only difference - canonical
 * NaN vs the scalar decoder's 480.0f - and e4m3_enc never emits them: it
 * clamps to 0x7E and maps zero/NaN to 0x00. Both facts are pinned by
 * e4m3_kv_codec_test.cu (host test, no GPU).
 *
 * Load shape: a decode score pass reads one whole row per thread, so a
 * byte-per-element loop touches one 32 B sector per lane (32 sectors per warp
 * instruction) and needs head_dim load instructions. Reading 4-code words
 * instead cuts both the load instructions and those sector requests 4x (a
 * 16 B group per access is expressed too, and stays 16 B aligned via
 * ig_fp8_pre_words(), which never touches a byte outside the row). The value
 * (V) pass keeps the per-lane byte load: its lanes already cover consecutive
 * bytes (one sector per warp instruction), so only the decode cost changes
 * there.
 */
#ifndef DS_E4M3_KV_CODEC_H
#define DS_E4M3_KV_CODEC_H

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <vector_types.h>

/* ---- storage layout + reference decoder -------------------------------- */

/* scalar code -> f32: `e` is the 4-bit exponent, `m` the 3-bit mantissa; a
 * zero exponent means the subnormal band (m * 2^-9), every other code is the
 * normal value 2^(e-7) * (1 + m/8) (the reference's bit assembly equals that
 * exactly, and e == 15 is finite in e4m3fn: 2^8 * (1 + m/8), max 448). */
__device__ __host__ __forceinline__ static float e4m3_dec_common(uint8_t b) {
    const uint32_t e = (b >> 3) & 0xFu;
    const uint32_t m = b & 7u;
    float v;
    if (e == 0) {
        v = (float)m * 0.001953125f; /* m * 2^-9 (subnormals) */
    } else {
        uint32_t bits = ((e + 120u) << 23) | (m << 20);
        float f;
        memcpy(&f, &bits, 4);
        v = f;
    }
    return (b & 0x80u) ? -v : v;
}

/* round-to-nearest-even float -> int, host and device (the device intrinsic
 * is not host callable and e4m3_enc has to run in the host test too). */
__device__ __host__ __forceinline__ static int ig_f2i_rn(float x) {
#if defined(__CUDA_ARCH__)
    return __float2int_rn(x);
#else
    return (int)nearbyintf(x); /* C default rounding mode is RN-even */
#endif
}

/* f32 -> scalar code: 0 and NaN map to +0, +-max clamps to +-448 (0x7E), so
 * 0x7F / 0xFF (e4m3fn NaN) are never stored. Rounding host/device identical:
 * only +, -, *, /, ldexpf and ig_f2i_rn are used. */
__device__ __host__ __forceinline__ static uint8_t e4m3_enc(float x) {
    uint8_t s = 0;
    if (x < 0.0f) { s = 0x80; x = -x; }
    if (!(x > 0.0f)) return s;             /* zero and NaN encode as 0 */
    if (x >= 448.0f) return s | 0x7E;      /* clamp to max finite 448 */
    if (x < 0.0009765625f) {               /* below 2^-10: subnormal/zero */
        int m = ig_f2i_rn(x * 512.0f);
        return m >= 8 ? (s | 0x08) : (s | (uint8_t)m);
    }
    uint32_t u; memcpy(&u, &x, 4);
    int e = (int)(u >> 23) - 127;
    int q = ig_f2i_rn(ldexpf(x, 3 - e)); /* mantissa in [8,16] */
    if (q == 16) { q = 8; e += 1; }
    if (e < -6) {                          /* denormal band 2^-10 .. 2^-6 */
        int m = ig_f2i_rn(ldexpf(x, 9));
        return m >= 8 ? (s | 0x08) : (s | (uint8_t)m);
    }
    if (e > 8) return s | 0x7E;
    return s | (uint8_t)(((e + 7) << 3) | (q - 8));
}

/* ---- hardware decoder (sm_89+) ---------------------------------------- */

/* One packed pair -> two f32, low byte to v[0]. This is NVIDIA's own
 * conversion entry point (cuda_fp8.h): it emits cvt.rn.f16x2.e4m3x2 on
 * sm_89+ and the header's portable bit-twiddle otherwise, with the low byte
 * of the pair landing in the low half of the returned half2 - the same
 * contract the reference decoder follows. The host build runs the portable
 * half, so e4m3_kv_codec_test.cu exercises the real byte -> lane mapping. */
__device__ __host__ __forceinline__ static void ig_e4m3_dec2(uint32_t pair, float *v) {
    const __half2 h =
        __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)pair, __NV_E4M3);
    const float2 f = __half22float2(h);
    v[0] = f.x; /* pair byte 0 */
    v[1] = f.y; /* pair byte 1 */
}

/* one code -> f32. The unused high byte of the pair is a constant zero, not a
 * memory read, so this is safe on the last byte of a row. */
__device__ __host__ __forceinline__ static float ig_e4m3_dec1(uint8_t b) {
    float v[2];
    ig_e4m3_dec2((uint32_t)b, v);
    return v[0];
}

/* four consecutive codes packed in one 4 B word -> v[0..3] (low byte first,
 * matching the ascending-d row order the attention loops sum in). */
__device__ __host__ __forceinline__ static void ig_e4m3_dec4(uint32_t w, float *v) {
    ig_e4m3_dec2(w & 0xFFFFu, v);
    ig_e4m3_dec2(w >> 16, v + 2);
}

/* 4 B / 16 B loads of packed codes: vector loads on the device, memcpy in the
 * host build (the host test executes this file too). */
__device__ __host__ __forceinline__ static uint32_t ig_ld_u32(const void *p) {
#if defined(__CUDA_ARCH__)
    return *(const uint32_t *)p;
#else
    uint32_t w;
    memcpy(&w, p, 4);
    return w;
#endif
}

__device__ __host__ __forceinline__ static void ig_ld_u32x4(const void *p, uint32_t *w) {
#if defined(__CUDA_ARCH__)
    const uint4 v = *(const uint4 *)p;
    w[0] = v.x; w[1] = v.y; w[2] = v.z; w[3] = v.w;
#else
    memcpy(w, p, 16);
#endif
}

/* Number of leading 4-code words to read one word at a time so that the rest
 * of the row starts 16 B aligned (0..3, capped at nw so a short row never
 * runs past its own end). Requires a 4 B aligned row start, which is what
 * every fp8 row is (stride head_dim + 4, head_dim % 4 == 0). */
__device__ __host__ __forceinline__ static uint32_t ig_fp8_pre_words(const void *row, uint32_t nw) {
    const uint32_t mis = (uint32_t)(((uintptr_t)row) & 15u) >> 2; /* 0..3 words */
    const uint32_t pre = mis ? (4u - mis) : 0u;
    return pre < nw ? pre : nw;
}

/* Accumulate one 4-code word into `dot`, ascending d, in exactly the shape
 * the generic loop uses (`dot += sq[d] * v`, one fma per element, no
 * reassociation) so the fp8 score pass stays bit-identical. */
#define DS_FP8_DOT_WORD(W, BASE) do {                                          \
        float v_[4];                                                           \
        ig_e4m3_dec4((W), v_);                                                 \
        dot += sq[(BASE) + 0u] * v_[0];                                        \
        dot += sq[(BASE) + 1u] * v_[1];                                        \
        dot += sq[(BASE) + 2u] * v_[2];                                        \
        dot += sq[(BASE) + 3u] * v_[3];                                        \
    } while (0)

/* Score-pass dot of one fp8 row against one query row: bit-identical to
 * `for (d = 0; d < head_dim; d++) dot += sq[d] * e4m3_dec_common(row[d]);`
 * but with 4-code words, 16-code vector loads after the alignment prefix,
 * and two hardware converts per 4 codes. Falls back to the scalar map when
 * the row is not 4 B aligned. Reads nothing outside the row. */
__device__ __host__ __forceinline__ static float ig_gqa_kdot_fp8(
        const void *row_void, const float *sq, uint32_t head_dim) {
    const uint8_t *row = (const uint8_t *)row_void;
    float dot = 0.0f;
    uint32_t d = 0;
    if ((((uintptr_t)row) & 3u) == 0u) {
        const uint32_t nw = head_dim >> 2; /* whole 4-code words */
        uint32_t i = ig_fp8_pre_words(row, nw);
        for (uint32_t k = 0; k < i; k++) {
            DS_FP8_DOT_WORD(ig_ld_u32(row + ((uint64_t)k << 2)), (k << 2));
        }
        for (uint32_t g = (nw - i) >> 2; g != 0u; g--) {
            uint32_t w4[4];
            ig_ld_u32x4(row + ((uint64_t)i << 2), w4);
            DS_FP8_DOT_WORD(w4[0], ((i + 0u) << 2));
            DS_FP8_DOT_WORD(w4[1], ((i + 1u) << 2));
            DS_FP8_DOT_WORD(w4[2], ((i + 2u) << 2));
            DS_FP8_DOT_WORD(w4[3], ((i + 3u) << 2));
            i += 4u;
        }
        for (; i < nw; i++) {
            DS_FP8_DOT_WORD(ig_ld_u32(row + ((uint64_t)i << 2)), (i << 2));
        }
        d = nw << 2;
    }
    for (; d < head_dim; d++) dot += sq[d] * ig_e4m3_dec1(row[d]);
    return dot;
}

#undef DS_FP8_DOT_WORD

#endif /* DS_E4M3_KV_CODEC_H */
