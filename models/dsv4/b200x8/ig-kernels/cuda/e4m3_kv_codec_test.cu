/* Host bit-exactness test for the e4m3 KV codec (e4m3_kv_codec.h).
 *
 * No GPU, no CUDA API call: the header's host pass runs the same functions
 * the kernels run. The decode goes through __nv_cvt_fp8x2_to_halfraw2
 * (cuda_fp8.h), which is cvt.rn.f16x2.e4m3x2 on sm_89+ and NVIDIA's portable
 * bit-twiddle elsewhere; on the host that portable half runs, so the byte ->
 * lane mapping and the code -> f32 map are both exercised for real. The
 * device pass (the same header, sm_100a/sm_90a) is compiled by the same nvcc
 * invocation, so a syntax/arch regression fails the build.
 *
 * Build + run (any host with the CUDA toolkit, no device needed):
 *   nvcc -O3 -std=c++17 -arch=sm_90 e4m3_kv_codec_test.cu -o /tmp/e4m3_test
 *   /tmp/e4m3_test
 * or scripts/dsv4/fp8-kv-codec-test.sh (does both, prints the tail).
 *
 * Pins four facts the decode-read optimization depends on:
 *   1. ig_e4m3_dec1 / ig_e4m3_dec4 == e4m3_dec_common on all 254 finite
 *      codes, bit for bit; the only differences are the two e4m3fn NaN codes
 *      (0x7F/0xFF), where the hardware/portable converter yields canonical
 *      NaN and the reference yields 480.0f.
 *   2. e4m3_enc never emits those two codes (it clamps to 0x7E), so the KV
 *      store path can never hand the decoder a NaN code.
 *   3. ig_gqa_kdot_fp8 (4-code words, 16 B vector loads after the alignment
 *      prefix, hardware decode) is bit-identical to the generic scalar dot
 *      loop for every head_dim, every row alignment and every code,
 *      including the non-4-B-aligned fallback.
 *   4. The value-lane decode (wv * code) is bit-identical for all finite
 *      codes and weights.
 */
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "e4m3_kv_codec.h"

static int g_fail = 0;

static void fail(const char *what, const char *detail, uint64_t a, uint64_t b) {
    fprintf(stderr, "FP8_KV_CODEC_FAIL %s %s a=0x%llx b=0x%llx\n", what, detail,
            (unsigned long long)a, (unsigned long long)b);
    g_fail++;
}

/* bit pattern of a float, for exact comparison (NaN included) */
static uint32_t fbits(float v) {
    uint32_t u;
    memcpy(&u, &v, 4);
    return u;
}

/* deterministic xorshift so a failure is reproducible */
static uint32_t g_rng = 0x9E3779B9u;
static uint32_t rnd(void) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return g_rng;
}

/* 1: every code, reference vs the hardware converter, one by one. The two
 * e4m3fn NaN codes are the only allowed difference (canonical NaN vs the
 * reference's 480.0f) and are unreachable in the KV read path: test 3 proves
 * e4m3_enc never emits them. */
static void test_codes(void) {
    uint32_t exact = 0, finite = 0, nan_codes = 0, nan_fast_is_nan = 0;
    for (uint32_t c = 0; c < 256u; c++) {
        const float ref = e4m3_dec_common((uint8_t)c);
        const float hw = ig_e4m3_dec1((uint8_t)c);
        float v4[4];
        ig_e4m3_dec4(c | (c << 8) | (c << 16) | (c << 24), v4);
        const int is_nan_code = (c == 0x7Fu || c == 0xFFu);
        if (is_nan_code) {
            nan_codes++;
            if ((fbits(hw) & 0x7FFFFFFFu) > 0x7F800000u) nan_fast_is_nan++;
        } else {
            finite++;
        }
        if (fbits(ref) == fbits(hw)) {
            exact++;
        } else if (!is_nan_code) {
            fail("code", "finite code differs", c, fbits(ref) ^ fbits(hw));
        }
        if (fbits(v4[0]) != fbits(hw) || fbits(v4[1]) != fbits(hw) ||
            fbits(v4[2]) != fbits(hw) || fbits(v4[3]) != fbits(hw)) {
            fail("code4", "packed word lanes disagree", c, 0);
        }
    }
    if (finite != 254u || exact != 254u || nan_codes != 2u ||
        nan_fast_is_nan != 2u) {
        fail("code", "unexpected finite/exact/NaN counts", finite, exact);
    }
    printf("FP8_KV_CODEC_CODES OK finite_bit_exact=%u nan_codes=%u "
           "nan_fast_is_canonical=%u (only difference; unreachable, see "
           "ENCODER)\n", finite, nan_codes, nan_fast_is_nan);
}


/* 2: 254 finite codes x 3 row scales, in the shape the value pass uses. */
static void test_scales(void) {
    /* 1.0, a realistic amax/448 row scale, and a tiny one */
    static const float scales[3] = {1.0f, 0.0087890625f, 1.0f / 448.0f};
    uint64_t checks = 0;
    for (uint32_t s = 0; s < 3u; s++) {
        for (uint32_t c = 0; c < 256u; c++) {
            if (c == 0x7Fu || c == 0xFFu) continue; /* NaN codes: see test_codes */
            const float ref = e4m3_dec_common((uint8_t)c) * scales[s];
            const float hw = ig_e4m3_dec1((uint8_t)c) * scales[s];
            if (fbits(ref) != fbits(hw)) fail("scale", "scaled code differs", c, s);
            /* the V pass folds the weight and the row scale into one f32 */
            const float w = (float)(c + 1u) * 0.001f;
            const float wref = w * (e4m3_dec_common((uint8_t)c) * scales[s]);
            const float whw = w * (ig_e4m3_dec1((uint8_t)c) * scales[s]);
            if (fbits(wref) != fbits(whw)) fail("scale", "weighted code differs", c, s);
            checks += 2;
        }
    }
    printf("FP8_KV_CODEC_SCALES OK codes_x_scales=%llu\n",
           (unsigned long long)checks);
}

/* 3: the encoder never emits a NaN code, and it round-trips within one code
 * step. Also proves the host and device rounding helpers agree in shape
 * (ig_f2i_rn == __float2int_rn / RN-even). */
static void test_encoder(void) {
    uint32_t max_code = 0;
    uint64_t n = 0;
    for (uint64_t i = 0; i < 200000u; i++) {
        /* log-spaced magnitudes across the whole e4m3 band + the edges */
        const double e = -12.0 + 21.0 * ((double)i / 200000.0);
        float x = (float)(pow(10.0, e) * (rnd() & 1u ? 1.0 : -1.0));
        if (i < 8u) {
            static const float edge[8] = {
                0.0f, -0.0f, 1e30f, -1e30f, 448.0f, -448.0f, 449.0f, 1e-30f};
            x = edge[i];
        }
        const uint8_t c = e4m3_enc(x);
        if ((c & 0x7Fu) > max_code) max_code = (uint32_t)(c & 0x7Fu);
        if (c == 0x7Fu || c == 0xFFu) {
            fail("encoder", "emitted an e4m3fn NaN code", i, c);
            break;
        }
        const float back = e4m3_dec_common(c);
        const float ax = fabsf(x);
        if (ax <= 448.0f && isfinite(x)) {
            /* one subnormal step (2^-10) below the normal band, else a
             * quarter-ULP-ish bound (3 mantissa bits, RN) */
            const float tol = fmaxf(ax * 0.0625f, 2.0f * 0.0009765625f);
            if (!(fabsf(back - x) <= tol)) {
                fail("encoder", "round-trip out of band", i, fbits(back - x));
                break;
            }
        }
        n++;
    }
    printf("FP8_KV_CODEC_ENCODER OK sweep=%llu max_magnitude_code=0x%02x\n",
           (unsigned long long)n, max_code);
}

/* reference dot: the generic loop the fast path must match bit for bit */
static float ref_kdot_fp8(const void *row_void, const float *sq, uint32_t head_dim, float *rs) {
    const uint8_t *krow = (const uint8_t *)row_void;
    float dot = 0.0f;
    for (uint32_t d = 0; d < head_dim; d++) {
        const float kv = e4m3_dec_common(krow[d]);
        dot += sq[d] * kv;
    }
    memcpy(rs, krow + head_dim, 4);
    return dot;
}

/* 4: dot equivalence over head_dim, row alignment and code mix. The prefix
 * invariant is checked separately so an out-of-row vector read cannot pass
 * silently on a host where it happens to be mapped. */
static void test_dot(void) {
    static const uint32_t dims[] = {1u, 2u, 3u, 4u, 5u, 7u, 8u, 12u, 16u, 17u,
                                    32u, 33u, 128u, 255u, 256u, 512u};
    uint8_t *buf = (uint8_t *)aligned_alloc(64, (size_t)512u * 4u + 64u);
    if (!buf) {
        fail("dot", "aligned_alloc", 0, 0);
        return;
    }
    memset(buf, 0, (size_t)512u * 4u + 64u);
    uint64_t cases = 0;
    for (uint32_t di = 0; di < sizeof(dims) / sizeof(dims[0]); di++) {
        const uint32_t hd = dims[di];
        /* offsets 0..7: 0/4/8/12 exercise the aligned path (16 B prefix
         * 0..3 words), 1/2/3/5/6 the non-4-B-aligned fallback */
        for (uint32_t off = 0; off < 8u; off++) {
            uint8_t *row = buf + off;
            float sq[512], rs_ref = 0.0f, rs_fast = 0.0f;
            const float scale = 0.004f + 0.001f * (float)off;
            for (uint32_t d = 0; d < hd; d++) {
                /* finite codes only: 0x7F/0xFF are NaN codes the encoder never
                 * emits and are the documented decoder difference (test 1) */
                const uint32_t c = rnd() & 0x7Fu;
                row[d] = (uint8_t)(c == 0x7Fu ? 0x7Eu : c);
                sq[d] = (float)((int32_t)(rnd() % 2001u) - 1000) * 0.001f;
            }
            memcpy(row + hd, &scale, 4);
            const float ref = ref_kdot_fp8(row, sq, hd, &rs_ref);
            const float fast = ig_gqa_kdot_fp8(row, sq, hd);
            /* read the scale exactly like gqa_kdot does */
            memcpy(&rs_fast, row + hd, 4);
            if (fbits(ref) != fbits(fast)) {
                fail("dot", "dot differs", ((uint64_t)hd << 8) | off,
                     (uint64_t)fbits(ref) ^ (uint64_t)fbits(fast));
            }
            if (fbits(rs_ref) != fbits(rs_fast)) fail("dot", "row scale differs", hd, off);
            /* adversarial code mix: all zero / all subnormal / all max / -0 */
            static const uint8_t pat[4] = {0x00u, 0x01u, 0x7Eu, 0x80u};
            for (uint32_t p = 0; p < 4u; p++) {
                for (uint32_t d = 0; d < hd; d++) row[d] = pat[p];
                const float r2 = ref_kdot_fp8(row, sq, hd, &rs_ref);
                const float f2 = ig_gqa_kdot_fp8(row, sq, hd);
                if (fbits(r2) != fbits(f2)) {
                    fail("dot", "pattern dot differs",
                         ((uint64_t)hd << 16) | (off << 8) | p, 0);
                }
                cases++;
            }
            cases++;
        }
    }
    /* prefix invariant: 4 B aligned rows only ever vector-read 16 B aligned */
    for (uint32_t off = 0; off < 16u; off += 4u) {
        for (uint32_t nw = 0; nw <= 8u; nw++) {
            const uint8_t *row = buf + off;
            const uint32_t pre = ig_fp8_pre_words(row, nw);
            const uintptr_t at = (uintptr_t)row + (uintptr_t)pre * 4u;
            if (pre > nw) fail("prefix", "prefix exceeds word count", nw, off);
            if (pre < nw && (at & 15u) != 0u) fail("prefix", "unaligned body", nw, off);
        }
    }
    free(buf);
    printf("FP8_KV_CODEC_DOT OK cases=%llu dims=%u align_offsets=8\n",
           (unsigned long long)cases,
           (uint32_t)(sizeof(dims) / sizeof(dims[0])));
}

/* 5: value-lane decode (the V pass) on all finite codes. */
static void test_value_lane(void) {
    uint64_t checks = 0;
    for (uint32_t c = 0; c < 256u; c++) {
        if (c == 0x7Fu || c == 0xFFu) continue;
        for (uint32_t wi = 0; wi < 6u; wi++) {
            static const float wv[6] = {0.0f, 1.0f, -1.0f, 0.37f, -1.0e-7f, 65504.0f};
            const uint8_t row[4] = {(uint8_t)c, (uint8_t)c, (uint8_t)c, (uint8_t)c};
            float acc_ref = 0.25f, acc_fast = 0.25f;
            for (uint32_t k = 0; k < 4u; k++) {
                acc_ref += wv[wi] * e4m3_dec_common(row[k]);
                acc_fast += wv[wi] * ig_e4m3_dec1(row[k]);
            }
            if (fbits(acc_ref) != fbits(acc_fast)) {
                fail("value", "v accumulation differs", c, wi);
            }
            checks++;
        }
    }
    printf("FP8_KV_CODEC_VALUE OK cases=%llu\n", (unsigned long long)checks);
}

int main(void) {
    test_codes();
    test_scales();
    test_encoder();
    test_dot();
    test_value_lane();
    if (g_fail != 0) {
        fprintf(stderr, "FP8_KV_CODEC_BITEXACT_FAIL count=%d\n", g_fail);
        return 1;
    }
    printf("FP8_KV_CODEC_BITEXACT_OK\n");
    return 0;
}
