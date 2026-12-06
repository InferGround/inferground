/* Stage-2 P2b: fused QNormRope + KVRope + quant + paged-insert kernel.
 *
 * Port of the vendored vLLM 0.29.0 kernel
 *   csrc/libtorch_stable/fused_deepseek_v4_qnorm_rope_kv_insert_kernel.cu
 * (SPDX-License-Identifier: Apache-2.0; SPDX-FileCopyrightText: Copyright
 * contributors to the vLLM project; structured after TensorRT-LLM's
 * applyMLARopeAndAssignQKVKernelGeneration in mlaKernels.cu, whose parent
 * fused_qknorm_rope_kernel.cu carries "Copyright (c) 2025, NVIDIA
 * CORPORATION", Apache-2.0). Registered in THIRD_PARTY_NOTICES.
 *
 * Upstream mechanism kept verbatim in structure: one warp per (token, slot),
 * 32 lanes x 16 elems = HEAD_DIM 512, slot < num_heads = live-Q
 * (per-head RMSNorm without weight + GPT-J RoPE on the last ROPE_DIM),
 * slot == num_heads = KV (RoPE + FP8 quant + paged-cache insert). The
 * adaptations for this engine (each deviation accounted below):
 *
 *   1. f32 in/out throughout (upstream is bf16 in/out with a cos/sin cache);
 *      the torch wrapper, ROCm branches, PDL launch attributes and the
 *      reduced-grid variant are dropped. Plain <<<>>> launches like every
 *      other ig_kernels entry (the whole TU is compiled with
 *      --use_fast_math, same as the legacy kernels it replaces).
 *   2. KV side adds the weighted RMSNorm the legacy chain performs in a
 *      separate launch (rms_norm with kv_a_norm) before the rope; upstream
 *      gets its KV already normed by a fused_q_kv_rmsnorm kernel. The norm
 *      reduce order is warp-based (vs the legacy 256-thread smem tree), so
 *      the output is NOT bitwise identical to the legacy chain - the
 *      IG_NORM_FUSE lane is gated by the drift band, not bitwise equality
 *      (decision D).
 *   3. RoPE c/s values come from a precomputed device table
 *      [max_pos][rot_dim] (cos half || sin half) filled by
 *      ig_dsv4_norm_cos_sin_fill with the exact device expression of the
 *      legacy mla_rope_yarn (same TU flags, so the c/s values themselves
 *      are bitwise identical to the legacy inline computation).
 *   4. KV epilogue reproduces THIS engine's codec chain instead of the
 *      upstream UE8M0 576B layout: 64-wide e4m3 round-trip on the noPE dims
 *      (ig_dsv4_fp8_sim), optional f16 round (kvq == 0), then the ring row
 *      written per the existing kvq codec (kvq=0: f32 copy, stride
 *      head_dim*4; kvq=1: e4m3 + per-row f32 scale at offset head_dim,
 *      stride head_dim+4) plus the bf16 SWA-pool mirror (paged_kv_store
 *      semantics). Row = position % wrap, position read from a device
 *      array so the launch is CUDA-graph capturable (no host-offset baked
 *      into the replay).
 *   5. q is updated in place (the legacy chain's gqa_head_rms_norm +
 *      dsv4_rope_tail_pos pair); v receives the norm+rope+fp8-sim result
 *      (the legacy rms_norm + dsv4_rope_tail_pos + dsv4_fp8_sim +
 *      dsv4_f16_round quartet).
 *
 * The engine arms this only for the single-token decode step (t == 1) with
 * kvq in {0, 1} and rotation off, behind IG_NORM_FUSE=1 (default off).
 */

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <math.h>

/* Head geometry is compile-time constant, faithful to the upstream kernel
 * and to the dsv4 engine shape (448 noPE + 64 rope). */
enum {
    kHeadDim = 512,
    kRopeDim = 64,
    kNopeDim = kHeadDim - kRopeDim, /* 448 */
    kNumLanes = 32,
    kElemsPerLane = kHeadDim / kNumLanes, /* 16 */
    kHalfRope = kRopeDim / 2,
};

/* ---- e4m3 toolkit (transcribed from gqa_kernels.inc, our own code) ----- */
/* e4m3_dec_common is __host__ __device__ because the selftest decodes the
 * quantized rows on the host; e4m3_enc stays device-only (it uses the
 * __float2int_rn device intrinsic, same as gqa_kernels.inc). */

__host__ __device__ __forceinline__ static float e4m3_dec_common(uint8_t b) {
    const uint32_t m = b & 0x7u;
    const uint32_t e = (b >> 3u) & 0xFu;
    float v;
    if (e == 0u) {
        v = (float)m * 0.001953125f; /* m * 2^-9 (subnormals) */
    } else {
        uint32_t bits = ((e + 120u) << 23) | (m << 20);
        memcpy(&v, &bits, 4);
    }
    return (b & 0x80u) ? -v : v;
}

__device__ __forceinline__ static uint8_t e4m3_enc(float x) {
    uint8_t s = 0;
    if (x < 0.0f) { s = 0x80; x = -x; }
    if (!(x > 0.0f)) return s;             /* zero and NaN encode as 0 */
    if (x >= 448.0f) return s | 0x7E;      /* clamp to max finite 448 */
    if (x < 0.0009765625f) {               /* below 2^-10: subnormal/zero */
        int m = __float2int_rn(x * 512.0f);
        return m >= 8 ? (s | 0x08) : (s | (uint8_t)m);
    }
    uint32_t u; memcpy(&u, &x, 4);
    int e = (int)(u >> 23) - 127;
    int q = __float2int_rn(ldexpf(x, 3 - e)); /* mantissa in [8,16] */
    if (q == 16) { q = 8; e += 1; }
    if (e < -6) {                          /* denormal band 2^-10 .. 2^-6 */
        int m = __float2int_rn(ldexpf(x, 9));
        return m >= 8 ? (s | 0x08) : (s | (uint8_t)m);
    }
    if (e > 8) return s | 0x7E;
    return s | (uint8_t)(((e + 7) << 3) | (q - 8));
}

/* ---- YaRN helpers (transcribed from mla_kernels.inc, our own code) ---- */

__device__ __forceinline__ static float nf_rope_ramp(float low, float high, int i0) {
    const float y = ((float)(i0 / 2) - low) / fmaxf(0.001f, high - low);
    return 1.0f - fminf(1.0f, fmaxf(0.0f, y));
}

__device__ __forceinline__ static void nf_rope_corr_dims(
        uint32_t n_dims, uint32_t n_ctx_orig, float freq_base,
        float beta_fast, float beta_slow, float *c0, float *c1) {
    const float denom = 2.0f * logf(freq_base);
    const float f_fast = (float)n_dims *
        logf((float)n_ctx_orig / (beta_fast * 2.0f * (float)M_PI)) / denom;
    const float f_slow = (float)n_dims *
        logf((float)n_ctx_orig / (beta_slow * 2.0f * (float)M_PI)) / denom;
    *c0 = fmaxf(0.0f, floorf(f_fast));
    *c1 = fminf((float)n_dims - 1.0f, ceilf(f_slow));
}

/* Same expression as mla_rope_yarn (mla_kernels.inc): the cos/sin table the
 * fused kernel reads is therefore bitwise identical to the values the
 * legacy dsv4_rope_tail_pos computes inline. */
__device__ __forceinline__ static void nf_rope_yarn(
        float theta_extrap, float freq_scale, float c0, float c1, int i0,
        float ext_factor, float mscale, float *cos_theta, float *sin_theta) {
    const float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    if (ext_factor != 0.0f) {
        const float ramp_mix = nf_rope_ramp(c0, c1, i0) * ext_factor;
        theta = theta_interp * (1.0f - ramp_mix) + theta_extrap * ramp_mix;
        mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);
    }
    *cos_theta = cosf(theta) * mscale;
    *sin_theta = sinf(theta) * mscale;
}

/* ---- cos/sin table fill ------------------------------------------------ */

/* Layout: row = [max_pos][rot_dim] fp32, cos half first then sin half
 * (cos at [pos][0..half), sin at [pos][half..rot_dim)) - the upstream
 * cos_sin_cache layout. One thread per (pos, pair). */
__global__ static void norm_cos_sin_fill_kernel(
        float *tbl, uint32_t max_pos, uint32_t rot_dim,
        uint32_t n_ctx_orig, float freq_base, float freq_scale,
        float ext_factor, float attn_factor, float beta_fast, float beta_slow) {
    const uint32_t half = rot_dim / 2u;
    const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= max_pos * half) return;
    const uint32_t pair = gid % half;
    const uint32_t pos = gid / half;
    const uint32_t i = pair * 2u;
    float corr0 = 0.0f, corr1 = 0.0f;
    if (ext_factor != 0.0f) {
        nf_rope_corr_dims(rot_dim, n_ctx_orig, freq_base,
                          beta_fast, beta_slow, &corr0, &corr1);
    }
    const float theta_extrap = (float)pos *
        powf(freq_base, -((float)i) / (float)rot_dim);
    float c, s;
    nf_rope_yarn(theta_extrap, freq_scale, corr0, corr1, (int)i,
                 ext_factor, attn_factor, &c, &s);
    tbl[(uint64_t)pos * rot_dim + pair] = c;
    tbl[(uint64_t)pos * rot_dim + half + pair] = s;
}

extern "C" int ig_dsv4_norm_cos_sin_fill(
        void *tbl_dev, uint32_t max_pos, uint32_t rot_dim,
        uint32_t n_ctx_orig, float freq_base, float freq_scale,
        float ext_factor, float attn_factor, float beta_fast, float beta_slow) {
    if (!tbl_dev || max_pos == 0 || rot_dim == 0 || (rot_dim & 1u) != 0) {
        return 0;
    }
    const uint32_t pairs = max_pos * (rot_dim / 2u);
    norm_cos_sin_fill_kernel<<<(pairs + 255u) / 256u, 256>>>(
            (float *)tbl_dev, max_pos, rot_dim, n_ctx_orig, freq_base,
            freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
    return cudaGetLastError() == cudaSuccess ? 1 : 0;
}

/* ---- warp reductions (upstream style) ---------------------------------- */

__device__ __forceinline__ static float nf_warp_sum(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, mask, 32);
    }
    return val;
}

/* Max |.| across the 4-lane groups a 64-wide quant block spans. */
__device__ __forceinline__ static float nf_warp4_max_abs(float val) {
    float peer = __shfl_xor_sync(0xffffffffu, val, 1);
    val = fmaxf(val, peer);
    peer = __shfl_xor_sync(0xffffffffu, val, 2);
    val = fmaxf(val, peer);
    return val;
}

__device__ __forceinline__ static float nf_warp_max(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, mask, 32));
    }
    return val;
}

/* ---- the fused kernel -------------------------------------------------- */

/* One warp per (token, slot):
 *   slot < n_head  -> live-Q: per-head RMSNorm (no weight) + RoPE, in place
 *   slot == n_head -> KV: weighted RMSNorm + RoPE + e4m3 round-trip on the
 *                     noPE dims + (kvq==0: f16 round) + quantized ring row +
 *                     bf16 SWA-pool mirror
 * Every output is written through the ring/SWA positions derived from the
 * device position array, so the recorded launch is replay-safe. */
__global__ static void dsv4_fused_qnorm_rope_kv_kernel(
        float *__restrict__ q,       /* [n_tok * n_head][kHeadDim], in place */
        const float *__restrict__ k, /* [n_tok][kHeadDim] raw kv projection */
        float *__restrict__ v,       /* [n_tok][kHeadDim] norm+rope+fp8-sim */
        const float *__restrict__ w, /* [kHeadDim] kv_a_norm weight */
        void *__restrict__ ring,     /* [n_swa][ring_row_bytes] quantized */
        void *__restrict__ swa,      /* [swa_window][kHeadDim] bf16, or NULL */
        const uint32_t *__restrict__ pos, /* [n_tok] device positions */
        const float *__restrict__ cos_sin, /* [max_pos][kRopeDim] fp32 */
        uint32_t n_tok, uint32_t n_head, float eps,
        uint32_t kvq, uint32_t ring_row_bytes,
        uint32_t n_swa, uint32_t swa_window) {
    const uint32_t warps_per_block = blockDim.x / 32u;
    const uint32_t warp_id = threadIdx.x / 32u;
    const uint32_t lane = threadIdx.x % 32u;
    const uint32_t global_warp = blockIdx.x * warps_per_block + warp_id;
    const uint32_t slots = n_head + 1u;
    const uint32_t token = global_warp / slots;
    const uint32_t slot = global_warp % slots;
    if (token >= n_tok) return;
    const bool is_kv = (slot == n_head);
    const uint32_t dim_base = lane * kElemsPerLane;

    /* Load this lane's 16 elements. */
    float elems[kElemsPerLane];
    {
        const float *src;
        if (is_kv) {
            src = k + (uint64_t)token * kHeadDim + dim_base;
        } else {
            src = q + ((uint64_t)token * n_head + slot) * kHeadDim + dim_base;
        }
#pragma unroll
        for (int i = 0; i < kElemsPerLane; i++) elems[i] = src[i];
    }

    /* RMSNorm. Q: no weight. KV: weight w[d] (the legacy rms_norm launch). */
    {
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < kElemsPerLane; i++) {
            sum += elems[i] * elems[i];
        }
        sum = nf_warp_sum(sum);
        const float rcp = rsqrtf(sum / (float)kHeadDim + eps);
#pragma unroll
        for (int i = 0; i < kElemsPerLane; i++) {
            const float wi = is_kv ? w[dim_base + i] : 1.0f;
            elems[i] = elems[i] * rcp * wi;
        }
    }

    /* GPT-J RoPE on the last kRopeDim dims, c/s from the device table. */
    if (dim_base >= kNopeDim) {
        const uint32_t p = pos[token];
        const float *cos_ptr = cos_sin + (uint64_t)p * kRopeDim;
        const float *sin_ptr = cos_ptr + kHalfRope;
        const uint32_t rope_local = dim_base - kNopeDim;
        const uint32_t half_base = rope_local >> 1u;
        float cos_arr[8], sin_arr[8];
#pragma unroll
        for (int j = 0; j < 8; j++) {
            cos_arr[j] = cos_ptr[half_base + j];
            sin_arr[j] = sin_ptr[half_base + j];
        }
#pragma unroll
        for (int j = 0; j < kElemsPerLane / 2; j++) {
            const float x_even = elems[2 * j];
            const float x_odd = elems[2 * j + 1];
            elems[2 * j] = x_even * cos_arr[j] - x_odd * sin_arr[j];
            elems[2 * j + 1] = x_even * sin_arr[j] + x_odd * cos_arr[j];
        }
    }

    if (!is_kv) {
        /* Live-Q: write back in place. */
        float *dst =
            q + ((uint64_t)token * n_head + slot) * kHeadDim + dim_base;
#pragma unroll
        for (int i = 0; i < kElemsPerLane; i++) dst[i] = elems[i];
        return;
    }

    /* ---- KV side ----
     * 1. e4m3 round-trip on the noPE dims (ig_dsv4_fp8_sim): 64-wide blocks
     *    (4 lanes each), per-block scale exp2(ceil(log2(amax/448))).
     * 2. kvq == 0: f16 round over the whole row (ig_dsv4_f16_round).
     * 3. Ring row: kvq == 0 -> f32 copy; kvq == 1 -> e4m3 + per-row f32
     *    scale at offset kHeadDim (ig_dsv4_kv_store codec).
     * 4. SWA mirror: bf16 of the final row (paged_kv_store_bf16). */
    if (dim_base < kNopeDim) {
        float block_max = 0.0f;
#pragma unroll
        for (int i = 0; i < kElemsPerLane; i++) {
            block_max = fmaxf(block_max, fabsf(elems[i]));
        }
        block_max = fmaxf(nf_warp4_max_abs(block_max), 1.0e-4f);
        const float fscale = exp2f(ceilf(log2f(block_max / 448.0f)));
#pragma unroll
        for (int i = 0; i < kElemsPerLane; i++) {
            float val = elems[i] / fscale;
            val = fminf(fmaxf(val, -448.0f), 448.0f);
            elems[i] = e4m3_dec_common(e4m3_enc(val)) * fscale;
        }
    }
    if (kvq == 0u) {
#pragma unroll
        for (int i = 0; i < kElemsPerLane; i++) {
            elems[i] = __half2float(__float2half(elems[i]));
        }
    }

    /* v out row (the legacy chain's st.v after fp8_sim / f16 round). */
    float *v_row = v + (uint64_t)token * kHeadDim;
#pragma unroll
    for (int i = 0; i < kElemsPerLane; i++) v_row[dim_base + i] = elems[i];

    const uint32_t p = pos[token];
    const uint32_t ring_row = p % n_swa;
    char *ring_dst = (char *)ring + (uint64_t)ring_row * ring_row_bytes;
    if (kvq == 0u) {
        float *out = (float *)ring_dst;
#pragma unroll
        for (int i = 0; i < kElemsPerLane; i++) out[dim_base + i] = elems[i];
    } else {
        float row_max = 0.0f;
#pragma unroll
        for (int i = 0; i < kElemsPerLane; i++) {
            row_max = fmaxf(row_max, fabsf(elems[i]));
        }
        row_max = nf_warp_max(row_max);
        /* Mirror dsv4_quant_row_serial KVQ=1 exactly: no amax floor (an
         * all-zero row stores scale 0), inv = 448/amax, scale = amax/448. */
        const float inv = row_max > 0.0f ? 448.0f / row_max : 0.0f;
        const float scale = row_max / 448.0f;
        uint8_t *out = (uint8_t *)ring_dst;
#pragma unroll
        for (int i = 0; i < kElemsPerLane; i++) {
            out[dim_base + i] = e4m3_enc(elems[i] * inv);
        }
        if (lane == 0u) memcpy(out + kHeadDim, &scale, 4);
    }

    if (swa != NULL) {
        const uint32_t swa_row = p % swa_window;
        __nv_bfloat16 *mirror =
            (__nv_bfloat16 *)swa + (uint64_t)swa_row * kHeadDim;
#pragma unroll
        for (int i = 0; i < kElemsPerLane; i++) {
            mirror[dim_base + i] = __float2bfloat16(elems[i]);
        }
    }
}

extern "C" int ig_dsv4_fused_qnorm_rope_kv(
        void *q_dev, const void *k_dev, void *v_dev, const void *w_dev,
        void *ring_dev, void *swa_dev, const void *pos_dev,
        const void *cos_sin_dev, uint32_t n_tok, uint32_t n_head,
        float eps, uint32_t kvq, uint32_t ring_row_bytes,
        uint32_t n_swa, uint32_t swa_window) {
    if (!q_dev || !k_dev || !v_dev || !w_dev || !ring_dev || !pos_dev ||
        !cos_sin_dev || n_tok == 0 || n_head == 0 || n_head > 64u ||
        kvq > 1u || n_swa == 0 ||
        (swa_dev != NULL && swa_window == 0)) {
        return 0;
    }
    const uint32_t total_warps = n_tok * (n_head + 1u);
    const uint32_t warps_per_block = 8u;
    const uint32_t grid =
        (total_warps + warps_per_block - 1u) / warps_per_block;
    dsv4_fused_qnorm_rope_kv_kernel<<<grid, 256>>>(
            (float *)q_dev, (const float *)k_dev, (float *)v_dev,
            (const float *)w_dev, ring_dev, swa_dev,
            (const uint32_t *)pos_dev, (const float *)cos_sin_dev,
            n_tok, n_head, eps, kvq, ring_row_bytes, n_swa, swa_window);
    return cudaGetLastError() == cudaSuccess ? 1 : 0;
}

/* ---- drift-gate selftest (fused chain vs the legacy launches) ---------- */

/* Decision D: the fused kernel's norm reduce order differs from the legacy
 * smem tree, so bitwise equality is NOT the gate. This selftest is the
 * device-level drift gate: it runs both chains on the same synthetic rows
 * and checks the maximum absolute difference against a band. The
 * end-to-end gate is the logit drift band (<= 2.4736, the G5 precedent)
 * on the B200 verification lease; this device gate catches wrong-layout /
 * wrong-formula bugs (O(1) diffs) before any token leaves the machine.
 *
 * Bands (calibrate on the first lease; printed maxima make the data
 * available): q is unquantized fp32, only the norm reduce order differs,
 * so 1e-3 is very conservative. KV rows pass through the e4m3 round-trip
 * (3-bit mantissa, step up to 0.125 at magnitude 1), so a value within
 * ~1e-7 of a rounding boundary can land on the neighbouring code; the band
 * is two e4m3 steps. */

/* Every selftest line goes to stderr, unbuffered. The verification payload
 * redirects the engine's stdout AND stderr into a pipe/FIFO, where C stdio on
 * stdout is FULLY buffered: a report written there is lost when the process
 * dies by a signal, which is what happened on the P2b lease
 * (a measured run, arm b): the process died by SIGSEGV inside the
 * load-time selftest region and neither the printed maxima nor a FAIL line ever
 * reached the rank log, so the arm could not be diagnosed from its own
 * evidence. stderr is unbuffered and the payload already captures it. The stage
 * markers make any future silent death localizable to one line instead of one
 * function. */
#define NF_LOG(...) do { \
        fprintf(stderr, __VA_ARGS__); \
        fflush(stderr); \
    } while (0)

static float nf_randf(uint32_t *s) {
    *s = *s * 1664525u + 1013904223u;
    return ((float)((*s >> 8) & 0xFFFFFFu) / 16777216.0f) * 2.0f - 1.0f;
}

static int nf_cmp_band(
        const char *what, const float *a, const float *b, size_t n,
        float band, float *out_max) {
    float m = 0.0f;
    for (size_t i = 0; i < n; i++) {
        const float d = fabsf(a[i] - b[i]);
        if (d > m) m = d;
    }
    if (out_max) *out_max = m;
    if (m > band) {
        NF_LOG("NORM_FUSE_SELFTEST_FAIL %s max_abs_diff=%.6g band=%.6g\n",
               what, m, band);
        return 0;
    }
    return 1;
}

/* Legacy chain signatures (defined in the sibling TUs of this crate). */
extern "C" int ig_rms_norm(void *x_dev, const void *inp_dev,
                           const void *weight_dev, uint32_t n, uint32_t rows,
                           float eps);
extern "C" int ig_gqa_head_rms_norm(void *x_dev, const void *w_dev,
                                    uint32_t rows, uint32_t head_dim,
                                    float eps);
extern "C" int ig_dsv4_rope_tail_pos(
        void *x_dev, const void *pos_dev, uint32_t n_tokens, uint32_t n_head,
        uint32_t head_dim, uint32_t rot_dim, uint32_t n_ctx_orig,
        float freq_base, float freq_scale, float ext_factor, float attn_factor,
        float beta_fast, float beta_slow, uint32_t inverse);
extern "C" int ig_dsv4_fp8_sim(void *x_dev, uint32_t n_rows, uint32_t head_dim,
                               uint32_t n_rot);
extern "C" int ig_dsv4_f16_round(void *x_dev, uint32_t n);
extern "C" int ig_dsv4_kv_store(void *dst_dev, const void *src_dev,
                                uint32_t head_dim, uint32_t kvq,
                                uint32_t turbo, const void *pi_dev);
extern "C" int ig_paged_kv_store_bf16(void *dst_dev, const void *src_dev,
                                      uint32_t head_dim, uint32_t seq,
                                      const uint32_t *pos_dev,
                                      uint32_t pos_idx, uint32_t n_swa);

/* Decode a kvq==1 ring row back to f32 (mirror of dsv4_attn row dequant). */
static void nf_decode_fp8_row(const unsigned char *row, uint32_t head_dim,
                              float *out) {
    float scale;
    memcpy(&scale, row + head_dim, 4);
    for (uint32_t d = 0; d < head_dim; d++) {
        out[d] = e4m3_dec_common(row[d]) * scale;
    }
}

extern "C" int ig_norm_fuse_selftest(void) {
    const uint32_t n_tok = 1u, n_head = 64u;
    const uint32_t head_dim = kHeadDim, rot_dim = kRopeDim;
    const uint32_t n_ctx_orig = 128u;
    const float freq_base = 10000.0f, freq_scale = 1.0f;
    const float ext_factor = 0.0f, attn_factor = 1.0f;
    const float beta_fast = 32.0f, beta_slow = 1.0f;
    const float eps = 1.0e-6f;
    const uint32_t max_pos = 64u;
    const uint32_t pos_v = 37u;
    const uint32_t n_swa = 128u, swa_window = 128u;
    /* The fused kernel derives every row from pos % wrap: ring row
     * pos_v % n_swa, mirror row pos_v % swa_window. The legacy stores get
     * the same offsets so both arms write and read the SAME rows (reading
     * row 0 while the writers target row 37 would trivially pass). */
    const uint64_t ring_off0 = (uint64_t)(pos_v % n_swa) * (head_dim * 4u);
    const uint64_t ring_off1 = (uint64_t)(pos_v % n_swa) * (head_dim + 4u);
    const uint64_t swa_off = (uint64_t)(pos_v % swa_window) * (head_dim * 2u);
    int ok = 1;
    uint32_t seed = 12345u;
    const size_t q_bytes = (size_t)n_tok * n_head * head_dim * 4;
    const size_t v_bytes = (size_t)n_tok * head_dim * 4;
    const size_t swa_bytes = (size_t)swa_window * head_dim * 2;
    /* Ring capacity: the WIDEST row stride of the two arms (kvq=0 stores a f32
     * row = head_dim*4 B; kvq=1 stores e4m3 + a f32 scale = head_dim+4 B). Both
     * arms write a row of the SAME buffer at their own stride, so the buffer
     * has to cover the f32 stride for the whole ring. Sizing it at the kvq=1
     * stride put the kvq=0 row (pos 37 -> 75776 B) 9728 B past the end of a
     * 66048 B allocation - an out-of-bounds WRITE by both the fused kernel and
     * the reference ig_dsv4_kv_store, and an out-of-bounds READ by the two D2H
     * comparisons (a measured run, arm b). */
    const size_t ring_bytes = (size_t)n_swa * head_dim * 4u;

    float *q_f = NULL, *q_r = NULL, *k_in = NULL, *v_f = NULL, *v_r = NULL;
    float *wnorm = NULL, *pos = NULL, *cos_sin = NULL;
    void *ring_f = NULL, *ring_r = NULL, *swa_f = NULL, *swa_r = NULL;
    float *hq_in = NULL; /* pristine q input, reused by both arms */
    float *hq_f = NULL, *hq_r = NULL, *hv_f = NULL, *hv_r = NULL;
    float *hswa_f = NULL, *hswa_r = NULL, *hrf = NULL, *hrr = NULL;
    float *hk_in = NULL, *hwn = NULL;
    int pass = 0;
#define NF_ALLOC(dst, bytes) do { \
        if (cudaMalloc(&(dst), (bytes)) != cudaSuccess) { \
            NF_LOG("NORM_FUSE_SELFTEST_FAIL alloc %s\n", #dst); \
            ok = 0; goto done; } } while (0)
    NF_ALLOC(q_f, (size_t)n_tok * n_head * head_dim * 4);
    NF_ALLOC(q_r, (size_t)n_tok * n_head * head_dim * 4);
    NF_ALLOC(k_in, (size_t)n_tok * head_dim * 4);
    NF_ALLOC(v_f, (size_t)n_tok * head_dim * 4);
    NF_ALLOC(v_r, (size_t)n_tok * head_dim * 4);
    NF_ALLOC(wnorm, head_dim * 4);
    NF_ALLOC(pos, n_tok * 4);
    NF_ALLOC(cos_sin, (size_t)max_pos * rot_dim * 4);
    NF_ALLOC(ring_f, ring_bytes);
    NF_ALLOC(ring_r, ring_bytes);
    NF_ALLOC(swa_f, (size_t)swa_window * head_dim * 2);
    NF_ALLOC(swa_r, (size_t)swa_window * head_dim * 2);
#undef NF_ALLOC
    /* Host-side layout guard: both arm offsets must leave room for that arm's
     * whole row. Cheap, and it turns a silent out-of-bounds device access into
     * a named failure line. */
    if (ring_off0 + (uint64_t)head_dim * 4u > (uint64_t)ring_bytes ||
        ring_off1 + (uint64_t)(head_dim + 4u) > (uint64_t)ring_bytes ||
        swa_off + (uint64_t)head_dim * 2u > (uint64_t)swa_bytes) {
        NF_LOG("NORM_FUSE_SELFTEST_FAIL ring layout ring_off0=%llu "
               "ring_off1=%llu swa_off=%llu ring_bytes=%zu swa_bytes=%zu\n",
               (unsigned long long)ring_off0, (unsigned long long)ring_off1,
               (unsigned long long)swa_off, ring_bytes, swa_bytes);
        ok = 0; goto done;
    }
    NF_LOG("NORM_FUSE_SELFTEST_STAGE alloc ring_bytes=%zu swa_bytes=%zu\n",
           ring_bytes, swa_bytes);
    hq_in = (float *)malloc(q_bytes);
    hq_f = (float *)malloc(q_bytes);
    hq_r = (float *)malloc(q_bytes);
    hv_f = (float *)malloc(v_bytes);
    hv_r = (float *)malloc(v_bytes);
    hswa_f = (float *)malloc(head_dim * 2);
    hswa_r = (float *)malloc(head_dim * 2);
    hrf = (float *)malloc(v_bytes);
    hrr = (float *)malloc(v_bytes);
    hk_in = (float *)malloc(v_bytes);
    hwn = (float *)malloc(head_dim * 4);
    if (!hq_in || !hq_f || !hq_r || !hv_f || !hv_r || !hswa_f || !hswa_r ||
        !hrf || !hrr || !hk_in || !hwn) {
        NF_LOG("NORM_FUSE_SELFTEST_FAIL host alloc\n");
        ok = 0; goto done;
    }
    {
        for (uint32_t i = 0; i < n_tok * n_head * head_dim; i++) {
            hq_in[i] = nf_randf(&seed) * 4.0f;
        }
        for (uint32_t i = 0; i < head_dim; i++) {
            hk_in[i] = nf_randf(&seed) * 4.0f;
        }
        for (uint32_t i = 0; i < head_dim; i++) {
            hwn[i] = 1.0f + 0.1f * nf_randf(&seed);
        }
        if (cudaMemcpy(q_f, hq_in, q_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(q_r, hq_in, q_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(k_in, hk_in, v_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(wnorm, hwn, head_dim * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(pos, &pos_v, 4, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemset(ring_f, 0, ring_bytes) != cudaSuccess ||
            cudaMemset(ring_r, 0, ring_bytes) != cudaSuccess ||
            cudaMemset(swa_f, 0, swa_bytes) != cudaSuccess ||
            cudaMemset(swa_r, 0, swa_bytes) != cudaSuccess) {
            NF_LOG("NORM_FUSE_SELFTEST_FAIL upload\n");
            ok = 0; goto done;
        }
    }
    /* Table fill: device-side c/s, bitwise the legacy inline values. */
    if (ig_dsv4_norm_cos_sin_fill(cos_sin, max_pos, rot_dim, n_ctx_orig,
                                  freq_base, freq_scale, ext_factor,
                                  attn_factor, beta_fast, beta_slow) == 0) {
        NF_LOG("NORM_FUSE_SELFTEST_FAIL cos_sin fill\n");
        ok = 0; goto done;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        NF_LOG("NORM_FUSE_SELFTEST_FAIL sync0\n");
        ok = 0; goto done;
    }

    NF_LOG("NORM_FUSE_SELFTEST_STAGE cos_sin kvq0\n");
    /* ---- kvq == 0 arm: fused vs legacy, drift band ---- */
    if (ig_dsv4_fused_qnorm_rope_kv(
            q_f, k_in, v_f, wnorm, ring_f, swa_f, pos, cos_sin, n_tok, n_head,
            eps, 0u, head_dim * 4, n_swa, swa_window) == 0 ||
        ig_gqa_head_rms_norm(q_r, NULL, n_tok * n_head, head_dim, eps) == 0 ||
        ig_dsv4_rope_tail_pos(q_r, pos, n_tok, n_head, head_dim, rot_dim,
                              n_ctx_orig, freq_base, freq_scale, ext_factor,
                              attn_factor, beta_fast, beta_slow, 0u) == 0 ||
        ig_rms_norm(v_r, k_in, wnorm, head_dim, n_tok, eps) == 0 ||
        ig_dsv4_rope_tail_pos(v_r, pos, n_tok, 1u, head_dim, rot_dim,
                              n_ctx_orig, freq_base, freq_scale, ext_factor,
                              attn_factor, beta_fast, beta_slow, 0u) == 0 ||
        ig_dsv4_fp8_sim(v_r, n_tok, head_dim, rot_dim) == 0 ||
        ig_dsv4_f16_round(v_r, n_tok * head_dim) == 0 ||
        ig_dsv4_kv_store((char *)ring_r + ring_off0, v_r, head_dim, 0u, 0u,
                          NULL) == 0 ||
        ig_paged_kv_store_bf16(swa_r, v_r, head_dim, 0u,
                               (const uint32_t *)pos, 0u, swa_window) == 0) {
        NF_LOG("NORM_FUSE_SELFTEST_FAIL launch kvq0\n");
        ok = 0; goto done;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        NF_LOG("NORM_FUSE_SELFTEST_FAIL sync1\n");
        ok = 0; goto done;
    }
    if (cudaMemcpy(hq_f, q_f, q_bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(hq_r, q_r, q_bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(hv_f, v_f, v_bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(hv_r, v_r, v_bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(hrf, (char *)ring_f + ring_off0, v_bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(hrr, (char *)ring_r + ring_off0, v_bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(hswa_f, (char *)swa_f + swa_off, head_dim * 2, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(hswa_r, (char *)swa_r + swa_off, head_dim * 2, cudaMemcpyDeviceToHost) != cudaSuccess) {
        NF_LOG("NORM_FUSE_SELFTEST_FAIL read kvq0\n");
        ok = 0; goto done;
    }
    {
        float mq = 0.0f, mv = 0.0f, mring = 0.0f, mswa = 0.0f;
        ok &= nf_cmp_band("q kvq0", hq_f, hq_r, n_tok * n_head * head_dim,
                          1.0e-3f, &mq);
        ok &= nf_cmp_band("v kvq0", hv_f, hv_r, n_tok * head_dim, 0.25f, &mv);
        ok &= nf_cmp_band("ring kvq0", hrf, hrr, head_dim, 0.25f, &mring);
        /* bf16 mirror decode for the comparison. */
        {
            const unsigned short *af = (const unsigned short *)hswa_f;
            const unsigned short *ar = (const unsigned short *)hswa_r;
            for (uint32_t d = 0; d < head_dim; d++) {
                __half hf, hr2;
                memcpy(&hf, &af[d], 2);
                memcpy(&hr2, &ar[d], 2);
                mswa = fmaxf(mswa,
                             fabsf(__half2float(hf) - __half2float(hr2)));
            }
            if (mswa > 0.25f) {
                NF_LOG("NORM_FUSE_SELFTEST_FAIL swa kvq0 max_abs_diff=%.6g band=%.6g\n",
                       mswa, 0.25f);
                ok = 0;
            }
        }
        NF_LOG("NORM_FUSE_SELFTEST kvq0 max q=%.6g v=%.6g ring=%.6g swa=%.6g\n",
               mq, mv, mring, mswa);
    }

    NF_LOG("NORM_FUSE_SELFTEST_STAGE kvq0 done\n");
    /* ---- kvq == 1 arm: fp8 codec rows, decoded comparison ---- */
    if (cudaMemset(ring_f, 0, ring_bytes) != cudaSuccess ||
        cudaMemset(ring_r, 0, ring_bytes) != cudaSuccess ||
        cudaMemset(swa_f, 0, swa_bytes) != cudaSuccess ||
        cudaMemset(swa_r, 0, swa_bytes) != cudaSuccess ||
        cudaMemcpy(q_f, hq_in, q_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(q_r, hq_in, q_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(k_in, hk_in, v_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        NF_LOG("NORM_FUSE_SELFTEST_FAIL reupload kvq1\n");
        ok = 0; goto done;
    }
    if (ig_dsv4_fused_qnorm_rope_kv(
            q_f, k_in, v_f, wnorm, ring_f, swa_f, pos, cos_sin, n_tok, n_head,
            eps, 1u, head_dim + 4u, n_swa, swa_window) == 0 ||
        ig_gqa_head_rms_norm(q_r, NULL, n_tok * n_head, head_dim, eps) == 0 ||
        ig_dsv4_rope_tail_pos(q_r, pos, n_tok, n_head, head_dim, rot_dim,
                              n_ctx_orig, freq_base, freq_scale, ext_factor,
                              attn_factor, beta_fast, beta_slow, 0u) == 0 ||
        ig_rms_norm(v_r, k_in, wnorm, head_dim, n_tok, eps) == 0 ||
        ig_dsv4_rope_tail_pos(v_r, pos, n_tok, 1u, head_dim, rot_dim,
                              n_ctx_orig, freq_base, freq_scale, ext_factor,
                              attn_factor, beta_fast, beta_slow, 0u) == 0 ||
        ig_dsv4_fp8_sim(v_r, n_tok, head_dim, rot_dim) == 0 ||
        ig_dsv4_kv_store((char *)ring_r + ring_off1, v_r, head_dim, 1u, 0u,
                          NULL) == 0 ||
        ig_paged_kv_store_bf16(swa_r, v_r, head_dim, 0u,
                               (const uint32_t *)pos, 0u, swa_window) == 0) {
        NF_LOG("NORM_FUSE_SELFTEST_FAIL launch kvq1\n");
        ok = 0; goto done;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        NF_LOG("NORM_FUSE_SELFTEST_FAIL sync2\n");
        ok = 0; goto done;
    }
    {
        float *dec_f = hrf, *dec_r = hrr;
        unsigned char *rb_f = (unsigned char *)malloc(head_dim + 4u);
        unsigned char *rb_r = (unsigned char *)malloc(head_dim + 4u);
        if (!rb_f || !rb_r) {
            NF_LOG("NORM_FUSE_SELFTEST_FAIL host alloc kvq1\n");
            free(rb_f); free(rb_r);
            ok = 0; goto done;
        }
        if (cudaMemcpy(rb_f, (char *)ring_f + ring_off1, head_dim + 4u, cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(rb_r, (char *)ring_r + ring_off1, head_dim + 4u, cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(hv_f, v_f, v_bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(hv_r, v_r, v_bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(hq_f, q_f, q_bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(hq_r, q_r, q_bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(hswa_f, (char *)swa_f + swa_off, head_dim * 2, cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(hswa_r, (char *)swa_r + swa_off, head_dim * 2, cudaMemcpyDeviceToHost) != cudaSuccess) {
            NF_LOG("NORM_FUSE_SELFTEST_FAIL read kvq1\n");
            free(rb_f); free(rb_r);
            ok = 0; goto done;
        }
        nf_decode_fp8_row(rb_f, head_dim, dec_f);
        nf_decode_fp8_row(rb_r, head_dim, dec_r);
        float mq = 0.0f, mv = 0.0f, mring = 0.0f, mscale = 0.0f;
        float sf, sr2;
        memcpy(&sf, rb_f + head_dim, 4);
        memcpy(&sr2, rb_r + head_dim, 4);
        mscale = fabsf(sf - sr2);
        ok &= nf_cmp_band("q kvq1", hq_f, hq_r, n_tok * n_head * head_dim,
                          1.0e-3f, &mq);
        ok &= nf_cmp_band("v kvq1", hv_f, hv_r, n_tok * head_dim, 0.25f, &mv);
        ok &= nf_cmp_band("ring kvq1 decoded", dec_f, dec_r, head_dim, 0.25f,
                          &mring);
        if (mscale > 0.25f) {
            NF_LOG("NORM_FUSE_SELFTEST_FAIL ring scale kvq1 diff=%.6g band=%.6g\n",
                   mscale, 0.25f);
            ok = 0;
        }
        NF_LOG("NORM_FUSE_SELFTEST kvq1 max q=%.6g v=%.6g ring_dec=%.6g scale=%.6g\n",
               mq, mv, mring, mscale);
        free(rb_f);
        free(rb_r);
    }

    NF_LOG("NORM_FUSE_SELFTEST_STAGE kvq1 done\n");
    /* ---- negative shape-contract checks ---- */
    if (ig_dsv4_fused_qnorm_rope_kv(q_f, k_in, v_f, wnorm, ring_f, NULL, pos,
                                    cos_sin, n_tok, n_head, eps, 1u,
                                    head_dim + 4u, 0u, swa_window) != 0 ||
        ig_dsv4_fused_qnorm_rope_kv(q_f, k_in, v_f, wnorm, ring_f, NULL, pos,
                                    cos_sin, n_tok, n_head, eps, 2u,
                                    head_dim + 4u, n_swa, swa_window) != 0 ||
        ig_dsv4_fused_qnorm_rope_kv(NULL, k_in, v_f, wnorm, ring_f, NULL, pos,
                                    cos_sin, n_tok, n_head, eps, 1u,
                                    head_dim + 4u, n_swa, swa_window) != 0) {
        NF_LOG("NORM_FUSE_SELFTEST_FAIL negative shape contract accepted\n");
        ok = 0;
    }
    pass = ok;
done:
    if (q_f) cudaFree(q_f);
    if (q_r) cudaFree(q_r);
    if (k_in) cudaFree(k_in);
    if (v_f) cudaFree(v_f);
    if (v_r) cudaFree(v_r);
    if (wnorm) cudaFree(wnorm);
    if (pos) cudaFree(pos);
    if (cos_sin) cudaFree(cos_sin);
    if (ring_f) cudaFree(ring_f);
    if (ring_r) cudaFree(ring_r);
    if (swa_f) cudaFree(swa_f);
    if (swa_r) cudaFree(swa_r);
    free(hq_in);
    free(hq_f);
    free(hq_r);
    free(hv_f);
    free(hv_r);
    free(hswa_f);
    free(hswa_r);
    free(hrf);
    free(hrr);
    free(hk_in);
    free(hwn);
    if (pass) NF_LOG("NORM_FUSE_SELFTEST_OK\n");
    return pass ? 1 : 0;
}
