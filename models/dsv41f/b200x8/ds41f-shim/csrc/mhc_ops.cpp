// mhc_ops.cpp - host reference for the mHC operator group.
//
// Upstream: tile-kernels==2.1.0 (wheel), driven by DeepInfer
//   deepinfer/model_executor/models/v4_modules/mhc_ops.py:8-14 (the six calls)
//   deepinfer/model_executor/models/v4_modules/mhc_ops.py:25-125 (views)
//   deepinfer/model_executor/models/v4_modules/hc.py:317-364 (_hc_pre)
// Contract: csrc/d41f_abi_mhc.h.
//
// Each body reproduces the corresponding exported TileLang kernel expression
// for expression, in the dtype the kernel uses (all six are f32 device code),
// so a parity harness can compare them byte for byte. Where the device code is
// not fully determined by the source, the comment says so:
//
//   * mhc_pre_split_mixes and mhc_sinkhorn call expf / rsqrtf, i.e. the CUDA
//     device libm (documented <=2 ulp). The host uses std::exp / std::sqrt.
//   * mhc_pre_apply_mix and mhc_pre_split_mixes use explicit tl::fma2, so those
//     are fused. mhc_post's emitted source has plain `acc + a*b` expressions,
//     so its fusion is the compiler's choice; this body assumes nvcc's default
//     -fmad=true contraction (one fma per step).
//   * mhc_sinkhorn's 4-term sums are the tl::AllReduce butterfly, whose pairing
//     is pinned in vendor/TileLang/include/tl_templates/cuda/reduce.h (see
//     butterfly_reduce_scalar): <-offset threads/2, then threads/2 recursively>.
//     The host sums below use exactly that pairing, not a left-to-right sum.
//
// Dispatch: each body is exported as d41f_<op>_ref (the oracle, always
// compiled) and the dispatching name d41f_<op> is a WEAK alias of it (see the
// bottom of the file). csrc/cuda/w5g1_mhc_cuda.cu gives d41f_<op> a strong
// definition under DS41F_WITH_CUDA_OPS=1, so the linker drops the weak alias and
// a call either reaches a compiled kernel or returns D41F_ERR_UNSUPPORTED naming
// the argument tuple. The switch is link-time; there is no runtime fallback.

#include "d41f_abi.h"
#include "d41f_abi_mhc.h"
#include "d41f_internal.h"

#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

constexpr int32_t kDtypeF32 = D41F_DTYPE_F32;
constexpr int32_t kDtypeBf16 = D41F_DTYPE_BF16;

constexpr int64_t kHidden = D41F_MHC_HIDDEN;
constexpr int64_t kMult = D41F_MHC_MULT;
constexpr int64_t kMult2 = D41F_MHC_MULT2;
constexpr int64_t kMult3 = D41F_MHC_MULT3;
constexpr int64_t kNSplits = D41F_MHC_N_SPLITS;
constexpr int64_t kRmsGroup = D41F_MHC_RMS_GROUP;
constexpr int64_t kSinkhornIters = D41F_MHC_SINKHORN_ITERS;

// The two literals baked into mhc_pre_split_mixes by the export. They come from
// the layer config, not from the kernel: hc_pre_eps and hc_post_mult_value.
//
// hc_post_mult_value is 2.0 (DeepInfer `hugging_face/config.py:27`), and the checkpoint
// overrides neither key. It is NOT hc_dynamic_scale: that key defaults to 0.01
// (`config.py:24`) and only initialises the [3] lane-scale parameter (`hc_blocks.py:39,41`).
// The two keys are 200x apart, and taking the wrong one put 0.01 here, which made the
// attention output enter the trunk 200x too weakly (post was exactly 1/200 of the
// reference's on all 1536 nonzero entries).
//
// The export bakes this value as a device-code literal
// (`vendor/TileLang/kernels/w5g1/mhc_pre_split_mixes/v41/kernel.cu`), so this constant and
// that literal must agree. A runtime route would need a re-export that takes the scalar as
// a kernel parameter; the vendored export has none (its seven parameters are all pointers
// plus `num_tokens`), so the baked literal is currently the only route.
constexpr float kPreEps = 1e-6f;
constexpr float kPostMult = 2.0f;
// Baked into mhc_sinkhorn: hc_sinkhorn_eps.
constexpr float kSinkhornEps = 1e-6f;
// Baked into mhc_reduce_partials_and_rmsnorm: hc_norm_eps.
constexpr float kNormEps = 1e-20f;

int32_t failf(int32_t code, const char *format, ...) {
    char message[256];
    va_list args;
    va_start(args, format);
    std::vsnprintf(message, sizeof(message), format, args);
    va_end(args);
    d41f_internal_set_error(message);
    return code;
}

// ---------------------------------------------------------------- bf16 helpers

// bf16 -> f32 is exact (bf16 is the top 16 bits of f32).
float bf16_to_f32(uint16_t value) {
    const uint32_t bits = static_cast<uint32_t>(value) << 16;
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

// f32 -> bf16 with round-to-nearest-even, which is what __float2bfloat16_rn (the
// conversion the emitted kernels use) does.
uint16_t f32_to_bf16(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);  // NaN stays NaN
    }
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7fffu + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

// ------------------------------------------------------------------ validation

int32_t require_desc(const d41f_tensor *tensor, const char *role) {
    if (tensor == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: descriptor is null", role);
    }
    if (d41f_check_tensor(tensor) != D41F_OK) {
        return failf(D41F_ERR_INVALID, "%s: malformed descriptor", role);
    }
    if (tensor->data == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: data pointer is null", role);
    }
    return D41F_OK;
}

// Exact rank, exact shape, dense last axis, and an optional row stride that must
// be exactly the dense one (these kernels have no stride arguments at all).
int32_t require_shape(const d41f_tensor *tensor, const char *role, int32_t dtype, int32_t ndim,
                      const int64_t *shape) {
    int32_t rc = require_desc(tensor, role);
    if (rc != D41F_OK) {
        return rc;
    }
    if (tensor->dtype != dtype) {
        return failf(D41F_ERR_UNSUPPORTED, "%s: dtype %d is not the entry's dtype %d", role,
                     static_cast<int>(tensor->dtype), static_cast<int>(dtype));
    }
    if (tensor->ndim != ndim) {
        return failf(D41F_ERR_SHAPE, "%s: expected %d-D, got ndim %d", role,
                     static_cast<int>(ndim), static_cast<int>(tensor->ndim));
    }
    int64_t dense = 1;
    for (int32_t axis = ndim - 1; axis >= 0; --axis) {
        if (tensor->shape[axis] != shape[axis]) {
            return failf(D41F_ERR_SHAPE, "%s: shape[%d] is %lld, expected %lld", role,
                         static_cast<int>(axis), static_cast<long long>(tensor->shape[axis]),
                         static_cast<long long>(shape[axis]));
        }
        if (tensor->stride[axis] != dense) {
            return failf(D41F_ERR_UNSUPPORTED,
                         "%s: must be dense row-major, stride[%d] is %lld, expected %lld", role,
                         static_cast<int>(axis), static_cast<long long>(tensor->stride[axis]),
                         static_cast<long long>(dense));
        }
        dense *= shape[axis];
    }
    return D41F_OK;
}

const float *f32c(const d41f_tensor *t) { return static_cast<const float *>(t->data); }
float *f32m(d41f_tensor *t) { return static_cast<float *>(t->data); }
const uint16_t *bf16c(const d41f_tensor *t) { return static_cast<const uint16_t *>(t->data); }
uint16_t *bf16m(d41f_tensor *t) { return static_cast<uint16_t *>(t->data); }

// ------------------------------------------------------------------- the bodies

// S1: out[t, m, h] = x[t, h] for every mhc path. Bitwise copy.
int32_t expand_body(const d41f_tensor *x, d41f_tensor *out, void *stream) {
    (void)stream;
    if (x == nullptr || x->ndim != 2) {
        return failf(D41F_ERR_SHAPE, "d41f_mhc_expand: x must be 2-D [n, 5120]");
    }
    const int64_t n = x->shape[0];
    const int64_t x_shape[2] = {n, kHidden};
    const int64_t out_shape[3] = {n, kMult, kHidden};
    int32_t rc = require_shape(x, "x", kDtypeBf16, 2, x_shape);
    if (rc != D41F_OK) return rc;
    rc = require_shape(out, "out", kDtypeBf16, 3, out_shape);
    if (rc != D41F_OK) return rc;

    const uint16_t *src = bf16c(x);
    uint16_t *dst = bf16m(out);
    for (int64_t t = 0; t < n; ++t) {
        const uint16_t *row = src + t * kHidden;
        for (int64_t m = 0; m < kMult; ++m) {
            std::memcpy(dst + (t * kMult + m) * kHidden, row,
                        static_cast<size_t>(kHidden) * sizeof(uint16_t));
        }
    }
    return D41F_OK;
}

// S2: out[t, h] = bf16(sum_m mix[t, m] * x[t, m, h]), accumulated m = 0..3 with
// one fma per step (the emitted kernel is a chain of tl::fma2 starting from 0).
int32_t pre_apply_mix_body(const d41f_tensor *x, const d41f_tensor *mix, d41f_tensor *out,
                           void *stream) {
    (void)stream;
    if (x == nullptr || x->ndim != 3) {
        return failf(D41F_ERR_SHAPE, "d41f_mhc_pre_apply_mix: x must be 3-D [n, 4, 5120]");
    }
    const int64_t n = x->shape[0];
    const int64_t x_shape[3] = {n, kMult, kHidden};
    const int64_t mix_shape[2] = {n, kMult};
    const int64_t out_shape[2] = {n, kHidden};
    int32_t rc = require_shape(x, "x", kDtypeBf16, 3, x_shape);
    if (rc != D41F_OK) return rc;
    rc = require_shape(mix, "mix", kDtypeF32, 2, mix_shape);
    if (rc != D41F_OK) return rc;
    rc = require_shape(out, "out", kDtypeBf16, 2, out_shape);
    if (rc != D41F_OK) return rc;

    const uint16_t *x_ptr = bf16c(x);
    const float *mix_ptr = f32c(mix);
    uint16_t *out_ptr = bf16m(out);
    for (int64_t t = 0; t < n; ++t) {
        const float *mix_row = mix_ptr + t * kMult;
        for (int64_t h = 0; h < kHidden; ++h) {
            float acc = 0.0f;
            for (int64_t m = 0; m < kMult; ++m) {
                acc = std::fma(mix_row[m], bf16_to_f32(x_ptr[(t * kMult + m) * kHidden + h]), acc);
            }
            out_ptr[t * kHidden + h] = f32_to_bf16(acc);
        }
    }
    return D41F_OK;
}

// S2: the 24 raw mixes -> pre (sigmoid + eps), post (sigmoid * hc_post_mult_value,
// 2.0), comb (affine). Group boundaries: [0,4) pre, [4,8) post, [8,24) comb.
int32_t pre_split_mixes_body(const d41f_tensor *input_mixes, const d41f_tensor *mhc_scale,
                             const d41f_tensor *mhc_base, d41f_tensor *pre_layer_mix,
                             d41f_tensor *post_layer_mix, d41f_tensor *comb_res_mix,
                             void *stream) {
    (void)stream;
    if (input_mixes == nullptr || input_mixes->ndim != 2) {
        return failf(D41F_ERR_SHAPE,
                     "d41f_mhc_pre_split_mixes: input_mixes must be 2-D [n, 24]");
    }
    const int64_t n = input_mixes->shape[0];
    const int64_t in_shape[2] = {n, kMult3};
    const int64_t scale_shape[1] = {3};
    const int64_t base_shape[1] = {kMult3};
    const int64_t pre_shape[2] = {n, kMult};
    const int64_t post_shape[2] = {n, kMult};
    const int64_t comb_shape[2] = {n, kMult2};
    int32_t rc = require_shape(input_mixes, "input_mixes", kDtypeF32, 2, in_shape);
    if (rc != D41F_OK) return rc;
    rc = require_shape(mhc_scale, "mhc_scale", kDtypeF32, 1, scale_shape);
    if (rc != D41F_OK) return rc;
    rc = require_shape(mhc_base, "mhc_base", kDtypeF32, 1, base_shape);
    if (rc != D41F_OK) return rc;
    rc = require_shape(pre_layer_mix, "pre_layer_mix", kDtypeF32, 2, pre_shape);
    if (rc != D41F_OK) return rc;
    rc = require_shape(post_layer_mix, "post_layer_mix", kDtypeF32, 2, post_shape);
    if (rc != D41F_OK) return rc;
    rc = require_shape(comb_res_mix, "comb_res_mix", kDtypeF32, 2, comb_shape);
    if (rc != D41F_OK) return rc;

    const float *in_ptr = f32c(input_mixes);
    const float *scale = f32c(mhc_scale);
    const float *base = f32c(mhc_base);
    float *pre_ptr = f32m(pre_layer_mix);
    float *post_ptr = f32m(post_layer_mix);
    float *comb_ptr = f32m(comb_res_mix);
    for (int64_t t = 0; t < n; ++t) {
        const float *row = in_ptr + t * kMult3;
        for (int64_t m = 0; m < kMult; ++m) {
            const float pre_z = std::fma(row[m], scale[0], base[m]);
            const float pre_e = std::exp(-pre_z);
            pre_ptr[t * kMult + m] = 1.0f / (1.0f + pre_e) + kPreEps;

            const float post_z = std::fma(row[kMult + m], scale[1], base[kMult + m]);
            const float post_e = std::exp(-post_z);
            post_ptr[t * kMult + m] = (1.0f / (1.0f + post_e)) * kPostMult;
        }
        for (int64_t k = 0; k < kMult2; ++k) {
            const int64_t src = 2 * kMult + k;
            comb_ptr[t * kMult2 + k] = std::fma(row[src], scale[2], base[src]);
        }
    }
    return D41F_OK;
}

// The two tl::AllReduce<SumOp, ...> trees of the sinkhorn kernel, with the exact
// butterfly pairing from vendor/TileLang/include/tl_templates/cuda/reduce.h:
//   rows: AllReduce<SumOp, 4, 1>  -> offset 2 then 1 -> (v0+v2)+(v1+v3)
//   cols: AllReduce<SumOp, 16, 4> -> offset 8 then 4 -> (m0c+m2c)+(m1c+m3c)
float row_sum4(const float m[4][4], int row) {
    return (m[row][0] + m[row][2]) + (m[row][1] + m[row][3]);
}

float col_sum4(const float m[4][4], int col) {
    return (m[0][col] + m[2][col]) + (m[1][col] + m[3][col]);
}

// One token's 20 Sinkhorn iterations. Iteration 1 is the row softmax (max, exp,
// divide by the row sum WITHOUT eps, then add eps); the column pass and all 19
// remaining iterations divide by (sum + eps).
//
// Extracted from `sinkhorn_body` so the fused `split_sinkhorn` oracle runs the
// very same arithmetic on the row the split just produced instead of a second
// copy of it: the pair's two bodies and the fused body cannot drift apart.
void sinkhorn_row(const float src[16], float dst[16]) {
    float m[4][4];
    // Iteration 1: row softmax. max is order-free; the exponentials are then
    // reduced with the butterfly tree the device uses.
    for (int r = 0; r < 4; ++r) {
        float row_max = -INFINITY;
        for (int c = 0; c < 4; ++c) {
            row_max = std::fmax(row_max, src[r * 4 + c]);
        }
        float e[4];
        for (int c = 0; c < 4; ++c) {
            e[c] = std::exp(src[r * 4 + c] - row_max);
        }
        const float row_sum = (e[0] + e[2]) + (e[1] + e[3]);
        for (int c = 0; c < 4; ++c) {
            m[r][c] = e[c] / row_sum + kSinkhornEps;
        }
    }
    for (int c = 0; c < 4; ++c) {
        const float col_sum = col_sum4(m, c);
        for (int r = 0; r < 4; ++r) {
            m[r][c] = m[r][c] / (col_sum + kSinkhornEps);
        }
    }
    for (int64_t it = 1; it < kSinkhornIters; ++it) {
        for (int r = 0; r < 4; ++r) {
            const float row_sum = row_sum4(m, r);
            for (int c = 0; c < 4; ++c) {
                m[r][c] = m[r][c] / (row_sum + kSinkhornEps);
            }
        }
        for (int c = 0; c < 4; ++c) {
            const float col_sum = col_sum4(m, c);
            for (int r = 0; r < 4; ++r) {
                m[r][c] = m[r][c] / (col_sum + kSinkhornEps);
            }
        }
    }
    for (int k = 0; k < 16; ++k) {
        dst[k] = m[k / 4][k % 4];
    }
}

int32_t sinkhorn_body(const d41f_tensor *comb_res_mix, d41f_tensor *out, void *stream) {
    (void)stream;
    if (comb_res_mix == nullptr || comb_res_mix->ndim != 3) {
        return failf(D41F_ERR_SHAPE, "d41f_mhc_sinkhorn: comb_res_mix must be 3-D [n, 4, 4]");
    }
    const int64_t n = comb_res_mix->shape[0];
    const int64_t in_shape[3] = {n, kMult, kMult};
    int32_t rc = require_shape(comb_res_mix, "comb_res_mix", kDtypeF32, 3, in_shape);
    if (rc != D41F_OK) return rc;
    rc = require_shape(out, "out", kDtypeF32, 3, in_shape);
    if (rc != D41F_OK) return rc;

    const float *in_ptr = f32c(comb_res_mix);
    float *out_ptr = f32m(out);
    for (int64_t t = 0; t < n; ++t) {
        sinkhorn_row(in_ptr + t * kMult2, out_ptr + t * kMult2);
    }
    return D41F_OK;
}

// post's value for one (token, path m, hidden column): c * d + sum_j a[j * 4 + m] * b,
// one fma per j in ascending order. Extracted from `post_body` so the fused
// `post_apply_mix` oracle computes the trunk element with the pair's own
// expression rather than a second copy of it.
float post_value(const float *comb_row, const uint16_t *residual_column, int64_t m,
                 float post_mix_m, uint16_t x_bits) {
    float acc = post_mix_m * bf16_to_f32(x_bits);
    for (int64_t j = 0; j < kMult; ++j) {
        acc = std::fma(comb_row[j * kMult + m], bf16_to_f32(residual_column[j * kHidden]), acc);
    }
    return acc;
}

// S2/S15/S19: out[t, m, h] = bf16(c[t, m] * d[t, h] + sum_j a[t, j, m] * b[t, j, h]),
// where the flat 16-float row of `a` is indexed a[j * 4 + m] (that is how the
// kernel reads a_frag).
int32_t post_body(const d41f_tensor *comb_res_mix, const d41f_tensor *residual,
                  const d41f_tensor *post_layer_mix, const d41f_tensor *x, d41f_tensor *out,
                  void *stream) {
    (void)stream;
    if (x == nullptr || x->ndim != 2) {
        return failf(D41F_ERR_SHAPE, "d41f_mhc_post: x must be 2-D [n, 5120]");
    }
    const int64_t n = x->shape[0];
    const int64_t comb_shape[3] = {n, kMult, kMult};
    const int64_t residual_shape[3] = {n, kMult, kHidden};
    const int64_t mix_shape[2] = {n, kMult};
    const int64_t x_shape[2] = {n, kHidden};
    int32_t rc = require_shape(comb_res_mix, "comb_res_mix", kDtypeF32, 3, comb_shape);
    if (rc != D41F_OK) return rc;
    rc = require_shape(residual, "residual", kDtypeBf16, 3, residual_shape);
    if (rc != D41F_OK) return rc;
    rc = require_shape(post_layer_mix, "post_layer_mix", kDtypeF32, 2, mix_shape);
    if (rc != D41F_OK) return rc;
    rc = require_shape(x, "x", kDtypeBf16, 2, x_shape);
    if (rc != D41F_OK) return rc;
    rc = require_shape(out, "out", kDtypeBf16, 3, residual_shape);
    if (rc != D41F_OK) return rc;

    const float *a_ptr = f32c(comb_res_mix);
    const uint16_t *b_ptr = bf16c(residual);
    const float *c_ptr = f32c(post_layer_mix);
    const uint16_t *d_ptr = bf16c(x);
    uint16_t *out_ptr = bf16m(out);
    for (int64_t t = 0; t < n; ++t) {
        const float *a_row = a_ptr + t * kMult2;
        const float *c_row = c_ptr + t * kMult;
        const uint16_t *residual_row = b_ptr + t * kMult * kHidden;
        const uint16_t *x_row = d_ptr + t * kHidden;
        for (int64_t m = 0; m < kMult; ++m) {
            for (int64_t h = 0; h < kHidden; ++h) {
                const float acc = post_value(a_row, residual_row + h, m, c_row[m], x_row[h]);
                out_ptr[(t * kMult + m) * kHidden + h] = f32_to_bf16(acc);
            }
        }
    }
    return D41F_OK;
}

// FUSED S2: the pair `pre_split_mixes` + `sinkhorn` in one body.
//
// It is the two bodies above, chained on the value they hand over: the 24 raw
// mixtures produce pre/post exactly as `pre_split_mixes_body` writes them, and
// the 16 comb values they also produce go straight into `sinkhorn_row` - which
// is the same function `sinkhorn_body` calls, so the 20 iterations cannot
// differ. The comb row lives on the stack, which is exactly the container that
// changes on the device (global memory -> shared memory); no expression moves.
int32_t split_sinkhorn_body(const d41f_tensor *input_mixes, const d41f_tensor *mhc_scale,
                            const d41f_tensor *mhc_base, d41f_tensor *pre_layer_mix,
                            d41f_tensor *post_layer_mix, d41f_tensor *comb_res_mix,
                            void *stream) {
    (void)stream;
    if (input_mixes == nullptr || input_mixes->ndim != 2) {
        return failf(D41F_ERR_SHAPE,
                     "d41f_mhc_split_sinkhorn: input_mixes must be 2-D [n, 24]");
    }
    const int64_t n = input_mixes->shape[0];
    const int64_t in_shape[2] = {n, kMult3};
    const int64_t scale_shape[1] = {3};
    const int64_t base_shape[1] = {kMult3};
    const int64_t pre_shape[2] = {n, kMult};
    const int64_t post_shape[2] = {n, kMult};
    const int64_t comb_shape[3] = {n, kMult, kMult};
    int32_t rc = require_shape(input_mixes, "input_mixes", kDtypeF32, 2, in_shape);
    if (rc != D41F_OK) return rc;
    rc = require_shape(mhc_scale, "mhc_scale", kDtypeF32, 1, scale_shape);
    if (rc != D41F_OK) return rc;
    rc = require_shape(mhc_base, "mhc_base", kDtypeF32, 1, base_shape);
    if (rc != D41F_OK) return rc;
    rc = require_shape(pre_layer_mix, "pre_layer_mix", kDtypeF32, 2, pre_shape);
    if (rc != D41F_OK) return rc;
    rc = require_shape(post_layer_mix, "post_layer_mix", kDtypeF32, 2, post_shape);
    if (rc != D41F_OK) return rc;
    rc = require_shape(comb_res_mix, "comb_res_mix", kDtypeF32, 3, comb_shape);
    if (rc != D41F_OK) return rc;

    const float *in_ptr = f32c(input_mixes);
    const float *scale = f32c(mhc_scale);
    const float *base = f32c(mhc_base);
    float *pre_ptr = f32m(pre_layer_mix);
    float *post_ptr = f32m(post_layer_mix);
    float *comb_ptr = f32m(comb_res_mix);
    for (int64_t t = 0; t < n; ++t) {
        const float *row = in_ptr + t * kMult3;
        for (int64_t m = 0; m < kMult; ++m) {
            const float pre_z = std::fma(row[m], scale[0], base[m]);
            const float pre_e = std::exp(-pre_z);
            pre_ptr[t * kMult + m] = 1.0f / (1.0f + pre_e) + kPreEps;

            const float post_z = std::fma(row[kMult + m], scale[1], base[kMult + m]);
            const float post_e = std::exp(-post_z);
            post_ptr[t * kMult + m] = (1.0f / (1.0f + post_e)) * kPostMult;
        }
        float comb[kMult2];
        for (int64_t k = 0; k < kMult2; ++k) {
            const int64_t src = 2 * kMult + k;
            comb[k] = std::fma(row[src], scale[2], base[src]);
        }
        sinkhorn_row(comb, comb_ptr + t * kMult2);
    }
    return D41F_OK;
}

// FUSED S2/S15/S19: the pair `post` + `pre_apply_mix` in one body.
//
// Each trunk element is `post_value` (the function `post_body` calls), rounded to
// bf16 exactly as the pair's store rounds it, then widened back and folded into
// apply's accumulator in ascending m - which is `pre_apply_mix_body`'s chain with
// the store/load in between removed. The iteration order differs from the two
// bodies' (h outside m, one token at a time); every output element is an
// independent chain, so the bytes do not depend on the order the elements are
// visited in.
int32_t post_apply_mix_body(const d41f_tensor *comb_res_mix, const d41f_tensor *residual,
                           const d41f_tensor *post_layer_mix, const d41f_tensor *x,
                           const d41f_tensor *pre_layer_mix, d41f_tensor *trunk,
                           d41f_tensor *mixed, void *stream) {
    (void)stream;
    if (x == nullptr || x->ndim != 2) {
        return failf(D41F_ERR_SHAPE, "d41f_mhc_post_apply_mix: x must be 2-D [n, 5120]");
    }
    const int64_t n = x->shape[0];
    const int64_t comb_shape[3] = {n, kMult, kMult};
    const int64_t residual_shape[3] = {n, kMult, kHidden};
    const int64_t mix_shape[2] = {n, kMult};
    const int64_t x_shape[2] = {n, kHidden};
    int32_t rc = require_shape(comb_res_mix, "comb_res_mix", kDtypeF32, 3, comb_shape);
    if (rc != D41F_OK) return rc;
    rc = require_shape(residual, "residual", kDtypeBf16, 3, residual_shape);
    if (rc != D41F_OK) return rc;
    rc = require_shape(post_layer_mix, "post_layer_mix", kDtypeF32, 2, mix_shape);
    if (rc != D41F_OK) return rc;
    rc = require_shape(x, "x", kDtypeBf16, 2, x_shape);
    if (rc != D41F_OK) return rc;
    rc = require_shape(pre_layer_mix, "pre_layer_mix", kDtypeF32, 2, mix_shape);
    if (rc != D41F_OK) return rc;
    rc = require_shape(trunk, "trunk", kDtypeBf16, 3, residual_shape);
    if (rc != D41F_OK) return rc;
    rc = require_shape(mixed, "mixed", kDtypeBf16, 2, x_shape);
    if (rc != D41F_OK) return rc;

    const float *a_ptr = f32c(comb_res_mix);
    const uint16_t *b_ptr = bf16c(residual);
    const float *c_ptr = f32c(post_layer_mix);
    const uint16_t *d_ptr = bf16c(x);
    const float *pre_ptr = f32c(pre_layer_mix);
    uint16_t *trunk_ptr = bf16m(trunk);
    uint16_t *mixed_ptr = bf16m(mixed);
    for (int64_t t = 0; t < n; ++t) {
        const float *a_row = a_ptr + t * kMult2;
        const float *c_row = c_ptr + t * kMult;
        const float *pre_row = pre_ptr + t * kMult;
        const uint16_t *residual_row = b_ptr + t * kMult * kHidden;
        const uint16_t *x_row = d_ptr + t * kHidden;
        for (int64_t h = 0; h < kHidden; ++h) {
            float acc = 0.0f;
            for (int64_t m = 0; m < kMult; ++m) {
                const uint16_t bits =
                    f32_to_bf16(post_value(a_row, residual_row + h, m, c_row[m], x_row[h]));
                trunk_ptr[(t * kMult + m) * kHidden + h] = bits;
                acc = std::fma(pre_row[m], bf16_to_f32(bits), acc);
            }
            mixed_ptr[t * kHidden + h] = f32_to_bf16(acc);
        }
    }
    return D41F_OK;
}

// S2: split-K reduction + RMSNorm epilogue. The 16 partials are summed in
// ascending split order (the device loop is serial), so those sums are exact.
int32_t reduce_body(const d41f_tensor *out_mul_splitted, const d41f_tensor *sqrsum_splitted,
                    d41f_tensor *out_mul, d41f_tensor *sqrsum, d41f_tensor *out, void *stream) {
    (void)stream;
    if (out_mul_splitted == nullptr || out_mul_splitted->ndim != 4) {
        return failf(D41F_ERR_SHAPE,
                     "d41f_mhc_reduce_partials_and_rmsnorm: out_mul_splitted must be 4-D "
                     "[16, n, 1, 24]");
    }
    const int64_t n = out_mul_splitted->shape[1];
    const int64_t om_shape[4] = {kNSplits, n, 1, kMult3};
    const int64_t ss_shape[3] = {kNSplits, n, 1};
    const int64_t out_mul_shape[3] = {n, 1, kMult3};
    const int64_t sqrsum_shape[2] = {n, 1};
    const int64_t out_shape[2] = {n, kMult3};
    int32_t rc = require_shape(out_mul_splitted, "out_mul_splitted", kDtypeF32, 4, om_shape);
    if (rc != D41F_OK) return rc;
    rc = require_shape(sqrsum_splitted, "sqrsum_splitted", kDtypeF32, 3, ss_shape);
    if (rc != D41F_OK) return rc;
    rc = require_shape(out_mul, "out_mul", kDtypeF32, 3, out_mul_shape);
    if (rc != D41F_OK) return rc;
    rc = require_shape(sqrsum, "sqrsum", kDtypeF32, 2, sqrsum_shape);
    if (rc != D41F_OK) return rc;
    rc = require_shape(out, "out", kDtypeF32, 2, out_shape);
    if (rc != D41F_OK) return rc;

    const float *om_ptr = f32c(out_mul_splitted);
    const float *ss_ptr = f32c(sqrsum_splitted);
    float *out_mul_ptr = f32m(out_mul);
    float *sqrsum_ptr = f32m(sqrsum);
    float *out_ptr = f32m(out);
    for (int64_t t = 0; t < n; ++t) {
        float total = 0.0f;
        for (int64_t s = 0; s < kNSplits; ++s) {
            total = total + ss_ptr[s * n + t];
        }
        sqrsum_ptr[t] = total;
        const float rms = 1.0f / std::sqrt(total / static_cast<float>(kRmsGroup) + kNormEps);
        for (int64_t c = 0; c < kMult3; ++c) {
            float acc = 0.0f;
            for (int64_t s = 0; s < kNSplits; ++s) {
                acc = acc + om_ptr[(s * n + t) * kMult3 + c];
            }
            out_mul_ptr[t * kMult3 + c] = acc;
            out_ptr[t * kMult3 + c] = 0.0f + (acc * rms);
        }
    }
    return D41F_OK;
}

}  // namespace

extern "C" {

int32_t d41f_mhc_expand_ref(const d41f_tensor *x, d41f_tensor *out, void *stream) {
    return expand_body(x, out, stream);
}

int32_t d41f_mhc_pre_apply_mix_ref(const d41f_tensor *x, const d41f_tensor *mix, d41f_tensor *out,
                                   void *stream) {
    return pre_apply_mix_body(x, mix, out, stream);
}

int32_t d41f_mhc_pre_split_mixes_ref(const d41f_tensor *input_mixes, const d41f_tensor *mhc_scale,
                                     const d41f_tensor *mhc_base, d41f_tensor *pre_layer_mix,
                                     d41f_tensor *post_layer_mix, d41f_tensor *comb_res_mix,
                                     void *stream) {
    return pre_split_mixes_body(input_mixes, mhc_scale, mhc_base, pre_layer_mix, post_layer_mix,
                                comb_res_mix, stream);
}

int32_t d41f_mhc_sinkhorn_ref(const d41f_tensor *comb_res_mix, d41f_tensor *out, void *stream) {
    return sinkhorn_body(comb_res_mix, out, stream);
}

int32_t d41f_mhc_post_ref(const d41f_tensor *comb_res_mix, const d41f_tensor *residual,
                          const d41f_tensor *post_layer_mix, const d41f_tensor *x,
                          d41f_tensor *out, void *stream) {
    return post_body(comb_res_mix, residual, post_layer_mix, x, out, stream);
}

int32_t d41f_mhc_split_sinkhorn_ref(const d41f_tensor *input_mixes,
                                    const d41f_tensor *mhc_scale, const d41f_tensor *mhc_base,
                                    d41f_tensor *pre_layer_mix, d41f_tensor *post_layer_mix,
                                    d41f_tensor *comb_res_mix, void *stream) {
    return split_sinkhorn_body(input_mixes, mhc_scale, mhc_base, pre_layer_mix, post_layer_mix,
                               comb_res_mix, stream);
}

int32_t d41f_mhc_post_apply_mix_ref(const d41f_tensor *comb_res_mix, const d41f_tensor *residual,
                                    const d41f_tensor *post_layer_mix, const d41f_tensor *x,
                                    const d41f_tensor *pre_layer_mix, d41f_tensor *trunk,
                                    d41f_tensor *mixed, void *stream) {
    return post_apply_mix_body(comb_res_mix, residual, post_layer_mix, x, pre_layer_mix, trunk,
                               mixed, stream);
}

int32_t d41f_mhc_reduce_partials_and_rmsnorm_ref(const d41f_tensor *out_mul_splitted,
                                                 const d41f_tensor *sqrsum_splitted,
                                                 d41f_tensor *out_mul, d41f_tensor *sqrsum,
                                                 d41f_tensor *out, void *stream) {
    return reduce_body(out_mul_splitted, sqrsum_splitted, out_mul, sqrsum, out, stream);
}

/* Weak oracle fallbacks for the six dispatching entries.
 *
 * The CUDA launcher TU (csrc/cuda/w5g1_mhc_cuda.cu) defines these entries
 * strongly under DS41F_WITH_CUDA_OPS=1; the linker then drops these weak
 * definitions, so a call either reaches a compiled CUDA kernel or returns
 * D41F_ERR_UNSUPPORTED naming the requested geometry. Without the CUDA TU these
 * weak definitions are the only ones, so the entry is exactly the host reference
 * that the mock build and the oracle unit tests use. The switch is link-time;
 * there is no runtime fallback and no silently different arithmetic.
 */
#if defined(__GNUC__) || defined(__clang__)
#define D41F_WEAK_ORACLE __attribute__((weak))
#else
#define D41F_WEAK_ORACLE
#endif

D41F_WEAK_ORACLE int32_t d41f_mhc_expand(const d41f_tensor *x, d41f_tensor *out, void *stream) {
    return d41f_mhc_expand_ref(x, out, stream);
}

D41F_WEAK_ORACLE int32_t d41f_mhc_pre_apply_mix(const d41f_tensor *x, const d41f_tensor *mix,
                                                d41f_tensor *out, void *stream) {
    return d41f_mhc_pre_apply_mix_ref(x, mix, out, stream);
}

D41F_WEAK_ORACLE int32_t d41f_mhc_pre_split_mixes(const d41f_tensor *input_mixes,
                                                  const d41f_tensor *mhc_scale,
                                                  const d41f_tensor *mhc_base,
                                                  d41f_tensor *pre_layer_mix,
                                                  d41f_tensor *post_layer_mix,
                                                  d41f_tensor *comb_res_mix, void *stream) {
    return d41f_mhc_pre_split_mixes_ref(input_mixes, mhc_scale, mhc_base, pre_layer_mix,
                                        post_layer_mix, comb_res_mix, stream);
}

D41F_WEAK_ORACLE int32_t d41f_mhc_sinkhorn(const d41f_tensor *comb_res_mix, d41f_tensor *out,
                                           void *stream) {
    return d41f_mhc_sinkhorn_ref(comb_res_mix, out, stream);
}

D41F_WEAK_ORACLE int32_t d41f_mhc_post(const d41f_tensor *comb_res_mix,
                                       const d41f_tensor *residual,
                                       const d41f_tensor *post_layer_mix, const d41f_tensor *x,
                                       d41f_tensor *out, void *stream) {
    return d41f_mhc_post_ref(comb_res_mix, residual, post_layer_mix, x, out, stream);
}

/* The two fused entries have the same weak/strong split as the six exports: the
 * CUDA launcher defines them strongly under DS41F_WITH_CUDA_OPS=1, and these weak
 * bodies keep a non-device build and the oracle tests calling the pair's
 * arithmetic. A switch that wants the unfused path calls the six exports
 * directly; nothing here changes them. */
D41F_WEAK_ORACLE int32_t d41f_mhc_split_sinkhorn(const d41f_tensor *input_mixes,
                                                 const d41f_tensor *mhc_scale,
                                                 const d41f_tensor *mhc_base,
                                                 d41f_tensor *pre_layer_mix,
                                                 d41f_tensor *post_layer_mix,
                                                 d41f_tensor *comb_res_mix, void *stream) {
    return d41f_mhc_split_sinkhorn_ref(input_mixes, mhc_scale, mhc_base, pre_layer_mix,
                                       post_layer_mix, comb_res_mix, stream);
}

D41F_WEAK_ORACLE int32_t d41f_mhc_post_apply_mix(const d41f_tensor *comb_res_mix,
                                                 const d41f_tensor *residual,
                                                 const d41f_tensor *post_layer_mix,
                                                 const d41f_tensor *x,
                                                 const d41f_tensor *pre_layer_mix,
                                                 d41f_tensor *trunk, d41f_tensor *mixed,
                                                 void *stream) {
    return d41f_mhc_post_apply_mix_ref(comb_res_mix, residual, post_layer_mix, x, pre_layer_mix,
                                       trunk, mixed, stream);
}

D41F_WEAK_ORACLE int32_t d41f_mhc_reduce_partials_and_rmsnorm(
    const d41f_tensor *out_mul_splitted, const d41f_tensor *sqrsum_splitted, d41f_tensor *out_mul,
    d41f_tensor *sqrsum, d41f_tensor *out, void *stream) {
    return d41f_mhc_reduce_partials_and_rmsnorm_ref(out_mul_splitted, sqrsum_splitted, out_mul,
                                                    sqrsum, out, stream);
}

}  // extern "C"
