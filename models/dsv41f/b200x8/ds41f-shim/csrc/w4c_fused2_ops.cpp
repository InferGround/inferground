// w4c_fused2_ops.cpp - host reference for the second "fused" batch.
//
// Upstream modules (DeepInfer deepinfer/model_executor/layers/tilelang_ops/cuda):
//   fused_transform.py  fused_norm_rope_hadamard_cast_store_kvcache_tl(...)
//                         -> d41f_fused_transform
//   random_sampling.py  random_sampling_tl(vocab_size, is_nextn_predict)
//                         -> d41f_random_sampling
//
// Contract: csrc/d41f_abi_w4c_fused.h. These bodies are the host oracle: they
// reproduce the per-element expressions, the guards and the scale arithmetic of
// the TileLang kernels, so a parity harness can compare them on any machine.
// Each entry names the kernel that replaces its loops once the CUDA backing
// lands; the entry name, the signature and every per-element expression stay
// unchanged at that point.
//
// Every check runs before the first write:
//   - d41f_fused_transform has no value-dependent reject, so validation of the
//     descriptors, the factory scalars and every position is the whole gate;
//   - d41f_random_sampling has two value-dependent rejects (a row with zero
//     fixed-point mass, and a row whose mass does not fit the documented
//     "sum <= 1" contract), so it runs the whole computation into a temporary
//     result vector first and copies it out only on success. An exhausted
//     RNG stream is detected in the same dry pass.
//
// CUDA takeover:
//   d41f_fused_transform -> fused_transform.py::_fused_norm_rope_hadamard_cast_
//     store_kvcache, grid ceildiv(rows, blk_m * head_blocks_per_program) with
//     blk_m = next_pow2(max(1, elements_per_thread * threads / blk_d)), one row
//     per blk_m row tile; the shared cos/sin staging, the warp xor norm tree,
//     the rope_shared round trip and the per-warp amax reduction are scheduling
//     for exactly the arithmetic written below.
//   d41f_random_sampling -> random_sampling.py::_random_sampling, grid
//     num_tokens, threads = 256 (bd = 2048) when vocab_size >= 8192 else
//     max(32, min(128, bd)); the T.rng_init(seed, seq)/T.rng_rand path replaces
//     the pre-drawn stream, everything else is unchanged.

#include "d41f_abi.h"
#include "d41f_abi_w4c_fused.h"
#include "d41f_internal.h"

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr int32_t kDtypeF32 = D41F_DTYPE_F32;
constexpr int32_t kDtypeBF16 = D41F_DTYPE_BF16;
constexpr int32_t kDtypeFP8E4M3 = D41F_DTYPE_FP8_E4M3;
constexpr int32_t kDtypeFP8E5M2 = D41F_DTYPE_FP8_E5M2;
constexpr int32_t kDtypeFP4 = D41F_DTYPE_FP4;
constexpr int32_t kDtypeI32 = D41F_DTYPE_I32;
constexpr int32_t kDtypeU8 = D41F_DTYPE_U8;

// tilelang_ops/common.py constants, verbatim.
constexpr float kFP8E4M3Max = 448.0f;
constexpr float kFP8AmaxMargin = 1e-4f;
constexpr float kFP8MinPositive = 0.001953125f;  // 2^-9
// random_sampling.py::Config.scale (uint32, 31 bits).
constexpr uint32_t kFixedOne = 1u << 31;
constexpr float kFixedOneF = 2147483648.0f;

int32_t failf(int32_t code, const char *format, ...) {
    char message[256];
    va_list args;
    va_start(args, format);
    std::vsnprintf(message, sizeof(message), format, args);
    va_end(args);
    d41f_internal_set_error(message);
    return code;
}

const char *dtype_name(int32_t dtype) {
    switch (dtype) {
        case kDtypeF32:
            return "f32";
        case kDtypeBF16:
            return "bf16";
        case kDtypeFP8E4M3:
            return "fp8_e4m3";
        case kDtypeFP8E5M2:
            return "fp8_e5m2";
        case kDtypeFP4:
            return "fp4_e2m1";
        case kDtypeI32:
            return "i32";
        case kDtypeU8:
            return "u8";
        default:
            return "other";
    }
}

// --- float conversions (same bit-level helpers as the w4b_* groups) --------

float bf16_to_f32(uint16_t bits) {
    const uint32_t word = static_cast<uint32_t>(bits) << 16;
    float value = 0.0f;
    std::memcpy(&value, &word, sizeof(value));
    return value;
}

uint16_t f32_to_bf16(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

float fp8_e4m3_to_f32(uint8_t byte) {
    const uint32_t exponent = (byte >> 3) & 0xFu;
    const uint32_t mantissa = byte & 0x7u;
    float value;
    if (exponent == 0) {
        value = std::ldexp(static_cast<float>(mantissa), -9);
    } else {
        value = std::ldexp(1.0f + static_cast<float>(mantissa) / 8.0f,
                           static_cast<int>(exponent) - 7);
    }
    return (byte & 0x80u) != 0 ? -value : value;
}

int round_half_even_to_int(float value) {
    const float base = std::floor(value);
    const float fraction = value - base;
    int result = static_cast<int>(base);
    if (fraction > 0.5f) {
        result += 1;
    } else if (fraction == 0.5f && (result & 1) != 0) {
        result += 1;
    }
    return result;
}

// __NV_SATFINITE e4m3 (round to nearest even, saturate at 448).
uint8_t f32_to_fp8_e4m3(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint8_t sign = (bits >> 31) != 0 ? 0x80u : 0x00u;
    const float magnitude = std::fabs(value);
    if (magnitude != magnitude) {
        return static_cast<uint8_t>(sign | 0x7Fu);
    }
    if (magnitude == 0.0f) {
        return sign;
    }
    int e8 = std::ilogb(magnitude);
    if (e8 < -6) {
        e8 = -6;
    }
    const float quantum = std::ldexp(1.0f, e8 - 3);
    int q = round_half_even_to_int(magnitude / quantum);
    if (q >= 16) {
        q = 8;
        e8 += 1;
    }
    if (e8 > 8) {
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    if (e8 == 8 && q > 14) {
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    int exponent_field;
    int mantissa_field;
    if (e8 == -6 && q < 8) {
        exponent_field = 0;
        mantissa_field = q;
    } else {
        exponent_field = e8 + 7;
        mantissa_field = q - 8;
    }
    return static_cast<uint8_t>(sign | (exponent_field << 3) | mantissa_field);
}

// tilelang_ops/quant.py::ue8m0_exp_scale, bit for bit; returns -ceil(log2(scale)).
int32_t ue8m0_exp_scale(float scale) {
    uint32_t bits = 0;
    std::memcpy(&bits, &scale, sizeof(bits));
    const uint32_t exponent =
        (((bits - 1u) >> 23) + 1u) - 127u;
    return -static_cast<int32_t>(exponent);
}

float exp_to_f32(int32_t exponent) {
    const uint32_t bits = static_cast<uint32_t>(exponent + 127) << 23;
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

uint8_t exp_to_ue8m0_byte(int32_t exponent) {
    return static_cast<uint8_t>(exponent + 127);
}

// --- descriptor gates ------------------------------------------------------

int32_t require_desc(const d41f_tensor *tensor, const char *role) {
    if (tensor == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: descriptor is null", role);
    }
    if (d41f_check_tensor(tensor) != D41F_OK) {
        return D41F_ERR_INVALID;
    }
    return D41F_OK;
}

int32_t require_dtype(const d41f_tensor *tensor, const char *role, int32_t code) {
    if (tensor->dtype != code) {
        return failf(D41F_ERR_UNSUPPORTED, "%s: dtype %d is not %s (%d)", role,
                     static_cast<int>(tensor->dtype), dtype_name(code), static_cast<int>(code));
    }
    return D41F_OK;
}

int32_t require_bool(int32_t value, const char *role) {
    if (value != 0 && value != 1) {
        return failf(D41F_ERR_INVALID, "%s must be 0 or 1, got %d", role,
                     static_cast<int>(value));
    }
    return D41F_OK;
}

int32_t require_contiguous_1d(const d41f_tensor *tensor, const char *role, int32_t dtype,
                              int64_t len) {
    int32_t rc = require_desc(tensor, role);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_dtype(tensor, role, dtype);
    if (rc != D41F_OK) {
        return rc;
    }
    if (tensor->ndim != 1) {
        return failf(D41F_ERR_SHAPE, "%s: expected 1-D, got ndim %d", role,
                     static_cast<int>(tensor->ndim));
    }
    if (tensor->shape[0] != len) {
        return failf(D41F_ERR_SHAPE, "%s: has %lld elements, expected %lld", role,
                     static_cast<long long>(tensor->shape[0]), static_cast<long long>(len));
    }
    if (tensor->stride[0] != 1) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "%s: 1-D tensor must be contiguous, stride[0] is %lld", role,
                     static_cast<long long>(tensor->stride[0]));
    }
    return D41F_OK;
}

// A dense 3-D tensor with the given shape (the upstream `T.Tensor` outputs).
int32_t require_dense_3d(const d41f_tensor *tensor, const char *role, int32_t dtype,
                         int64_t d0, int64_t d1, int64_t d2) {
    int32_t rc = require_desc(tensor, role);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_dtype(tensor, role, dtype);
    if (rc != D41F_OK) {
        return rc;
    }
    if (tensor->ndim != 3) {
        return failf(D41F_ERR_SHAPE, "%s: expected 3-D, got ndim %d", role,
                     static_cast<int>(tensor->ndim));
    }
    if (tensor->shape[0] != d0 || tensor->shape[1] != d1 || tensor->shape[2] != d2) {
        return failf(D41F_ERR_SHAPE,
                     "%s: shape is [%lld, %lld, %lld], expected [%lld, %lld, %lld]", role,
                     static_cast<long long>(tensor->shape[0]),
                     static_cast<long long>(tensor->shape[1]),
                     static_cast<long long>(tensor->shape[2]), static_cast<long long>(d0),
                     static_cast<long long>(d1), static_cast<long long>(d2));
    }
    if (tensor->stride[2] != 1 || tensor->stride[1] != d2 || tensor->stride[0] != d1 * d2) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "%s: output must be contiguous, strides are [%lld, %lld, %lld]", role,
                     static_cast<long long>(tensor->stride[0]),
                     static_cast<long long>(tensor->stride[1]),
                     static_cast<long long>(tensor->stride[2]));
    }
    return D41F_OK;
}

int32_t next_pow2(int64_t value) {
    int64_t result = 1;
    while (result < value) {
        result <<= 1;
    }
    return static_cast<int32_t>(result);
}

int32_t sf_element_size(int32_t sf_format) {
    switch (sf_format) {
        case D41F_SF_FORMAT_UE8M0:
        case D41F_SF_FORMAT_E4M3:
            return 1;
        case D41F_SF_FORMAT_FP32:
            return 4;
        default:
            return 0;
    }
}

int32_t sf_dtype(int32_t sf_format) {
    switch (sf_format) {
        case D41F_SF_FORMAT_UE8M0:
            return kDtypeU8;
        case D41F_SF_FORMAT_E4M3:
            return kDtypeFP8E4M3;
        case D41F_SF_FORMAT_FP32:
            return kDtypeF32;
        default:
            return -1;
    }
}

// -------------------------------------------------------------------------
// random_sampling.py
// -------------------------------------------------------------------------

// random_sampling.py::float_to_fixed, uint32 path: `T.cast(x * 2**31, uint32)`
// on a value in [0, 1] is a truncation (floor).
uint32_t fixed_from_probability(float probability) {
    return static_cast<uint32_t>(probability * kFixedOneF);
}

}  // namespace

int32_t d41f_random_sampling_ref(const d41f_random_sampling_args *args, void *stream) {
    (void)stream;
    if (args == nullptr) {
        return failf(D41F_ERR_INVALID, "random_sampling: args is null");
    }
    int32_t rc = require_bool(args->is_nextn_predict, "random_sampling: is_nextn_predict");
    if (rc != D41F_OK) {
        return rc;
    }
    if (args->vocab_size <= 0) {
        return failf(D41F_ERR_INVALID, "random_sampling: vocab_size must be positive, got %d",
                     static_cast<int>(args->vocab_size));
    }
    if (args->rng_draws < 0) {
        return failf(D41F_ERR_INVALID, "random_sampling: rng_draws must be >= 0, got %lld",
                     static_cast<long long>(args->rng_draws));
    }
    const int64_t vocab = args->vocab_size;

    const d41f_tensor *probs = args->probs;
    rc = require_desc(probs, "probs");
    if (rc != D41F_OK) {
        return rc;
    }
    if (probs->dtype != kDtypeF32) {
        return failf(D41F_ERR_UNSUPPORTED, "random_sampling: probs dtype %s is not f32",
                     dtype_name(probs->dtype));
    }
    if (probs->ndim != 2) {
        return failf(D41F_ERR_SHAPE, "random_sampling: probs must be 2-D, got ndim %d",
                     static_cast<int>(probs->ndim));
    }
    if (probs->shape[1] != vocab) {
        return failf(D41F_ERR_SHAPE,
                     "random_sampling: probs has %lld columns, vocab_size is %lld",
                     static_cast<long long>(probs->shape[1]), static_cast<long long>(vocab));
    }
    if (probs->stride[1] != 1) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "random_sampling: probs must be dense in the last axis, stride[1] is %lld",
                     static_cast<long long>(probs->stride[1]));
    }
    if (probs->stride[0] < vocab) {
        return failf(D41F_ERR_SHAPE,
                     "random_sampling: probs stride[0] %lld is smaller than vocab_size %lld",
                     static_cast<long long>(probs->stride[0]), static_cast<long long>(vocab));
    }
    if (probs->stride[0] % 8 != 0) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "random_sampling: probs stride[0] %lld must be a multiple of 8 "
                     "(upstream assert)", static_cast<long long>(probs->stride[0]));
    }
    const int64_t num_tokens = probs->shape[0];

    rc = require_contiguous_1d(args->seq_seeds, "seq_seeds", kDtypeU8, num_tokens * 8);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_contiguous_1d(args->sample_positions, "sample_positions", kDtypeI32,
                               num_tokens);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_contiguous_1d(args->out, "out", kDtypeI32, num_tokens);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_contiguous_1d(args->rng_uniforms, "rng_uniforms", kDtypeU8,
                               args->rng_draws * 8);
    if (rc != D41F_OK) {
        return rc;
    }

    const int32_t *positions = static_cast<const int32_t *>(args->sample_positions->data);
    for (int64_t row = 0; row < num_tokens; ++row) {
        if (positions[row] < 0) {
            return failf(D41F_ERR_INVALID,
                         "random_sampling: sample_positions[%lld] is %d, must be >= 0",
                         static_cast<long long>(row), static_cast<int>(positions[row]));
        }
    }

    const int64_t bd = vocab >= 8192 ? 2048 : next_pow2(vocab);
    const int64_t n_slots = (vocab + bd - 1) / bd;
    const uint64_t *words = reinterpret_cast<const uint64_t *>(args->rng_uniforms->data);
    int64_t draws_used = 0;

    std::vector<int32_t> results(static_cast<size_t>(num_tokens));
    std::vector<uint32_t> lane_cdf(static_cast<size_t>(bd));
    std::vector<uint64_t> lane_mass(static_cast<size_t>(bd));
    std::vector<float> row_values(static_cast<size_t>(vocab));

    for (int64_t row = 0; row < num_tokens; ++row) {
        const float *probs_row = static_cast<const float *>(probs->data) + row * probs->stride[0];
        for (int64_t col = 0; col < vocab; ++col) {
            const float p = probs_row[col];
            if (!(p >= 0.0f) || !std::isfinite(p)) {
                return failf(D41F_ERR_INVALID,
                             "random_sampling: probs[%lld, %lld] is %g, must be finite and >= 0",
                             static_cast<long long>(row), static_cast<long long>(col),
                             static_cast<double>(p));
            }
            row_values[static_cast<size_t>(col)] = p;
        }
        // Coarse pass: lane k sums the fixed-point weights of columns k + m*bd.
        // The tail of the last chunk reads 0 (upstream reads past the row).
        std::fill(lane_mass.begin(), lane_mass.end(), 0u);
        for (int64_t m = 0; m < n_slots; ++m) {
            const int64_t base = m * bd;
            const int64_t count = std::min(bd, vocab - base);
            for (int64_t k = 0; k < count; ++k) {
                lane_mass[static_cast<size_t>(k)] +=
                    fixed_from_probability(row_values[static_cast<size_t>(base + k)]);
            }
        }
        uint64_t total64 = 0;
        for (int64_t k = 0; k < bd; ++k) {
            if (lane_mass[static_cast<size_t>(k)] > 0xFFFFFFFFull) {
                return failf(D41F_ERR_INVALID,
                             "random_sampling: row %lld lane %lld fixed-point mass %llu wraps u32",
                             static_cast<long long>(row), static_cast<long long>(k),
                             static_cast<unsigned long long>(lane_mass[static_cast<size_t>(k)]));
            }
            total64 += lane_mass[static_cast<size_t>(k)];
        }
        if (total64 == 0) {
            return failf(D41F_ERR_INVALID,
                         "random_sampling: row %lld has zero total mass "
                         "(upstream device_assert)", static_cast<long long>(row));
        }
        if (total64 > static_cast<uint64_t>(kFixedOne)) {
            return failf(D41F_ERR_INVALID,
                         "random_sampling: row %lld fixed-point mass %llu exceeds 2^31; "
                         "the documented precondition is a row sum <= 1",
                         static_cast<long long>(row),
                         static_cast<unsigned long long>(total64));
        }
        uint32_t running = 0;
        for (int64_t k = 0; k < bd; ++k) {
            running += static_cast<uint32_t>(lane_mass[static_cast<size_t>(k)]);
            lane_cdf[static_cast<size_t>(k)] = running;
        }
        const uint32_t total = running;
        const uint32_t limit = (0xFFFFFFFFu / total) * total;
        uint32_t rnd = limit;
        while (rnd >= limit) {
            if (draws_used >= args->rng_draws) {
                return failf(D41F_ERR_INVALID,
                             "random_sampling: the pre-drawn RNG stream is exhausted "
                             "(%lld draws, row %lld still redrawing)",
                             static_cast<long long>(args->rng_draws),
                             static_cast<long long>(row));
            }
            rnd = static_cast<uint32_t>(words[draws_used]);
            ++draws_used;
        }
        const uint32_t r = rnd % total;
        // Unique lane with cdf[k-1] <= r < cdf[k]; r < total guarantees one.
        int64_t lane = 0;
        while (lane < bd && lane_cdf[static_cast<size_t>(lane)] <= r) {
            ++lane;
        }
        if (lane >= bd) {
            return failf(D41F_ERR_INVALID,
                         "random_sampling: row %lld has no CDF interval for r=%u", 
                         static_cast<long long>(row), static_cast<unsigned>(r));
        }
        const uint32_t lane_prev = lane > 0 ? lane_cdf[static_cast<size_t>(lane - 1)] : 0u;
        const uint32_t r2 = r - lane_prev;
        // Fine pass over the lane's arithmetic sequence.
        uint32_t cum = 0;
        uint32_t prev = 0;
        int32_t selected = 0;
        for (int64_t m = 0; m < n_slots; ++m) {
            const int64_t col = lane + m * bd;
            const uint32_t slot = col < vocab
                                      ? fixed_from_probability(row_values[static_cast<size_t>(col)])
                                      : 0u;
            cum += slot;
            if (col < vocab && prev <= r2 && cum > r2) {
                selected = static_cast<int32_t>(col);
            }
            prev = cum;
        }
        results[static_cast<size_t>(row)] = selected;
    }

    int32_t *out = static_cast<int32_t *>(args->out->data);
    for (int64_t row = 0; row < num_tokens; ++row) {
        out[row] = results[static_cast<size_t>(row)];
    }
    return D41F_OK;
}

// -------------------------------------------------------------------------
// fused_transform.py
// -------------------------------------------------------------------------

namespace {

struct TransformPlan {
    int64_t n = 0;
    int32_t num_heads = 0;
    int32_t head_dim = 0;
    int32_t chunks_per_row = 0;  // head_dim / 16, the norm lane count
    int32_t groups = 0;
    int32_t num_scales = 0;
    int32_t sf_elem = 0;
    int32_t sf_dtype = -1;
    int64_t seqlen_ro = 0;
    int64_t num_blocks = 0;
    int64_t block_size = 0;
    int32_t slot_bound = 0;
    bool do_norm = false;
    bool do_rope = false;
    bool do_hadamard = false;
    bool do_cast = false;
    bool return_bf16 = false;
    bool return_quant = false;
    bool store_cache = false;
    bool round_sf = false;
    int32_t cast_fmt = D41F_CAST_FMT_NONE;
    int32_t sf_format = D41F_SF_FORMAT_NONE;
    int32_t bf16_stage = D41F_BF16_STAGE_NORM;
    int32_t rotary_dim = 0;
    int32_t half_rotary_dim = 0;
    int32_t rope_offset = 0;
    bool is_neox = false;
    bool conjugate = false;
    float norm_eps = 0.0f;
    float hadamard_scale = 1.0f;
    int32_t cache_quantized_dtype = 0;
    int32_t cache_do_cast = 0;
    int32_t cache_elements_per_sf = 0;
    // Value bytes one token's cast occupies: head_dim for e4m3, head_dim/2 for
    // packed e2m1 (cuda_fp4.h:63-71 packs the earlier value in the low nibble).
    int32_t quant_bytes = 0;
};

// One group's scale factors and the f32 multiplier the quantization uses.
struct GroupScale {
    float multiplier = 1.0f;  // applied to f32(x) before the e4m3 cast
    float sf_f32 = 1.0f;      // stored in out_sf / cache_sf when fp32
    uint8_t sf_byte = 0;      // stored when the sf dtype is one byte
    bool bf16_multiply = false;  // true on the round_sf path
    uint16_t multiplier_bf16 = 0;
};

constexpr float kE2m1Max = 6.0f;

// e2m1 nibble -> f32, the exact inverse of the encoder below.
float e2m1_to_f32(uint8_t bits) {
    const int sign = (bits >> 3) & 1;
    const int exponent = (bits >> 1) & 0x3;
    const int mantissa = bits & 0x1;
    float magnitude;
    if (exponent == 0) {
        magnitude = 0.5f * static_cast<float>(mantissa);
    } else {
        magnitude = std::ldexp(1.0f + 0.5f * static_cast<float>(mantissa), exponent - 1);
    }
    return sign != 0 ? -magnitude : magnitude;
}

// f32 -> e2m1 RNE, saturating at +-6 (the PTX `cvt.rn.satfinite.e2m1x2.f32`
// that cuda_fp4.hpp:228-236 uses). The finite magnitudes are
// 0, 0.5, 1, 1.5, 2, 3, 4, 6; a tie picks the code whose mantissa bit is even.
uint8_t f32_to_e2m1(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint8_t sign = static_cast<uint8_t>((bits >> 28) & 0x8u);
    float magnitude = std::fabs(value);
    if (!(magnitude == magnitude)) {
        return static_cast<uint8_t>(sign | 0xF);
    }
    if (magnitude > kE2m1Max) magnitude = kE2m1Max;
    static const float kE2m1Values[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    int chosen = 0;
    float best = std::fabs(magnitude - kE2m1Values[0]);
    for (int code = 1; code < 8; ++code) {
        const float distance = std::fabs(magnitude - kE2m1Values[code]);
        if (distance < best || (distance == best && (code & 1) == 0)) {
            chosen = code;
            best = distance;
        }
    }
    return static_cast<uint8_t>(sign | static_cast<uint8_t>(chosen));
}

// `qmax` is the largest magnitude the value format can hold: 448 for e4m3,
// 6 for e2m1 (cache_common.py `ref_cast_from_bf16` for V41_FP4).
GroupScale make_group_scale(float amax, int32_t sf_format, bool round_sf, float qmax) {
    GroupScale scale;
    const float clipped = std::max(amax, kFP8AmaxMargin);
    if (round_sf) {
        const int32_t exponent = -ue8m0_exp_scale(clipped * (1.0f / qmax));
        scale.multiplier_bf16 = static_cast<uint16_t>((127 - exponent) << 7);
        scale.multiplier = bf16_to_f32(scale.multiplier_bf16);
        scale.sf_f32 = exp_to_f32(exponent);
        scale.sf_byte = exp_to_ue8m0_byte(exponent);
        scale.bf16_multiply = true;
    } else if (sf_format == D41F_SF_FORMAT_E4M3) {
        const float widened = std::max(clipped, kFP8MinPositive * qmax);
        const float sf_raw = std::min(widened * (1.0f / qmax), kFP8E4M3Max);
        scale.sf_byte = f32_to_fp8_e4m3(sf_raw);
        scale.sf_f32 = fp8_e4m3_to_f32(scale.sf_byte);
        scale.multiplier = 1.0f / scale.sf_f32;
    } else {
        scale.multiplier = qmax / clipped;
        scale.sf_f32 = clipped / qmax;
        scale.sf_byte = f32_to_fp8_e4m3(scale.sf_f32);
    }
    return scale;
}

// The device writes 1, 2 or 4 bytes per scale factor depending on the format.
void store_sf(uint8_t *dest, int32_t sf_format, const GroupScale &scale) {
    switch (sf_format) {
        case D41F_SF_FORMAT_UE8M0:
        case D41F_SF_FORMAT_E4M3:
            *dest = scale.sf_byte;
            break;
        case D41F_SF_FORMAT_FP32:
            std::memcpy(dest, &scale.sf_f32, sizeof(float));
            break;
        default:
            break;
    }
}

}  // namespace

int32_t d41f_fused_transform_ref(const d41f_fused_transform_args *args, void *stream) {
    (void)stream;
    if (args == nullptr) {
        return failf(D41F_ERR_INVALID, "fused_transform: args is null");
    }

    TransformPlan plan;
    plan.num_heads = args->num_heads;
    plan.head_dim = args->head_dim;
    if (plan.head_dim != 128 && plan.head_dim != 512) {
        return failf(D41F_ERR_INVALID, "fused_transform: head_dim %d is not 128 or 512 "
                     "(upstream assert)", static_cast<int>(plan.head_dim));
    }
    if (plan.num_heads < 1) {
        return failf(D41F_ERR_INVALID, "fused_transform: num_heads %d must be >= 1",
                     static_cast<int>(plan.num_heads));
    }
    int32_t rc = require_bool(args->do_norm, "fused_transform: do_norm");
    if (rc == D41F_OK) rc = require_bool(args->do_rope, "fused_transform: do_rope");
    if (rc == D41F_OK) rc = require_bool(args->is_neox, "fused_transform: is_neox");
    if (rc == D41F_OK) rc = require_bool(args->conjugate, "fused_transform: conjugate");
    if (rc == D41F_OK) rc = require_bool(args->do_hadamard, "fused_transform: do_hadamard");
    if (rc == D41F_OK) rc = require_bool(args->round_sf, "fused_transform: round_sf");
    if (rc == D41F_OK) rc = require_bool(args->return_bf16, "fused_transform: return_bf16");
    if (rc == D41F_OK) rc = require_bool(args->return_quant, "fused_transform: return_quant");
    if (rc == D41F_OK) rc = require_bool(args->small_batch, "fused_transform: small_batch");
    if (rc == D41F_OK) rc = require_bool(args->cache_do_cast, "fused_transform: cache_do_cast");
    if (rc == D41F_OK) {
        rc = require_bool(args->cache_token_interleaved,
                          "fused_transform: cache_token_interleaved");
    }
    if (rc != D41F_OK) {
        return rc;
    }
    plan.do_norm = args->do_norm != 0;
    plan.do_rope = args->do_rope != 0;
    plan.is_neox = args->is_neox != 0;
    plan.conjugate = args->conjugate != 0;
    plan.do_hadamard = args->do_hadamard != 0;
    plan.round_sf = args->round_sf != 0;
    plan.return_bf16 = args->return_bf16 != 0;
    plan.return_quant = args->return_quant != 0;
    plan.cache_do_cast = args->cache_do_cast;
    plan.norm_eps = args->norm_eps;
    if (!(plan.norm_eps >= 0.0f)) {
        return failf(D41F_ERR_INVALID, "fused_transform: norm_eps must be >= 0, got %g",
                     static_cast<double>(plan.norm_eps));
    }
    plan.hadamard_scale = args->hadamard_scale;
    if (!std::isfinite(plan.hadamard_scale)) {
        return failf(D41F_ERR_INVALID, "fused_transform: hadamard_scale must be finite");
    }
    plan.bf16_stage = args->bf16_stage;
    if (plan.bf16_stage != D41F_BF16_STAGE_NORM &&
        plan.bf16_stage != D41F_BF16_STAGE_TRANSFORM &&
        plan.bf16_stage != D41F_BF16_STAGE_CAST_BACK) {
        return failf(D41F_ERR_INVALID, "fused_transform: bf16_stage %d is unknown "
                     "(0 = norm, 1 = transform, 2 = cast_back)",
                     static_cast<int>(plan.bf16_stage));
    }

    // --- cast factory scalars ---
    plan.cast_fmt = args->cast_fmt;
    if (plan.cast_fmt != D41F_CAST_FMT_NONE && plan.cast_fmt != D41F_CAST_FMT_E4M3 &&
        plan.cast_fmt != D41F_CAST_FMT_E2M1) {
        return failf(D41F_ERR_INVALID, "fused_transform: cast_fmt %d is unknown",
                     static_cast<int>(plan.cast_fmt));
    }
    plan.do_cast = plan.cast_fmt != D41F_CAST_FMT_NONE;
    plan.sf_format = args->sf_format;
    if (plan.sf_format < D41F_SF_FORMAT_NONE || plan.sf_format > D41F_SF_FORMAT_FP32) {
        return failf(D41F_ERR_INVALID, "fused_transform: sf_format %d is unknown",
                     static_cast<int>(plan.sf_format));
    }
    if (plan.do_cast) {
        if (plan.sf_format == D41F_SF_FORMAT_NONE) {
            return failf(D41F_ERR_INVALID, "fused_transform: do_cast needs a sf_format");
        }
        const int32_t npc = args->num_per_channels;
        if (npc != 16 && npc != 32 && npc != 64 && npc != 128) {
            return failf(D41F_ERR_INVALID, "fused_transform: num_per_channels %d is not in "
                         "(16, 32, 64, 128)", static_cast<int>(npc));
        }
        if (plan.head_dim % npc != 0) {
            return failf(D41F_ERR_SHAPE, "fused_transform: num_per_channels %d does not "
                         "divide head_dim %d", static_cast<int>(npc), static_cast<int>(plan.head_dim));
        }
        if (plan.sf_format == D41F_SF_FORMAT_UE8M0 && !plan.round_sf) {
            return failf(D41F_ERR_INVALID, "fused_transform: sf_format ue8m0 requires round_sf");
        }
        if (plan.sf_format == D41F_SF_FORMAT_E4M3 && plan.round_sf) {
            return failf(D41F_ERR_INVALID, "fused_transform: sf_format e4m3 requires "
                         "round_sf == 0 (e4m3 scales use their own narrowing)");
        }
        // FP4's only cast tuple is the main-cache one: 16-value groups with an
        // e4m3 scale (`CastArgs.from_cache_format(V41_FP4_FORMAT)`,
        // fused_transform.py:254-257) on the 512-wide main KV row.
        if (plan.cast_fmt == D41F_CAST_FMT_E2M1 &&
            (npc != 16 || plan.round_sf || plan.sf_format != D41F_SF_FORMAT_E4M3 ||
             plan.head_dim != 512)) {
            return failf(D41F_ERR_UNSUPPORTED,
                         "fused_transform: fp4 e2m1 is only defined with num_per_channels 16, "
                         "round_sf 0, sf_format e4m3 and head_dim 512 (V41_FP4_FORMAT), got "
                         "npc %d, round_sf %d, sf_format %d, head_dim %d",
                         static_cast<int>(npc), static_cast<int>(plan.round_sf),
                         static_cast<int>(plan.sf_format), static_cast<int>(plan.head_dim));
        }
        plan.groups = plan.head_dim / npc;
    } else {
        if (args->num_per_channels != 0 || plan.sf_format != D41F_SF_FORMAT_NONE) {
            return failf(D41F_ERR_INVALID, "fused_transform: without do_cast "
                         "num_per_channels must be 0 and sf_format empty");
        }
        plan.groups = 1;
    }
    if (plan.bf16_stage == D41F_BF16_STAGE_CAST_BACK && !plan.do_cast) {
        return failf(D41F_ERR_INVALID, "fused_transform: bf16_stage cast_back requires do_cast");
    }
    if (plan.return_quant && !plan.do_cast) {
        return failf(D41F_ERR_INVALID, "fused_transform: return_quant requires do_cast");
    }
    if (plan.return_quant && plan.cast_fmt == D41F_CAST_FMT_E2M1) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "fused_transform: return_quant is not defined for packed e2m1; the cache "
                     "store and a bf16 cast-back are the two fp4 output modes");
    }
    plan.sf_elem = sf_element_size(plan.sf_format);
    plan.sf_dtype = sf_dtype(plan.sf_format);
    plan.chunks_per_row = plan.head_dim / 16;
    plan.quant_bytes = plan.cast_fmt == D41F_CAST_FMT_E2M1 ? plan.head_dim / 2 : plan.head_dim;
    plan.num_scales = plan.do_cast
                          ? (plan.head_dim + args->num_per_channels - 1) / args->num_per_channels
                          : 1;

    // --- rope factory scalars ---
    plan.rotary_dim = args->rotary_dim;
    plan.rope_offset = args->rope_offset;
    if (plan.do_rope) {
        if (plan.rotary_dim <= 0 || plan.rotary_dim > plan.head_dim ||
            plan.rotary_dim % 2 != 0) {
            return failf(D41F_ERR_INVALID, "fused_transform: rotary_dim %d must be even and "
                         "in (0, head_dim]", static_cast<int>(plan.rotary_dim));
        }
        if (plan.rope_offset < 0 || plan.rope_offset + plan.rotary_dim != plan.head_dim) {
            return failf(D41F_ERR_INVALID, "fused_transform: rope_offset %d + rotary_dim %d "
                         "must equal head_dim %d", static_cast<int>(plan.rope_offset),
                         static_cast<int>(plan.rotary_dim), static_cast<int>(plan.head_dim));
        }
        plan.half_rotary_dim = plan.rotary_dim / 2;
    }
    if (plan.do_hadamard && plan.head_dim != 128) {
        return failf(D41F_ERR_INVALID, "fused_transform: do_hadamard requires head_dim 128, "
                     "got %d", static_cast<int>(plan.head_dim));
    }

    // --- x ---
    rc = require_desc(args->x, "x");
    if (rc != D41F_OK) {
        return rc;
    }
    if (args->x->dtype != kDtypeBF16) {
        return failf(D41F_ERR_UNSUPPORTED, "fused_transform: x dtype %s is not bf16",
                     dtype_name(args->x->dtype));
    }
    if (args->x->ndim != 3) {
        return failf(D41F_ERR_SHAPE, "fused_transform: x must be 3-D, got ndim %d",
                     static_cast<int>(args->x->ndim));
    }
    if (args->x->shape[1] != plan.num_heads || args->x->shape[2] != plan.head_dim) {
        return failf(D41F_ERR_SHAPE,
                     "fused_transform: x shape is [%lld, %lld, %lld], expected "
                     "[*, %lld, %lld]", static_cast<long long>(args->x->shape[0]),
                     static_cast<long long>(args->x->shape[1]),
                     static_cast<long long>(args->x->shape[2]),
                     static_cast<long long>(plan.num_heads),
                     static_cast<long long>(plan.head_dim));
    }
    plan.n = args->x->shape[0];
    if (args->x->stride[2] != 1) {
        return failf(D41F_ERR_UNSUPPORTED, "fused_transform: x last axis must be dense, "
                     "stride[2] is %lld", static_cast<long long>(args->x->stride[2]));
    }
    if (args->x->stride[1] < plan.head_dim || args->x->stride[1] % 16 != 0) {
        return failf(D41F_ERR_UNSUPPORTED, "fused_transform: x stride[1] %lld must be at "
                     "least head_dim and a multiple of 16", 
                     static_cast<long long>(args->x->stride[1]));
    }
    if (args->x->stride[0] % 16 != 0 ||
        args->x->stride[0] < static_cast<int64_t>(plan.num_heads) * args->x->stride[1]) {
        return failf(D41F_ERR_UNSUPPORTED, "fused_transform: x stride[0] %lld must be a "
                     "multiple of 16 and cover num_heads rows of stride %lld",
                     static_cast<long long>(args->x->stride[0]),
                     static_cast<long long>(args->x->stride[1]));
    }

    // --- weight ---
    if (plan.do_norm) {
        rc = require_contiguous_1d(args->weight, "weight", kDtypeBF16, plan.head_dim);
        if (rc != D41F_OK) {
            return rc;
        }
    }

    // --- rope inputs ---
    const int64_t *positions_i64 = nullptr;
    const int32_t *positions_i32 = nullptr;
    if (plan.do_rope) {
        rc = require_desc(args->positions, "positions");
        if (rc != D41F_OK) {
            return rc;
        }
        if (args->positions->ndim != 1) {
            return failf(D41F_ERR_SHAPE, "fused_transform: positions must be 1-D");
        }
        if (args->positions->dtype == kDtypeI32) {
            if (args->positions->shape[0] != plan.n || args->positions->stride[0] != 1) {
                return failf(D41F_ERR_SHAPE, "fused_transform: positions must be [n] i32 "
                             "contiguous");
            }
            positions_i32 = static_cast<const int32_t *>(args->positions->data);
        } else if (args->positions->dtype == kDtypeU8) {
            if (args->positions->shape[0] != plan.n * 8 || args->positions->stride[0] != 1) {
                return failf(D41F_ERR_SHAPE, "fused_transform: an int64 positions view must "
                             "be 8 bytes per element (8*n u8), got %lld",
                             static_cast<long long>(args->positions->shape[0]));
            }
            positions_i64 = static_cast<const int64_t *>(args->positions->data);
        } else {
            return failf(D41F_ERR_UNSUPPORTED, "fused_transform: positions dtype %s is not "
                         "i32 (5) or an 8-byte i64 view (6)",
                         dtype_name(args->positions->dtype));
        }
        rc = require_desc(args->cos, "cos");
        if (rc == D41F_OK) rc = require_desc(args->sin, "sin");
        if (rc != D41F_OK) {
            return rc;
        }
        if (args->cos->dtype != kDtypeF32 || args->sin->dtype != kDtypeF32) {
            return failf(D41F_ERR_UNSUPPORTED, "fused_transform: cos/sin must be f32");
        }
        if (args->cos->ndim != 2 || args->sin->ndim != 2) {
            return failf(D41F_ERR_SHAPE, "fused_transform: cos/sin must be 2-D");
        }
        if (args->cos->shape[1] != plan.half_rotary_dim ||
            args->sin->shape[1] != plan.half_rotary_dim) {
            return failf(D41F_ERR_SHAPE, "fused_transform: cos/sin must have rotary_dim/2 = %d "
                         "columns", static_cast<int>(plan.half_rotary_dim));
        }
        if (args->cos->shape[0] != args->sin->shape[0]) {
            return failf(D41F_ERR_SHAPE, "fused_transform: cos and sin must have the same "
                         "seqlen_ro");
        }
        if (args->cos->stride[1] != 1 || args->sin->stride[1] != 1) {
            return failf(D41F_ERR_UNSUPPORTED, "fused_transform: cos/sin last axis must be "
                         "dense");
        }
        if (args->cos->stride[0] != args->sin->stride[0]) {
            return failf(D41F_ERR_UNSUPPORTED, "fused_transform: cos and sin share the "
                         "upstream dynamic cos_sin_stride, so their stride[0] values must "
                         "match (%lld vs %lld)",
                         static_cast<long long>(args->cos->stride[0]),
                         static_cast<long long>(args->sin->stride[0]));
        }
        if (args->cos->stride[0] < plan.half_rotary_dim) {
            return failf(D41F_ERR_SHAPE, "fused_transform: cos_sin_stride %lld is smaller "
                         "than rotary_dim/2 %d", static_cast<long long>(args->cos->stride[0]),
                         static_cast<int>(plan.half_rotary_dim));
        }
        plan.seqlen_ro = args->cos->shape[0];
        for (int64_t token = 0; token < plan.n; ++token) {
            const int64_t position = positions_i32 != nullptr
                                         ? static_cast<int64_t>(positions_i32[token])
                                         : positions_i64[token];
            if (position < 0 || position >= plan.seqlen_ro) {
                return failf(D41F_ERR_INVALID, "fused_transform: position %lld of token %lld "
                             "is outside [0, %lld) (upstream T.assume)",
                             static_cast<long long>(position), static_cast<long long>(token),
                             static_cast<long long>(plan.seqlen_ro));
            }
        }
    }

    // --- outputs ---
    if (plan.return_bf16) {
        rc = require_dense_3d(args->out_bf16, "out_bf16", kDtypeBF16, plan.n,
                              plan.num_heads, plan.head_dim);
        if (rc != D41F_OK) {
            return rc;
        }
    }
    if (plan.return_quant) {
        rc = require_dense_3d(args->out_quant, "out_quant",
                              plan.cast_fmt == D41F_CAST_FMT_E2M1 ? kDtypeU8 : kDtypeFP8E4M3,
                              plan.n, plan.num_heads, plan.quant_bytes);
        if (rc != D41F_OK) {
            return rc;
        }
        rc = require_dense_3d(args->out_sf, "out_sf", plan.sf_dtype, plan.n,
                              plan.num_heads, plan.groups);
        if (rc != D41F_OK) {
            return rc;
        }
    }

    // --- cache layout (pinned in the header) ---
    plan.cache_quantized_dtype = args->cache_quantized_dtype;
    if (plan.cache_quantized_dtype != D41F_CAST_FMT_NONE &&
        plan.cache_quantized_dtype != D41F_CAST_FMT_E4M3 &&
        plan.cache_quantized_dtype != D41F_CAST_FMT_E2M1) {
        return failf(D41F_ERR_INVALID, "fused_transform: cache quantized dtype %d is unknown",
                     static_cast<int>(plan.cache_quantized_dtype));
    }
    plan.store_cache = plan.cache_quantized_dtype != D41F_CAST_FMT_NONE;
    if (plan.store_cache) {
        if (!plan.do_cast) {
            return failf(D41F_ERR_INVALID, "fused_transform: a cache layout requires do_cast");
        }
        if (plan.cache_quantized_dtype != plan.cast_fmt) {
            return failf(D41F_ERR_INVALID, "fused_transform: cache value dtype %d must equal "
                         "cast_fmt %d", static_cast<int>(plan.cache_quantized_dtype),
                         static_cast<int>(plan.cast_fmt));
        }
        if (plan.num_heads != 1) {
            return failf(D41F_ERR_INVALID, "fused_transform: cache store requires num_heads "
                         "== 1, got %d", static_cast<int>(plan.num_heads));
        }
        if (args->cache_quantized_elements != plan.head_dim ||
            args->cache_bf16_elements != 0) {
            return failf(D41F_ERR_INVALID, "fused_transform: cache must hold exactly "
                         "head_dim %d quantized elements and no bf16 tail, got %d/%d",
                         static_cast<int>(plan.head_dim),
                         static_cast<int>(args->cache_quantized_elements),
                         static_cast<int>(args->cache_bf16_elements));
        }
        if (args->cache_elements_per_sf != args->num_per_channels) {
            return failf(D41F_ERR_INVALID, "fused_transform: cache elements_per_sf %d must "
                         "equal num_per_channels %d; an unequal group size leaves an sf tail "
                         "the kernel never writes",
                         static_cast<int>(args->cache_elements_per_sf),
                         static_cast<int>(args->num_per_channels));
        }
        if (args->cache_sf_format != plan.sf_format) {
            return failf(D41F_ERR_INVALID, "fused_transform: cache sf_format %d must equal "
                         "the cast sf_format %d",
                         static_cast<int>(args->cache_sf_format),
                         static_cast<int>(plan.sf_format));
        }
        if (plan.cache_do_cast == 0) {
            if (plan.head_dim != 128) {
                return failf(D41F_ERR_INVALID, "fused_transform: a non-cast cache layout "
                             "(block-wide index cache) requires head_dim 128, got %d",
                             static_cast<int>(plan.head_dim));
            }
        } else {
            if (plan.head_dim != 512) {
                return failf(D41F_ERR_INVALID, "fused_transform: a cast cache layout requires "
                             "head_dim 512, got %d", static_cast<int>(plan.head_dim));
            }
            if (plan.round_sf != (plan.sf_format != D41F_SF_FORMAT_E4M3)) {
                return failf(D41F_ERR_INVALID, "fused_transform: a cast cache layout pins "
                             "round_sf == (sf_format != e4m3)");
            }
            if (!args->cache_token_interleaved) {
                return failf(D41F_ERR_INVALID, "fused_transform: a cast cache layout must be "
                             "token-interleaved (upstream assert)");
            }
        }
        plan.block_size = args->block_size;
        if (plan.block_size <= 0) {
            return failf(D41F_ERR_INVALID, "fused_transform: block_size must be positive, "
                         "got %lld", static_cast<long long>(plan.block_size));
        }
        rc = require_desc(args->cache_quant, "cache_quant");
        if (rc == D41F_OK) {
            rc = require_dtype(args->cache_quant, "cache_quant",
                               plan.cache_quantized_dtype == D41F_CAST_FMT_E2M1
                                   ? kDtypeU8
                                   : kDtypeFP8E4M3);
        }
        if (rc == D41F_OK) rc = require_desc(args->cache_sf, "cache_sf");
        if (rc == D41F_OK) rc = require_dtype(args->cache_sf, "cache_sf", plan.sf_dtype);
        if (rc != D41F_OK) {
            return rc;
        }
        if (args->cache_quant->ndim != 3 || args->cache_sf->ndim != 3) {
            return failf(D41F_ERR_SHAPE, "fused_transform: cache_quant/cache_sf must be 3-D");
        }
        plan.num_blocks = args->cache_quant->shape[0];
        if (plan.num_blocks <= 0 || plan.num_blocks != args->cache_sf->shape[0]) {
            return failf(D41F_ERR_SHAPE, "fused_transform: cache num_blocks mismatch "
                         "(%lld vs %lld)",
                         static_cast<long long>(plan.num_blocks),
                         static_cast<long long>(args->cache_sf->shape[0]));
        }
        if (args->cache_quant->shape[1] != plan.block_size ||
            args->cache_sf->shape[1] != plan.block_size) {
            return failf(D41F_ERR_SHAPE, "fused_transform: block_size %lld does not match "
                         "the cache token axis (%lld, %lld)",
                         static_cast<long long>(plan.block_size),
                         static_cast<long long>(args->cache_quant->shape[1]),
                         static_cast<long long>(args->cache_sf->shape[1]));
        }
        if (args->cache_quant->shape[2] != plan.quant_bytes) {
            return failf(D41F_ERR_SHAPE, "fused_transform: cache_quant has %lld value "
                         "columns, expected %d (%s)",
                         static_cast<long long>(args->cache_quant->shape[2]),
                         static_cast<int>(plan.quant_bytes),
                         plan.cache_quantized_dtype == D41F_CAST_FMT_E2M1
                             ? "512 e2m1 values packed two per byte"
                             : "one byte per e4m3 value");
        }
        if (args->cache_sf->shape[2] != plan.num_scales) {
            return failf(D41F_ERR_SHAPE, "fused_transform: cache_sf has %lld scale columns, "
                         "expected %d", static_cast<long long>(args->cache_sf->shape[2]),
                         static_cast<int>(plan.num_scales));
        }
        if (args->cache_quant->stride[2] != 1 || args->cache_sf->stride[2] != 1) {
            return failf(D41F_ERR_UNSUPPORTED, "fused_transform: cache last axes must be "
                         "dense");
        }
        if (args->cache_quant->stride[1] < plan.quant_bytes ||
            args->cache_quant->stride[1] % 16 != 0) {
            return failf(D41F_ERR_UNSUPPORTED, "fused_transform: cache value token stride "
                         "%lld must be at least %d and a multiple of 16",
                         static_cast<long long>(args->cache_quant->stride[1]),
                         static_cast<int>(plan.quant_bytes));
        }
        // The FP4 main cache is the token-interleaved 288-byte record: the value
        // and scale views must describe the same block byte stride, and the
        // token stride is the whole record (cache_common.py:104-127).
        if (plan.cache_quantized_dtype == D41F_CAST_FMT_E2M1) {
            if (args->cache_quant->stride[1] != 288 || args->cache_sf->stride[1] != 288) {
                return failf(D41F_ERR_SHAPE, "fused_transform: the fp4 main cache record is "
                             "288 B ([256 packed | 32 e4m3]) and both views must use that "
                             "token stride, got %lld and %lld",
                             static_cast<long long>(args->cache_quant->stride[1]),
                             static_cast<long long>(args->cache_sf->stride[1]));
            }
        }
        if (args->cache_sf->stride[1] < plan.num_scales) {
            return failf(D41F_ERR_SHAPE, "fused_transform: cache scale token stride %lld is "
                         "smaller than num_scales %d",
                         static_cast<long long>(args->cache_sf->stride[1]),
                         static_cast<int>(plan.num_scales));
        }
        if (args->cache_sf->stride[0] * plan.sf_elem % 32 != 0) {
            return failf(D41F_ERR_UNSUPPORTED, "fused_transform: cache block byte stride "
                         "%lld is not a multiple of 32",
                         static_cast<long long>(args->cache_sf->stride[0] * plan.sf_elem));
        }
        if (args->cache_quant->stride[0] !=
            args->cache_sf->stride[0] * plan.sf_elem) {
            return failf(D41F_ERR_UNSUPPORTED, "fused_transform: cache value block stride "
                         "%lld must equal the scale block byte stride %lld "
                         "(d41f_tensor strides are in elements)",
                         static_cast<long long>(args->cache_quant->stride[0]),
                         static_cast<long long>(args->cache_sf->stride[0] * plan.sf_elem));
        }
        rc = require_contiguous_1d(args->slot_mapping, "slot_mapping", kDtypeI32, plan.n);
        if (rc != D41F_OK) {
            return rc;
        }
        if (plan.num_blocks * plan.block_size > 0x7FFFFFFFll) {
            return failf(D41F_ERR_INVALID, "fused_transform: num_blocks * block_size exceeds "
                         "i32");
        }
        plan.slot_bound = static_cast<int32_t>(plan.num_blocks * plan.block_size);
    } else {
        if (args->cache_quantized_elements != 0 || args->cache_elements_per_sf != 0 ||
            args->cache_bf16_elements != 0 || args->cache_sf_format != D41F_SF_FORMAT_NONE) {
            return failf(D41F_ERR_INVALID, "fused_transform: no cache dtype requires the "
                         "other cache fields to be zero");
        }
    }

    // --- the pipeline itself ------------------------------------------------
    const uint16_t *x_bits = static_cast<const uint16_t *>(args->x->data);
    const uint16_t *weight_bits =
        plan.do_norm ? static_cast<const uint16_t *>(args->weight->data) : nullptr;
    const float *cos_data = plan.do_rope ? static_cast<const float *>(args->cos->data) : nullptr;
    const float *sin_data = plan.do_rope ? static_cast<const float *>(args->sin->data) : nullptr;
    const int64_t cos_stride = plan.do_rope ? args->cos->stride[0] : 0;
    uint16_t *out_bf16 = plan.return_bf16 ? static_cast<uint16_t *>(args->out_bf16->data)
                                          : nullptr;
    uint8_t *out_quant =
        plan.return_quant ? static_cast<uint8_t *>(args->out_quant->data) : nullptr;
    uint8_t *out_sf = plan.return_quant ? static_cast<uint8_t *>(args->out_sf->data) : nullptr;
    uint8_t *cache_quant =
        plan.store_cache ? static_cast<uint8_t *>(args->cache_quant->data) : nullptr;
    uint8_t *cache_sf =
        plan.store_cache ? static_cast<uint8_t *>(args->cache_sf->data) : nullptr;
    const int32_t *slots =
        plan.store_cache ? static_cast<const int32_t *>(args->slot_mapping->data) : nullptr;
    const int32_t *positions_data =
        plan.do_rope ? static_cast<const int32_t *>(args->positions->data) : nullptr;
    const bool positions_wide =
        plan.do_rope && args->positions->dtype == kDtypeU8;

    std::vector<float> values(static_cast<size_t>(plan.head_dim));
    std::vector<float> norm_partial(static_cast<size_t>(plan.chunks_per_row));
    std::vector<float> norm_tree(static_cast<size_t>(plan.chunks_per_row));
    std::vector<float> rstd(static_cast<size_t>(plan.chunks_per_row));
    std::vector<uint16_t> current(static_cast<size_t>(plan.head_dim));
    std::vector<uint8_t> quantized(static_cast<size_t>(plan.head_dim));
    std::vector<uint8_t> packed(static_cast<size_t>(plan.quant_bytes));

    const int64_t rows = plan.n * plan.num_heads;
    for (int64_t row = 0; row < rows; ++row) {
        const int64_t token = row / plan.num_heads;
        const int64_t head = row % plan.num_heads;
        const uint16_t *x_row = x_bits + token * args->x->stride[0] +
                                head * args->x->stride[1];
        for (int32_t col = 0; col < plan.head_dim; ++col) {
            current[static_cast<size_t>(col)] = x_row[col];
        }

        if (plan.do_norm) {
            // Lane partials: even/odd element sums, then p0 + p1, all f32.
            for (int32_t lane = 0; lane < plan.chunks_per_row; ++lane) {
                float even = 0.0f;
                float odd = 0.0f;
                const int32_t base = lane * 16;
                for (int32_t k = 0; k < 16; ++k) {
                    const float v = bf16_to_f32(x_row[base + k]);
                    const float square = v * v;
                    if ((k & 1) == 0) {
                        even += square;
                    } else {
                        odd += square;
                    }
                }
                norm_partial[static_cast<size_t>(lane)] = even + odd;
            }
            // Warp xor tree, masks chunks_per_row/2 down to 1; each lane keeps
            // its own tree result (the kernel's register). Snapshot semantics.
            std::copy(norm_partial.begin(), norm_partial.end(), norm_tree.begin());
            std::vector<float> next(static_cast<size_t>(plan.chunks_per_row));
            for (int32_t mask = plan.chunks_per_row / 2; mask >= 1; mask >>= 1) {
                for (int32_t i = 0; i < plan.chunks_per_row; ++i) {
                    next[static_cast<size_t>(i)] =
                        norm_tree[static_cast<size_t>(i)] +
                        norm_tree[static_cast<size_t>(i ^ mask)];
                }
                norm_tree.swap(next);
            }
            for (int32_t lane = 0; lane < plan.chunks_per_row; ++lane) {
                const float mean_square =
                    norm_tree[static_cast<size_t>(lane)] / static_cast<float>(plan.head_dim);
                rstd[static_cast<size_t>(lane)] = 1.0f / std::sqrt(mean_square + plan.norm_eps);
            }
            for (int32_t col = 0; col < plan.head_dim; ++col) {
                const float xv = bf16_to_f32(current[static_cast<size_t>(col)]);
                const float wv = bf16_to_f32(weight_bits[col]);
                current[static_cast<size_t>(col)] =
                    f32_to_bf16(xv * rstd[static_cast<size_t>(col / 16)] * wv);
            }
        }

        if (plan.return_bf16 && plan.bf16_stage == D41F_BF16_STAGE_NORM) {
            uint16_t *dest = out_bf16 + (token * plan.num_heads + head) * plan.head_dim;
            for (int32_t col = 0; col < plan.head_dim; ++col) {
                dest[col] = current[static_cast<size_t>(col)];
            }
        }

        if (plan.do_rope) {
            const int64_t position = positions_wide
                                         ? reinterpret_cast<const int64_t *>(positions_data)[token]
                                         : static_cast<int64_t>(positions_data[token]);
            const float *cos_row = cos_data + position * cos_stride;
            const float *sin_row = sin_data + position * cos_stride;
            for (int32_t j = 0; j < plan.half_rotary_dim; ++j) {
                const int32_t x0_idx = plan.is_neox ? j : 2 * j;
                const int32_t x1_idx = plan.is_neox ? plan.half_rotary_dim + j : 2 * j + 1;
                const float x0 = bf16_to_f32(current[static_cast<size_t>(plan.rope_offset + x0_idx)]);
                const float x1 = bf16_to_f32(current[static_cast<size_t>(plan.rope_offset + x1_idx)]);
                const float c = cos_row[j];
                const float s = sin_row[j];
                float y0;
                float y1;
                if (plan.conjugate) {
                    y0 = std::fma(x0, c, x1 * s);
                    y1 = std::fma(x0, -s, x1 * c);
                } else {
                    y0 = std::fma(x0, c, -(x1 * s));
                    y1 = std::fma(x0, s, x1 * c);
                }
                current[static_cast<size_t>(plan.rope_offset + x0_idx)] = f32_to_bf16(y0);
                current[static_cast<size_t>(plan.rope_offset + x1_idx)] = f32_to_bf16(y1);
            }
        }

        if (plan.do_hadamard) {
            // Natural-order Walsh-Hadamard: out[n] = sum_m (-1)^popcount(n&m) x[m].
            // The iterative butterflies match the kernel's within-chunk stages
            // followed by the three warp xor stages, add for add.
            for (int32_t col = 0; col < plan.head_dim; ++col) {
                values[static_cast<size_t>(col)] =
                    bf16_to_f32(current[static_cast<size_t>(col)]);
            }
            for (int32_t step = 1; step < plan.head_dim; step <<= 1) {
                for (int32_t base = 0; base < plan.head_dim; base += 2 * step) {
                    for (int32_t k = 0; k < step; ++k) {
                        const float u = values[static_cast<size_t>(base + k)];
                        const float v = values[static_cast<size_t>(base + k + step)];
                        values[static_cast<size_t>(base + k)] = u + v;
                        values[static_cast<size_t>(base + k + step)] = u - v;
                    }
                }
            }
            for (int32_t col = 0; col < plan.head_dim; ++col) {
                current[static_cast<size_t>(col)] =
                    f32_to_bf16(values[static_cast<size_t>(col)] * plan.hadamard_scale);
            }
        }

        if (plan.return_bf16 && plan.bf16_stage == D41F_BF16_STAGE_TRANSFORM) {
            uint16_t *dest = out_bf16 + (token * plan.num_heads + head) * plan.head_dim;
            for (int32_t col = 0; col < plan.head_dim; ++col) {
                dest[col] = current[static_cast<size_t>(col)];
            }
        }

        const float qmax = plan.cast_fmt == D41F_CAST_FMT_E2M1 ? kE2m1Max : kFP8E4M3Max;
        GroupScale group_scale{};
        if (plan.do_cast) {
            const int32_t npc = plan.groups > 0 ? plan.head_dim / plan.groups : plan.head_dim;
            for (int32_t group = 0; group < plan.groups; ++group) {
                float amax = 0.0f;
                for (int32_t k = 0; k < npc; ++k) {
                    const float v = bf16_to_f32(current[static_cast<size_t>(group * npc + k)]);
                    amax = std::max(amax, std::fabs(v));
                }
                group_scale = make_group_scale(amax, plan.sf_format, plan.round_sf, qmax);
                for (int32_t k = 0; k < npc; ++k) {
                    const int32_t col = group * npc + k;
                    const float xv = bf16_to_f32(current[static_cast<size_t>(col)]);
                    float scaled;
                    if (group_scale.bf16_multiply) {
                        scaled = bf16_to_f32(f32_to_bf16(xv * group_scale.multiplier));
                    } else {
                        scaled = xv * group_scale.multiplier;
                    }
                    quantized[static_cast<size_t>(col)] =
                        plan.cast_fmt == D41F_CAST_FMT_E2M1 ? f32_to_e2m1(scaled)
                                                            : f32_to_fp8_e4m3(scaled);
                }
                if (plan.return_quant) {
                    store_sf(out_sf + ((token * plan.num_heads + head) * plan.groups + group) *
                                          plan.sf_elem,
                             plan.sf_format, group_scale);
                }
            }
        }
        // The cache (and the return_quant view) stores the byte payload: one
        // e4m3 byte per value, or two e2m1 values per byte with the earlier
        // value in the low nibble.
        if (plan.cast_fmt == D41F_CAST_FMT_E2M1) {
            for (int32_t col = 0; col < plan.head_dim; col += 2) {
                packed[static_cast<size_t>(col / 2)] =
                    static_cast<uint8_t>((quantized[static_cast<size_t>(col)] & 0x0F) |
                                         ((quantized[static_cast<size_t>(col + 1)] & 0x0F) << 4));
            }
        } else {
            std::memcpy(packed.data(), quantized.data(), static_cast<size_t>(plan.quant_bytes));
        }

        if (plan.do_cast) {
            if (plan.return_quant) {
                uint8_t *dest = out_quant + (token * plan.num_heads + head) * plan.quant_bytes;
                std::memcpy(dest, packed.data(), static_cast<size_t>(plan.quant_bytes));
            }
            if (plan.return_bf16 && plan.bf16_stage == D41F_BF16_STAGE_CAST_BACK) {
                uint16_t *dest = out_bf16 + (token * plan.num_heads + head) * plan.head_dim;
                const int32_t npc = plan.head_dim / plan.groups;
                for (int32_t group = 0; group < plan.groups; ++group) {
                    float amax = 0.0f;
                    for (int32_t k = 0; k < npc; ++k) {
                        const float v =
                            bf16_to_f32(current[static_cast<size_t>(group * npc + k)]);
                        amax = std::max(amax, std::fabs(v));
                    }
                    const GroupScale scale =
                        make_group_scale(amax, plan.sf_format, plan.round_sf, qmax);
                    for (int32_t k = 0; k < npc; ++k) {
                        const int32_t col = group * npc + k;
                        const float value =
                            (plan.cast_fmt == D41F_CAST_FMT_E2M1
                                 ? e2m1_to_f32(quantized[static_cast<size_t>(col)])
                                 : fp8_e4m3_to_f32(quantized[static_cast<size_t>(col)])) *
                            scale.sf_f32;
                        dest[col] = f32_to_bf16(value);
                    }
                }
            }
        }

        if (plan.store_cache) {
            int32_t slot = -1;
            if (token < plan.n) {
                slot = slots[token];
                if (slot >= plan.slot_bound) {
                    slot = -1;
                }
            }
            if (slot >= 0) {
                const int64_t block = slot / plan.block_size;
                const int64_t offset = slot % plan.block_size;
                if (block >= 0 && block < plan.num_blocks) {
                    uint8_t *quant_dest = cache_quant + block * args->cache_quant->stride[0] +
                                          offset * args->cache_quant->stride[1];
                    std::memcpy(quant_dest, packed.data(), static_cast<size_t>(plan.quant_bytes));
                    const int32_t npc = plan.head_dim / plan.groups;
                    for (int32_t group = 0; group < plan.groups; ++group) {
                        float amax = 0.0f;
                        for (int32_t k = 0; k < npc; ++k) {
                            const float v =
                                bf16_to_f32(current[static_cast<size_t>(group * npc + k)]);
                            amax = std::max(amax, std::fabs(v));
                        }
                        const GroupScale scale =
                            make_group_scale(amax, plan.sf_format, plan.round_sf, qmax);
                        uint8_t *sf_dest = cache_sf + block * args->cache_sf->stride[0] +
                                           offset * args->cache_sf->stride[1] +
                                           static_cast<int64_t>(group) * plan.sf_elem;
                        store_sf(sf_dest, plan.sf_format, scale);
                    }
                }
            }
        }
    }
    return D41F_OK;
}

/* Weak oracle fallbacks for the two dispatching entries; see the note in
 * csrc/w4c_fused_ops.cpp. Under DS41F_WITH_CUDA_OPS=1 the strong definitions in
 * csrc/cuda/w4c_fused2_cuda.cu replace them at link time. */
#if defined(__GNUC__) || defined(__clang__)
#define D41F_WEAK_ORACLE __attribute__((weak))
#else
#define D41F_WEAK_ORACLE
#endif

extern "C" {

D41F_WEAK_ORACLE int32_t d41f_random_sampling(const d41f_random_sampling_args *args,
                                              void *stream) {
    return d41f_random_sampling_ref(args, stream);
}

D41F_WEAK_ORACLE int32_t d41f_fused_transform(const d41f_fused_transform_args *args,
                                              void *stream) {
    return d41f_fused_transform_ref(args, stream);
}

}  // extern "C"
