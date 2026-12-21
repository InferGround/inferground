// d41f_lib_ops.cpp - host oracles for the library-level ABI entries.
//
// The block-quantised FP8 GEMM entry. This file holds two things:
//   1. the shared argument gate `d41f_int_block_gemm_validate`, called by both
//      the host oracle (here) and the vendor binding (d41f_lib_vendor.cpp), so
//      the two cannot disagree about what a legal call is;
//   2. `d41f_gemm_fp8_block_ref`, the oracle: dequantise A and B block-wise to
//      f32 and multiply. It runs anywhere (no CUDA, no torch), and it is what
//      the sandbox tests and the on-device parity test compare against.
//
// Upstream reference: deepinfer/model_executor/layers/linear.py:150-167 (the
// call) and :70-76 (the weight scale-factor transform), plus
// vendor/DeepGEMM/csrc/apis/gemm.hpp:fp8_fp4_gemm_nt (the kernel contract).
// Contract: csrc/d41f_abi_lib.h.

#include "d41f_abi.h"
#include "d41f_abi_lib.h"
#include "d41f_internal.h"

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace {

// The scale-factor block width of the V4.1 recipe (linear.py:13-19).
constexpr int64_t kBlockK = 32;
// K must be a multiple of that 32-wide block: it is the recipe's own
// granularity. Narrower vendor fact, recorded but not enforced here: DeepGEMM
// packs four ue8m0 scales per int32 along K
// (vendor/DeepGEMM/csrc/apis/layout.hpp:136 `packed_sf_k = ceil_div(sf_k, 4)`),
// so K/32 should be a multiple of 4, and every V4.1 GEMM does use a multiple of
// 128 (5120, 1792, 1280, 512, 8192). A K that is 32-aligned but not
// 128-aligned still reaches DeepGEMM, which asserts on any shape it cannot
// serve, so that path fails loud (D41F_ERR_BACKEND) rather than silently.
// linear.py:8 `_OUTPUT_ALIGNMENT_BYTES`: every V4.1 GEMM output row must be a
// multiple of 32 bytes, asserted at linear.py:97-99.
constexpr int64_t kOutputAlignmentBytes = 32;

void set_error(const char *format, ...) {
    char message[256];
    va_list args;
    va_start(args, format);
    std::vsnprintf(message, sizeof(message), format, args);
    va_end(args);
    d41f_internal_set_error(message);
}

int64_t ceil_div(int64_t value, int64_t divisor) {
    return (value + divisor - 1) / divisor;
}

int64_t element_size(int32_t dtype) {
    switch (dtype) {
        case D41F_DTYPE_F32:
            return 4;
        case D41F_DTYPE_BF16:
            return 2;
        case D41F_DTYPE_FP8_E4M3:
            return 1;
        default:
            return 0;
    }
}

// OCP e4m3 -> f32: sign, 4 exponent bits (bias 7), 3 mantissa bits, no
// infinity, NaN only for |S1111.111|. Decoded exactly (every e4m3 value is a
// multiple of 2^-9), so the oracle is not the source of any tolerance.
float e4m3_to_f32(uint8_t bits) {
    const int sign = (bits >> 7) & 1;
    const int exponent = (bits >> 3) & 0xF;
    const int mantissa = bits & 0x7;
    float magnitude;
    if (exponent == 0) {
        magnitude = std::ldexp(static_cast<float>(mantissa), -9);  // 2^-6 * mant/8
    } else if (exponent == 0xF && mantissa == 0x7) {
        // The only NaN pattern of OCP e4m3 (0x7F / 0xFF); 0x7E is 448.
        magnitude = std::nanf("");
    } else {
        magnitude = std::ldexp(1.0f + mantissa / 8.0f, exponent - 7);
    }
    return sign != 0 ? -magnitude : magnitude;
}
// bf16 -> f32: exact, the inverse of the rounding below.
float bf16_to_f32(uint16_t bits) {
    const uint32_t wide = static_cast<uint32_t>(bits) << 16;
    float value;
    std::memcpy(&value, &wide, sizeof(value));
    return value;
}

// Packed FP4 e2m1 -> f32. sign(1) exponent(2, bias 1) mantissa(1); the finite
// magnitudes are 0, 0.5, 1, 1.5, 2, 3, 4, 6. Exact, like e4m3 above, so the
// oracle contributes no tolerance.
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

// How many k values a weight tensor's last extent covers: packed FP4 halves it.
int64_t logical_k(int32_t dtype, int64_t last_extent) {
    return dtype == D41F_DTYPE_FP4 ? last_extent * 2 : last_extent;
}

// f32 -> bf16, round to nearest even (the store the vendor epilogue uses).

// f32 -> bf16, round to nearest even (the store the vendor epilogue uses).
uint16_t f32_to_bf16(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t rounding_bias = 0x7fffu + ((bits >> 16) & 1u);
    bits += rounding_bias;
    return static_cast<uint16_t>(bits >> 16);
}

// One descriptor gate: dtype, rank 2, positive extents, unit last stride.
int32_t require_2d(const d41f_tensor *tensor, const char *role, int32_t dtype) {
    if (tensor == nullptr) {
        set_error("%s: descriptor is null", role);
        return D41F_ERR_INVALID;
    }
    if (tensor->ndim != 2) {
        set_error("%s: expected 2-D, got ndim %d", role, static_cast<int>(tensor->ndim));
        return D41F_ERR_SHAPE;
    }
    if (tensor->shape[0] <= 0 || tensor->shape[1] <= 0) {
        set_error("%s: extents [%lld, %lld] must be positive", role,
                  static_cast<long long>(tensor->shape[0]),
                  static_cast<long long>(tensor->shape[1]));
        return D41F_ERR_SHAPE;
    }
    if (tensor->data == nullptr) {
        set_error("%s: data is null", role);
        return D41F_ERR_INVALID;
    }
    if (tensor->dtype != dtype) {
        set_error("%s: dtype %d is not %d", role, static_cast<int>(tensor->dtype),
                  static_cast<int>(dtype));
        return D41F_ERR_UNSUPPORTED;
    }
    if (tensor->stride[1] != 1) {
        set_error("%s: last stride %lld must be 1 (N-major / K-major)", role,
                  static_cast<long long>(tensor->stride[1]));
        return D41F_ERR_SHAPE;
    }
    if (tensor->stride[0] < tensor->shape[1]) {
        set_error("%s: row stride %lld is smaller than the row extent %lld", role,
                  static_cast<long long>(tensor->stride[0]),
                  static_cast<long long>(tensor->shape[1]));
        return D41F_ERR_SHAPE;
    }
    return D41F_OK;
}

// fp8 operand: contiguous (the vendor kernel reads A/B as K-major tiles and the
// activation side is always freshly cast, so a padded fp8 operand is a caller
// bug rather than a layout choice).
int32_t require_fp8_contiguous(const d41f_tensor *tensor, const char *role) {
    const int32_t status = require_2d(tensor, role, D41F_DTYPE_FP8_E4M3);
    if (status != D41F_OK) {
        return status;
    }
    if (tensor->stride[0] != tensor->shape[1]) {
        set_error("%s: row stride %lld must equal the row extent %lld (fp8 operands are "
                  "contiguous)",
                  role, static_cast<long long>(tensor->stride[0]),
                  static_cast<long long>(tensor->shape[1]));
        return D41F_ERR_SHAPE;
    }
    return D41F_OK;
}

}  // namespace

extern "C" int32_t d41f_int_block_gemm_validate(const d41f_tensor *a, const d41f_tensor *sfa,
                                                const d41f_tensor *b, const d41f_tensor *sfb,
                                                const d41f_tensor *d,
                                                int32_t recipe_gran_m_a, int32_t recipe_gran_n_b,
                                                int32_t recipe_gran_k,
                                                int64_t *m, int64_t *n, int64_t *k) {
    // The recipe comes first: a caller that quantised at another granularity
    // must be told so before any extent is compared, otherwise a (1, 1, 32)
    // scale-factor pair would be read as a shape error and the real cause (a
    // different recipe) would never reach the message.
    if (recipe_gran_m_a != D41F_RECIPE_GRAN_M_A || recipe_gran_n_b != D41F_RECIPE_GRAN_N_B ||
        recipe_gran_k != D41F_RECIPE_GRAN_K) {
        set_error("fp8 block gemm: recipe (%d, %d, %d) is not the V4.1 recipe (%d, %d, %d); "
                  "A is per-token (1, 32) and B is per (32, 32) block, ue8m0 scales",
                  static_cast<int>(recipe_gran_m_a), static_cast<int>(recipe_gran_n_b),
                  static_cast<int>(recipe_gran_k), D41F_RECIPE_GRAN_M_A,
                  D41F_RECIPE_GRAN_N_B, D41F_RECIPE_GRAN_K);
        return D41F_ERR_UNSUPPORTED;
    }

    int32_t status = require_fp8_contiguous(a, "a");
    if (status != D41F_OK) {
        return status;
    }
    status = require_fp8_contiguous(b, "b");
    if (status != D41F_OK) {
        return status;
    }
    if (a->shape[1] != b->shape[1]) {
        set_error("fp8 block gemm: K mismatch, a is [%lld, %lld] and b is [%lld, %lld]",
                  static_cast<long long>(a->shape[0]), static_cast<long long>(a->shape[1]),
                  static_cast<long long>(b->shape[0]), static_cast<long long>(b->shape[1]));
        return D41F_ERR_SHAPE;
    }
    const int64_t rows = a->shape[0];
    const int64_t cols = b->shape[0];
    const int64_t depth = a->shape[1];
    if (depth % kBlockK != 0) {
        set_error("fp8 block gemm: K %lld is not a multiple of the %lld-wide scale block",
                  static_cast<long long>(depth), static_cast<long long>(kBlockK));
        return D41F_ERR_SHAPE;
    }
    const int64_t blocks_k = depth / kBlockK;

    // D: bf16 or f32, [M, N], N-major, rows padded to the 32-byte V4.1
    // alignment (linear.py:97-99).
    if (d == nullptr) {
        set_error("d: descriptor is null");
        return D41F_ERR_INVALID;
    }
    if (d->dtype != D41F_DTYPE_BF16 && d->dtype != D41F_DTYPE_F32) {
        set_error("d: dtype %d must be bf16 (%d) or f32 (%d)", static_cast<int>(d->dtype),
                  D41F_DTYPE_BF16, D41F_DTYPE_F32);
        return D41F_ERR_UNSUPPORTED;
    }
    const int32_t d_dtype = d->dtype;
    status = require_2d(d, "d", d_dtype);
    if (status != D41F_OK) {
        return status;
    }
    if (d->shape[0] != rows || d->shape[1] != cols) {
        set_error("d: extents [%lld, %lld] do not match [M, N] = [%lld, %lld]",
                  static_cast<long long>(d->shape[0]), static_cast<long long>(d->shape[1]),
                  static_cast<long long>(rows), static_cast<long long>(cols));
        return D41F_ERR_SHAPE;
    }
    const int64_t d_row_bytes = d->stride[0] * element_size(d_dtype);
    if (d_row_bytes % kOutputAlignmentBytes != 0) {
        set_error("d: row stride %lld elements = %lld bytes is not a multiple of %lld",
                  static_cast<long long>(d->stride[0]), static_cast<long long>(d_row_bytes),
                  static_cast<long long>(kOutputAlignmentBytes));
        return D41F_ERR_SHAPE;
    }

    // SFA: [M, K/32] f32, one scale per (1, 32) block.
    status = require_2d(sfa, "sfa", D41F_DTYPE_F32);
    if (status != D41F_OK) {
        return status;
    }
    if (sfa->shape[0] != rows || sfa->shape[1] != blocks_k) {
        set_error("sfa: extents [%lld, %lld] do not match recipe (%d, %d, %d) => [%lld, %lld]",
                  static_cast<long long>(sfa->shape[0]),
                  static_cast<long long>(sfa->shape[1]), D41F_RECIPE_GRAN_M_A,
                  D41F_RECIPE_GRAN_N_B, D41F_RECIPE_GRAN_K, static_cast<long long>(rows),
                  static_cast<long long>(blocks_k));
        return D41F_ERR_SHAPE;
    }

    // SFB: [N/32, K/32] f32, one scale per (32, 32) block. This is the extent
    // check that makes the "(1, 32, 32) recipe written as (1, 1, 32)" case red:
    // a per-row scale factor table has 32 times as many rows.
    const int64_t blocks_n = ceil_div(cols, 32);
    status = require_2d(sfb, "sfb", D41F_DTYPE_F32);
    if (status != D41F_OK) {
        return status;
    }
    if (sfb->shape[0] != blocks_n || sfb->shape[1] != blocks_k) {
        set_error("sfb: extents [%lld, %lld] do not match recipe (%d, %d, %d) => [%lld, %lld]",
                  static_cast<long long>(sfb->shape[0]),
                  static_cast<long long>(sfb->shape[1]), D41F_RECIPE_GRAN_M_A,
                  D41F_RECIPE_GRAN_N_B, D41F_RECIPE_GRAN_K, static_cast<long long>(blocks_n),
                  static_cast<long long>(blocks_k));
        return D41F_ERR_SHAPE;
    }

    if (m != nullptr) {
        *m = rows;
    }
    if (n != nullptr) {
        *n = cols;
    }
    if (k != nullptr) {
        *k = depth;
    }
    return D41F_OK;
}

extern "C" int32_t d41f_gemm_fp8_block_ref(const d41f_tensor *a, const d41f_tensor *sfa,
                                           const d41f_tensor *b, const d41f_tensor *sfb,
                                           d41f_tensor *d,
                                           int32_t recipe_gran_m_a, int32_t recipe_gran_n_b,
                                           int32_t recipe_gran_k, void *stream) {
    (void)stream;  // the oracle is host code; the stream is part of the ABI shape

    int64_t rows = 0;
    int64_t cols = 0;
    int64_t depth = 0;
    const int32_t status = d41f_int_block_gemm_validate(a, sfa, b, sfb, d, recipe_gran_m_a,
                                                       recipe_gran_n_b, recipe_gran_k, &rows,
                                                       &cols, &depth);
    if (status != D41F_OK) {
        return status;
    }

    const auto *a_data = static_cast<const uint8_t *>(a->data);
    const auto *b_data = static_cast<const uint8_t *>(b->data);
    const auto *sfa_data = static_cast<const float *>(sfa->data);
    const auto *sfb_data = static_cast<const float *>(sfb->data);
    const int64_t blocks_k = depth / kBlockK;

    // Dequantise B once: every output row reads all of it.
    std::vector<float> b_deq(static_cast<size_t>(cols * depth));
    for (int64_t j = 0; j < cols; ++j) {
        const float *sfb_row = sfb_data + (j / 32) * blocks_k;
        for (int64_t kb = 0; kb < blocks_k; ++kb) {
            const float scale = sfb_row[kb];
            const int64_t base = j * depth + kb * kBlockK;
            for (int64_t kk = 0; kk < kBlockK; ++kk) {
                b_deq[static_cast<size_t>(base + kk)] = e4m3_to_f32(b_data[base + kk]) * scale;
            }
        }
    }

    std::vector<float> a_row(static_cast<size_t>(depth));
    for (int64_t i = 0; i < rows; ++i) {
        // Dequantise one A row: A is per-token, so the scale depends on (i, kb).
        const float *sfa_row = sfa_data + i * blocks_k;
        for (int64_t kb = 0; kb < blocks_k; ++kb) {
            const float scale = sfa_row[kb];
            const int64_t base = i * depth + kb * kBlockK;
            for (int64_t kk = 0; kk < kBlockK; ++kk) {
                a_row[static_cast<size_t>(kb * kBlockK + kk)] =
                    e4m3_to_f32(a_data[base + kk]) * scale;
            }
        }
        for (int64_t j = 0; j < cols; ++j) {
            // Double accumulation: the oracle must not round where the kernel
            // accumulates in f32, otherwise a parity tolerance would have to
            // cover both operand dequantisation and summation order.
            double accumulator = 0.0;
            const float *b_row = b_deq.data() + j * depth;
            for (int64_t t = 0; t < depth; ++t) {
                accumulator += static_cast<double>(a_row[static_cast<size_t>(t)]) *
                               static_cast<double>(b_row[t]);
            }
            const int64_t out_index = i * d->stride[0] + j * d->stride[1];
            if (d->dtype == D41F_DTYPE_BF16) {
                static_cast<uint16_t *>(d->data)[out_index] =
                    f32_to_bf16(static_cast<float>(accumulator));
            } else {
                static_cast<float *>(d->data)[out_index] = static_cast<float>(accumulator);
            }
        }
    }
    return D41F_OK;
}

/* ---------------------------------------------------------------------------
 * The per-row weight scale-factor GEMM.
 *
 * A second entry, not a mode on `d41f_gemm_fp8_block`. The block entry's
 * published contract is one sfb form (`[N/32, K/32]` f32, recipe `(1,32,32)`),
 * and dispatching on the sfb dtype there would weaken the gate that keeps a
 * wrong table from producing a plausible forward. Here the activation keeps the
 * per-token f32 table the cast already produces, and the weight takes the
 * reference's post-transform form: packed ue8m0 words, one row per MN row,
 * stored MN-major.
 *
 * The pair transform in DeepGEMM applies the two per-tensor transforms
 * independently (`vendor/DeepGEMM/csrc/apis/layout.hpp:60-66`): the f32 sfa is
 * packed to int32, the int32 sfb is checked and returned unchanged. So a mixed
 * pair is legal and this is the port's one-arithmetic-path spelling of the
 * reference's `linear.py:165` call.
 * ------------------------------------------------------------------------- */

extern "C" int32_t d41f_int_block_gemm_row_sf_validate(
    const d41f_tensor *a, const d41f_tensor *sfa, const d41f_tensor *b,
    const d41f_tensor *sfb, const d41f_tensor *d, int32_t recipe_gran_mn_a,
    int32_t recipe_gran_mn_b, int32_t recipe_gran_k, int64_t *m, int64_t *n, int64_t *k) {
    if (recipe_gran_mn_a != 1 || recipe_gran_mn_b != 1 || recipe_gran_k != kBlockK) {
        set_error(
            "fp8 row-sf gemm: recipe (%d, %d, %d) is not the per-row recipe (1, 1, %d); "
            "A is per token and B is per row, ue8m0 words",
            static_cast<int>(recipe_gran_mn_a), static_cast<int>(recipe_gran_mn_b),
            static_cast<int>(recipe_gran_k), static_cast<int>(kBlockK));
        return D41F_ERR_UNSUPPORTED;
    }

    int32_t status = require_fp8_contiguous(a, "a");
    if (status != D41F_OK) {
        return status;
    }
    status = require_fp8_contiguous(b, "b");
    if (status != D41F_OK) {
        return status;
    }
    if (a->shape[1] != b->shape[1]) {
        set_error("fp8 row-sf gemm: K mismatch, a is [%lld, %lld] and b is [%lld, %lld]",
                  static_cast<long long>(a->shape[0]), static_cast<long long>(a->shape[1]),
                  static_cast<long long>(b->shape[0]), static_cast<long long>(b->shape[1]));
        return D41F_ERR_SHAPE;
    }
    const int64_t rows = a->shape[0];
    const int64_t cols = b->shape[0];
    const int64_t depth = a->shape[1];
    // The word form packs four 32-value groups, so K has to be a whole number
    // of 128s. A K that is only 32-aligned cannot be expressed in this table.
    if (depth % 128 != 0) {
        set_error("fp8 row-sf gemm: K %lld is not a multiple of the 128-wide packed word",
                  static_cast<long long>(depth));
        return D41F_ERR_SHAPE;
    }
    const int64_t blocks_k = depth / kBlockK;
    const int64_t words = depth / 128;

    if (d == nullptr) {
        set_error("d: descriptor is null");
        return D41F_ERR_INVALID;
    }
    if (d->dtype != D41F_DTYPE_BF16 && d->dtype != D41F_DTYPE_F32) {
        set_error("d: dtype %d must be bf16 (%d) or f32 (%d)", static_cast<int>(d->dtype),
                  D41F_DTYPE_BF16, D41F_DTYPE_F32);
        return D41F_ERR_UNSUPPORTED;
    }
    const int32_t d_dtype = d->dtype;
    status = require_2d(d, "d", d_dtype);
    if (status != D41F_OK) {
        return status;
    }
    if (d->shape[0] != rows || d->shape[1] != cols) {
        set_error("d: extents [%lld, %lld] do not match [M, N] = [%lld, %lld]",
                  static_cast<long long>(d->shape[0]),
                  static_cast<long long>(d->shape[1]), static_cast<long long>(rows),
                  static_cast<long long>(cols));
        return D41F_ERR_SHAPE;
    }
    const int64_t d_row_bytes = d->stride[0] * element_size(d_dtype);
    if (d_row_bytes % kOutputAlignmentBytes != 0) {
        set_error("d: row stride %lld elements = %lld bytes is not a multiple of %lld",
                  static_cast<long long>(d->stride[0]), static_cast<long long>(d_row_bytes),
                  static_cast<long long>(kOutputAlignmentBytes));
        return D41F_ERR_SHAPE;
    }

    // SFA stays the block entry's per-token f32 table: the activation cast emits
    // this form and nothing about the weight change moves it.
    status = require_2d(sfa, "sfa", D41F_DTYPE_F32);
    if (status != D41F_OK) {
        return status;
    }
    if (sfa->shape[0] != rows || sfa->shape[1] != blocks_k) {
        set_error("sfa: extents [%lld, %lld] do not match the per-token table [%lld, %lld]",
                  static_cast<long long>(sfa->shape[0]),
                  static_cast<long long>(sfa->shape[1]), static_cast<long long>(rows),
                  static_cast<long long>(blocks_k));
        return D41F_ERR_SHAPE;
    }

    // SFB is the MN-major packed word table: descriptor [N, K/128] int32 with
    // stride[0] == 1 and stride[1] >= align_up(N, 4), a multiple of 4. Four
    // checks, each of which the block table or a row-major table fails:
    //   * dtype float   -> a block table passed here (UNSUPPORTED);
    //   * stride[0] != 1 -> a row-major [N, words] table (SHAPE);
    //   * stride[1] too small or not 4-aligned -> a misaligned MN view (SHAPE);
    //   * shape[0] != N -> a [N/32, K/32] table read as words (SHAPE).
    if (sfb == nullptr) {
        set_error("sfb: descriptor is null");
        return D41F_ERR_INVALID;
    }
    if (sfb->ndim != 2) {
        set_error("sfb: expected 2-D, got ndim %d", static_cast<int>(sfb->ndim));
        return D41F_ERR_SHAPE;
    }
    if (sfb->dtype != D41F_DTYPE_I32) {
        set_error("sfb: dtype %d is not the packed ue8m0 word form (%d); a block table or a "
                  "per-row f32 table is not accepted by this entry",
                  static_cast<int>(sfb->dtype), D41F_DTYPE_I32);
        return D41F_ERR_UNSUPPORTED;
    }
    if (sfb->data == nullptr) {
        set_error("sfb: data is null");
        return D41F_ERR_INVALID;
    }
    if (sfb->shape[0] != cols || sfb->shape[1] != words) {
        set_error("sfb: extents [%lld, %lld] do not match the per-row word table [N, K/128] = "
                  "[%lld, %lld]",
                  static_cast<long long>(sfb->shape[0]),
                  static_cast<long long>(sfb->shape[1]), static_cast<long long>(cols),
                  static_cast<long long>(words));
        return D41F_ERR_SHAPE;
    }
    if (sfb->stride[0] != 1) {
        set_error("sfb: stride[0] %lld is not 1; the word table is MN-major (a row-major "
                  "[N, words] table has stride[0] == words)",
                  static_cast<long long>(sfb->stride[0]));
        return D41F_ERR_SHAPE;
    }
    const int64_t aligned_cols = ceil_div(cols, 4) * 4;
    if (sfb->stride[1] < aligned_cols || sfb->stride[1] % 4 != 0) {
        set_error("sfb: word stride %lld must be >= align_up(N, 4) = %lld and a multiple of 4",
                  static_cast<long long>(sfb->stride[1]),
                  static_cast<long long>(aligned_cols));
        return D41F_ERR_SHAPE;
    }

    if (m != nullptr) {
        *m = rows;
    }
    if (n != nullptr) {
        *n = cols;
    }
    if (k != nullptr) {
        *k = depth;
    }
    return D41F_OK;
}

extern "C" int32_t d41f_gemm_fp8_block_row_sf_ref(
    const d41f_tensor *a, const d41f_tensor *sfa, const d41f_tensor *b,
    const d41f_tensor *sfb, d41f_tensor *d, int32_t recipe_gran_mn_a,
    int32_t recipe_gran_mn_b, int32_t recipe_gran_k, void *stream) {
    (void)stream;  // the oracle is host code; the stream is part of the ABI shape

    int64_t rows = 0;
    int64_t cols = 0;
    int64_t depth = 0;
    const int32_t status = d41f_int_block_gemm_row_sf_validate(
        a, sfa, b, sfb, d, recipe_gran_mn_a, recipe_gran_mn_b, recipe_gran_k, &rows, &cols,
        &depth);
    if (status != D41F_OK) {
        return status;
    }

    const auto *a_data = static_cast<const uint8_t *>(a->data);
    const auto *b_data = static_cast<const uint8_t *>(b->data);
    const auto *sfa_data = static_cast<const float *>(sfa->data);
    const auto *sfb_data = static_cast<const int32_t *>(sfb->data);
    const int64_t blocks_k = depth / kBlockK;

    // Dequantise B from the per-row words: word w covers K-blocks 4w..4w+3,
    // little group first. Element (j, w) is at `sfb_data[j + w * stride[1]]`
    // because stride[0] == 1 (already checked by the gate).
    std::vector<float> b_deq(static_cast<size_t>(cols * depth));
    for (int64_t j = 0; j < cols; ++j) {
        const int32_t *sfb_row = sfb_data + j;
        for (int64_t kb = 0; kb < blocks_k; ++kb) {
            const uint32_t word =
                static_cast<uint32_t>(sfb_row[(kb / 4) * sfb->stride[1]]);
            const uint8_t exponent = static_cast<uint8_t>((word >> (8 * (kb % 4))) & 0xFFu);
            const float scale = std::ldexp(1.0f, static_cast<int>(exponent) - 127);
            const int64_t base = j * depth + kb * kBlockK;
            for (int64_t kk = 0; kk < kBlockK; ++kk) {
                b_deq[static_cast<size_t>(base + kk)] = e4m3_to_f32(b_data[base + kk]) * scale;
            }
        }
    }

    std::vector<float> a_row(static_cast<size_t>(depth));
    for (int64_t i = 0; i < rows; ++i) {
        const float *sfa_row = sfa_data + i * blocks_k;
        for (int64_t kb = 0; kb < blocks_k; ++kb) {
            const float scale = sfa_row[kb];
            const int64_t base = i * depth + kb * kBlockK;
            for (int64_t kk = 0; kk < kBlockK; ++kk) {
                a_row[static_cast<size_t>(kb * kBlockK + kk)] =
                    e4m3_to_f32(a_data[base + kk]) * scale;
            }
        }
        for (int64_t j = 0; j < cols; ++j) {
            // The same double accumulation as the block oracle: the row form
            // changes the scale table, not the arithmetic.
            double accumulator = 0.0;
            const float *b_row = b_deq.data() + j * depth;
            for (int64_t t = 0; t < depth; ++t) {
                accumulator += static_cast<double>(a_row[static_cast<size_t>(t)]) *
                               static_cast<double>(b_row[t]);
            }
            const int64_t out_index = i * d->stride[0] + j * d->stride[1];
            if (d->dtype == D41F_DTYPE_BF16) {
                static_cast<uint16_t *>(d->data)[out_index] =
                    f32_to_bf16(static_cast<float>(accumulator));
            } else {
                static_cast<float *>(d->data)[out_index] = static_cast<float>(accumulator);
            }
        }
    }
    return D41F_OK;
}

/* ===========================================================================
 * GD7 T1: the packed-scale block GEMM and the pack that feeds it.
 *
 * Contract: csrc/d41f_abi_lib.h. The vendor binding is in d41f_lib_vendor.cpp;
 * this TU holds the shared argument gate and the host oracle, so the mock build
 * (no vendor, no CUDA) rejects exactly the calls a vendor build rejects and can
 * pin the numbers against the f32 path.
 *
 * The one relation that makes the two paths interchangeable, stated once here
 * because both the gate and the oracle depend on it:
 *
 *   expand(byte b) = f32 bits (0x00 -> 0x00400000, 0x01..0xfe -> b << 23,
 *                               0xff -> 0x7fc00000)
 *   pack(bits)     = (bits >> 23) per K group, four groups per int32 word,
 *                    little group first  (smxx_layout.cuh:158-181)
 *   => pack(expand(b)) == b for b in 0x01..0xfe,
 *
 * and 0x00/0xff are the two bytes whose f32 form is not a normal power of two,
 * which the vendor's own pack trap rejects (smxx_layout.cuh:174). So handing the
 * packed word over is the same call the f32 path makes, minus the two launches.
 * =========================================================================== */

namespace {

// The f32 scale a ue8m0 byte stands for: exactly the bits d41f_expand_sf_ue8m0
// writes (csrc/cuda/w5_sf_expand_cuda.cu), including the 0xff NaN sentinel and
// the one subnormal power (0x00 -> 2^-127, which ldexp produces exactly).
float ue8m0_byte_to_f32_scale(uint8_t byte) {
    if (byte == 0xffu) {
        return std::nanf("");
    }
    return std::ldexp(1.0f, static_cast<int>(byte) - 127);
}

// A and B are fp8 and D is the same output form the block entry takes; only the
// scale tables differ, so this part of the gate is spelled once for the packed
// entry. Returns the problem size.
int32_t validate_packed_gemm_operands(const d41f_tensor *a, const d41f_tensor *b,
                                      const d41f_tensor *d, int64_t *rows, int64_t *cols,
                                      int64_t *depth) {
    int32_t status = require_fp8_contiguous(a, "a");
    if (status != D41F_OK) {
        return status;
    }
    status = require_fp8_contiguous(b, "b");
    if (status != D41F_OK) {
        return status;
    }
    if (a->shape[1] != b->shape[1]) {
        set_error("fp8 packed gemm: K mismatch, a is [%lld, %lld] and b is [%lld, %lld]",
                  static_cast<long long>(a->shape[0]), static_cast<long long>(a->shape[1]),
                  static_cast<long long>(b->shape[0]), static_cast<long long>(b->shape[1]));
        return D41F_ERR_SHAPE;
    }
    const int64_t m = a->shape[0];
    const int64_t n = b->shape[0];
    const int64_t k = a->shape[1];
    // A packed word covers four 32-value groups; K has to be a whole number of
    // words, exactly as the per-row entry requires.
    if (k % 128 != 0) {
        set_error("fp8 packed gemm: K %lld is not a multiple of the 128-wide packed word",
                  static_cast<long long>(k));
        return D41F_ERR_SHAPE;
    }
    if (d == nullptr) {
        set_error("d: descriptor is null");
        return D41F_ERR_INVALID;
    }
    if (d->dtype != D41F_DTYPE_BF16 && d->dtype != D41F_DTYPE_F32) {
        set_error("d: dtype %d must be bf16 (%d) or f32 (%d)", static_cast<int>(d->dtype),
                  D41F_DTYPE_BF16, D41F_DTYPE_F32);
        return D41F_ERR_UNSUPPORTED;
    }
    const int32_t d_dtype = d->dtype;
    status = require_2d(d, "d", d_dtype);
    if (status != D41F_OK) {
        return status;
    }
    if (d->shape[0] != m || d->shape[1] != n) {
        set_error("d: extents [%lld, %lld] do not match [M, N] = [%lld, %lld]",
                  static_cast<long long>(d->shape[0]), static_cast<long long>(d->shape[1]),
                  static_cast<long long>(m), static_cast<long long>(n));
        return D41F_ERR_SHAPE;
    }
    const int64_t d_row_bytes = d->stride[0] * element_size(d_dtype);
    if (d_row_bytes % kOutputAlignmentBytes != 0) {
        set_error("d: row stride %lld elements = %lld bytes is not a multiple of %lld",
                  static_cast<long long>(d->stride[0]), static_cast<long long>(d_row_bytes),
                  static_cast<long long>(kOutputAlignmentBytes));
        return D41F_ERR_SHAPE;
    }
    if (rows != nullptr) {
        *rows = m;
    }
    if (cols != nullptr) {
        *cols = n;
    }
    if (depth != nullptr) {
        *depth = k;
    }
    return D41F_OK;
}

// One MN-major packed word table: `[mn, k/128]` int32 with stride[0] == 1 and
// stride[1] >= align_up(mn, 4), a multiple of 4 -- the layout DeepGEMM checks
// before it will read the tensor (csrc/utils/layout.hpp:120-129).
int32_t require_mn_major_words(const d41f_tensor *sf, const char *role, int64_t mn,
                               int64_t words) {
    if (sf == nullptr) {
        set_error("%s: descriptor is null", role);
        return D41F_ERR_INVALID;
    }
    if (sf->ndim != 2) {
        set_error("%s: expected 2-D, got ndim %d", role, static_cast<int>(sf->ndim));
        return D41F_ERR_SHAPE;
    }
    if (sf->dtype != D41F_DTYPE_I32) {
        set_error("%s: dtype %d is not the packed ue8m0 word form (%d)", role,
                  static_cast<int>(sf->dtype), D41F_DTYPE_I32);
        return D41F_ERR_UNSUPPORTED;
    }
    if (sf->data == nullptr) {
        set_error("%s: data is null", role);
        return D41F_ERR_INVALID;
    }
    if (sf->shape[0] != mn || sf->shape[1] != words) {
        set_error("%s: extents [%lld, %lld] do not match the packed word table [%lld, %lld]",
                  role, static_cast<long long>(sf->shape[0]),
                  static_cast<long long>(sf->shape[1]), static_cast<long long>(mn),
                  static_cast<long long>(words));
        return D41F_ERR_SHAPE;
    }
    if (sf->stride[0] != 1) {
        set_error("%s: stride[0] %lld is not 1; the word table is MN-major", role,
                  static_cast<long long>(sf->stride[0]));
        return D41F_ERR_SHAPE;
    }
    const int64_t aligned_mn = ceil_div(mn, 4) * 4;
    if (sf->stride[1] < aligned_mn || sf->stride[1] % 4 != 0) {
        set_error("%s: word stride %lld must be >= align_up(%lld, 4) = %lld and a multiple of 4",
                  role, static_cast<long long>(sf->stride[1]), static_cast<long long>(mn),
                  static_cast<long long>(aligned_mn));
        return D41F_ERR_SHAPE;
    }
    return D41F_OK;
}

}  // namespace

extern "C" int32_t d41f_int_block_gemm_packed_validate(
    const d41f_tensor *a, const d41f_tensor *sfa, const d41f_tensor *b, const d41f_tensor *sfb,
    const d41f_tensor *d, int32_t recipe_gran_mn_a, int32_t recipe_gran_mn_b,
    int32_t recipe_gran_k, int64_t *m, int64_t *n, int64_t *k) {
    // Recipe first, as in every other gate: a caller that names a form this entry
    // does not serve must hear "recipe", not "shape".
    if (recipe_gran_mn_a != 1 || recipe_gran_k != kBlockK ||
        (recipe_gran_mn_b != 1 && recipe_gran_mn_b != 32)) {
        set_error("fp8 packed gemm: recipe (%d, %d, %d) is not one of the packed forms "
                  "(1, 32, %d) [f32 block sfb] or (1, 1, %d) [packed per-row sfb]",
                  static_cast<int>(recipe_gran_mn_a), static_cast<int>(recipe_gran_mn_b),
                  static_cast<int>(recipe_gran_k), static_cast<int>(kBlockK),
                  static_cast<int>(kBlockK));
        return D41F_ERR_UNSUPPORTED;
    }

    int64_t rows = 0;
    int64_t cols = 0;
    int64_t depth = 0;
    const int32_t status =
        validate_packed_gemm_operands(a, b, d, &rows, &cols, &depth);
    if (status != D41F_OK) {
        return status;
    }
    const int64_t blocks_k = depth / kBlockK;
    const int64_t words = depth / 128;

    // SFA: the packed words, MN-major. This is the operand the entry exists for,
    // so its shape and stride are checked here rather than delegated.
    const int32_t sfa_status = require_mn_major_words(sfa, "sfa", rows, words);
    if (sfa_status != D41F_OK) {
        return sfa_status;
    }

    if (recipe_gran_mn_b == 1) {
        // Per-row word table, exactly `d41f_gemm_fp8_block_row_sf`'s sfb.
        const int32_t sfb_status = require_mn_major_words(sfb, "sfb", cols, words);
        if (sfb_status != D41F_OK) {
            return sfb_status;
        }
    } else {
        // Block table, exactly `d41f_gemm_fp8_block`'s sfb.
        const int32_t sfb_status = require_2d(sfb, "sfb", D41F_DTYPE_F32);
        if (sfb_status != D41F_OK) {
            return sfb_status;
        }
        const int64_t blocks_n = ceil_div(cols, 32);
        if (sfb->shape[0] != blocks_n || sfb->shape[1] != blocks_k) {
            set_error("sfb: extents [%lld, %lld] do not match the block table [N/32, K/32] = "
                      "[%lld, %lld]",
                      static_cast<long long>(sfb->shape[0]),
                      static_cast<long long>(sfb->shape[1]),
                      static_cast<long long>(blocks_n), static_cast<long long>(blocks_k));
            return D41F_ERR_SHAPE;
        }
    }

    if (m != nullptr) {
        *m = rows;
    }
    if (n != nullptr) {
        *n = cols;
    }
    if (k != nullptr) {
        *k = depth;
    }
    return D41F_OK;
}

extern "C" int32_t d41f_gemm_fp8_block_packed_ref(
    const d41f_tensor *a, const d41f_tensor *sfa, const d41f_tensor *b,
    const d41f_tensor *sfb, d41f_tensor *d, int32_t recipe_gran_mn_a,
    int32_t recipe_gran_mn_b, int32_t recipe_gran_k, void *stream) {
    (void)stream;  // the oracle is host code; the stream is part of the ABI shape

    int64_t rows = 0;
    int64_t cols = 0;
    int64_t depth = 0;
    const int32_t status = d41f_int_block_gemm_packed_validate(
        a, sfa, b, sfb, d, recipe_gran_mn_a, recipe_gran_mn_b, recipe_gran_k, &rows, &cols,
        &depth);
    if (status != D41F_OK) {
        return status;
    }

    const auto *a_data = static_cast<const uint8_t *>(a->data);
    const auto *b_data = static_cast<const uint8_t *>(b->data);
    const auto *sfa_words = static_cast<const int32_t *>(sfa->data);
    const int64_t blocks_k = depth / kBlockK;

    // Expand the activation words to their exact f32 scales. This is the same
    // table `d41f_expand_sf_ue8m0` writes, so the oracle compares the packed
    // entry against the same arithmetic the f32 path evaluates.
    std::vector<float> a_scale(static_cast<size_t>(rows * blocks_k));
    for (int64_t i = 0; i < rows; ++i) {
        for (int64_t kb = 0; kb < blocks_k; ++kb) {
            const int32_t raw = sfa_words[i * sfa->stride[0] + (kb / 4) * sfa->stride[1]];
            const auto byte = static_cast<uint8_t>((static_cast<uint32_t>(raw) >> (8 * (kb % 4))) &
                                                   0xFFu);
            a_scale[static_cast<size_t>(i * blocks_k + kb)] = ue8m0_byte_to_f32_scale(byte);
        }
    }

    // Expand the weight scales to the per-row form, from whichever table the
    // recipe named: the block table is broadcast over its 32 rows, the per-row
    // table already has one entry per row.
    std::vector<float> b_scale(static_cast<size_t>(cols * blocks_k));
    if (recipe_gran_mn_b == 1) {
        const auto *sfb_words = static_cast<const int32_t *>(sfb->data);
        for (int64_t j = 0; j < cols; ++j) {
            for (int64_t kb = 0; kb < blocks_k; ++kb) {
                const int32_t raw =
                    sfb_words[j * sfb->stride[0] + (kb / 4) * sfb->stride[1]];
                const auto byte =
                    static_cast<uint8_t>((static_cast<uint32_t>(raw) >> (8 * (kb % 4))) & 0xFFu);
                b_scale[static_cast<size_t>(j * blocks_k + kb)] = ue8m0_byte_to_f32_scale(byte);
            }
        }
    } else {
        const auto *sfb_table = static_cast<const float *>(sfb->data);
        for (int64_t j = 0; j < cols; ++j) {
            const float *block_row = sfb_table + (j / 32) * blocks_k;
            for (int64_t kb = 0; kb < blocks_k; ++kb) {
                b_scale[static_cast<size_t>(j * blocks_k + kb)] = block_row[kb];
            }
        }
    }

    // Dequantise B once: every output row reads all of it.
    std::vector<float> b_deq(static_cast<size_t>(cols * depth));
    for (int64_t j = 0; j < cols; ++j) {
        for (int64_t kb = 0; kb < blocks_k; ++kb) {
            const float scale = b_scale[static_cast<size_t>(j * blocks_k + kb)];
            const int64_t base = j * depth + kb * kBlockK;
            for (int64_t kk = 0; kk < kBlockK; ++kk) {
                b_deq[static_cast<size_t>(base + kk)] = e4m3_to_f32(b_data[base + kk]) * scale;
            }
        }
    }

    std::vector<float> a_row(static_cast<size_t>(depth));
    for (int64_t i = 0; i < rows; ++i) {
        for (int64_t kb = 0; kb < blocks_k; ++kb) {
            const float scale = a_scale[static_cast<size_t>(i * blocks_k + kb)];
            const int64_t base = i * depth + kb * kBlockK;
            for (int64_t kk = 0; kk < kBlockK; ++kk) {
                a_row[static_cast<size_t>(kb * kBlockK + kk)] =
                    e4m3_to_f32(a_data[base + kk]) * scale;
            }
        }
        for (int64_t j = 0; j < cols; ++j) {
            // Double accumulation, the same rule the block oracle follows: the
            // packed form changes the scale table, not the arithmetic.
            double accumulator = 0.0;
            const float *b_row = b_deq.data() + j * depth;
            for (int64_t t = 0; t < depth; ++t) {
                accumulator += static_cast<double>(a_row[static_cast<size_t>(t)]) *
                               static_cast<double>(b_row[t]);
            }
            const int64_t out_index = i * d->stride[0] + j * d->stride[1];
            if (d->dtype == D41F_DTYPE_BF16) {
                static_cast<uint16_t *>(d->data)[out_index] =
                    f32_to_bf16(static_cast<float>(accumulator));
            } else {
                static_cast<float *>(d->data)[out_index] = static_cast<float>(accumulator);
            }
        }
    }
    return D41F_OK;
}

extern "C" int32_t d41f_int_sf_pack_validate(const d41f_tensor *src, const d41f_tensor *dst,
                                             int64_t *rows, int64_t *words) {
    if (src == nullptr || dst == nullptr) {
        set_error("sf pack: descriptor is null");
        return D41F_ERR_INVALID;
    }
    if (src->ndim != 2 || dst->ndim != 2) {
        set_error("sf pack: src and dst must be rank 2, got %d and %d", static_cast<int>(src->ndim),
                  static_cast<int>(dst->ndim));
        return D41F_ERR_SHAPE;
    }
    if (src->data == nullptr || dst->data == nullptr) {
        set_error("sf pack: %s data is null", src->data == nullptr ? "src" : "dst");
        return D41F_ERR_INVALID;
    }
    if (src->dtype != D41F_DTYPE_U8) {
        set_error("sf pack: src dtype %d is not u8 (%d); the pack takes the norm's row-major "
                  "ue8m0 byte table",
                  static_cast<int>(src->dtype), D41F_DTYPE_U8);
        return D41F_ERR_UNSUPPORTED;
    }
    if (dst->dtype != D41F_DTYPE_I32) {
        set_error("sf pack: dst dtype %d is not i32 (%d)", static_cast<int>(dst->dtype),
                  D41F_DTYPE_I32);
        return D41F_ERR_UNSUPPORTED;
    }
    const int64_t r = src->shape[0];
    const int64_t groups = src->shape[1];
    if (r <= 0 || groups <= 0) {
        set_error("sf pack: extents [%lld, %lld] must be positive", static_cast<long long>(r),
                  static_cast<long long>(groups));
        return D41F_ERR_SHAPE;
    }
    // Four ue8m0 bytes are one word, and the bytes must be adjacent: that is the
    // whole point of the entry (it copies, it does not gather).
    if (groups % 4 != 0) {
        set_error("sf pack: src last extent %lld is not a multiple of 4 (one word per four "
                  "32-value groups)",
                  static_cast<long long>(groups));
        return D41F_ERR_SHAPE;
    }
    if (src->stride[1] != 1 || src->stride[0] != groups) {
        set_error("sf pack: src must be contiguous, got strides (%lld, %lld) for a row of %lld",
                  static_cast<long long>(src->stride[0]),
                  static_cast<long long>(src->stride[1]), static_cast<long long>(groups));
        return D41F_ERR_SHAPE;
    }
    const int64_t w = groups / 4;
    if (dst->shape[0] != r || dst->shape[1] != w) {
        set_error("sf pack: dst extents [%lld, %lld] do not match the word table [%lld, %lld]",
                  static_cast<long long>(dst->shape[0]),
                  static_cast<long long>(dst->shape[1]), static_cast<long long>(r),
                  static_cast<long long>(w));
        return D41F_ERR_SHAPE;
    }
    if (dst->stride[0] != 1) {
        set_error("sf pack: dst stride[0] %lld is not 1; the word table is MN-major",
                  static_cast<long long>(dst->stride[0]));
        return D41F_ERR_SHAPE;
    }
    const int64_t aligned_rows = ceil_div(r, 4) * 4;
    if (dst->stride[1] < aligned_rows || dst->stride[1] % 4 != 0) {
        set_error("sf pack: dst word stride %lld must be >= align_up(%lld, 4) = %lld and a "
                  "multiple of 4",
                  static_cast<long long>(dst->stride[1]), static_cast<long long>(r),
                  static_cast<long long>(aligned_rows));
        return D41F_ERR_SHAPE;
    }
    if (rows != nullptr) {
        *rows = r;
    }
    if (words != nullptr) {
        *words = w;
    }
    return D41F_OK;
}

extern "C" int32_t d41f_pack_sf_ue8m0_ref(const d41f_tensor *src, d41f_tensor *dst,
                                          void *stream) {
    (void)stream;  // host code; the stream is part of the ABI shape
    int64_t rows = 0;
    int64_t words = 0;
    const int32_t status = d41f_int_sf_pack_validate(src, dst, &rows, &words);
    if (status != D41F_OK) {
        return status;
    }
    const auto *bytes = static_cast<const uint8_t *>(src->data);
    auto *out = static_cast<uint32_t *>(dst->data);
    for (int64_t t = 0; t < rows; ++t) {
        for (int64_t w = 0; w < words; ++w) {
            const uint8_t *group = bytes + t * src->stride[0] + w * 4;
            // Little group first: the word DeepGEMM's pack kernel builds.
            const uint32_t word = static_cast<uint32_t>(group[0]) |
                                  (static_cast<uint32_t>(group[1]) << 8u) |
                                  (static_cast<uint32_t>(group[2]) << 16u) |
                                  (static_cast<uint32_t>(group[3]) << 24u);
            out[t * dst->stride[0] + w * dst->stride[1]] = word;
        }
    }
    return D41F_OK;
}

#ifndef DS41F_WITH_CUDA_OPS
/* Host/mock builds have no CUDA launcher: the dispatching symbol is the host
 * reference. CUDA-ops builds get a strong definition from
 * csrc/cuda/w7_pack_sf_cuda.cu, so this fallback is not compiled there - one
 * definition, chosen at build time, never at run time. */
extern "C" int32_t d41f_pack_sf_ue8m0(const d41f_tensor *src, d41f_tensor *dst, void *stream) {
    return d41f_pack_sf_ue8m0_ref(src, dst, stream);
}
#endif

#if !defined(D41F_WITH_VENDOR)
/* Vendor builds get this symbol from d41f_lib_vendor.cpp instead. The gate runs
 * first so the mock and vendor builds reject exactly the same calls, and only
 * then does the missing backend get reported. */
extern "C" int32_t d41f_gemm_fp8_block_packed(
    const d41f_tensor *a, const d41f_tensor *sfa, const d41f_tensor *b,
    const d41f_tensor *sfb, d41f_tensor *d, int32_t recipe_gran_mn_a,
    int32_t recipe_gran_mn_b, int32_t recipe_gran_k, void *stream) {
    (void)stream;
    const int32_t status = d41f_int_block_gemm_packed_validate(
        a, sfa, b, sfb, d, recipe_gran_mn_a, recipe_gran_mn_b, recipe_gran_k, nullptr, nullptr,
        nullptr);
    if (status != D41F_OK) {
        return status;
    }
    set_error("fp8 packed gemm requires the vendor backend: build with DS41F_WITH_VENDOR=1 and "
              "call d41f_backend_init first");
    return D41F_ERR_BACKEND;
}

/* The block entry's mock stub, in the same vendor-less region. */
extern "C" int32_t d41f_gemm_fp8_block(const d41f_tensor *a, const d41f_tensor *sfa,
                                       const d41f_tensor *b, const d41f_tensor *sfb,
                                       d41f_tensor *d, int32_t recipe_gran_m_a,
                                       int32_t recipe_gran_n_b, int32_t recipe_gran_k,
                                       void *stream) {
    (void)stream;
    const int32_t status = d41f_int_block_gemm_validate(a, sfa, b, sfb, d, recipe_gran_m_a,
                                                       recipe_gran_n_b, recipe_gran_k, nullptr,
                                                       nullptr, nullptr);
    if (status != D41F_OK) {
        return status;
    }
    set_error("fp8 block gemm requires the vendor backend: build with DS41F_WITH_VENDOR=1 and "
              "call d41f_backend_init first");
    return D41F_ERR_BACKEND;
}

extern "C" int32_t d41f_gemm_fp8_block_row_sf(
    const d41f_tensor *a, const d41f_tensor *sfa, const d41f_tensor *b,
    const d41f_tensor *sfb, d41f_tensor *d, int32_t recipe_gran_mn_a,
    int32_t recipe_gran_mn_b, int32_t recipe_gran_k, void *stream) {
    (void)stream;
    const int32_t status = d41f_int_block_gemm_row_sf_validate(
        a, sfa, b, sfb, d, recipe_gran_mn_a, recipe_gran_mn_b, recipe_gran_k, nullptr, nullptr,
        nullptr);
    if (status != D41F_OK) {
        return status;
    }
    set_error("fp8 row-sf gemm requires the vendor backend: build with DS41F_WITH_VENDOR=1 and "
              "call d41f_backend_init first");
    return D41F_ERR_BACKEND;
}
#endif

// ===========================================================================
// The standalone MXFP8 activation cast.
//
// Upstream: deepinfer/model_executor/layers/linear.py:17-25 (`per_token_cast`
// with fmt=e4m3, num_per_channels=32, round_sf=True, use_packed_ue8m0=True) and
// the `ue8m0_exp_scale` macro it shares with tilelang_ops/quant.py, which is
// already reproduced bit for bit in this shim for `d41f_norm`. The scale
// is rounded *up* to the next power of two by that macro, and DeepGEMM's ue8m0
// pack then truncates the mantissa, which is lossless only because the scale is
// already a power of two.
//
// There is no vendor binding for this entry: see the note in
// d41f_lib_vendor.cpp. The arithmetic lives here, in the always-compiled TU, and
// the two exported symbols (`d41f_cast_fp8_block` and `..._ref`) are the same
// function. A cast has no accumulation order, so this path is bit-exact by
// construction and the tests compare bytes rather than tolerances.
// ===========================================================================

namespace {

// e4m3's largest finite value; the cast saturates here (__NV_SATFINITE).
constexpr float kCastE4m3Max = 448.0f;
// The floor a per-block amax is clamped to before the scale is derived. It is
// the upstream caller's margin (norm.py applies the same 1e-4 before calling
// `ue8m0_exp_scale`), and it is what keeps an all-zero block's scale finite and
// non-zero instead of 0 or NaN: amax=1e-4 gives E=-22, i.e. sf = 2^-22.
constexpr float kCastAmaxFloor = 1e-4f;

// Round half to even, the tie rule of the e4m3 cast.
int cast_round_half_even(float value) {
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

// tilelang_ops/quant.py::ue8m0_exp_scale, bit for bit:
//   scale_bits = reinterpret(uint32, scale)
//   return -reinterpret(int32, ((scale_bits - 1) >> 23) + 1 - 127)
// The `- 1` makes the result ceil(log2(scale)) rather than floor, so a
// non-power-of-two ratio lands on the next exponent up and the scaled block
// never exceeds 448. For a power-of-two input the result is exact.
int32_t cast_ue8m0_exp_scale(float scale) {
    uint32_t bits = 0;
    std::memcpy(&bits, &scale, sizeof(bits));
    const uint32_t exponent = (((bits - 1u) >> 23) + 1u) - 127u;
    return -static_cast<int32_t>(exponent);
}

// f32 -> OCP e4m3 in the sign-magnitude encoding, saturating at 448.
//
// The caller has already scaled the value, so |value| <= 448 except for a
// non-finite input; that case saturates (inf) or returns the NaN pattern (0x7F,
// the only NaN of e4m3). `elem_rounding` selects RNE (the vendor conversion,
// `__NV_SATFINITE`) or truncation toward zero, and the two differ on values that
// sit off the destination grid by more than half a step.
uint8_t cast_f32_to_e4m3(float value, int32_t elem_rounding) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint8_t sign = (bits >> 31) != 0 ? 0x80u : 0x00u;
    const float magnitude = std::fabs(value);
    if (magnitude != magnitude) {
        return static_cast<uint8_t>(sign | 0x7Fu);
    }
    if (magnitude == 0.0f) {
        return sign;  // +-0 keeps its sign, as the vendor store does
    }
    if (!(magnitude <= std::numeric_limits<float>::max())) {
        return static_cast<uint8_t>(sign | 0x7Eu);  // +-inf saturates at 448
    }
    int exponent = std::ilogb(magnitude);
    if (exponent < -6) {
        exponent = -6;  // the subnormal grid: quantum 2^-9, mantissa 0..7
    }
    const float quantum = std::ldexp(1.0f, exponent - 3);
    const float units = magnitude / quantum;  // exact: a power-of-two division
    int q = elem_rounding == D41F_ELEM_ROUND_RTZ ? static_cast<int>(units)
                                                 : cast_round_half_even(units);
    if (q >= 16) {
        q = 8;
        exponent += 1;
    }
    if (exponent > 8 || (exponent == 8 && q > 14)) {
        return static_cast<uint8_t>(sign | 0x7Eu);  // 448
    }
    int exponent_field = 0;
    int mantissa_field = 0;
    if (exponent == -6 && q < 8) {
        exponent_field = 0;
        mantissa_field = q;
    } else {
        exponent_field = exponent + 7;
        mantissa_field = q - 8;
    }
    return static_cast<uint8_t>(sign | (exponent_field << 3) | mantissa_field);
}

// One source element as f32. bf16 is exact; f32 is itself.
float cast_read_scalar(const void *base, int64_t offset, int32_t dtype) {
    if (dtype == D41F_DTYPE_BF16) {
        return bf16_to_f32(static_cast<const uint16_t *>(base)[offset]);
    }
    return static_cast<const float *>(base)[offset];
}

}  // namespace

extern "C" int32_t d41f_int_cast_fp8_block_validate(const d41f_tensor *src,
                                                    const d41f_tensor *dst,
                                                    const d41f_tensor *sf, int32_t block_k,
                                                    int32_t round_sf, int32_t elem_rounding,
                                                    int32_t sf_packing, int64_t *rows,
                                                    int64_t *cols) {
    // The convention words come first, exactly like the GEMM's recipe: a caller
    // that cast at another granularity, or asked for a packing that cannot carry
    // the scale it asked for, must be told that rather than have the request
    // read as a shape error.
    if (block_k != D41F_CAST_BLOCK_K) {
        set_error("cast fp8 block: block_k %d is not the V4.1 granularity %d (one scale per "
                  "(1, 32) block)",
                  static_cast<int>(block_k), D41F_CAST_BLOCK_K);
        return D41F_ERR_UNSUPPORTED;
    }
    if (round_sf != D41F_SF_ROUND_EXACT && round_sf != D41F_SF_ROUND_POW2) {
        set_error("cast fp8 block: round_sf %d is neither %d (exact) nor %d (power of two)",
                  static_cast<int>(round_sf), D41F_SF_ROUND_EXACT, D41F_SF_ROUND_POW2);
        return D41F_ERR_UNSUPPORTED;
    }
    if (elem_rounding != D41F_ELEM_ROUND_RTZ && elem_rounding != D41F_ELEM_ROUND_RNE) {
        set_error("cast fp8 block: elem_rounding %d is neither %d (toward zero) nor %d (nearest "
                  "even)",
                  static_cast<int>(elem_rounding), D41F_ELEM_ROUND_RTZ, D41F_ELEM_ROUND_RNE);
        return D41F_ERR_UNSUPPORTED;
    }
    if (sf_packing != D41F_SF_WORDS_F32 && sf_packing != D41F_SF_PACKED_UE8M0) {
        set_error("cast fp8 block: sf_packing %d is neither %d (f32 words) nor %d (ue8m0 bytes)",
                  static_cast<int>(sf_packing), D41F_SF_WORDS_F32, D41F_SF_PACKED_UE8M0);
        return D41F_ERR_UNSUPPORTED;
    }
    if (round_sf == D41F_SF_ROUND_EXACT && sf_packing == D41F_SF_PACKED_UE8M0) {
        set_error("cast fp8 block: round_sf=%d emits a scale of amax/448, which is not a power of "
                  "two in general, and a ue8m0 byte can only hold a power of two; ask for "
                  "round_sf=%d or sf_packing=%d",
                  D41F_SF_ROUND_EXACT, D41F_SF_ROUND_POW2, D41F_SF_WORDS_F32);
        return D41F_ERR_UNSUPPORTED;
    }

    if (src == nullptr) {
        set_error("src: descriptor is null");
        return D41F_ERR_INVALID;
    }
    if (src->dtype != D41F_DTYPE_F32 && src->dtype != D41F_DTYPE_BF16) {
        set_error("src: dtype %d must be f32 (%d) or bf16 (%d)", static_cast<int>(src->dtype),
                  D41F_DTYPE_F32, D41F_DTYPE_BF16);
        return D41F_ERR_UNSUPPORTED;
    }
    const int32_t src_dtype = src->dtype;
    int32_t status = require_2d(src, "src", src_dtype);
    if (status != D41F_OK) {
        return status;
    }
    const int64_t num_rows = src->shape[0];
    const int64_t num_cols = src->shape[1];
    if (num_cols % D41F_CAST_BLOCK_K != 0) {
        set_error("cast fp8 block: cols %lld is not a multiple of the %d-wide scale block",
                  static_cast<long long>(num_cols), D41F_CAST_BLOCK_K);
        return D41F_ERR_SHAPE;
    }

    // dst is the GEMM's `a` operand: fp8 e4m3, contiguous, K-major.
    status = require_fp8_contiguous(dst, "dst");
    if (status != D41F_OK) {
        return status;
    }
    if (dst->shape[0] != num_rows || dst->shape[1] != num_cols) {
        set_error("dst: extents [%lld, %lld] do not match src [%lld, %lld]",
                  static_cast<long long>(dst->shape[0]), static_cast<long long>(dst->shape[1]),
                  static_cast<long long>(num_rows), static_cast<long long>(num_cols));
        return D41F_ERR_SHAPE;
    }

    // sf's dtype is the packing word, and the two must agree: an f32 buffer read
    // as ue8m0 bytes (or the reverse) would reinterpret four bytes as one.
    const int64_t blocks = num_cols / D41F_CAST_BLOCK_K;
    const int32_t sf_dtype = sf_packing == D41F_SF_PACKED_UE8M0 ? D41F_DTYPE_U8 : D41F_DTYPE_F32;
    if (sf == nullptr) {
        set_error("sf: descriptor is null");
        return D41F_ERR_INVALID;
    }
    if (sf->dtype != sf_dtype) {
        set_error("sf: dtype %d does not match sf_packing %d, which needs %d",
                  static_cast<int>(sf->dtype), static_cast<int>(sf_packing),
                  static_cast<int>(sf_dtype));
        return D41F_ERR_UNSUPPORTED;
    }
    status = require_2d(sf, "sf", sf_dtype);
    if (status != D41F_OK) {
        return status;
    }
    if (sf->shape[0] != num_rows || sf->shape[1] != blocks) {
        set_error("sf: extents [%lld, %lld] do not match [rows, cols/%d] = [%lld, %lld]",
                  static_cast<long long>(sf->shape[0]), static_cast<long long>(sf->shape[1]),
                  D41F_CAST_BLOCK_K, static_cast<long long>(num_rows),
                  static_cast<long long>(blocks));
        return D41F_ERR_SHAPE;
    }

    if (rows != nullptr) {
        *rows = num_rows;
    }
    if (cols != nullptr) {
        *cols = num_cols;
    }
    return D41F_OK;
}

namespace {

int32_t cast_fp8_block_impl(const d41f_tensor *src, d41f_tensor *dst, d41f_tensor *sf,
                            int32_t block_k, int32_t round_sf, int32_t elem_rounding,
                            int32_t sf_packing, void *stream) {
    (void)stream;  // host code; the stream is part of the ABI shape

    int64_t rows = 0;
    int64_t cols = 0;
    const int32_t status = d41f_int_cast_fp8_block_validate(
        src, dst, sf, block_k, round_sf, elem_rounding, sf_packing, &rows, &cols);
    if (status != D41F_OK) {
        return status;
    }

    const int64_t blocks = cols / D41F_CAST_BLOCK_K;
    const int32_t src_dtype = src->dtype;
    const auto *src_base = static_cast<const uint8_t *>(src->data);
    auto *dst_data = static_cast<uint8_t *>(dst->data);
    auto *sf_words = sf_packing == D41F_SF_WORDS_F32 ? static_cast<float *>(sf->data) : nullptr;
    auto *sf_bytes = sf_packing == D41F_SF_PACKED_UE8M0 ? static_cast<uint8_t *>(sf->data)
                                                        : nullptr;

    for (int64_t i = 0; i < rows; ++i) {
        const int64_t src_row = i * src->stride[0];
        const int64_t dst_row = i * dst->stride[0];
        const int64_t sf_row = i * sf->stride[0];
        for (int64_t b = 0; b < blocks; ++b) {
            const int64_t lo = b * D41F_CAST_BLOCK_K;
            // One pass for the amax, one for the cast. The amax domain is the
            // stored dtype's values, which is exactly the vendor's
            // `T.cast(T.cast(v, dtype), reduce_dtype)` for a bf16 activation.
            float amax = 0.0f;
            for (int64_t j = lo; j < lo + D41F_CAST_BLOCK_K; ++j) {
                const float magnitude = std::fabs(cast_read_scalar(src_base, src_row + j, src_dtype));
                if (magnitude > amax) {
                    amax = magnitude;  // NaN compares false, so it never becomes the amax
                }
            }
            // The floor keeps an all-zero (or all-NaN) block's scale non-zero
            // and finite; +inf is clamped to FLT_MAX so its block still gets a
            // representable scale, and the value itself then saturates at 448.
            if (!(amax >= kCastAmaxFloor)) {
                amax = kCastAmaxFloor;
            }
            if (!(amax <= std::numeric_limits<float>::max())) {
                amax = std::numeric_limits<float>::max();
            }

            float multiplier = 0.0f;
            float dequant = 0.0f;
            uint8_t scale_byte = 0;
            if (round_sf == D41F_SF_ROUND_POW2) {
                // multiplier = 2^-E, dequant = 2^E, byte = E + 127:
                //   E = ceil(log2(amax / 448))
                const int32_t neg_exponent = cast_ue8m0_exp_scale(amax / kCastE4m3Max);
                multiplier = std::ldexp(1.0f, neg_exponent);
                dequant = std::ldexp(1.0f, -neg_exponent);
                scale_byte = static_cast<uint8_t>(-neg_exponent + 127);
            } else {
                multiplier = kCastE4m3Max / amax;
                dequant = amax / kCastE4m3Max;
            }

            for (int64_t j = lo; j < lo + D41F_CAST_BLOCK_K; ++j) {
                const float value = cast_read_scalar(src_base, src_row + j, src_dtype);
                dst_data[dst_row + j] = cast_f32_to_e4m3(value * multiplier, elem_rounding);
            }
            if (sf_words != nullptr) {
                sf_words[sf_row + b] = dequant;
            } else {
                sf_bytes[sf_row + b] = scale_byte;
            }
        }
    }
    d41f_internal_set_error("");
    return D41F_OK;
}

}  // namespace

extern "C" int32_t d41f_cast_fp8_block(const d41f_tensor *src, d41f_tensor *dst, d41f_tensor *sf,
                                       int32_t block_k, int32_t round_sf, int32_t elem_rounding,
                                       int32_t sf_packing, void *stream) {
    return cast_fp8_block_impl(src, dst, sf, block_k, round_sf, elem_rounding, sf_packing, stream);
}

/* Same function, host-oracle name. The vendor tree has no standalone cast (see
 * d41f_lib_vendor.cpp), so the dispatching symbol above is the host path; this
 * alias keeps the library naming convention and lets a device implementation take
 * over `d41f_cast_fp8_block` later without changing its callers. */
extern "C" int32_t d41f_cast_fp8_block_ref(const d41f_tensor *src, d41f_tensor *dst,
                                           d41f_tensor *sf, int32_t block_k, int32_t round_sf,
                                           int32_t elem_rounding, int32_t sf_packing,
                                           void *stream) {
    return cast_fp8_block_impl(src, dst, sf, block_k, round_sf, elem_rounding, sf_packing, stream);
}

// ===========================================================================
// Device-side ue8m0 -> f32 scale-table expansion.
//
// The arithmetic is a bit expansion, not a conversion: every ue8m0 byte b in
// 0x01..0xfe is exactly 2^(b-127), whose f32 bits are b << 23; 0x00 is the one
// subnormal power (2^-127, bits 0x00400000) and 0xff is the sentinel the port's
// host conversion maps to `f32::NAN` (bits 0x7fc00000). Building the bits
// directly is what makes the host reference and the device kernel byte-equal by
// construction rather than by a libm agreement.
// ===========================================================================

namespace {

inline uint32_t ue8m0_byte_to_f32_bits(uint8_t byte) {
    if (byte == 0xffu) {
        return 0x7fc00000u;  // the port's f32::NAN sentinel
    }
    if (byte == 0u) {
        return 0x00400000u;  // 2^-127, the only subnormal power of two
    }
    return static_cast<uint32_t>(byte) << 23;
}

}  // namespace

extern "C" int32_t d41f_int_sf_expand_validate(const d41f_tensor *src, const d41f_tensor *dst,
                                               int64_t *rows, int64_t *words) {
    if (d41f_check_tensor(src) != D41F_OK || d41f_check_tensor(dst) != D41F_OK) {
        return D41F_ERR_INVALID;
    }
    if (src->ndim != 2 || dst->ndim != 2) {
        set_error("sf expand: src and dst must both be rank 2, got %d and %d", src->ndim,
                  dst->ndim);
        return D41F_ERR_SHAPE;
    }
    const int64_t r = src->shape[0];
    int64_t w = 0;
    if (src->dtype == D41F_DTYPE_U8) {
        if (src->shape[1] % 4 != 0 || src->shape[1] <= 0) {
            set_error("sf expand: u8 source last extent %lld is not a positive multiple of 4",
                      static_cast<long long>(src->shape[1]));
            return D41F_ERR_SHAPE;
        }
        w = src->shape[1] / 4;
        if (src->stride[0] != src->shape[1] || src->stride[1] != 1) {
            set_error("sf expand: u8 source must be contiguous, got strides (%lld, %lld) for "
                      "extent %lld",
                      static_cast<long long>(src->stride[0]),
                      static_cast<long long>(src->stride[1]),
                      static_cast<long long>(src->shape[1]));
            return D41F_ERR_SHAPE;
        }
    } else if (src->dtype == D41F_DTYPE_I32) {
        w = src->shape[1];
        if (src->stride[0] < 1 || src->stride[1] < 1) {
            set_error("sf expand: i32 source strides (%lld, %lld) must be non-negative and "
                      "non-zero",
                      static_cast<long long>(src->stride[0]),
                      static_cast<long long>(src->stride[1]));
            return D41F_ERR_INVALID;
        }
    } else {
        set_error("sf expand: source dtype %d is neither u8 (%d) nor i32 (%d)", src->dtype,
                  D41F_DTYPE_U8, D41F_DTYPE_I32);
        return D41F_ERR_UNSUPPORTED;
    }
    if (dst->dtype != D41F_DTYPE_F32) {
        set_error("sf expand: dst dtype %d must be f32 (%d)", dst->dtype, D41F_DTYPE_F32);
        return D41F_ERR_UNSUPPORTED;
    }
    if (dst->shape[0] != r || dst->shape[1] != 4 * w) {
        set_error("sf expand: dst is [%lld, %lld], expected [%lld, %lld]", 
                  static_cast<long long>(dst->shape[0]),
                  static_cast<long long>(dst->shape[1]), static_cast<long long>(r),
                  static_cast<long long>(4 * w));
        return D41F_ERR_SHAPE;
    }
    if (dst->stride[0] != 4 * w || dst->stride[1] != 1) {
        set_error("sf expand: dst must be row-major contiguous, got strides (%lld, %lld) for "
                  "width %lld",
                  static_cast<long long>(dst->stride[0]),
                  static_cast<long long>(dst->stride[1]), static_cast<long long>(4 * w));
        return D41F_ERR_SHAPE;
    }
    if (rows != nullptr) {
        *rows = r;
    }
    if (words != nullptr) {
        *words = w;
    }
    return D41F_OK;
}

extern "C" int32_t d41f_expand_sf_ue8m0_ref(const d41f_tensor *src, d41f_tensor *dst,
                                            void *stream) {
    (void)stream;  // host code; the stream is part of the ABI shape
    int64_t rows = 0;
    int64_t words = 0;
    const int32_t status = d41f_int_sf_expand_validate(src, dst, &rows, &words);
    if (status != D41F_OK) {
        return status;
    }
    auto *out = static_cast<uint32_t *>(dst->data);
    if (src->dtype == D41F_DTYPE_U8) {
        const auto *bytes = static_cast<const uint8_t *>(src->data);
        const int64_t total = rows * words * 4;
        for (int64_t i = 0; i < total; ++i) {
            out[i] = ue8m0_byte_to_f32_bits(bytes[i]);
        }
        return D41F_OK;
    }
    // i32: the four bytes of each word are four consecutive K blocks.
    auto *words_in = static_cast<const uint32_t *>(src->data);
    for (int64_t t = 0; t < rows; ++t) {
        for (int64_t w = 0; w < words; ++w) {
            const uint32_t word = words_in[t * src->stride[0] + w * src->stride[1]];
            for (int j = 0; j < 4; ++j) {
                out[(t * words + w) * 4 + j] =
                    ue8m0_byte_to_f32_bits(static_cast<uint8_t>((word >> (8 * j)) & 0xffu));
            }
        }
    }
    return D41F_OK;
}

#ifndef DS41F_WITH_CUDA_OPS
/* Host/mock builds have no CUDA launcher: the dispatching symbol is the host
 * reference. CUDA-ops builds get a strong definition from
 * csrc/cuda/w5_sf_expand_cuda.cu, so this weak fallback is not compiled there -
 * one definition, chosen at build time, never at run time. */
extern "C" int32_t d41f_expand_sf_ue8m0(const d41f_tensor *src, d41f_tensor *dst,
                                        void *stream) {
    return d41f_expand_sf_ue8m0_ref(src, dst, stream);
}
#endif

// ===========================================================================
// FlashMLA's fused norm + rope + attention +
// rope + cast entries.
//
// Upstream: vendor/FlashMLA/csrc/api/fused_norm_rope_attn_rope_cast_fwd.cpp:32
// (prefill) and :190 (decode). The kernel contract is the SM100 core-attn
// kernel under cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/.
// Contract: csrc/d41f_abi_lib.h.
//
// The two entries differ only in where the KV rows come from (a dense bf16
// window for prefill, a paged fp8 e4m3 + ue8m0 cache for decode), so the gate
// and the oracle share one implementation.
//
// What the oracle reproduces (all of it from the kernel source):
//   * the q-norm fold: the kernel never normalises q, it folds
//     rsqrt(||q||^2/d_qk + eps) into the score multiplier (kernel.cuh:909-917),
//     with the sum of squares taken over the *raw* bf16 q (kernel.cuh:600-620);
//   * the q RoPE, interleaved pairs over the last rope_dim dims, cos in the
//     first half of the cache row and sin in the second (kernel.cuh:27-33,
//     :561-562), rounded to bf16 like the TMEM store;
//   * the log2-domain softmax with the sink added to the denominator only
//     (kernel.cuh:672-676): output = sum(p*v)/(li + 2^(sink*log2e - mi));
//   * the *conjugate* RoPE on the last rope_dim output dims (kernel.cuh:731-753),
//     in f32 as the epilogue does;
//   * the per-32 fp8 cast and its scale factor, including the kernel's own
//     power-of-two rounding bit trick and the absmax clamp (kernel.cuh:764-793),
//     and the output/sf index layout the kernel stores with.
// What it deliberately does not reproduce: the MMA and
// split-block summation order (the oracle accumulates in double), the tensor
// core's fp8 saturation corner (unreachable once the scale factor is right),
// and the `max_logits` output, which the vendor allocates and never writes.
// ===========================================================================

namespace {

constexpr int64_t kMlaHeadDim = D41F_MLA_HEAD_DIM;
constexpr int64_t kMlaRopeDim = D41F_MLA_ROPE_DIM;
constexpr int64_t kMlaSfGran = D41F_MLA_SF_GRAN;
constexpr int64_t kMlaSfPerWord = 4;
constexpr int64_t kMlaKvBytesPerToken = 528;  // kv_cache_format.h:24, V41: 512 + 16
constexpr int64_t kMlaKvScales = 16;          // one ue8m0 byte per 32 dims
// The FP4 extra cache: 512 e2m1 values packed two per byte plus 32 e4m3
// scales, one per 16 values (kv_cache_format.h:5-24; cache_common.py's
// V41_FP4_FORMAT). The scale is e4m3, not ue8m0: the kernel dequantises with
// `e4m3x2_to_bf16x2` (dequant_utils.cuh:90-96) and the writer's reference takes
// `amax/6` narrowed to e4m3 (cache_common.py: ref_cast_from_bf16).
constexpr int64_t kMlaFp4BytesPerToken = 288;
constexpr int64_t kMlaFp4ValueBytes = 256;
constexpr int64_t kMlaFp4SfGran = 16;  // one e4m3 scale per 16 dims
constexpr float kMlaE2m1Max = 6.0f;
constexpr float kMlaLog2E = 1.44269504f;      // common.h:19
constexpr double kMlaLn2 = 0.69314718055994530942;
constexpr float kMlaMaxInitVal = -1e30f;      // kernel.cuh:17
constexpr float kMlaQuantClampMin = 1e-4f;    // kernel.cuh:18
constexpr float kMlaE4m3Max = 448.0f;
// WV_GROUP_SIZE, a compile-time constant of every kernel instantiation (config.h:107).
constexpr int64_t kMlaWvGroupSize = 8;

// ue8m0 byte -> power of two. 0xFF is the NaN encoding; the kernel never stores it.
float mla_ue8m0_to_f32(uint8_t byte) {
    return std::ldexp(1.0f, static_cast<int>(byte) - 127);
}

// f32 -> OCP e4m3, round to nearest even, saturating at +-448 (the epilogue
// converts with __NV_SATFINITE). Every e4m3 magnitude is a multiple of 2^-9, so
// the nearest code is found by an exact binary search over the 127 finite codes
// of the exact decoder above; ties go to the even code, as RNE requires.
uint8_t mla_f32_to_e4m3(float value) {
    // The sign comes from the bit pattern, not from a comparison: the kernel casts
    // with `__nv_cvt_float2_to_fp8x2(..., __NV_SATFINITE, __NV_E4M3)`
    // (kernel.cuh:782-786), and that conversion copies the input's sign bit, so a
    // value that rounds to zero comes out as -0.0 (0x80) when it was negative or
    // negative-zero. Comparing `value < 0.0f` misses -0.0 and turned every such
    // element into +0.0, which is what a device run measured:
    // 2112 bytes of 0x80 vs 0x00 with delta == 0.
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint8_t sign = static_cast<uint8_t>((bits >> 24) & 0x80u);
    if (value != value) {
        return static_cast<uint8_t>(sign | 0x7F);  // e4m3 NaN, the only NaN pattern
    }
    const float magnitude = std::fabs(value);
    if (magnitude >= kMlaE4m3Max) {
        return static_cast<uint8_t>(sign | 0x7E);
    }
    int low = 0;
    int high = 126;
    while (low < high) {
        const int mid = (low + high + 1) / 2;
        if (e4m3_to_f32(static_cast<uint8_t>(mid)) <= magnitude) {
            low = mid;
        } else {
            high = mid - 1;
        }
    }
    const float lower = e4m3_to_f32(static_cast<uint8_t>(low));
    const float upper = (low < 126) ? e4m3_to_f32(static_cast<uint8_t>(low + 1)) : kMlaE4m3Max;
    int chosen = low;
    const float below = magnitude - lower;
    const float above = upper - magnitude;
    if (above < below || (above == below && ((low + 1) % 2 == 0))) {
        chosen = low + 1;
    }
    return static_cast<uint8_t>(sign | static_cast<uint8_t>(chosen));
}

// One descriptor gate: presence, well-formedness, rank, dtype.
int32_t mla_require(const d41f_tensor *tensor, const char *role, int64_t ndim, int32_t dtype) {
    if (tensor == nullptr) {
        set_error("%s: descriptor is null", role);
        return D41F_ERR_INVALID;
    }
    const int32_t status = d41f_check_tensor(tensor);
    if (status != D41F_OK) {
        set_error("%s: %s", role, d41f_last_error());
        return status;
    }
    if (tensor->ndim != ndim) {
        set_error("%s: expected %lld-D, got ndim %lld", role, static_cast<long long>(ndim),
                  static_cast<long long>(tensor->ndim));
        return D41F_ERR_SHAPE;
    }
    if (tensor->dtype != dtype) {
        set_error("%s: dtype %d is not %d", role, static_cast<int>(tensor->dtype),
                  static_cast<int>(dtype));
        return D41F_ERR_UNSUPPORTED;
    }
    return D41F_OK;
}

int32_t mla_require_extent(const d41f_tensor *tensor, const char *role, int64_t dim,
                           int64_t expected) {
    if (tensor->shape[dim] != expected) {
        set_error("%s: extent[%lld] is %lld, expected %lld", role, static_cast<long long>(dim),
                  static_cast<long long>(tensor->shape[dim]), static_cast<long long>(expected));
        return D41F_ERR_SHAPE;
    }
    return D41F_OK;
}

int32_t mla_require_stride(const d41f_tensor *tensor, const char *role, int64_t dim,
                           int64_t expected) {
    if (tensor->stride[dim] != expected) {
        set_error("%s: stride[%lld] is %lld, expected %lld", role, static_cast<long long>(dim),
                  static_cast<long long>(tensor->stride[dim]), static_cast<long long>(expected));
        return D41F_ERR_SHAPE;
    }
    return D41F_OK;
}

// kernel.cuh:1596 asserts `params.stride_indices_s_q * sizeof(int) % 32 == 0`:
// the indices row stride feeds a 32-byte TMA/vector access inside the kernel, so
// a row of `topk` ints (e.g. 3 => 12 B) is not sufficient on its own.
int32_t mla_require_indices_row_alignment(const d41f_tensor *indices) {
    const int64_t bytes = indices->stride[0] * 4;
    if (bytes % 32 != 0) {
        set_error("indices: stride[0] must be 32B aligned (kernel.cuh:1596 asserts "
                  "`params.stride_indices_s_q*sizeof(int) %% 32 == 0`), got %lld elements "
                  "(%lld bytes); pad the row stride to a multiple of 8 ints",
                  static_cast<long long>(indices->stride[0]), static_cast<long long>(bytes));
        return D41F_ERR_SHAPE;
    }
    return D41F_OK;
}

// A caller buffer that the vendor hands to cuTensorMapEncodeTiled must be 16B
// aligned: kv_cache_utils.cuh:48 asserts it for the decode cache, and the
// prefill tensor map has the same driver requirement.
int32_t mla_require_pointer_alignment(const d41f_tensor *tensor, const char *role) {
    const uintptr_t address = reinterpret_cast<uintptr_t>(tensor->data);
    if (address % 16 != 0) {
        set_error("%s: base address %p must be 16B aligned (kv_cache_utils.cuh:48 asserts "
                  "`(int64_t)kv %% 16 == 0`; the prefill tensor map has the same requirement)",
                  role, tensor->data);
        return D41F_ERR_SHAPE;
    }
    return D41F_OK;
}

// The scalar half of the gate: every "only X is supported" TORCH_CHECK of the
// two vendor entries, expressed once. Any other value is a rejection, so a
// caller cannot silently run a different contract through the same entry.
template <typename Args>
int32_t mla_validate_scalars(const Args *args) {
    if (args->d_v != static_cast<int32_t>(kMlaHeadDim)) {
        set_error("d_v: only head_size_v == %lld is supported, got %d",
                  static_cast<long long>(kMlaHeadDim), static_cast<int>(args->d_v));
        return D41F_ERR_UNSUPPORTED;
    }
    if (args->rope_dim != static_cast<int32_t>(kMlaRopeDim)) {
        set_error("rope_dim: only rope_dim == %lld is supported, got %d",
                  static_cast<long long>(kMlaRopeDim), static_cast<int>(args->rope_dim));
        return D41F_ERR_UNSUPPORTED;
    }
    if (args->is_rope_neox_style != 0) {
        set_error("is_rope_neox_style: only is_rope_neox_style == 0 is supported, got %d",
                  static_cast<int>(args->is_rope_neox_style));
        return D41F_ERR_UNSUPPORTED;
    }
    if (args->use_tma_aligned_col_major_sf != 1) {
        set_error("use_tma_aligned_col_major_sf: must be 1, got %d",
                  static_cast<int>(args->use_tma_aligned_col_major_sf));
        return D41F_ERR_UNSUPPORTED;
    }
    if (args->round_sf != 1) {
        set_error("round_sf: must be 1, got %d", static_cast<int>(args->round_sf));
        return D41F_ERR_UNSUPPORTED;
    }
    if (args->use_packed_ue8m0 != 1) {
        set_error("use_packed_ue8m0: must be 1, got %d", static_cast<int>(args->use_packed_ue8m0));
        return D41F_ERR_UNSUPPORTED;
    }
    if (args->num_per_channels != static_cast<int32_t>(kMlaSfGran)) {
        set_error("num_per_channels: must be %lld, got %d", static_cast<long long>(kMlaSfGran),
                  static_cast<int>(args->num_per_channels));
        return D41F_ERR_UNSUPPORTED;
    }
    if (args->enable_q_norm != 0 && args->enable_q_norm != 1) {
        set_error("enable_q_norm: must be 0 or 1, got %d", static_cast<int>(args->enable_q_norm));
        return D41F_ERR_UNSUPPORTED;
    }
    if (!(args->rms_norm_eps >= 0.0f)) {
        set_error("rms_norm_eps: must be non-negative and not NaN, got %g",
                  static_cast<double>(args->rms_norm_eps));
        return D41F_ERR_INVALID;
    }
    if (!(args->sm_scale > 0.0f)) {
        set_error("sm_scale: must be positive, got %g", static_cast<double>(args->sm_scale));
        return D41F_ERR_INVALID;
    }
    return D41F_OK;
}

// The q/kv/indices/position/cache half of the gate, shared by both entries.
// `q`, `indices` and the KV descriptor differ in rank between the two modes, so
// they are checked by the callers. This one checks what they have in common and
// fills the geometry.
int32_t mla_validate_common_inputs(const d41f_tensor *q, const d41f_tensor *token_positions,
                                   const d41f_tensor *cos_sin_cache, const d41f_tensor *attn_sink,
                                   const d41f_tensor *topk_length, int32_t n_wv_group,
                                   d41f_mla_geometry *geometry) {
    int32_t status = mla_require(token_positions, "token_positions", 1, D41F_DTYPE_I32);
    if (status != D41F_OK) {
        return status;
    }
    status = mla_require_stride(token_positions, "token_positions", 0, 1);
    if (status != D41F_OK) {
        return status;
    }
    status = mla_require(cos_sin_cache, "cos_sin_cache", 2, D41F_DTYPE_F32);
    if (status != D41F_OK) {
        return status;
    }
    status = mla_require_extent(cos_sin_cache, "cos_sin_cache", 1, kMlaRopeDim);
    if (status != D41F_OK) {
        return status;
    }
    status = mla_require_stride(cos_sin_cache, "cos_sin_cache", 1, 1);
    if (status != D41F_OK) {
        return status;
    }
    status = mla_require_stride(cos_sin_cache, "cos_sin_cache", 0, kMlaRopeDim);
    if (status != D41F_OK) {
        return status;
    }
    if (attn_sink != nullptr) {
        status = mla_require(attn_sink, "attn_sink", 1, D41F_DTYPE_F32);
        if (status != D41F_OK) {
            return status;
        }
        status = mla_require_stride(attn_sink, "attn_sink", 0, 1);
        if (status != D41F_OK) {
            return status;
        }
    }
    if (topk_length != nullptr) {
        status = mla_require(topk_length, "topk_length", 1, D41F_DTYPE_I32);
        if (status != D41F_OK) {
            return status;
        }
        status = mla_require_stride(topk_length, "topk_length", 0, 1);
        if (status != D41F_OK) {
            return status;
        }
    }

    const int64_t h_q = q->shape[1];
    if (h_q != 64 && h_q != 128) {
        set_error("q: only h_q == 64 or 128 is supported, got %lld", static_cast<long long>(h_q));
        return D41F_ERR_UNSUPPORTED;
    }
    if (n_wv_group <= 0) {
        set_error("n_wv_group: must be positive, got %d", static_cast<int>(n_wv_group));
        return D41F_ERR_INVALID;
    }
    if (h_q % n_wv_group != 0) {
        set_error("n_wv_group: h_q %% n_wv_group must be 0, got h_q = %lld, n_wv_group = %d",
                  static_cast<long long>(h_q), static_cast<int>(n_wv_group));
        return D41F_ERR_SHAPE;
    }
    if (attn_sink != nullptr) {
        status = mla_require_extent(attn_sink, "attn_sink", 0, h_q);
        if (status != D41F_OK) {
            return status;
        }
    }
    if (topk_length != nullptr) {
        status = mla_require_extent(topk_length, "topk_length", 0, q->shape[0]);
        if (status != D41F_OK) {
            return status;
        }
    }
    if (token_positions->shape[0] != q->shape[0]) {
        set_error("token_positions: extent[0] is %lld, expected s_q = %lld",
                  static_cast<long long>(token_positions->shape[0]),
                  static_cast<long long>(q->shape[0]));
        return D41F_ERR_SHAPE;
    }

    geometry->s_q = q->shape[0];
    geometry->h_q = h_q;
    geometry->n_wv_group = n_wv_group;
    geometry->wv_group_size = h_q / n_wv_group;
    // kernel.cuh:1600 asserts params.wv_group_size == WV_GROUP_SIZE, and
    // config.h:107 fixes WV_GROUP_SIZE = 8 for every instantiation. The vendor
    // api only checks h_q %% n_wv_group == 0, so an n_wv_group that divides h_q
    // but does not give 8 (e.g. 4 with h_q = 64) would abort inside the kernel.
    if (geometry->wv_group_size != kMlaWvGroupSize) {
        set_error("n_wv_group: the kernel fixes wv_group_size to %lld (kernel.cuh:1600 asserts "
                  "params.wv_group_size == WV_GROUP_SIZE, config.h:107), got h_q = %lld, "
                  "n_wv_group = %d => wv_group_size = %lld",
                  static_cast<long long>(kMlaWvGroupSize), static_cast<long long>(h_q),
                  static_cast<int>(n_wv_group),
                  static_cast<long long>(geometry->wv_group_size));
        return D41F_ERR_UNSUPPORTED;
    }
    geometry->aligned_tokens = ceil_div(geometry->s_q, 4) * 4;
    return D41F_OK;
}

// The Q and rotary input checks shared by both entries.
int32_t mla_validate_q_inputs(const d41f_tensor *q, const d41f_tensor *token_positions,
                             const d41f_tensor *cos_sin_cache, const d41f_tensor *attn_sink,
                             const d41f_tensor *topk_length, int32_t n_wv_group,
                             d41f_mla_geometry *geometry) {
    int32_t status = mla_require(q, "q", 3, D41F_DTYPE_BF16);
    if (status != D41F_OK) {
        return status;
    }
    status = mla_require_extent(q, "q", 2, kMlaHeadDim);
    if (status != D41F_OK) {
        return status;
    }
    status = mla_require_stride(q, "q", 2, 1);
    if (status != D41F_OK) {
        return status;
    }
    // q is in the permuted layout, so only stride[0] may be padded: the kernel
    // reads one token's h_q*d_qk values with a single stride (vendor :107).
    status = mla_require_stride(q, "q", 1, kMlaHeadDim);
    if (status != D41F_OK) {
        return status;
    }
    // kernel.cuh:596-600 fetches q with 256-bit loads (KU_LDG_256 is
    // ld.global.v4.u64, i.e. 32 B), so every token base has to be 32B aligned.
    // The vendor api does not assert this one; it is inferred from the load width,
    // and V4.1 always satisfies it because every GEMM output row is 32B aligned
    // (linear.py:97-99).
    if ((q->stride[0] * 2) % 32 != 0) {
        set_error("q: token stride must keep the 32B alignment of the 256-bit q loads "
                  "(kernel.cuh:596-600, KU_LDG_256 = ld.global.v4.u64), got stride[0] = %lld "
                  "elements (%lld bytes)",
                  static_cast<long long>(q->stride[0]),
                  static_cast<long long>(q->stride[0] * 2));
        return D41F_ERR_SHAPE;
    }
    return mla_validate_common_inputs(q, token_positions, cos_sin_cache, attn_sink, topk_length,
                                      n_wv_group, geometry);
}

int32_t mla_validate_outputs(const d41f_tensor *out_fp8, const d41f_tensor *out_sf,
                             const d41f_tensor *lse, const d41f_mla_geometry *geometry) {
    const int64_t group_dim = geometry->wv_group_size * kMlaHeadDim;
    const int64_t sf_words = group_dim / (kMlaSfGran * kMlaSfPerWord);
    int32_t status = mla_require(out_fp8, "out_fp8", 3, D41F_DTYPE_FP8_E4M3);
    if (status != D41F_OK) {
        return status;
    }
    status = mla_require_extent(out_fp8, "out_fp8", 0, geometry->s_q);
    if (status != D41F_OK) {
        return status;
    }
    status = mla_require_extent(out_fp8, "out_fp8", 1, geometry->n_wv_group);
    if (status != D41F_OK) {
        return status;
    }
    status = mla_require_extent(out_fp8, "out_fp8", 2, group_dim);
    if (status != D41F_OK) {
        return status;
    }
    status = mla_require_stride(out_fp8, "out_fp8", 2, 1);
    if (status != D41F_OK) {
        return status;
    }
    status = mla_require_stride(out_fp8, "out_fp8", 1, group_dim);
    if (status != D41F_OK) {
        return status;
    }
    status = mla_require_stride(out_fp8, "out_fp8", 0, geometry->n_wv_group * group_dim);
    if (status != D41F_OK) {
        return status;
    }
    status = mla_require(out_sf, "out_sf", 3, D41F_DTYPE_I32);
    if (status != D41F_OK) {
        return status;
    }
    status = mla_require_extent(out_sf, "out_sf", 0, geometry->s_q);
    if (status != D41F_OK) {
        return status;
    }
    status = mla_require_extent(out_sf, "out_sf", 1, geometry->n_wv_group);
    if (status != D41F_OK) {
        return status;
    }
    status = mla_require_extent(out_sf, "out_sf", 2, sf_words);
    if (status != D41F_OK) {
        return status;
    }
    status = mla_require_stride(out_sf, "out_sf", 0, 1);
    if (status != D41F_OK) {
        return status;
    }
    status = mla_require_stride(out_sf, "out_sf", 2, geometry->aligned_tokens);
    if (status != D41F_OK) {
        return status;
    }
    status = mla_require_stride(out_sf, "out_sf", 1, sf_words * geometry->aligned_tokens);
    if (status != D41F_OK) {
        return status;
    }
    if (lse != nullptr) {
        status = mla_require(lse, "lse", 2, D41F_DTYPE_F32);
        if (status != D41F_OK) {
            return status;
        }
        status = mla_require_extent(lse, "lse", 0, geometry->s_q);
        if (status != D41F_OK) {
            return status;
        }
        status = mla_require_extent(lse, "lse", 1, geometry->h_q);
        if (status != D41F_OK) {
            return status;
        }
        status = mla_require_stride(lse, "lse", 1, 1);
        if (status != D41F_OK) {
            return status;
        }
        status = mla_require_stride(lse, "lse", 0, geometry->h_q);
        if (status != D41F_OK) {
            return status;
        }
    }
    return D41F_OK;
}

}  // namespace

extern "C" int32_t d41f_int_mla_prefill_validate_inputs(
    const d41f_mla_prefill_fused_args *args, d41f_mla_geometry *geometry) {
    if (args == nullptr) {
        set_error("mla prefill: args is null");
        return D41F_ERR_INVALID;
    }
    d41f_mla_geometry local{};
    d41f_mla_geometry *out = (geometry != nullptr) ? geometry : &local;

    int32_t status = mla_validate_scalars(args);
    if (status != D41F_OK) {
        return status;
    }
    status = mla_require(args->kv, "kv", 3, D41F_DTYPE_BF16);
    if (status != D41F_OK) {
        return status;
    }
    status = mla_require_extent(args->kv, "kv", 1, 1);  // only MQA (h_kv == 1)
    if (status != D41F_OK) {
        return status;
    }
    status = mla_require_extent(args->kv, "kv", 2, kMlaHeadDim);
    if (status != D41F_OK) {
        return status;
    }
    status = mla_require_stride(args->kv, "kv", 2, 1);
    if (status != D41F_OK) {
        return status;
    }
    // The prefill tensor map takes kv.stride(0) as the global stride in bytes
    // (kernel.cuh:1657-1661), which cuTensorMapEncodeTiled requires to be a
    // multiple of 16.
    if ((args->kv->stride[0] * 2) % 16 != 0) {
        set_error("kv: stride[0] must be a multiple of 8 bf16 elements (16 B) because it "
                  "becomes the tensor map global stride (kernel.cuh:1657-1661), got %lld "
                  "elements (%lld bytes)",
                  static_cast<long long>(args->kv->stride[0]),
                  static_cast<long long>(args->kv->stride[0] * 2));
        return D41F_ERR_SHAPE;
    }
    status = mla_require_pointer_alignment(args->kv, "kv");
    if (status != D41F_OK) {
        return status;
    }
    status = mla_require(args->indices, "indices", 3, D41F_DTYPE_I32);
    if (status != D41F_OK) {
        return status;
    }
    status = mla_require_extent(args->indices, "indices", 1, 1);
    if (status != D41F_OK) {
        return status;
    }
    status = mla_require_stride(args->indices, "indices", 2, 1);
    if (status != D41F_OK) {
        return status;
    }
    status = mla_require_indices_row_alignment(args->indices);
    if (status != D41F_OK) {
        return status;
    }
    if (args->indices->shape[0] != args->q->shape[0]) {
        set_error("indices: extent[0] is %lld, expected s_q = %lld",
                  static_cast<long long>(args->indices->shape[0]),
                  static_cast<long long>(args->q->shape[0]));
        return D41F_ERR_SHAPE;
    }
    if (args->kv->shape[0] <= 0) {
        set_error("kv: s_kv must be positive, got %lld", static_cast<long long>(args->kv->shape[0]));
        return D41F_ERR_SHAPE;
    }

    status = mla_validate_q_inputs(args->q, args->token_positions, args->cos_sin_cache,
                                   args->attn_sink, args->topk_length, args->n_wv_group, out);
    if (status != D41F_OK) {
        return status;
    }
    out->topk = args->indices->shape[2];
    out->kv_slots = args->kv->shape[0];
    return D41F_OK;
}

extern "C" int32_t d41f_int_mla_prefill_validate(const d41f_mla_prefill_fused_args *args,
                                                 d41f_mla_geometry *geometry) {
    d41f_mla_geometry local{};
    d41f_mla_geometry *out = geometry ? geometry : &local;
    const int32_t status = d41f_int_mla_prefill_validate_inputs(args, out);
    if (status != D41F_OK) return status;
    return mla_validate_outputs(args->out_fp8, args->out_sf, args->lse, out);
}

extern "C" int32_t d41f_int_mla_decode_validate_inputs(
    const d41f_mla_decode_fused_args *args, d41f_mla_geometry *geometry) {
    if (args == nullptr) {
        set_error("mla decode: args is null");
        return D41F_ERR_INVALID;
    }
    d41f_mla_geometry local{};
    d41f_mla_geometry *out = (geometry != nullptr) ? geometry : &local;

    int32_t status = mla_validate_scalars(args);
    if (status != D41F_OK) {
        return status;
    }
    // The FP4 extra cache is the layer >= 2 path: the vendor
    // reads it as a second segment of the same softmax, so a non-null extra_kv
    // is accepted exactly when its descriptors are the ones the kernel can
    // address. See d41f_abi_lib.h for the byte-row layouts.
    if (args->extra_kv != nullptr || args->extra_indices != nullptr ||
        args->extra_topk_length != nullptr) {
        if (args->extra_kv == nullptr || args->extra_indices == nullptr) {
            set_error("extra_kv: extra_kv and extra_indices are a pair (the vendor asserts "
                      "`extra_indices must be provided when extra_kv is provided`; "
                      "fused_norm_rope_attn_rope_cast_fwd.cpp:258-262)");
            return D41F_ERR_INVALID;
        }
        status = mla_require(args->extra_kv, "extra_kv", 4, D41F_DTYPE_U8);
        if (status != D41F_OK) {
            return status;
        }
        if (args->extra_kv->shape[2] != 1) {
            set_error("extra_kv: extent[2] is %lld, expected 1 (h_kv == 1)",
                      static_cast<long long>(args->extra_kv->shape[2]));
            return D41F_ERR_SHAPE;
        }
        const int64_t extra_bytes = args->extra_kv->shape[3];
        if (extra_bytes != kMlaKvBytesPerToken && extra_bytes != kMlaFp4BytesPerToken) {
            set_error("extra_kv: bytes_per_token is %lld, expected %lld (V4.1 fp4) or %lld "
                      "(V4.1 fp8); the vendor detects the format from this extent",
                      static_cast<long long>(extra_bytes),
                      static_cast<long long>(kMlaFp4BytesPerToken),
                      static_cast<long long>(kMlaKvBytesPerToken));
            return D41F_ERR_UNSUPPORTED;
        }
        // The vendor asserts `extra_kv->stride(1) == kv_cache_bytes_per_token`:
        // the whole page must be contiguous (fused_..._fwd.cpp:319-321).
        status = mla_require_stride(args->extra_kv, "extra_kv", 3, 1);
        if (status != D41F_OK) return status;
        status = mla_require_stride(args->extra_kv, "extra_kv", 2, extra_bytes);
        if (status != D41F_OK) return status;
        status = mla_require_stride(args->extra_kv, "extra_kv", 1, extra_bytes);
        if (status != D41F_OK) return status;
        if (args->extra_kv->stride[0] % extra_bytes != 0) {
            set_error("extra_kv: stride[0] must be a whole number of %lld-byte rows, got %lld",
                      static_cast<long long>(extra_bytes),
                      static_cast<long long>(args->extra_kv->stride[0]));
            return D41F_ERR_SHAPE;
        }
        status = mla_require_pointer_alignment(args->extra_kv, "extra_kv");
        if (status != D41F_OK) return status;
        if (args->extra_kv->shape[0] <= 0 || args->extra_kv->shape[1] <= 0) {
            set_error("extra_kv: num_blocks and page_block_size must be positive, got [%lld, %lld]",
                      static_cast<long long>(args->extra_kv->shape[0]),
                      static_cast<long long>(args->extra_kv->shape[1]));
            return D41F_ERR_SHAPE;
        }
        status = mla_require(args->extra_indices, "extra_indices", 2, D41F_DTYPE_I32);
        if (status != D41F_OK) return status;
        status = mla_require_stride(args->extra_indices, "extra_indices", 1, 1);
        if (status != D41F_OK) return status;
        status = mla_require_indices_row_alignment(args->extra_indices);
        if (status != D41F_OK) return status;
        if (args->extra_indices->shape[0] != args->q->shape[0]) {
            set_error("extra_indices: extent[0] is %lld, expected s_q = %lld",
                      static_cast<long long>(args->extra_indices->shape[0]),
                      static_cast<long long>(args->q->shape[0]));
            return D41F_ERR_SHAPE;
        }
        if (args->extra_indices->shape[1] < 0) {
            set_error("extra_indices: extra_topk must be >= 0, got %lld",
                      static_cast<long long>(args->extra_indices->shape[1]));
            return D41F_ERR_SHAPE;
        }
        if (args->extra_topk_length != nullptr) {
            status = mla_require(args->extra_topk_length, "extra_topk_length", 1, D41F_DTYPE_I32);
            if (status != D41F_OK) return status;
            status = mla_require_stride(args->extra_topk_length, "extra_topk_length", 0, 1);
            if (status != D41F_OK) return status;
            if (args->extra_topk_length->shape[0] != args->q->shape[0]) {
                set_error("extra_topk_length: extent[0] is %lld, expected s_q = %lld",
                          static_cast<long long>(args->extra_topk_length->shape[0]),
                          static_cast<long long>(args->q->shape[0]));
                return D41F_ERR_SHAPE;
            }
        }
    }
    status = mla_require(args->kv, "kv", 4, D41F_DTYPE_FP8_E4M3);
    if (status != D41F_OK) {
        return status;
    }
    status = mla_require_extent(args->kv, "kv", 2, 1);
    if (status != D41F_OK) {
        return status;
    }
    status = mla_require_extent(args->kv, "kv", 3, kMlaKvBytesPerToken);
    if (status != D41F_OK) {
        return status;
    }
    status = mla_require_stride(args->kv, "kv", 3, 1);
    if (status != D41F_OK) {
        return status;
    }
    status = mla_require_stride(args->kv, "kv", 2, kMlaKvBytesPerToken);
    if (status != D41F_OK) {
        return status;
    }
    // The whole page block must be contiguous (vendor :314).
    status = mla_require_stride(args->kv, "kv", 1, kMlaKvBytesPerToken);
    if (status != D41F_OK) {
        return status;
    }
    // kv_cache_utils.cuh:49 asserts `block_stride_bytes %% TOKEN_STRIDE == 0`, i.e.
    // the num_blocks stride must be a whole number of 528-byte tokens.
    if (args->kv->stride[0] % kMlaKvBytesPerToken != 0) {
        set_error("kv: stride[0] must be a multiple of %lld bytes (kv_cache_utils.cuh:49 asserts "
                  "`block_stride_bytes %% TOKEN_STRIDE == 0`), got %lld bytes",
                  static_cast<long long>(kMlaKvBytesPerToken),
                  static_cast<long long>(args->kv->stride[0]));
        return D41F_ERR_SHAPE;
    }
    status = mla_require_pointer_alignment(args->kv, "kv");
    if (status != D41F_OK) {
        return status;
    }
    status = mla_require(args->indices, "indices", 2, D41F_DTYPE_I32);
    if (status != D41F_OK) {
        return status;
    }
    status = mla_require_stride(args->indices, "indices", 1, 1);
    if (status != D41F_OK) {
        return status;
    }
    status = mla_require_indices_row_alignment(args->indices);
    if (status != D41F_OK) {
        return status;
    }
    if (args->indices->shape[0] != args->q->shape[0]) {
        set_error("indices: extent[0] is %lld, expected s_q = %lld",
                  static_cast<long long>(args->indices->shape[0]),
                  static_cast<long long>(args->q->shape[0]));
        return D41F_ERR_SHAPE;
    }
    if (args->indices->shape[1] <= 0) {
        set_error("indices: topk must be positive, got %lld",
                  static_cast<long long>(args->indices->shape[1]));
        return D41F_ERR_SHAPE;
    }
    // With an FP4 extra cache the vendor's gather4 groups the orig/extra
    // boundary at 8 rows, so the *main* index width must be a multiple of 8
    // (kernel.cuh:1612). The extra width has no such rule.
    if (args->extra_kv != nullptr && args->extra_kv->shape[3] == kMlaFp4BytesPerToken &&
        args->indices->shape[1] % 8 != 0) {
        set_error("indices: topk is %lld, expected a multiple of 8 when extra_kv is the FP4 "
                  "cache (kernel.cuh:1612 groups the orig/extra boundary at 8 rows)",
                  static_cast<long long>(args->indices->shape[1]));
        return D41F_ERR_SHAPE;
    }
    if (args->kv->shape[0] <= 0 || args->kv->shape[1] <= 0) {
        set_error("kv: num_blocks and page_block_size must be positive, got [%lld, %lld]",
                  static_cast<long long>(args->kv->shape[0]),
                  static_cast<long long>(args->kv->shape[1]));
        return D41F_ERR_SHAPE;
    }

    status = mla_validate_q_inputs(args->q, args->token_positions, args->cos_sin_cache,
                                   args->attn_sink, args->topk_length, args->n_wv_group, out);
    if (status != D41F_OK) {
        return status;
    }
    out->topk = args->indices->shape[1];
    out->kv_slots = args->kv->shape[0] * args->kv->shape[1];
    return D41F_OK;
}

extern "C" int32_t d41f_int_mla_validate_outputs(
    const d41f_tensor *fp8, const d41f_tensor *sf, const d41f_tensor *lse,
    const d41f_mla_geometry *geometry) {
    return mla_validate_outputs(fp8, sf, lse, geometry);
}

extern "C" int32_t d41f_int_mla_decode_validate(const d41f_mla_decode_fused_args *args,
                                                d41f_mla_geometry *geometry) {
    d41f_mla_geometry local{};
    auto *out = geometry != nullptr ? geometry : &local;
    const int32_t status = d41f_int_mla_decode_validate_inputs(args, out);
    if (status != D41F_OK) return status;
    return mla_validate_outputs(args->out_fp8, args->out_sf, args->lse, out);
}

namespace {

// One KV row as the kernel sees it: the dense bf16 window for prefill, the
// dequantised (e4m3 * 2^scale, rounded to bf16 as the kernel's dequant does)
// paged cache for decode, or the FP4 extra cache: packed e2m1 times an
// e4m3 scale per 16 dims. Both dequantisations are exact in bf16 for the values
// the formats can hold, so the oracle adds no rounding of its own.
enum class MlaKvFormat { Fp8E4m3, Fp4E2m1 };

struct MlaKvReader {
    const d41f_tensor *kv = nullptr;
    bool paged = false;
    int64_t page_block_size = 0;
    MlaKvFormat format = MlaKvFormat::Fp8E4m3;

    // Reads token `slot` into `row` (kMlaHeadDim floats).
    void read(int64_t slot, float *row) const {
        if (!paged) {
            const auto *base = static_cast<const uint16_t *>(kv->data) + slot * kv->stride[0];
            for (int64_t d = 0; d < kMlaHeadDim; ++d) {
                row[d] = bf16_to_f32(base[d]);
            }
            return;
        }
        const int64_t block = slot / page_block_size;
        const int64_t offset = slot % page_block_size;
        const auto *bytes = static_cast<const uint8_t *>(kv->data) +
                            block * kv->stride[0] + offset * kv->stride[1];
        if (format == MlaKvFormat::Fp8E4m3) {
            for (int64_t d = 0; d < kMlaHeadDim; ++d) {
                const float scale = mla_ue8m0_to_f32(bytes[kMlaHeadDim + d / kMlaSfGran]);
                const float value = e4m3_to_f32(bytes[d]) * scale;
                row[d] = bf16_to_f32(f32_to_bf16(value));
            }
            return;
        }
        // FP4: 256 packed value bytes, then 32 e4m3 scale bytes (one per 16).
        // The earlier element is the low nibble (cuda_fp4.h:63-71).
        for (int64_t d = 0; d < kMlaHeadDim; ++d) {
            const uint8_t packed = bytes[d / 2];
            const uint8_t nibble = static_cast<uint8_t>(((d % 2) == 0) ? (packed & 0x0F)
                                                                     : ((packed >> 4) & 0x0F));
            const float scale = e4m3_to_f32(bytes[kMlaFp4ValueBytes + d / kMlaFp4SfGran]);
            const float value = e2m1_to_f32(nibble) * scale;
            row[d] = bf16_to_f32(f32_to_bf16(value));
        }
    }
};

// The q-side per-(token, head) quantities: the raw sum of squares (the kernel's
// norm denominator) and the roped q, rounded to bf16 (kernel.cuh:610-613).
struct MlaQuery {
    double sqr_sum = 0.0;
    float q[kMlaHeadDim] = {};
};

// Flat offset of (h, d) inside one token of the permuted q layout, i.e. the
// inverse of permute_q_b_proj's `out_row_idx` (kernel.cu:38).
int64_t mla_permuted_offset(int64_t h_q, int64_t h, int64_t d) {
    return (d / 16) * h_q * 16 + h * 16 + (d % 16);
}

}  // namespace

// The shared oracle body. Reproduces the fused pipeline in the vendor's own
// order: fold the norm into the score multiplier, log2-domain softmax, sink in
// the denominator, conjugate rope on the epilogue, then the per-32 cast.
static int32_t mla_fused_ref_impl(const d41f_tensor *q, const d41f_tensor *token_positions,
                                  const d41f_tensor *cos_sin_cache, const d41f_tensor *attn_sink,
                                  const d41f_tensor *topk_length, const d41f_tensor *indices,
                                  const MlaKvReader &kv_reader, const d41f_tensor *extra_indices,
                                  const d41f_tensor *extra_topk_length,
                                  const MlaKvReader &extra_reader, int64_t extra_kv_slots,
                                  d41f_tensor *out_fp8, d41f_tensor *out_sf, d41f_tensor *lse,
                                  float sm_scale, float rms_norm_eps, int32_t enable_q_norm,
                                  const d41f_mla_geometry &geometry) {
    const int64_t s_q = geometry.s_q;
    const int64_t h_q = geometry.h_q;
    const int64_t topk = geometry.topk;
    const int64_t extra_topk = (extra_indices != nullptr)
                                   ? extra_indices->shape[extra_indices->ndim - 1]
                                   : 0;
    const int64_t total_topk = topk + extra_topk;
    const int64_t wv_group_size = geometry.wv_group_size;
    const int64_t n_wv_group = geometry.n_wv_group;
    const int64_t group_dim = wv_group_size * kMlaHeadDim;
    const int64_t dim_blocks = kMlaHeadDim / kMlaSfGran;  // 16

    const auto *positions = static_cast<const int32_t *>(token_positions->data);
    const auto *cos_sin = static_cast<const float *>(cos_sin_cache->data);
    const auto *sink = (attn_sink != nullptr) ? static_cast<const float *>(attn_sink->data) : nullptr;
    const auto *lengths = (topk_length != nullptr) ? static_cast<const int32_t *>(topk_length->data)
                                                   : nullptr;
    const auto *extra_lengths =
        (extra_topk_length != nullptr) ? static_cast<const int32_t *>(extra_topk_length->data)
                                       : nullptr;
    const auto *index_data = static_cast<const int32_t *>(indices->data);
    const auto *extra_index_data = (extra_indices != nullptr)
                                       ? static_cast<const int32_t *>(extra_indices->data)
                                       : nullptr;
    const auto *q_data = static_cast<const uint16_t *>(q->data);
    auto *out_bytes = static_cast<uint8_t *>(out_fp8->data);

    // Every scale-factor byte of the caller's buffer is written below, but the
    // words are packed four bytes at a time, so zero the words first.
    if (out_sf != nullptr) {
        auto *words = static_cast<uint32_t *>(out_sf->data);
        for (int64_t t = 0; t < s_q; ++t) {
            for (int64_t g = 0; g < n_wv_group; ++g) {
                for (int64_t w = 0; w < group_dim / (kMlaSfGran * kMlaSfPerWord); ++w) {
                    words[t * out_sf->stride[0] + g * out_sf->stride[1] + w * out_sf->stride[2]] = 0u;
                }
            }
        }
    }

    std::vector<float> keys(static_cast<size_t>(total_topk * kMlaHeadDim));
    std::vector<double> logits(static_cast<size_t>(total_topk));
    std::vector<double> dots(static_cast<size_t>(total_topk));
    std::vector<char> valid(static_cast<size_t>(total_topk));
    std::vector<float> query(kMlaHeadDim);
    std::vector<double> accumulator(kMlaHeadDim);
    std::vector<float> context(kMlaHeadDim);
    std::vector<float> cos_half(kMlaRopeDim / 2);
    std::vector<float> sin_half(kMlaRopeDim / 2);

    for (int64_t t = 0; t < s_q; ++t) {
        const int64_t position = positions[t];
        if (position < 0 || position >= cos_sin_cache->shape[0]) {
            set_error("token_positions: token %lld has position %lld outside the cos/sin cache "
                      "(%lld rows)",
                      static_cast<long long>(t), static_cast<long long>(position),
                      static_cast<long long>(cos_sin_cache->shape[0]));
            return D41F_ERR_SHAPE;
        }
        const float *row = cos_sin + position * cos_sin_cache->stride[0];
        for (int64_t j = 0; j < kMlaRopeDim / 2; ++j) {
            cos_half[static_cast<size_t>(j)] = row[j];
            sin_half[static_cast<size_t>(j)] = row[kMlaRopeDim / 2 + j];
        }

        const int64_t row_topk = (lengths != nullptr) ? static_cast<int64_t>(lengths[t]) : topk;
        if (row_topk < 0 || row_topk > topk) {
            set_error("topk_length: token %lld has %lld valid slots, topk is %lld",
                      static_cast<long long>(t), static_cast<long long>(row_topk),
                      static_cast<long long>(topk));
            return D41F_ERR_SHAPE;
        }
        // `j` walks the last dimension of the index tensor: prefill carries a
        // [s_q, 1, topk] descriptor (stride[2] == 1) and decode a [s_q, topk] one
        // (stride[1] == 1). Using stride[1] unconditionally gathered prefill's
        // padding column instead of its indices, which is what the first device run
        // with real numbers exposed.
        const int64_t topk_stride = indices->stride[indices->ndim - 1];
        for (int64_t j = 0; j < topk; ++j) {
            const int64_t slot = index_data[t * indices->stride[0] + j * topk_stride];
            valid[static_cast<size_t>(j)] =
                (j < row_topk && slot >= 0 && slot < geometry.kv_slots) ? 1 : 0;
            if (valid[static_cast<size_t>(j)] != 0) {
                kv_reader.read(slot, keys.data() + j * kMlaHeadDim);
            }
        }
        // The vendor concatenates the two caches: every `indices` slot first,
        // then every `extra_indices` slot, and the softmax runs over the whole
        // list (kernel.cuh:1605-1615). Mirroring the order is what makes the
        // oracle's `mi`/`li` reproducible rather than merely close.
        if (extra_topk > 0) {
            const int64_t row_extra = (extra_lengths != nullptr)
                                          ? static_cast<int64_t>(extra_lengths[t])
                                          : extra_topk;
            if (row_extra < 0 || row_extra > extra_topk) {
                set_error("extra_topk_length: token %lld has %lld valid slots, extra_topk is %lld",
                          static_cast<long long>(t), static_cast<long long>(row_extra),
                          static_cast<long long>(extra_topk));
                return D41F_ERR_SHAPE;
            }
            const int64_t extra_stride = extra_indices->stride[extra_indices->ndim - 1];
            for (int64_t e = 0; e < extra_topk; ++e) {
                const int64_t slot =
                    extra_index_data[t * extra_indices->stride[0] + e * extra_stride];
                const int64_t at = topk + e;
                valid[static_cast<size_t>(at)] =
                    (e < row_extra && slot >= 0 && slot < extra_kv_slots) ? 1 : 0;
                if (valid[static_cast<size_t>(at)] != 0) {
                    extra_reader.read(slot, keys.data() + at * kMlaHeadDim);
                }
            }
        }

        for (int64_t h = 0; h < h_q; ++h) {
            // Load the raw q of one head through the permuted layout, take the
            // sum of squares of the raw values (kernel.cuh:600-620), then rope.
            const uint16_t *token_base = q_data + t * q->stride[0];  // the permutation lives inside one token
            double sqr_sum = 0.0;
            for (int64_t d = 0; d < kMlaHeadDim; ++d) {
                const float value =
                    bf16_to_f32(token_base[mla_permuted_offset(h_q, h, d)]);
                query[static_cast<size_t>(d)] = value;
                sqr_sum += static_cast<double>(value) * static_cast<double>(value);
            }
            for (int64_t j = 0; j < kMlaRopeDim / 2; ++j) {
                const int64_t d0 = (kMlaHeadDim - kMlaRopeDim) + 2 * j;
                const float x0 = query[static_cast<size_t>(d0)];
                const float x1 = query[static_cast<size_t>(d0 + 1)];
                const float c = cos_half[static_cast<size_t>(j)];
                const float s = sin_half[static_cast<size_t>(j)];
                // apply_rope (kernel.cuh:27-33) on the interleaved pair.
                query[static_cast<size_t>(d0)] = bf16_to_f32(f32_to_bf16(x0 * c - x1 * s));
                query[static_cast<size_t>(d0 + 1)] = bf16_to_f32(f32_to_bf16(x0 * s + x1 * c));
            }

            double multiplier = static_cast<double>(sm_scale) * static_cast<double>(kMlaLog2E);
            if (enable_q_norm != 0) {
                const double mean = sqr_sum / static_cast<double>(kMlaHeadDim) +
                                    static_cast<double>(rms_norm_eps);
                multiplier /= std::sqrt(mean);
            }

            double mi = kMlaMaxInitVal;
            for (int64_t j = 0; j < total_topk; ++j) {
                if (valid[static_cast<size_t>(j)] == 0) {
                    logits[static_cast<size_t>(j)] = -std::numeric_limits<double>::infinity();
                    continue;
                }
                const float *key = keys.data() + j * kMlaHeadDim;
                double dot = 0.0;
                for (int64_t d = 0; d < kMlaHeadDim; ++d) {
                    dot += static_cast<double>(query[static_cast<size_t>(d)]) *
                           static_cast<double>(key[d]);
                }
                dots[static_cast<size_t>(j)] = dot;
                const double logit = dot * multiplier;
                logits[static_cast<size_t>(j)] = logit;
                mi = std::max(mi, logit);
            }

            double li = 0.0;
            std::fill(accumulator.begin(), accumulator.end(), 0.0);
            for (int64_t j = 0; j < total_topk; ++j) {
                if (valid[static_cast<size_t>(j)] == 0) {
                    continue;
                }
                // The kernel forms p as exp2f(fma(score, multiplier, -mi)) and keeps its
                // f32 value in `li`, but the P that reaches the P*V MMA is rounded to
                // bf16: get_s_from_p stores `__float22bfloat162_rn(d)` into `s`
                // (common_subroutine.h:205-222) and kernel.cuh:976-977 feeds that bf16 `s`
                // to the MMA while returning the f32 sum as the li contribution. That is
                // why lse can agree to 1e-5 while the context payload differs: up to
                // 2^-9 relative per term moves a few percent of the e4m3 bytes by one
                // step, and a 32-dim block's absmax usually stays in the same binade.
                const double p = std::exp2(std::fma(dots[static_cast<size_t>(j)], multiplier, -mi));
                const double p_for_mma =
                    static_cast<double>(bf16_to_f32(f32_to_bf16(static_cast<float>(p))));
                li += p;
                const float *key = keys.data() + j * kMlaHeadDim;
                for (int64_t d = 0; d < kMlaHeadDim; ++d) {
                    accumulator[static_cast<size_t>(d)] +=
                        p_for_mma * static_cast<double>(key[d]);
                }
            }
            double output_scale = 0.0;
            if (li != 0.0) {
                const double sink_term =
                    (sink != nullptr)
                        ? std::exp2(static_cast<double>(sink[h]) * static_cast<double>(kMlaLog2E) - mi)
                        : 0.0;
                output_scale = 1.0 / (li + sink_term);
            }

            if (lse != nullptr) {
                float value;
                if (li == 0.0) {
                    value = std::numeric_limits<float>::infinity();
                } else {
                    value = static_cast<float>(static_cast<double>(mi) *
                                                   static_cast<double>(kMlaLn2) +
                                               std::log(li));
                }
                static_cast<float *>(lse->data)[t * lse->stride[0] + h * lse->stride[1]] = value;
            }

            for (int64_t d = 0; d < kMlaHeadDim; ++d) {
                context[static_cast<size_t>(d)] = static_cast<float>(accumulator[static_cast<size_t>(d)]);
            }
            // Conjugate rope on the last rope_dim output dims (kernel.cuh:731-753):
            // the cached sin is negated before apply_rope is applied to O.
            for (int64_t j = 0; j < kMlaRopeDim / 2; ++j) {
                const int64_t d0 = (kMlaHeadDim - kMlaRopeDim) + 2 * j;
                const float x0 = context[static_cast<size_t>(d0)];
                const float x1 = context[static_cast<size_t>(d0 + 1)];
                const float c = cos_half[static_cast<size_t>(j)];
                const float s = -sin_half[static_cast<size_t>(j)];
                context[static_cast<size_t>(d0)] = x0 * c - x1 * s;
                context[static_cast<size_t>(d0 + 1)] = x0 * s + x1 * c;
            }

            const float scale = static_cast<float>(output_scale);
            const int64_t group = h / wv_group_size;
            const int64_t head_in_group = h % wv_group_size;
            for (int64_t block = 0; block < dim_blocks; ++block) {
                float absmax = 0.0f;
                for (int64_t i = 0; i < kMlaSfGran; ++i) {
                    absmax = std::max(absmax, std::fabs(context[static_cast<size_t>(block * kMlaSfGran + i)]));
                }
                // kernel.cuh:764-772: absmax * output_scale, clamped, / 448, then
                // the power-of-two rounding bit trick that produces the ue8m0 byte.
                const float scaled_absmax = std::max(kMlaQuantClampMin, absmax * scale);
                const float sf = scaled_absmax / kMlaE4m3Max;
                uint32_t sf_bits;
                std::memcpy(&sf_bits, &sf, sizeof(sf_bits));
                const uint32_t exponent =
                    static_cast<uint32_t>((static_cast<int32_t>(sf_bits - 1u) >> 23) + (1 - 127));
                float sf_inv;
                const uint32_t inverse_bits = (127u - exponent) << 23;
                std::memcpy(&sf_inv, &inverse_bits, sizeof(sf_inv));
                const float cast_multiplier = scale * sf_inv;
                for (int64_t i = 0; i < kMlaSfGran; ++i) {
                    const int64_t d = block * kMlaSfGran + i;
                    const int64_t offset = (d / kMlaSfGran) * kMlaSfGran * wv_group_size +
                                           head_in_group * kMlaSfGran + (d % kMlaSfGran);
                    out_bytes[t * out_fp8->stride[0] + group * out_fp8->stride[1] + offset] =
                        mla_f32_to_e4m3(context[static_cast<size_t>(d)] * cast_multiplier);
                }
                // Byte (h + block*wv_group_size) of the packed scale factor
                // (kernel.cuh:791-793), little-endian inside the int32 word.
                const int64_t sf_index = head_in_group + block * wv_group_size;
                auto *words = static_cast<uint32_t *>(out_sf->data);
                const int64_t word = t * out_sf->stride[0] + group * out_sf->stride[1] +
                                     (sf_index / kMlaSfPerWord) * out_sf->stride[2];
                const uint32_t shift = static_cast<uint32_t>(8 * (sf_index % kMlaSfPerWord));
                words[word] = (words[word] & ~(0xFFu << shift)) |
                              (static_cast<uint32_t>(exponent + 127u) << shift);
            }
        }
    }
    return D41F_OK;
}

extern "C" int32_t d41f_mla_prefill_fused_ref(const d41f_mla_prefill_fused_args *args,
                                              void *stream) {
    (void)stream;  // host oracle: the stream is part of the ABI shape only
    d41f_mla_geometry geometry{};
    const int32_t status = d41f_int_mla_prefill_validate(args, &geometry);
    if (status != D41F_OK) {
        return status;
    }
    MlaKvReader reader;
    reader.kv = args->kv;
    return mla_fused_ref_impl(args->q, args->token_positions, args->cos_sin_cache, args->attn_sink,
                              args->topk_length, args->indices, reader, nullptr, nullptr, reader,
                              0, args->out_fp8, args->out_sf, args->lse, args->sm_scale,
                              args->rms_norm_eps, args->enable_q_norm, geometry);
}

extern "C" int32_t d41f_mla_decode_fused_ref(const d41f_mla_decode_fused_args *args,
                                             void *stream) {
    (void)stream;
    d41f_mla_geometry geometry{};
    const int32_t status = d41f_int_mla_decode_validate(args, &geometry);
    if (status != D41F_OK) {
        return status;
    }
    MlaKvReader reader;
    reader.kv = args->kv;
    reader.paged = true;
    reader.page_block_size = args->kv->shape[1];
    MlaKvReader extra;
    const int64_t extra_slots =
        (args->extra_kv != nullptr) ? args->extra_kv->shape[0] * args->extra_kv->shape[1] : 0;
    if (args->extra_kv != nullptr) {
        extra.kv = args->extra_kv;
        extra.paged = true;
        extra.page_block_size = args->extra_kv->shape[1];
        extra.format = (args->extra_kv->shape[3] == kMlaFp4BytesPerToken)
                           ? MlaKvFormat::Fp4E2m1
                           : MlaKvFormat::Fp8E4m3;
    }
    return mla_fused_ref_impl(args->q, args->token_positions, args->cos_sin_cache, args->attn_sink,
                              args->topk_length, args->indices, reader, args->extra_indices,
                              args->extra_topk_length, extra, extra_slots, args->out_fp8,
                              args->out_sf, args->lse, args->sm_scale, args->rms_norm_eps,
                              args->enable_q_norm, geometry);
}


/* ========================================================================= *
 * The MoE entries.
 *
 * The three blocks below are, in order: the symmetric-buffer size formula,
 * the fused gate oracle and the fused MoE oracle.
 *
 * The size formula is a line-by-line port of
 *   deep_gemm::mega::get_symm_buffer_size_for_mega_moe
 *     (vendor/DeepGEMM/csrc/apis/mega_moe.hpp:36-92) and
 *   deep_gemm::layout::MegaMoEBuffer::{Workspace, buffers}::get_num_bytes
 *     (vendor/DeepGEMM/deep_gemm/include/deep_gemm/layout/mega_moe.cuh:93-456)
 * with one deliberate change: the SM count, which the vendor reads from the
 * live device in get_num_sms_for_mega_moe (csrc/jit_kernels/heuristics/
 * mega_moe.hpp:67), is an input. That makes the whole formula a pure host
 * function that the sandbox can pin, and the on-device parity test re-derives
 * it from the vendor header and compares. Every constant below cites the header
 * line it comes from; the port is the one place a transcription error could
 * hide, so the pin matters.
 * ========================================================================= */

namespace {

/* layout/mega_moe.cuh:14-17 */
constexpr int64_t kCandidateBlockM[8] = {8, 16, 32, 64, 96, 128, 192, 240};
constexpr int64_t kNumCandidateBlockMs = 8;
constexpr int64_t kMaxCandidateBlockM = 240;
constexpr int64_t kMinCandidateBlockM = 8;
constexpr int64_t kLcmCandidateBlockM = 1920;
/* layout/mega_moe.cuh:54-57 (MegaMoESignals) and layout/sym_buffer.cuh:7 */
constexpr int64_t kNumMaxRanks = 72;
constexpr int64_t kNumMaxExperts = 2048;
constexpr int64_t kNumMaxExpertsPerRank = 512;
constexpr int64_t kNumMaxRingBlocks = 1 << 20;
constexpr int64_t kNumMaxSharedL2Blocks = 1 << 15;
constexpr int64_t kNumDeviceLocalityDomains = 2; /* common/types.cuh:57 */
/* scheduler/mega_moe.cuh:53-54 */
constexpr int64_t kMegaMoeBlockN = 128;
constexpr int64_t kNumCtasPerCluster = 2;

inline int64_t align_up(int64_t value, int64_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

int64_t ceil_div_i64(int64_t value, int64_t divisor) { return (value + divisor - 1) / divisor; }

/* sizeof(deep_gemm::layout::MegaMoESignals), layout/mega_moe.cuh:59-89.
 *
 * Derived member by member because the struct is 21 MB almost entirely because
 * of four kNumMaxRingBlocks arrays; the derive-and-assert below is what the
 * vendor-TU parity entry checks against the real sizeof(). */
int64_t mega_moe_signals_bytes() {
    int64_t n = 0;
    n += 4 * 4;                          /* grid_sync_count[kNumMaxGridSyncCounters = 4] */
    n += 4;                              /* nvl_barrier_counter */
    n += 2 * 4;                          /* nvl_barrier_signals[2] */
    n += 4 * kNumDeviceLocalityDomains * 4; /* l1/l2/shared_l1/shared_l2 task_count[2] each */
    n = align_up(n, 128);                /* alignas(128) combine_ready_grid_idx */
    n += kNumMaxRanks * 8;
    n = align_up(n, 128);                /* alignas(128) peer_grid_idx */
    n += kNumMaxRanks * 8;
    n = align_up(n, 128); /* alignas(128) expert_send_count */
    n += kNumMaxExperts * 8;
    n += kNumMaxExperts * 8;      /* expert_recv_count */
    n += kNumMaxExpertsPerRank * 8; /* expert_recv_count_sum */
    n += kNumMaxRingBlocks * 4;   /* l1_full_count */
    n += kNumMaxRingBlocks * 4;   /* l1_empty_count */
    n += kNumMaxRingBlocks * 8;   /* l2_full_mask */
    n += kNumMaxRingBlocks * 4;   /* l2_empty_count */
    n += kNumMaxSharedL2Blocks * 4; /* shared_l2_full_count */
    n = align_up(n, 128);           /* struct alignas(128) */
    return n;
}

/* scheduler/mega_moe.cuh:19-41 get_num_l1_warmup_waves. */
int64_t num_l1_warmup_waves(int64_t num_total_m_blocks, int64_t num_clusters,
                            int64_t num_l1_n_clusters, int64_t num_l2_n_clusters) {
    const int64_t num_first_l2_wave_m_blocks = ceil_div_i64(num_clusters, num_l2_n_clusters);
    const int64_t num_l1_warmup_clusters_for_first_l2_wave =
        ceil_div_i64(num_first_l2_wave_m_blocks * num_l1_n_clusters, num_clusters);
    const int64_t num_interleave_cluster_diff_per_m_block =
        num_l1_n_clusters > num_l2_n_clusters ? num_l1_n_clusters - num_l2_n_clusters : 0;
    const int64_t num_warmup_waves_for_interleave_schedule =
        ceil_div_i64(num_l1_n_clusters +
                         (num_total_m_blocks - 1) * num_interleave_cluster_diff_per_m_block,
                     num_clusters) + 1;
    return num_l1_warmup_clusters_for_first_l2_wave > num_warmup_waves_for_interleave_schedule
               ? num_l1_warmup_clusters_for_first_l2_wave
               : num_warmup_waves_for_interleave_schedule;
}

/* scheduler/mega_moe.cuh:47-79 get_num_max_live_pool_blocks. */
int64_t num_max_live_pool_blocks(int64_t num_total_m_blocks, int64_t num_sms, int64_t hidden,
                                 int64_t intermediate_hidden) {
    const int64_t num_clusters = num_sms / kNumCtasPerCluster;
    const int64_t num_l1_n_clusters = intermediate_hidden * 2 / (kNumCtasPerCluster * kMegaMoeBlockN);
    const int64_t num_l2_n_clusters = hidden / (kNumCtasPerCluster * kMegaMoeBlockN);
    const int64_t num_l1_clusters = num_total_m_blocks * num_l1_n_clusters;
    const int64_t num_l1_waves = ceil_div_i64(num_l1_clusters, num_clusters);
    const int64_t num_min_l1_warmup_waves =
        num_l1_warmup_waves(num_total_m_blocks, num_clusters, num_l1_n_clusters, num_l2_n_clusters);
    const int64_t warmup_waves =
        num_min_l1_warmup_waves < num_l1_waves ? num_min_l1_warmup_waves : num_l1_waves;
    const int64_t num_l1_warmup_clusters =
        warmup_waves * num_clusters < num_l1_clusters ? warmup_waves * num_clusters : num_l1_clusters;
    const int64_t num_live_blocks_after_warmup = ceil_div_i64(num_l1_warmup_clusters, num_l1_n_clusters);
    const int64_t frontier_growth =
        num_l2_n_clusters > num_l1_n_clusters
            ? ceil_div_i64(num_total_m_blocks * (num_l2_n_clusters - num_l1_n_clusters), num_l2_n_clusters)
            : 0;
    const int64_t min_n_clusters =
        num_l1_n_clusters < num_l2_n_clusters ? num_l1_n_clusters : num_l2_n_clusters;
    const int64_t wave_margin = ceil_div_i64(num_clusters, min_n_clusters);
    const int64_t live = num_live_blocks_after_warmup + frontier_growth + wave_margin;
    return live < num_total_m_blocks ? live : num_total_m_blocks;
}

/* layout/mega_moe.cuh:20-28 get_num_max_pool_tokens. */
int64_t num_max_pool_tokens(int64_t num_ranks, int64_t num_max_tokens_per_rank, int64_t num_topk,
                            int64_t num_experts_per_rank) {
    const int64_t num_max_recv_tokens = num_ranks * num_max_tokens_per_rank;
    const int64_t num_max_experts_per_token =
        num_topk < num_experts_per_rank ? num_topk : num_experts_per_rank;
    return align_up(num_max_recv_tokens * num_max_experts_per_token +
                        num_experts_per_rank * (kMaxCandidateBlockM - 1),
                    kLcmCandidateBlockM);
}

/* layout/mega_moe.cuh:31-34 get_num_sf_ring_tokens. */
int64_t num_sf_ring_tokens(int64_t ring_tokens, int64_t block_m) {
    return (ring_tokens / block_m) * align_up(block_m, 128);
}

/* layout/mega_moe.cuh:37-40 get_num_max_shared_sf_tokens. */
int64_t num_max_shared_sf_tokens(int64_t num_max_tokens_per_rank) {
    return ceil_div_i64(num_max_tokens_per_rank, kMinCandidateBlockM) * 128;
}

/* A layout::Data: the byte width of one row/token of a buffer, plus whether the
 * vendor requires TMA alignment (mega_moe.cuh:256-283). */
struct DataBytes {
    int64_t num_bytes;
};

}  // namespace

extern "C" int32_t d41f_int_sym_buffer_validate(const d41f_sym_buffer_config *config,
                                                int64_t *num_bytes) {
    if (config == nullptr) {
        set_error("sym_buffer config: pointer is null");
        return D41F_ERR_INVALID;
    }
    if (config->num_ranks <= 0) {
        set_error("sym_buffer config: num_ranks %d must be positive",
                  static_cast<int>(config->num_ranks));
        return D41F_ERR_SHAPE;
    }
    if (config->num_ranks > static_cast<int32_t>(kNumMaxRanks)) {
        set_error("sym_buffer config: num_ranks %d exceeds the vendor layout maximum %lld",
                  static_cast<int>(config->num_ranks), static_cast<long long>(kNumMaxRanks));
        return D41F_ERR_SHAPE;
    }
    if (config->num_experts <= 0) {
        set_error("sym_buffer config: num_experts %d must be positive",
                  static_cast<int>(config->num_experts));
        return D41F_ERR_SHAPE;
    }
    if (config->num_experts > static_cast<int32_t>(kNumMaxExperts)) {
        set_error("sym_buffer config: num_experts %d exceeds the vendor layout maximum %lld",
                  static_cast<int>(config->num_experts), static_cast<long long>(kNumMaxExperts));
        return D41F_ERR_SHAPE;
    }
    if (config->num_experts % config->num_ranks != 0) {
        set_error("sym_buffer config: num_experts %d is not divisible by num_ranks %d",
                  static_cast<int>(config->num_experts), static_cast<int>(config->num_ranks));
        return D41F_ERR_SHAPE;
    }
    const int64_t num_experts_per_rank = config->num_experts / config->num_ranks;
    if (num_experts_per_rank > kNumMaxExpertsPerRank) {
        set_error("sym_buffer config: %lld experts per rank exceeds the vendor layout maximum %lld",
                  static_cast<long long>(num_experts_per_rank),
                  static_cast<long long>(kNumMaxExpertsPerRank));
        return D41F_ERR_SHAPE;
    }
    if (config->num_max_tokens_per_rank <= 0) {
        set_error("sym_buffer config: num_max_tokens_per_rank %d must be positive",
                  static_cast<int>(config->num_max_tokens_per_rank));
        return D41F_ERR_SHAPE;
    }
    if (config->num_topk <= 0) {
        set_error("sym_buffer config: num_topk %d must be positive",
                  static_cast<int>(config->num_topk));
        return D41F_ERR_SHAPE;
    }
    if (config->num_shared_experts < 0) {
        set_error("sym_buffer config: num_shared_experts %d must not be negative",
                  static_cast<int>(config->num_shared_experts));
        return D41F_ERR_SHAPE;
    }
    if (config->with_sf != 0 && config->with_sf != 1) {
        set_error("sym_buffer config: with_sf %d must be 0 (bf16) or 1 (fp8/fp4)",
                  static_cast<int>(config->with_sf));
        return D41F_ERR_UNSUPPORTED;
    }
    const bool with_sf = config->with_sf == 1;
    if (config->hidden <= 0 || config->intermediate_hidden <= 0) {
        set_error("sym_buffer config: hidden %d and intermediate_hidden %d must be positive",
                  static_cast<int>(config->hidden), static_cast<int>(config->intermediate_hidden));
        return D41F_ERR_SHAPE;
    }
    /* scheduler/mega_moe.cuh:56-57: the scheduler splits N over CTA pairs of 128,
     * on both the L1 (2*I) and the L2 (H) side. */
    if ((static_cast<int64_t>(config->intermediate_hidden) * 2) % (kNumCtasPerCluster * kMegaMoeBlockN) != 0) {
        set_error("sym_buffer config: 2*intermediate_hidden %d is not a multiple of %lld "
                  "(the vendor scheduler's CTA-pair N tile)",
                  static_cast<int>(config->intermediate_hidden) * 2,
                  static_cast<long long>(kNumCtasPerCluster * kMegaMoeBlockN));
        return D41F_ERR_SHAPE;
    }
    if (config->hidden % (kNumCtasPerCluster * kMegaMoeBlockN) != 0) {
        set_error("sym_buffer config: hidden %d is not a multiple of %lld (the vendor "
                  "scheduler's CTA-pair N tile)",
                  static_cast<int>(config->hidden),
                  static_cast<long long>(kNumCtasPerCluster * kMegaMoeBlockN));
        return D41F_ERR_SHAPE;
    }
    if (config->num_sms <= 0) {
        set_error("sym_buffer config: num_sms %d must be positive (B200 = %d)",
                  static_cast<int>(config->num_sms), D41F_MOE_SMS_B200);
        return D41F_ERR_SHAPE;
    }
    if (config->num_sms % static_cast<int32_t>(kNumCtasPerCluster) != 0) {
        set_error("sym_buffer config: num_sms %d must be even (clusters are CTA pairs)",
                  static_cast<int>(config->num_sms));
        return D41F_ERR_SHAPE;
    }
    if (with_sf) {
        /* csrc/apis/mega_moe.hpp:86-89 */
        if (config->hidden % 128 != 0 || config->intermediate_hidden % 128 != 0) {
            set_error("sym_buffer config: with_sf requires hidden %d and intermediate_hidden %d "
                      "to be multiples of 128",
                      static_cast<int>(config->hidden),
                      static_cast<int>(config->intermediate_hidden));
            return D41F_ERR_SHAPE;
        }
        if (config->intermediate_hidden * config->num_shared_experts % 128 != 0) {
            set_error("sym_buffer config: shared_intermediate_hidden %d is not a multiple of 128",
                      static_cast<int>(config->intermediate_hidden) * config->num_shared_experts);
            return D41F_ERR_SHAPE;
        }
    }

    const int64_t num_ranks = config->num_ranks;
    const int64_t num_experts = config->num_experts;
    const int64_t num_max_tokens = config->num_max_tokens_per_rank;
    const int64_t num_topk = config->num_topk;
    const int64_t hidden = config->hidden;
    const int64_t intermediate_hidden = config->intermediate_hidden;
    const int64_t num_shared_experts = config->num_shared_experts;
    const int64_t num_sms = config->num_sms;

    /* Ring capacity, csrc/apis/mega_moe.hpp:46-60. */
    const int64_t num_active_topk = num_topk < num_experts_per_rank ? num_topk : num_experts_per_rank;
    const int64_t num_max_routed_tokens = num_max_tokens * num_ranks * num_active_topk;
    int64_t num_ring_tokens = 0;
    for (int64_t index = 0; index < kNumCandidateBlockMs; ++index) {
        const int64_t block_m = kCandidateBlockM[index];
        const int64_t num_pool_blocks = ceil_div_i64(num_max_routed_tokens, block_m) + num_experts_per_rank;
        const int64_t num_live = num_max_live_pool_blocks(num_pool_blocks, num_sms, hidden, intermediate_hidden);
        const int64_t candidate = num_live * block_m;
        num_ring_tokens = candidate > num_ring_tokens ? candidate : num_ring_tokens;
    }
    num_ring_tokens = align_up(num_ring_tokens, kLcmCandidateBlockM);

    int64_t num_sf_ring = 0;
    if (with_sf) {
        for (int64_t index = 0; index < kNumCandidateBlockMs; ++index) {
            const int64_t candidate = num_sf_ring_tokens(num_ring_tokens, kCandidateBlockM[index]);
            num_sf_ring = candidate > num_sf_ring ? candidate : num_sf_ring;
        }
        if (num_ring_tokens > kNumMaxRingBlocks * kMinCandidateBlockM) {
            set_error("sym_buffer config: num_ring_tokens %lld exceeds the signals capacity %lld",
                      static_cast<long long>(num_ring_tokens),
                      static_cast<long long>(kNumMaxRingBlocks * kMinCandidateBlockM));
            return D41F_ERR_SHAPE;
        }
    }

    /* ---- Workspace::get_num_bytes, layout/mega_moe.cuh:128-146 ---- */
    const int64_t pool_tokens =
        num_max_pool_tokens(num_ranks, num_max_tokens, num_topk, num_experts_per_rank);
    int64_t total = mega_moe_signals_bytes();
    total += num_experts * num_max_tokens * 4; /* source token-topk */
    total += pool_tokens * 12;                 /* sizeof(TokenSrcMetadata) */
    total = align_up(total, 16);               /* TMA descriptor alignment */

    /* ---- MegaMoEBuffer constructor, layout/mega_moe.cuh:368-456 ----
     * Every Buffer here is constructed with num_ranks = 1, so a buffer's byte
     * count is num_max_tokens_per_rank * data_width (Buffer::get_num_bytes,
     * mega_moe.cuh:310-313). */
    const int64_t mma_elem_bytes = with_sf ? 1 : 2;
    const int64_t input_token_width = hidden * mma_elem_bytes;
    const int64_t intermediate_token_width = intermediate_hidden * mma_elem_bytes;
    /* layout::Data(hidden / 32) packs four ue8m0 bytes per int32. */
    const int64_t input_sf_width = with_sf ? hidden / 32 : 0;
    const int64_t intermediate_sf_width = with_sf ? intermediate_hidden / 32 : 0;
    const int64_t shared_intermediate_hidden = intermediate_hidden * num_shared_experts;
    const int64_t shared_intermediate_token_width = shared_intermediate_hidden * mma_elem_bytes;
    const int64_t shared_intermediate_sf_width = with_sf ? shared_intermediate_hidden / 32 : 0;
    const int64_t shared_sf_tokens = with_sf ? num_max_shared_sf_tokens(num_max_tokens) : 0;

    total += input_token_width * num_max_tokens;        /* input_token_buffer */
    total += input_sf_width * num_max_tokens;           /* input_sf_buffer */
    total += num_topk * 8 * num_max_tokens;             /* input_topk_idx_buffer */
    total += num_topk * 4 * num_max_tokens;             /* input_topk_weights_buffer */
    total += input_sf_width * (num_shared_experts > 0 ? shared_sf_tokens : 0);
    total += shared_intermediate_token_width * (num_shared_experts > 0 ? num_max_tokens : 0);
    total += shared_intermediate_sf_width * (num_shared_experts > 0 ? shared_sf_tokens : 0);
    total += input_token_width * num_ring_tokens;       /* l1_token_buffer */
    total += input_sf_width * num_sf_ring;              /* l1_sf_buffer */
    total += 4 * num_ring_tokens;                       /* l1_topk_weights_buffer */
    total += intermediate_token_width * num_ring_tokens; /* l2_token_buffer */
    total += intermediate_sf_width * num_sf_ring;        /* l2_sf_buffer */
    total += hidden * 2 * (num_topk + (num_shared_experts > 0 ? 1 : 0)) * num_max_tokens;

    if (num_bytes != nullptr) {
        *num_bytes = total;
    }
    return D41F_OK;
}

extern "C" int32_t d41f_sym_buffer_size(const d41f_sym_buffer_config *config, int64_t *num_bytes,
                                        void *stream) {
    (void)stream; /* pure host arithmetic; the stream is part of the ABI shape */
    if (num_bytes == nullptr) {
        set_error("sym_buffer size: num_bytes pointer is null");
        return D41F_ERR_INVALID;
    }
    return d41f_int_sym_buffer_validate(config, num_bytes);
}

#ifndef D41F_WITH_VENDOR
extern "C" int32_t d41f_sym_buffer_create(const d41f_sym_buffer_config *config, d41f_sym_buffer *out,
                                          void *stream) {
    (void)stream;
    if (out == nullptr) {
        set_error("sym_buffer create: output handle is null");
        return D41F_ERR_INVALID;
    }
    const int32_t status = d41f_int_sym_buffer_validate(config, nullptr);
    if (status != D41F_OK) {
        return status;
    }
    set_error("sym_buffer create requires the vendor backend: build with DS41F_WITH_VENDOR=1 and "
              "call d41f_backend_init first (the buffer itself needs only cudaMalloc)");
    return D41F_ERR_BACKEND;
}

extern "C" int32_t d41f_sym_buffer_destroy(d41f_sym_buffer *buffer, void *stream) {
    (void)stream;
    if (buffer == nullptr) {
        set_error("sym_buffer destroy: handle is null");
        return D41F_ERR_INVALID;
    }
    set_error("sym_buffer destroy requires the vendor backend: build with DS41F_WITH_VENDOR=1");
    return D41F_ERR_BACKEND;
}
#endif

/* ========================================================================= *
 * The fused gate.
 * ========================================================================= */

namespace {

/* csrc/apis/mega_gate.hpp:128-131 */
constexpr int64_t kGateHiddenAlignment = 256;
constexpr int64_t kGateNumMaxRoutedExperts = 512;
constexpr int64_t kGateNumMaxTopk = 32;

/* 3-D weight tensor: fixed dtype, positive extents, contiguous. */
int32_t require_3d_contiguous(const d41f_tensor *tensor, const char *role, int32_t dtype) {
    if (tensor == nullptr) {
        set_error("%s: descriptor is null", role);
        return D41F_ERR_INVALID;
    }
    if (tensor->ndim != 3) {
        set_error("%s: expected 3-D, got ndim %d", role, static_cast<int>(tensor->ndim));
        return D41F_ERR_SHAPE;
    }
    if (tensor->shape[0] <= 0 || tensor->shape[1] <= 0 || tensor->shape[2] <= 0) {
        set_error("%s: extents [%lld, %lld, %lld] must be positive", role,
                  static_cast<long long>(tensor->shape[0]),
                  static_cast<long long>(tensor->shape[1]),
                  static_cast<long long>(tensor->shape[2]));
        return D41F_ERR_SHAPE;
    }
    if (tensor->data == nullptr) {
        set_error("%s: data is null", role);
        return D41F_ERR_INVALID;
    }
    if (tensor->dtype != dtype) {
        set_error("%s: dtype %d is not %d", role, static_cast<int>(tensor->dtype),
                  static_cast<int>(dtype));
        return D41F_ERR_UNSUPPORTED;
    }
    const int64_t rows = tensor->shape[1];
    const int64_t cols = tensor->shape[2];
    if (tensor->stride[2] != 1 || tensor->stride[1] != cols ||
        tensor->stride[0] != rows * cols) {
        set_error("%s: strides [%lld, %lld, %lld] must be contiguous for [%lld, %lld, %lld]", role,
                  static_cast<long long>(tensor->stride[0]),
                  static_cast<long long>(tensor->stride[1]),
                  static_cast<long long>(tensor->stride[2]),
                  static_cast<long long>(tensor->shape[0]), static_cast<long long>(rows),
                  static_cast<long long>(cols));
        return D41F_ERR_SHAPE;
    }
    return D41F_OK;
}

/* Contiguous 2-D tensor of a given dtype, used for the outputs. */
int32_t require_out_2d(const d41f_tensor *tensor, const char *role, int32_t dtype, int64_t rows,
                       int64_t cols) {
    const int32_t status = require_2d(tensor, role, dtype);
    if (status != D41F_OK) {
        return status;
    }
    if (tensor->shape[0] != rows || tensor->shape[1] != cols) {
        set_error("%s: extents [%lld, %lld] must be [%lld, %lld]", role,
                  static_cast<long long>(tensor->shape[0]),
                  static_cast<long long>(tensor->shape[1]), static_cast<long long>(rows),
                  static_cast<long long>(cols));
        return D41F_ERR_SHAPE;
    }
    if (tensor->stride[0] != cols) {
        set_error("%s: row stride %lld must equal the row extent %lld (the vendor asserts "
                  "contiguity)",
                  role, static_cast<long long>(tensor->stride[0]), static_cast<long long>(cols));
        return D41F_ERR_SHAPE;
    }
    return D41F_OK;
}

/* Numerically stable softplus, then sqrt: V4.1's scoring_func="sqrtsoftplus". */
double sqrt_softplus(double value) {
    double inner;
    if (value > 0.0) {
        inner = value + std::log1p(std::exp(-value));
    } else {
        inner = std::log1p(std::exp(value));
    }
    return std::sqrt(inner);
}

/* Row `i` of `weight`, dotted with `x_row`, in double. */
double dot_bf16(const uint16_t *weight_row, const float *x_row, int64_t hidden) {
    double accumulator = 0.0;
    for (int64_t t = 0; t < hidden; ++t) {
        accumulator += static_cast<double>(bf16_to_f32(weight_row[t])) *
                       static_cast<double>(x_row[t]);
    }
    return accumulator;
}

}  // namespace

extern "C" int32_t d41f_int_moe_gate_validate(const d41f_moe_gate_args *args, int64_t *num_tokens,
                                              int64_t *hidden, int64_t *num_experts,
                                              int64_t *num_physical_topk) {
    if (args == nullptr) {
        set_error("moe gate: args pointer is null");
        return D41F_ERR_INVALID;
    }
    int32_t status = require_2d(args->x, "x", D41F_DTYPE_BF16);
    if (status != D41F_OK) {
        return status;
    }
    status = require_2d(args->weight, "weight", D41F_DTYPE_BF16);
    if (status != D41F_OK) {
        return status;
    }
    const int64_t tokens = args->x->shape[0];
    const int64_t hidden_size = args->x->shape[1];
    const int64_t experts = args->weight->shape[0];
    if (args->weight->shape[1] != hidden_size) {
        set_error("weight: hidden %lld does not match x's %lld",
                  static_cast<long long>(args->weight->shape[1]),
                  static_cast<long long>(hidden_size));
        return D41F_ERR_SHAPE;
    }
    if (hidden_size % kGateHiddenAlignment != 0) {
        set_error("x: hidden %lld is not a multiple of %lld (the vendor gate's alignment)",
                  static_cast<long long>(hidden_size),
                  static_cast<long long>(kGateHiddenAlignment));
        return D41F_ERR_SHAPE;
    }
    if (experts > kGateNumMaxRoutedExperts) {
        set_error("weight: %lld routed experts exceed the vendor gate maximum %lld",
                  static_cast<long long>(experts),
                  static_cast<long long>(kGateNumMaxRoutedExperts));
        return D41F_ERR_SHAPE;
    }
    if (args->num_topk <= 0 || args->num_topk > experts) {
        set_error("num_topk %d must be in [1, %lld]", static_cast<int>(args->num_topk),
                  static_cast<long long>(experts));
        return D41F_ERR_SHAPE;
    }
    /* The contract's named negative case. V4.1 asserts norm_topk_prob=True
     * (mlp.py:164-170) and the vendor kernel normalises unconditionally
     * (csrc/apis/mega_gate.hpp:55-56), so 0 has no implementation to select. */
    if (args->norm_topk_prob != 1) {
        set_error("norm_topk_prob %d must be 1: V4.1 routes with norm_topk_prob=True and "
                  "bf16_mega_gate always normalises the weights over the top-k sum, so 0 would "
                  "silently change the routing weights, not the routing",
                  static_cast<int>(args->norm_topk_prob));
        return D41F_ERR_UNSUPPORTED;
    }
    if (!std::isfinite(args->routed_scaling_factor)) {
        set_error("routed_scaling_factor %f must be finite",
                  static_cast<double>(args->routed_scaling_factor));
        return D41F_ERR_UNSUPPORTED;
    }
    if (args->ep_rank < 0) {
        set_error("ep_rank %d must not be negative", static_cast<int>(args->ep_rank));
        return D41F_ERR_INVALID;
    }
    int64_t shared = 0;
    if (args->shared_as_routed != 0) {
        if (args->num_shared_experts != 1 && args->num_shared_experts != 2) {
            set_error("num_shared_experts %d must be 1 or 2 when shared_as_routed is set",
                      static_cast<int>(args->num_shared_experts));
            return D41F_ERR_SHAPE;
        }
        if (args->num_topk % args->num_shared_experts != 0) {
            set_error("num_topk %d must be divisible by num_shared_experts %d",
                      static_cast<int>(args->num_topk),
                      static_cast<int>(args->num_shared_experts));
            return D41F_ERR_SHAPE;
        }
        if (experts % (args->num_topk / args->num_shared_experts) != 0) {
            set_error("num_routed_experts %lld must be divisible by num_topk/num_shared_experts %d",
                      static_cast<long long>(experts),
                      static_cast<int>(args->num_topk / args->num_shared_experts));
            return D41F_ERR_SHAPE;
        }
        shared = args->num_shared_experts;
    }
    const int64_t physical_topk = args->num_topk + shared;
    if (physical_topk > kGateNumMaxTopk) {
        set_error("physical top-k %lld (num_topk %d + %lld shared) exceeds the vendor maximum %lld",
                  static_cast<long long>(physical_topk), static_cast<int>(args->num_topk),
                  static_cast<long long>(shared), static_cast<long long>(kGateNumMaxTopk));
        return D41F_ERR_SHAPE;
    }

    if (args->bias != nullptr) {
        const int32_t bias_status = require_2d(args->bias, "bias", D41F_DTYPE_F32);
        if (bias_status != D41F_OK) {
            return bias_status;
        }
        if (args->bias->shape[0] != experts || args->bias->shape[1] != 1) {
            set_error("bias: extents [%lld, %lld] must be [%lld, 1]",
                      static_cast<long long>(args->bias->shape[0]),
                      static_cast<long long>(args->bias->shape[1]),
                      static_cast<long long>(experts));
            return D41F_ERR_SHAPE;
        }
    }
    if (args->mask != nullptr) {
        const int32_t mask_status = require_2d(args->mask, "mask", D41F_DTYPE_U8);
        if (mask_status != D41F_OK) {
            return mask_status;
        }
        if (args->mask->shape[0] != tokens || args->mask->shape[1] != 1) {
            set_error("mask: extents [%lld, %lld] must be [%lld, 1]",
                      static_cast<long long>(args->mask->shape[0]),
                      static_cast<long long>(args->mask->shape[1]),
                      static_cast<long long>(tokens));
            return D41F_ERR_SHAPE;
        }
    }
    /* The vendor asserts `to_physical_map.has_value() == logical_count.has_value()`
     * (csrc/apis/mega_gate.hpp:186). */
    if ((args->to_physical_map == nullptr) != (args->logical_count == nullptr)) {
        set_error("%s: to_physical_map and logical_count must be present together",
                  args->to_physical_map == nullptr ? "logical_count" : "to_physical_map");
        return D41F_ERR_INVALID;
    }
    if (args->to_physical_map != nullptr) {
        const int32_t map_status = require_2d(args->to_physical_map, "to_physical_map", D41F_DTYPE_I32);
        if (map_status != D41F_OK) {
            return map_status;
        }
        if (args->to_physical_map->shape[0] != experts + shared || args->to_physical_map->shape[1] <= 0) {
            set_error("to_physical_map: extents [%lld, %lld] must be [%lld, dup] with dup > 0",
                      static_cast<long long>(args->to_physical_map->shape[0]),
                      static_cast<long long>(args->to_physical_map->shape[1]),
                      static_cast<long long>(experts + shared));
            return D41F_ERR_SHAPE;
        }
        const int32_t count_status = require_2d(args->logical_count, "logical_count", D41F_DTYPE_I32);
        if (count_status != D41F_OK) {
            return count_status;
        }
        if (args->logical_count->shape[0] != experts + shared || args->logical_count->shape[1] != 1) {
            set_error("logical_count: extents [%lld, %lld] must be [%lld, 1]",
                      static_cast<long long>(args->logical_count->shape[0]),
                      static_cast<long long>(args->logical_count->shape[1]),
                      static_cast<long long>(experts + shared));
            return D41F_ERR_SHAPE;
        }
    }

    status = require_out_2d(args->topk_idx, "topk_idx", D41F_DTYPE_I64, tokens, physical_topk);
    if (status != D41F_OK) {
        return status;
    }
    status = require_out_2d(args->topk_weights, "topk_weights", D41F_DTYPE_F32, tokens, physical_topk);
    if (status != D41F_OK) {
        return status;
    }
    /* The two outputs must not share memory. The kernel writes them at the same
     * `output_idx` (epilogue/sm100_mega_gate.cuh:178-180), one as int64 and one
     * as float, so an aliased pair would leave whichever was written last and
     * the other table would read back as that table's bits. */
    if (args->topk_idx->data == args->topk_weights->data) {
        set_error("topk_idx: shares memory with topk_weights (%p); the kernel writes an int64 and "
                  "a float at the same slot index, so one table would be the other's bits",
                  args->topk_idx->data);
        return D41F_ERR_INVALID;
    }
    /* The activation rows must advance. A stride of zero would make every token
     * read the same row; that is not the observed defect (the weights varied) but
     * it is the one input shape that makes a constant routing table legitimate,
     * so it is refused rather than silently accepted. */
    if (tokens > 1 && args->x->stride[0] == 0) {
        set_error("x: row stride is 0, so all %lld tokens read the same activation row and a "
                  "constant top-k table would be indistinguishable from a bug",
                  static_cast<long long>(tokens));
        return D41F_ERR_SHAPE;
    }
    if (num_tokens != nullptr) {
        *num_tokens = tokens;
    }
    if (hidden != nullptr) {
        *hidden = hidden_size;
    }
    if (num_experts != nullptr) {
        *num_experts = experts;
    }
    if (num_physical_topk != nullptr) {
        *num_physical_topk = physical_topk;
    }
    return D41F_OK;
}

extern "C" int32_t d41f_moe_gate_ref(const d41f_moe_gate_args *args, void *stream) {
    (void)stream;
    int64_t tokens = 0, hidden_size = 0, experts = 0, physical_topk = 0;
    const int32_t status = d41f_int_moe_gate_validate(args, &tokens, &hidden_size, &experts,
                                                      &physical_topk);
    if (status != D41F_OK) {
        return status;
    }
    /* The shared-expert fusion changes which slots the kernel emits; the oracle
     * keeps the S = 0 contract that t12 pins and says so rather than inventing
     * the vendor's private ordering. */
    if (args->shared_as_routed != 0) {
        set_error("moe gate ref: shared_as_routed %d is not implemented by the host oracle "
                  "(only the S = 0 path); the vendor entry still serves it",
                  static_cast<int>(args->shared_as_routed));
        return D41F_ERR_UNSUPPORTED;
    }

    const auto *x_data = static_cast<const uint16_t *>(args->x->data);
    const auto *w_data = static_cast<const uint16_t *>(args->weight->data);
    const float *bias_data = args->bias != nullptr ? static_cast<const float *>(args->bias->data) : nullptr;
    const auto *mask_data = args->mask != nullptr ? static_cast<const uint8_t *>(args->mask->data) : nullptr;
    auto *idx_data = static_cast<int64_t *>(args->topk_idx->data);
    auto *weight_data = static_cast<float *>(args->topk_weights->data);
    const int64_t topk = args->num_topk;
    const double scale = static_cast<double>(args->routed_scaling_factor);
    const int64_t physical_topk_out = physical_topk;

    std::vector<float> x_row(static_cast<size_t>(hidden_size));
    std::vector<double> score(static_cast<size_t>(experts));
    std::vector<int64_t> order(static_cast<size_t>(experts));

    for (int64_t token = 0; token < tokens; ++token) {
        for (int64_t h = 0; h < hidden_size; ++h) {
            x_row[static_cast<size_t>(h)] = bf16_to_f32(x_data[token * hidden_size + h]);
        }
        for (int64_t e = 0; e < experts; ++e) {
            const double logit = dot_bf16(w_data + e * hidden_size, x_row.data(), hidden_size);
            score[static_cast<size_t>(e)] = sqrt_softplus(logit);
            order[static_cast<size_t>(e)] = e;
        }
        /* Rank on score + bias, descending, ties to the lower expert index --
         * the vendor's documented ranking (csrc/apis/mega_gate.hpp:54-56). */
        std::stable_sort(order.begin(), order.end(), [&](int64_t lhs, int64_t rhs) {
            const double lhs_rank = score[static_cast<size_t>(lhs)] +
                                    (bias_data != nullptr ? bias_data[lhs] : 0.0);
            const double rhs_rank = score[static_cast<size_t>(rhs)] +
                                    (bias_data != nullptr ? bias_data[rhs] : 0.0);
            if (lhs_rank != rhs_rank) {
                return lhs_rank > rhs_rank;
            }
            return lhs < rhs;
        });
        const bool masked_out = mask_data != nullptr && mask_data[token] == 0;
        float *out_weights = weight_data + token * physical_topk_out;
        int64_t *out_idx = idx_data + token * physical_topk_out;
        if (masked_out) {
            /* The vendor kernel skips a masked-out token but still returns its
             * row; -1 marks "no expert" and a zero weight. */
            for (int64_t j = 0; j < physical_topk_out; ++j) {
                out_idx[j] = -1;
                out_weights[j] = 0.0f;
            }
            continue;
        }
        double denominator = 0.0;
        for (int64_t j = 0; j < topk; ++j) {
            denominator += score[static_cast<size_t>(order[static_cast<size_t>(j)])];
        }
        for (int64_t j = 0; j < topk; ++j) {
            const int64_t e = order[static_cast<size_t>(j)];
            out_idx[j] = e;
            out_weights[j] = static_cast<float>(score[static_cast<size_t>(e)] / denominator * scale);
        }
    }
    return D41F_OK;
}

/* ========================================================================= *
 * The fused MoE.
 * ========================================================================= */

/* ========================================================================= *
 * The weight scale factors and the joint BLOCK_M contract.
 *
 * The scale-factor layout itself is documented once, in d41f_abi_lib.h; this
 * block only enforces it. The BLOCK_M port is a transcription of
 * deep_gemm::mega::get_block_config_for_mega_moe
 * (vendor/DeepGEMM/csrc/jit_kernels/heuristics/mega_moe.hpp:88-110), including
 * its f32 arithmetic, because the tile choice is a step function of that float:
 * computing it in double can select a different tile at the boundaries.
 * ========================================================================= */

namespace {

/* csrc/jit_kernels/heuristics/mega_moe.hpp:94-110, the block_m half. */
int64_t mega_moe_block_m(int64_t num_ranks, int64_t num_experts, int64_t num_topk,
                         int64_t num_tokens) {
    /* `static_cast<float>(num_tokens) * num_ranks * num_topk / num_experts`:
     * the first operand is float, so every step is f32. */
    const float expected = static_cast<float>(num_tokens) *
                           static_cast<float>(num_ranks) *
                           static_cast<float>(num_topk) /
                           static_cast<float>(num_experts);
    const float covered = expected + std::sqrt(expected);

    int64_t block_m = expected <= 10.0f ? 16 : 32;
    if (expected > 24.0f) {
        int64_t num_blocks = static_cast<int64_t>(std::ceil(covered / 240.0f));
        if (num_blocks == 1 && covered > 192.0f && num_experts / num_ranks < 14) {
            num_blocks = 2;
        }
        const int64_t candidates[4] = {64, 128, 192, 240};
        for (int64_t index = 0; index < 4; ++index) {
            block_m = candidates[index];
            if (static_cast<float>(num_blocks * candidates[index]) >= covered) {
                break;
            }
        }
    }
    return block_m;
}

/* One scale-factor word covers D41F_MOE_SF_K_VALUES_PER_WORD k values. */
int64_t sf_words_for_k(int64_t k) { return k / D41F_MOE_SF_K_VALUES_PER_WORD; }

/* Routed weight scale factors: 3-D, MN-major, TMA-aligned pitch.
 * vendor/DeepGEMM/csrc/utils/layout.hpp:112-131 with num_groups = E. */
int32_t require_routed_weight_sf(const d41f_tensor *tensor, const char *role, int64_t num_groups,
                                 int64_t mn, int64_t k) {
    if (tensor == nullptr) {
        set_error("%s: descriptor is null (required on the with_sf path; build the tensor with "
                  "dsv41f-weights' MegaMoeWeightSf)",
                  role);
        return D41F_ERR_INVALID;
    }
    if (tensor->ndim != 3) {
        set_error("%s: expected 3-D [groups, mn, k/128] (routed weight scale factors carry the "
                  "expert group dimension), got ndim %d",
                  role, static_cast<int>(tensor->ndim));
        return D41F_ERR_SHAPE;
    }
    if (tensor->dtype != D41F_DTYPE_I32) {
        set_error("%s: dtype %d must be i32 (four ue8m0 exponents per word)", role,
                  static_cast<int>(tensor->dtype));
        return D41F_ERR_UNSUPPORTED;
    }
    if (tensor->data == nullptr) {
        set_error("%s: data is null", role);
        return D41F_ERR_INVALID;
    }
    const int64_t sf_k = sf_words_for_k(k);
    if (tensor->shape[0] != num_groups || tensor->shape[1] != mn || tensor->shape[2] != sf_k) {
        set_error("%s: extents [%lld, %lld, %lld] must be [%lld, %lld, %lld] "
                  "(groups, mn, k/128 with k = %lld)",
                  role, static_cast<long long>(tensor->shape[0]),
                  static_cast<long long>(tensor->shape[1]),
                  static_cast<long long>(tensor->shape[2]), static_cast<long long>(num_groups),
                  static_cast<long long>(mn), static_cast<long long>(sf_k),
                  static_cast<long long>(k));
        return D41F_ERR_SHAPE;
    }
    /* MN-major: the vendor asserts `sf.stride(-2) == 1 or mn == 1`
     * (layout.hpp:124-125). */
    if (tensor->stride[1] != 1) {
        set_error("%s: stride[1] (the mn axis) is %lld, must be 1 -- the kernel loads the scale "
                  "factors MN-major (layout.hpp:125); a plain contiguous [E, mn, k/128] tensor has "
                  "stride[1] == k/128 and would be read transposed",
                  role, static_cast<long long>(tensor->stride[1]));
        return D41F_ERR_SHAPE;
    }
    const int64_t pitch = tensor->stride[2];
    const int64_t compact = align_up(mn, 4); /* get_tma_aligned_size(mn, 4) */
    if (pitch < compact) {
        set_error("%s: stride[2] (pitch) %lld is below align(mn, 4) = %lld (layout.hpp:127)", role,
                  static_cast<long long>(pitch), static_cast<long long>(compact));
        return D41F_ERR_SHAPE;
    }
    if (pitch % 4 != 0) {
        set_error("%s: pitch %lld is not a multiple of 4 (layout.hpp:128)", role,
                  static_cast<long long>(pitch));
        return D41F_ERR_SHAPE;
    }
    if (tensor->stride[0] != pitch * sf_k) {
        set_error("%s: stride[0] %lld must be stride[2]*shape[2] = %lld (layout.hpp:122)", role,
                  static_cast<long long>(tensor->stride[0]),
                  static_cast<long long>(pitch * sf_k));
        return D41F_ERR_SHAPE;
    }
    return D41F_OK;
}

/* Shared weight scale factors: 2-D, because the vendor passes
 * num_groups = std::nullopt and therefore asserts `dim == 2`
 * (layout.hpp:116). */
int32_t require_shared_weight_sf(const d41f_tensor *tensor, const char *role, int64_t mn,
                                 int64_t k) {
    if (tensor == nullptr) {
        set_error("%s: descriptor is null (required when the symmetric buffer carries shared "
                  "experts)",
                  role);
        return D41F_ERR_INVALID;
    }
    if (tensor->ndim != 2) {
        set_error("%s: expected 2-D [mn, k/128] -- the vendor passes num_groups = nullopt for the "
                  "shared experts and then asserts sf.dim() == 2 (layout.hpp:116); a [1, mn, k/128] "
                  "tensor is rejected there, not reinterpreted",
                  role);
        return D41F_ERR_SHAPE;
    }
    if (tensor->dtype != D41F_DTYPE_I32) {
        set_error("%s: dtype %d must be i32", role, static_cast<int>(tensor->dtype));
        return D41F_ERR_UNSUPPORTED;
    }
    if (tensor->data == nullptr) {
        set_error("%s: data is null", role);
        return D41F_ERR_INVALID;
    }
    const int64_t sf_k = sf_words_for_k(k);
    if (tensor->shape[0] != mn || tensor->shape[1] != sf_k) {
        set_error("%s: extents [%lld, %lld] must be [%lld, %lld] (mn, k/128 with k = %lld)", role,
                  static_cast<long long>(tensor->shape[0]),
                  static_cast<long long>(tensor->shape[1]), static_cast<long long>(mn),
                  static_cast<long long>(sf_k), static_cast<long long>(k));
        return D41F_ERR_SHAPE;
    }
    if (tensor->stride[0] != 1) {
        set_error("%s: stride[0] (the mn axis) is %lld, must be 1 (MN-major)", role,
                  static_cast<long long>(tensor->stride[0]));
        return D41F_ERR_SHAPE;
    }
    const int64_t pitch = tensor->stride[1];
    const int64_t compact = align_up(mn, 4);
    if (pitch < compact || pitch % 4 != 0) {
        set_error("%s: pitch (stride[1]) %lld must be >= align(mn, 4) = %lld and a multiple of 4",
                  role, static_cast<long long>(pitch), static_cast<long long>(compact));
        return D41F_ERR_SHAPE;
    }
    return D41F_OK;
}

}  // namespace

extern "C" int32_t d41f_moe_block_m(const d41f_moe_block_m_args *args, int32_t *block_m,
                                    void *stream) {
    (void)stream;
    if (args == nullptr) {
        set_error("moe block_m: args pointer is null");
        return D41F_ERR_INVALID;
    }
    if (block_m == nullptr) {
        set_error("moe block_m: output pointer is null");
        return D41F_ERR_INVALID;
    }
    if (args->num_ranks <= 0 || args->num_experts <= 0) {
        set_error("moe block_m: num_ranks %d and num_experts %d must be positive",
                  static_cast<int>(args->num_ranks), static_cast<int>(args->num_experts));
        return D41F_ERR_SHAPE;
    }
    if (args->num_experts % args->num_ranks != 0) {
        set_error("moe block_m: num_experts %d is not divisible by num_ranks %d",
                  static_cast<int>(args->num_experts), static_cast<int>(args->num_ranks));
        return D41F_ERR_SHAPE;
    }
    if (args->num_max_tokens_per_rank <= 0) {
        set_error("moe block_m: num_max_tokens_per_rank %d must be positive",
                  static_cast<int>(args->num_max_tokens_per_rank));
        return D41F_ERR_SHAPE;
    }
    if (args->num_topk <= 0) {
        set_error("moe block_m: num_topk %d must be positive", static_cast<int>(args->num_topk));
        return D41F_ERR_SHAPE;
    }
    if (args->num_tokens < 0) {
        set_error("moe block_m: num_tokens %d must not be negative",
                  static_cast<int>(args->num_tokens));
        return D41F_ERR_SHAPE;
    }
    if (args->with_sf != 0 && args->with_sf != 1) {
        set_error("moe block_m: with_sf %d must be 0 (bf16) or 1 (fp8/fp4)",
                  static_cast<int>(args->with_sf));
        return D41F_ERR_UNSUPPORTED;
    }
    *block_m = static_cast<int32_t>(mega_moe_block_m(args->num_ranks, args->num_experts,
                                                     args->num_topk, args->num_tokens));
    return D41F_OK;
}

extern "C" int32_t d41f_int_mega_moe_validate(const d41f_mega_moe_args *args, int64_t *num_tokens,
                                              int64_t *hidden, int64_t *intermediate_hidden,
                                              int64_t *num_experts_per_rank) {
    if (args == nullptr) {
        set_error("mega_moe: args pointer is null");
        return D41F_ERR_INVALID;
    }
    /* The handle first: an unallocated or foreign buffer is the failure this
     * group exists to catch, and it must not be reported as a shape error. */
    if (args->sym_buffer == nullptr) {
        set_error("sym_buffer: pointer is null; d41f_mega_moe needs a handle from "
                  "d41f_sym_buffer_create with the same geometry");
        return D41F_ERR_INVALID;
    }
    if (args->sym_buffer->is_allocated != 1 || args->sym_buffer->base == nullptr) {
        set_error("sym_buffer: handle is not allocated (is_allocated %d, base %p); the MoE kernel "
                  "carves every activation, scale factor, top-k table and ring buffer out of this "
                  "one range, so an unallocated handle would fault or silently alias",
                  static_cast<int>(args->sym_buffer->is_allocated), args->sym_buffer->base);
        return D41F_ERR_INVALID;
    }
    const d41f_sym_buffer_config &config = args->sym_buffer->config;
    /* The cross-rank pointer contract. Without this the kernel would be told
     * about a different base than the one this rank's buffer actually has, and
     * the damage would surface as a numerics difference, not an addressing
     * fault. */
    if (args->sym_buffer_ptrs == nullptr) {
        set_error("sym_buffer_ptrs: pointer is null; it must carry one device address per rank "
                  "(num_ranks = %d)",
                  static_cast<int>(config.num_ranks));
        return D41F_ERR_INVALID;
    }
    if (args->num_sym_ranks != config.num_ranks) {
        set_error("num_sym_ranks %d disagrees with the sym_buffer's num_ranks %d",
                  static_cast<int>(args->num_sym_ranks), static_cast<int>(config.num_ranks));
        return D41F_ERR_SHAPE;
    }
    if (args->sym_buffer_ptrs[args->rank_idx] !=
        static_cast<int64_t>(reinterpret_cast<intptr_t>(args->sym_buffer->base))) {
        set_error("sym_buffer_ptrs[%d] = %lld is not the handle's base %lld; the kernel would read "
                  "and write a different range than the one this handle owns, which shows up as a "
                  "numerics error rather than an addressing one",
                  static_cast<int>(args->rank_idx),
                  static_cast<long long>(args->sym_buffer_ptrs[args->rank_idx]),
                  static_cast<long long>(reinterpret_cast<intptr_t>(args->sym_buffer->base)));
        return D41F_ERR_INVALID;
    }
    const bool with_sf = config.with_sf == 1;

    const int32_t x_dtype = with_sf ? D41F_DTYPE_FP8_E4M3 : D41F_DTYPE_BF16;
    int32_t status = require_2d(args->x, "x", x_dtype);
    if (status != D41F_OK) {
        return status;
    }
    if (args->x->stride[0] != args->x->shape[1]) {
        set_error("x: row stride %lld must equal the row extent %lld (the vendor's activation "
                  "buffer is dense)",
                  static_cast<long long>(args->x->stride[0]),
                  static_cast<long long>(args->x->shape[1]));
        return D41F_ERR_SHAPE;
    }
    const int64_t tokens = args->x->shape[0];
    const int64_t hidden_size = args->x->shape[1];
    if (hidden_size != config.hidden) {
        set_error("x: hidden %lld disagrees with the sym_buffer's %d", static_cast<long long>(hidden_size),
                  static_cast<int>(config.hidden));
        return D41F_ERR_SHAPE;
    }
    if (tokens > config.num_max_tokens_per_rank) {
        set_error("x: %lld tokens exceed the sym_buffer's num_max_tokens_per_rank %d",
                  static_cast<long long>(tokens), static_cast<int>(config.num_max_tokens_per_rank));
        return D41F_ERR_SHAPE;
    }
    if (with_sf) {
        status = require_2d(args->x_sf, "x_sf", D41F_DTYPE_I32);
        if (status != D41F_OK) {
            return status;
        }
        if (args->x_sf->shape[0] != tokens || args->x_sf->shape[1] != hidden_size / 128) {
            set_error("x_sf: extents [%lld, %lld] must be [%lld, %lld] (four ue8m0 scales per int32 "
                      "along K)",
                      static_cast<long long>(args->x_sf->shape[0]),
                      static_cast<long long>(args->x_sf->shape[1]), static_cast<long long>(tokens),
                      static_cast<long long>(hidden_size / 128));
            return D41F_ERR_SHAPE;
        }
    } else if (args->x_sf != nullptr) {
        set_error("x_sf: must be absent on the bf16 path (sym_buffer with_sf = 0)");
        return D41F_ERR_INVALID;
    }

    status = require_2d(args->topk_idx, "topk_idx", D41F_DTYPE_I64);
    if (status != D41F_OK) {
        return status;
    }
    status = require_2d(args->topk_weights, "topk_weights", D41F_DTYPE_F32);
    if (status != D41F_OK) {
        return status;
    }
    if (args->topk_idx->shape[0] != tokens || args->topk_idx->shape[1] != config.num_topk) {
        set_error("topk_idx: extents [%lld, %lld] must be [%lld, %d]",
                  static_cast<long long>(args->topk_idx->shape[0]),
                  static_cast<long long>(args->topk_idx->shape[1]), static_cast<long long>(tokens),
                  static_cast<int>(config.num_topk));
        return D41F_ERR_SHAPE;
    }
    if (args->topk_weights->shape[0] != tokens || args->topk_weights->shape[1] != config.num_topk) {
        set_error("topk_weights: extents [%lld, %lld] must be [%lld, %d]",
                  static_cast<long long>(args->topk_weights->shape[0]),
                  static_cast<long long>(args->topk_weights->shape[1]),
                  static_cast<long long>(tokens), static_cast<int>(config.num_topk));
        return D41F_ERR_SHAPE;
    }

    const int32_t weight_dtype = with_sf ? D41F_DTYPE_FP8_E4M3 : D41F_DTYPE_BF16;
    if (args->l1_weights == nullptr || args->l2_weights == nullptr) {
        set_error("%s: descriptor is null",
                  args->l1_weights == nullptr ? "l1_weights" : "l2_weights");
        return D41F_ERR_INVALID;
    }
    /* The two weight kinds the checkpoint actually has (audit.rs:385-393): FP8
     * for the shared expert, packed FP4 for the routed ones. Anything else is
     * refused rather than read at the wrong width. */
    int32_t declared_weight_dtype = weight_dtype;
    if (with_sf && args->l1_weights->dtype == D41F_DTYPE_FP4) {
        declared_weight_dtype = D41F_DTYPE_FP4;
    }
    if (args->l1_weights->dtype != declared_weight_dtype) {
        set_error("l1_weights: dtype %d must be %d (fp8_e4m3) or %d (packed fp4, I8 payload "
                  "with the K extent halved)",
                  static_cast<int>(args->l1_weights->dtype), static_cast<int>(weight_dtype),
                  D41F_DTYPE_FP4);
        return D41F_ERR_UNSUPPORTED;
    }
    status = require_3d_contiguous(args->l1_weights, "l1_weights", declared_weight_dtype);
    if (status != D41F_OK) {
        return status;
    }
    status = require_3d_contiguous(args->l2_weights, "l2_weights", declared_weight_dtype);
    if (status != D41F_OK) {
        return status;
    }
    const int64_t experts_per_rank = config.num_experts / config.num_ranks;
    /* Last extent -> logical k: packed FP4 covers two k values per element. */
    const int64_t inter = logical_k(declared_weight_dtype, args->l2_weights->shape[2]);
    if (args->l1_weights->shape[0] != experts_per_rank || args->l2_weights->shape[0] != experts_per_rank) {
        set_error("l1_weights/l2_weights: %lld and %lld experts per rank, the sym_buffer was created "
                  "for %lld (num_experts %d / num_ranks %d)",
                  static_cast<long long>(args->l1_weights->shape[0]),
                  static_cast<long long>(args->l2_weights->shape[0]),
                  static_cast<long long>(experts_per_rank), static_cast<int>(config.num_experts),
                  static_cast<int>(config.num_ranks));
        return D41F_ERR_SHAPE;
    }
    if (args->l1_weights->shape[1] != 2 * inter ||
        logical_k(declared_weight_dtype, args->l1_weights->shape[2]) != hidden_size) {
        set_error("l1_weights: extents [%lld, %lld, %lld] must be [%lld, %lld, %lld]",
                  static_cast<long long>(args->l1_weights->shape[0]),
                  static_cast<long long>(args->l1_weights->shape[1]),
                  static_cast<long long>(args->l1_weights->shape[2]),
                  static_cast<long long>(experts_per_rank), static_cast<long long>(2 * inter),
                  static_cast<long long>(hidden_size));
        return D41F_ERR_SHAPE;
    }
    if (args->l2_weights->shape[1] != hidden_size) {
        set_error("l2_weights: hidden %lld must equal x's %lld",
                  static_cast<long long>(args->l2_weights->shape[1]),
                  static_cast<long long>(hidden_size));
        return D41F_ERR_SHAPE;
    }
    if (inter != config.intermediate_hidden) {
        set_error("l2_weights: intermediate %lld disagrees with the sym_buffer's %d",
                  static_cast<long long>(inter), static_cast<int>(config.intermediate_hidden));
        return D41F_ERR_SHAPE;
    }
    if ((args->shared_l1_weights == nullptr) != (args->shared_l2_weights == nullptr)) {
        set_error("%s: shared_l1_weights and shared_l2_weights must be present together",
                  args->shared_l1_weights == nullptr ? "shared_l2_weights" : "shared_l1_weights");
        return D41F_ERR_INVALID;
    }
    if ((args->shared_l1_weights != nullptr) != (config.num_shared_experts > 0)) {
        set_error("shared_l1_weights: %s but the sym_buffer was created with num_shared_experts %d",
                  args->shared_l1_weights != nullptr ? "present" : "absent",
                  static_cast<int>(config.num_shared_experts));
        return D41F_ERR_SHAPE;
    }
    if (args->shared_l1_weights != nullptr) {
        const int64_t shared_inter = inter * config.num_shared_experts;
        /* TWO-DIMENSIONAL. The vendor checks the shared weights with
         * check_weights_layout_2d (csrc/apis/mega_moe.hpp:211-212), which calls
         * get_logical_shape<2> for an unlocalized tensor, and get_shape asserts
         * `t.dim() == N` (csrc/utils/layout.hpp:51). Passing [1, 2SI, H] trips
         * that assert with the message "t.dim() == N" -- which does not say
         * which tensor or which rank. Only the routed weights carry the expert
         * axis; the shared expert is a plain (N, K) matrix. */
        status = require_2d(args->shared_l1_weights, "shared_l1_weights", weight_dtype);
        if (status != D41F_OK) {
            return status;
        }
        if (args->shared_l1_weights->ndim != 2) {
            set_error("shared_l1_weights: ndim %d must be 2 ([2*S*I, H]); the vendor's "
                      "check_weights_layout_2d asserts dim == 2 (mega_moe.hpp:211), unlike the "
                      "routed weights which carry the expert axis",
                      static_cast<int>(args->shared_l1_weights->ndim));
            return D41F_ERR_SHAPE;
        }
        status = require_2d(args->shared_l2_weights, "shared_l2_weights", weight_dtype);
        if (status != D41F_OK) {
            return status;
        }
        if (args->shared_l2_weights->ndim != 2) {
            set_error("shared_l2_weights: ndim %d must be 2 ([H, S*I])",
                      static_cast<int>(args->shared_l2_weights->ndim));
            return D41F_ERR_SHAPE;
        }
        /* The shared expert's tensor carries its own dtype, and logical_k is a
         * function of it: reading a packed-FP4 routed dtype against an FP8 shared
         * tensor reports a logical k that belongs to neither. */
        if (args->shared_l1_weights->shape[0] != 2 * shared_inter ||
            logical_k(args->shared_l1_weights->dtype,
                      args->shared_l1_weights->shape[1]) != hidden_size) {
            /* Print the logical K next to the declared width. A packed FP4 weight
             * declares half the logical K, so without it the message reads
             * "[512, 512] must be [512, 512]" - identical numbers for a real failure,
             * which happened while wiring the vision tower's norm. */
            set_error("shared_l1_weights: extents [%lld, %lld] (logical k %lld) must be "
                      "[%lld, %lld] (logical k %lld, dtype %d)",
                      static_cast<long long>(args->shared_l1_weights->shape[0]),
                      static_cast<long long>(args->shared_l1_weights->shape[1]),
                      static_cast<long long>(logical_k(args->shared_l1_weights->dtype,
                                       args->shared_l1_weights->shape[1])),
                      static_cast<long long>(2 * shared_inter),
                      static_cast<long long>(hidden_size),
                      static_cast<long long>(hidden_size),
                      static_cast<int>(declared_weight_dtype));
            return D41F_ERR_SHAPE;
        }
        if (args->shared_l2_weights->shape[0] != hidden_size ||
            logical_k(args->shared_l2_weights->dtype,
                      args->shared_l2_weights->shape[1]) != shared_inter) {
            set_error("shared_l2_weights: extents [%lld, %lld] must be [%lld, %lld]",
                      static_cast<long long>(args->shared_l2_weights->shape[0]),
                      static_cast<long long>(args->shared_l2_weights->shape[1]),
                      static_cast<long long>(hidden_size), static_cast<long long>(shared_inter));
            return D41F_ERR_SHAPE;
        }
    }
    if (args->rank_idx < 0 || args->rank_idx >= config.num_ranks) {
        set_error("rank_idx %d must be in [0, %d)", static_cast<int>(args->rank_idx),
                  static_cast<int>(config.num_ranks));
        return D41F_ERR_INVALID;
    }
    if (args->num_experts != config.num_experts) {
        set_error("num_experts %d disagrees with the sym_buffer's %d", static_cast<int>(args->num_experts),
                  static_cast<int>(config.num_experts));
        return D41F_ERR_SHAPE;
    }
    if (args->num_topk != config.num_topk) {
        set_error("num_topk %d disagrees with the sym_buffer's %d", static_cast<int>(args->num_topk),
                  static_cast<int>(config.num_topk));
        return D41F_ERR_SHAPE;
    }
    if (!(args->activation_clamp >= 0.0f) && args->activation_clamp != -1.0f) {
        set_error("activation_clamp %f must be >= 0, or exactly -1 for \"absent\"",
                  static_cast<double>(args->activation_clamp));
        return D41F_ERR_UNSUPPORTED;
    }
    status = require_2d(args->y, "y", D41F_DTYPE_BF16);
    if (status != D41F_OK) {
        return status;
    }
    if (args->y->shape[0] != tokens || args->y->shape[1] != hidden_size) {
        set_error("y: extents [%lld, %lld] must be [%lld, %lld]",
                  static_cast<long long>(args->y->shape[0]),
                  static_cast<long long>(args->y->shape[1]), static_cast<long long>(tokens),
                  static_cast<long long>(hidden_size));
        return D41F_ERR_SHAPE;
    }
    if (num_tokens != nullptr) {
        *num_tokens = tokens;
    }
    if (hidden != nullptr) {
        *hidden = hidden_size;
    }
    if (intermediate_hidden != nullptr) {
        *intermediate_hidden = inter;
    }
    if (num_experts_per_rank != nullptr) {
        *num_experts_per_rank = experts_per_rank;
    }
    return D41F_OK;
}

namespace {

/* UTCCP MN permutation of the weight scale factors, per 128-element atom:
 *   p(m) = (m & ~127) + (m & 31) * 4 + ((m >> 5) & 3)
 * The weight loader's arrangement stores the word for MN position m at slot p(m)
 * (`MegaMoeWeightSf::with_arrangement`, dsv41f-weights/src/moe_layout.rs), so
 * reading position m means reading slot p(m). This permutation is invisible to
 * every stride check, which is why it is stated in the header and pinned by the
 * loader's invariants; the oracle repeats the formula rather than assuming the
 * identity. */
int64_t utccp_slot(int64_t m) {
    /* `utccp_index` from dsv41f-weights/src/moe_layout.rs:293-295:
     *   utccp_index(m) = (m & ~127) + utccp_atom_index(m & 127)
     *   utccp_atom_index(r) = (r & 31) * 4 + ((r >> 5) & 3)
     * The block base matters: the atom index is defined on the 128-element
     * UTCCP atom, so dropping `m & ~127` folds every block onto the first one
     * and the map stops being injective for mn > 128. V4.1's mn are 2560 (L1)
     * and 5120 (L2), i.e. 20 and 40 blocks, so the omission would have
     * mis-scaled most of the weight table. */
    return (m & ~static_cast<int64_t>(127)) + ((m & 31) * 4 + ((m >> 5) & 3));
}

}  // namespace

static int32_t mega_moe_ref_impl(const d41f_mega_moe_args *args,
                                 const d41f_moe_weight_sf *weight_sf) {
    int64_t tokens = 0, hidden_size = 0, inter = 0, experts_per_rank = 0;
    const int32_t status = d41f_int_mega_moe_validate(args, &tokens, &hidden_size, &inter,
                                                      &experts_per_rank);
    if (status != D41F_OK) {
        return status;
    }
    const d41f_sym_buffer_config &config = args->sym_buffer->config;
    const bool with_sf = config.with_sf == 1;
    const d41f_tensor *l1_sf = weight_sf != nullptr ? weight_sf->l1_weights_sf : nullptr;
    const d41f_tensor *l2_sf = weight_sf != nullptr ? weight_sf->l2_weights_sf : nullptr;
    const d41f_tensor *shared_l1_sf =
        weight_sf != nullptr ? weight_sf->shared_l1_weights_sf : nullptr;
    const d41f_tensor *shared_l2_sf =
        weight_sf != nullptr ? weight_sf->shared_l2_weights_sf : nullptr;
    const bool has_clamp = args->activation_clamp >= 0.0f;
    const double clamp_value = has_clamp ? static_cast<double>(args->activation_clamp) : 0.0;
    const bool has_shared = config.num_shared_experts > 0;
    const int64_t shared_inter = inter * config.num_shared_experts;

    /* Dequantise the activation side once. */
    std::vector<float> x_all(static_cast<size_t>(tokens * hidden_size));
    if (with_sf) {
        const auto *x_data = static_cast<const uint8_t *>(args->x->data);
        const auto *sf = static_cast<const int32_t *>(args->x_sf->data);
        const int64_t groups = hidden_size / 32;
        for (int64_t t = 0; t < tokens; ++t) {
            for (int64_t k = 0; k < hidden_size; ++k) {
                /* SF is packed four-per-int32 along K (layout.hpp:136). */
                const int32_t packed = sf[t * (hidden_size / 128) + k / 128];
                const int shift = static_cast<int>((k / 32) % 4) * 8;
                const uint8_t exponent = static_cast<uint8_t>((packed >> shift) & 0xFF);
                const float scale = std::ldexp(1.0f, static_cast<int>(exponent) - 127);
                x_all[static_cast<size_t>(t * hidden_size + k)] =
                    e4m3_to_f32(x_data[t * hidden_size + k]) * scale;
            }
        }
        (void)groups;
    } else {
        const auto *x_data = static_cast<const uint16_t *>(args->x->data);
        for (int64_t index = 0; index < tokens * hidden_size; ++index) {
            x_all[static_cast<size_t>(index)] = bf16_to_f32(x_data[index]);
        }
    }

    /* A weight row as f32, on the fly: the oracle never materialises the whole
     * expert table. */
    /* 3-D weight element [expert, row, column]. The three strides matter: a
     * [E, 2I, H] tensor's stride[1] is H, not 1. */
    /* One ue8m0 exponent per 128 k values: four 32-value groups share a word,
     * group g = (k/32) % 4 sits in byte g. Verified against the 32-value
     * granularity of the recipe (d41f_abi_lib.h, "recipe"). */
    const auto read_sf = [&](const d41f_tensor *sf, int64_t expert, int64_t mn, int64_t column) {
        const int64_t sf_k = column / D41F_MOE_SF_K_VALUES_PER_WORD;
        const int64_t slot = utccp_slot(mn);
        const int64_t base = sf->ndim == 3 ? expert * sf->stride[0] : 0;
        const int64_t word_index = base + slot * sf->stride[sf->ndim - 2] +
                                   sf_k * sf->stride[sf->ndim - 1];
        const uint32_t word = static_cast<const uint32_t *>(sf->data)[word_index];
        const int group = static_cast<int>((column / 32) % 4);
        const uint8_t exponent = static_cast<uint8_t>((word >> (8 * group)) & 0xFFu);
        return std::ldexp(1.0f, static_cast<int>(exponent) - 127);
    };
    const auto read_weight = [&](const d41f_tensor *tensor, const d41f_tensor *sf, int64_t expert,
                                 int64_t row, int64_t column) {
        if (with_sf) {
            /* Packed FP4 puts two k values per byte, low nibble first
             * (cuda_fp4.h:63-71: x() is `__x & 0x0F`, "first fp4"). */
            const bool packed_fp4 = tensor->dtype == D41F_DTYPE_FP4;
            const int64_t element = packed_fp4 ? column / 2 : column;
            const int64_t index = tensor->ndim == 3
                                      ? expert * tensor->stride[0] + row * tensor->stride[1] + element
                                      : row * tensor->stride[0] + element;
            const uint8_t byte = static_cast<const uint8_t *>(tensor->data)[index];
            const double value = packed_fp4
                                     ? static_cast<double>((column % 2 == 0)
                                                               ? e2m1_to_f32(byte & 0x0F)
                                                               : e2m1_to_f32((byte >> 4) & 0x0F))
                                     : static_cast<double>(e4m3_to_f32(byte));
            /* The table is required on this path; the fp8 gate has already
             * refused a call without one. */
            const double scale =
                sf != nullptr ? static_cast<double>(read_sf(sf, expert, row, column)) : 1.0;
            return value * scale;
        }
        const int64_t index = tensor->ndim == 3
                                  ? expert * tensor->stride[0] + row * tensor->stride[1] + column
                                  : row * tensor->stride[0] + column;
        return static_cast<double>(bf16_to_f32(static_cast<const uint16_t *>(tensor->data)[index]));
    };
    const auto read_index = [&](const d41f_tensor *tensor, int64_t row, int64_t column) {
        return static_cast<int64_t *>(tensor->data)[row * tensor->stride[0] + column];
    };
    const auto read_float = [&](const d41f_tensor *tensor, int64_t row, int64_t column) {
        return static_cast<double>(static_cast<float *>(tensor->data)[row * tensor->stride[0] + column]);
    };

    /* swiglu: silu(gate) * up, both clamped to `activation_clamp` before the
     * activation (the vendor applies the clamp to the L1 output).
     *
     * The pair lives at rows `n` and `n + 8`, not at `i` and `width + i`: the MoE's
     * L1 weight is the vendor's gate/up interleave, `[g0..7, u0..7, g8..15, u8..15,
     * ...]` (`_interleave_weights` with gran 8, deep_gemm/mega/__init__.py:113-127,
     * applied by `transform_weights_for_mega_moe` at :155-176), because the kernel's
     * TMEM epilogue reads the data paths `n` and `n + 8` as one SwiGLU pair
     * (sm100_fp8_fp4_mega_moe.cuh:1066-1108). A caller that hands over the
     * checkpoint's `[w1 | w3]` stacking gets `silu(gate_i) * gate_{i+8}` here and
     * on the device, and a shape- and stride-identical table cannot tell the two
     * apart. */
    std::vector<double> act(static_cast<size_t>(inter > shared_inter ? inter : shared_inter));
    constexpr int64_t kGateUpGran = 8;
    const auto swiglu = [&](const d41f_tensor *weights, const d41f_tensor *sf, int64_t expert,
                            int64_t width, const float *token_row, double *out) {
        for (int64_t i = 0; i < width; ++i) {
            const int64_t gate_row = (i / kGateUpGran) * (2 * kGateUpGran) + (i % kGateUpGran);
            const int64_t up_row = gate_row + kGateUpGran;
            double gate_value = 0.0;
            double up_value = 0.0;
            for (int64_t k = 0; k < hidden_size; ++k) {
                const double activation = static_cast<double>(token_row[k]);
                gate_value += read_weight(weights, sf, expert, gate_row, k) * activation;
                up_value += read_weight(weights, sf, expert, up_row, k) * activation;
            }
            if (has_clamp) {
                gate_value = gate_value < clamp_value ? gate_value : clamp_value;
                up_value = up_value < clamp_value ? up_value : clamp_value;
            }
            out[i] = gate_value / (1.0 + std::exp(-gate_value)) * up_value;
        }
    };

    std::vector<double> accumulator(static_cast<size_t>(hidden_size));
    std::vector<double> hidden_out(static_cast<size_t>(inter));
    std::vector<double> shared_out(static_cast<size_t>(shared_inter > 0 ? shared_inter : 1));
    auto *y_data = static_cast<uint16_t *>(args->y->data);

    for (int64_t token = 0; token < tokens; ++token) {
        const float *token_row = x_all.data() + token * hidden_size;
        std::fill(accumulator.begin(), accumulator.end(), 0.0);
        for (int64_t slot = 0; slot < config.num_topk; ++slot) {
            const int64_t expert = read_index(args->topk_idx, token, slot);
            /* The gate emits -1 for "no expert" (a masked-out token). */
            if (expert < 0) {
                continue;
            }
            if (expert >= config.num_experts) {
                set_error("topk_idx[%lld][%lld] = %lld is outside [0, %d)", static_cast<long long>(token),
                          static_cast<long long>(slot), static_cast<long long>(expert),
                          static_cast<int>(config.num_experts));
                return D41F_ERR_SHAPE;
            }
            const int64_t local = expert % experts_per_rank;
            const double weight = read_float(args->topk_weights, token, slot);
            swiglu(args->l1_weights, l1_sf, local, inter, token_row, hidden_out.data());
            for (int64_t h = 0; h < hidden_size; ++h) {
                double value = 0.0;
                for (int64_t i = 0; i < inter; ++i) {
                    value += read_weight(args->l2_weights, l2_sf, local, h, i) *
                             hidden_out[static_cast<size_t>(i)];
                }
                accumulator[static_cast<size_t>(h)] += weight * value;
            }
        }
        if (has_shared) {
            /* The shared expert runs for every token and is not weighted. */
            swiglu(args->shared_l1_weights, shared_l1_sf, 0, shared_inter, token_row, shared_out.data());
            for (int64_t h = 0; h < hidden_size; ++h) {
                double value = 0.0;
                for (int64_t i = 0; i < shared_inter; ++i) {
                    value += read_weight(args->shared_l2_weights, shared_l2_sf, 0, h, i) *
                             shared_out[static_cast<size_t>(i)];
                }
                accumulator[static_cast<size_t>(h)] += value;
            }
        }
        for (int64_t h = 0; h < hidden_size; ++h) {
            y_data[token * args->y->stride[0] + h] =
                f32_to_bf16(static_cast<float>(accumulator[static_cast<size_t>(h)]));
        }
    }
    return D41F_OK;
}

/* The fp8/fp4 gate: every check the bf16 path makes, plus the weight scale factors
 * and the joint BLOCK_M. Separate from d41f_int_mega_moe_validate so that the
 * validated bf16 entry keeps its exact behaviour. */
extern "C" int32_t d41f_int_mega_moe_fp8_validate(const d41f_mega_moe_args *args,
                                                  const d41f_moe_weight_sf *weight_sf,
                                                  int64_t *num_tokens, int64_t *hidden,
                                                  int64_t *intermediate_hidden,
                                                  int64_t *num_experts_per_rank) {
    if (weight_sf == nullptr) {
        set_error("weight_sf: pointer is null; the fp8/fp4 path needs the weight scale "
                  "factors (d41f_mega_moe_fp8)");
        return D41F_ERR_INVALID;
    }
    int64_t tokens = 0, hidden_size = 0, inter = 0, experts_per_rank = 0;
    const int32_t status = d41f_int_mega_moe_validate(args, &tokens, &hidden_size, &inter,
                                                      &experts_per_rank);
    if (status != D41F_OK) {
        return status;
    }
    const d41f_sym_buffer_config &config = args->sym_buffer->config;
    if (config.with_sf != 1) {
        set_error("sym_buffer: with_sf is %d but d41f_mega_moe_fp8 needs an fp8/fp4 buffer "
                  "(with_sf = 1); the bf16 path is d41f_mega_moe",
                  static_cast<int>(config.with_sf));
        return D41F_ERR_UNSUPPORTED;
    }
    /* The scale factors belong to their weight: L1 is [E, 2I, H], L2 is [E, H, I]. */
    int32_t sf_status = require_routed_weight_sf(weight_sf->l1_weights_sf, "l1_weights_sf",
                                                 experts_per_rank, 2 * inter, hidden_size);
    if (sf_status != D41F_OK) {
        return sf_status;
    }
    sf_status = require_routed_weight_sf(weight_sf->l2_weights_sf, "l2_weights_sf",
                                         experts_per_rank, hidden_size, inter);
    if (sf_status != D41F_OK) {
        return sf_status;
    }
    if (config.num_shared_experts > 0) {
        sf_status = require_shared_weight_sf(weight_sf->shared_l1_weights_sf, "shared_l1_weights_sf",
                                             2 * inter * config.num_shared_experts, hidden_size);
        if (sf_status != D41F_OK) {
            return sf_status;
        }
        sf_status = require_shared_weight_sf(weight_sf->shared_l2_weights_sf, "shared_l2_weights_sf",
                                             hidden_size, inter * config.num_shared_experts);
        if (sf_status != D41F_OK) {
            return sf_status;
        }
    } else if (weight_sf->shared_l1_weights_sf != nullptr ||
               weight_sf->shared_l2_weights_sf != nullptr) {
        set_error("shared_l1_weights_sf: present but the symmetric buffer was created with "
                  "num_shared_experts 0");
        return D41F_ERR_SHAPE;
    }
    /* The joint BLOCK_M contract. The value is an input so that d41f_norm can be
     * handed the same number; recomputing it here is what makes the agreement
     * checkable rather than hoped for. */
    const int64_t expected_block_m =
        mega_moe_block_m(config.num_ranks, config.num_experts, config.num_topk, tokens);
    /* MoE tile skew: the heuristic sizes the tile for uniform routing. A caller whose routing is
     * skewed may pass the tile the same heuristic derives for `2 * tokens + 1` rows instead
     * (d41f_moe_block_m asked with that count); the kernel is then instantiated with the
     * caller's BLOCK_M (see mega_moe_fp8), so the pages and the kernel still agree. */
    const int64_t skewed_block_m =
        mega_moe_block_m(config.num_ranks, config.num_experts, config.num_topk, 2 * tokens + 1);
    if (weight_sf->block_m != expected_block_m && weight_sf->block_m != skewed_block_m) {
        set_error("block_m %d is neither the value the vendor heuristic derives for this call (%lld, "
                  "from num_ranks %d, num_experts %d, num_topk %d, num_tokens %lld) nor its skew "
                  "tile (%lld, the same heuristic at 2 * num_tokens + 1); "
                  "d41f_moe_block_m returns it and d41f_norm's shared_sf_block_m must be the same "
                  "number, otherwise the shared scale-factor pages are addressed with a different "
                  "BLOCK_M than the kernel reads them with",
                  static_cast<int>(weight_sf->block_m), static_cast<long long>(expected_block_m),
                  static_cast<int>(config.num_ranks), static_cast<int>(config.num_experts),
                  static_cast<int>(config.num_topk), static_cast<long long>(tokens),
                  static_cast<long long>(skewed_block_m));
        return D41F_ERR_SHAPE;
    }
    if (num_tokens != nullptr) {
        *num_tokens = tokens;
    }
    if (hidden != nullptr) {
        *hidden = hidden_size;
    }
    if (intermediate_hidden != nullptr) {
        *intermediate_hidden = inter;
    }
    if (num_experts_per_rank != nullptr) {
        *num_experts_per_rank = experts_per_rank;
    }
    return D41F_OK;
}

extern "C" int32_t d41f_mega_moe_ref(const d41f_mega_moe_args *args, void *stream) {
    (void)stream;
    /* The bf16 gate. A with_sf buffer is refused by name rather than served with
     * a silently unscaled weight read. */
    if (args != nullptr && args->sym_buffer != nullptr && args->sym_buffer->config.with_sf == 1) {
        set_error("sym_buffer: with_sf is 1, so this call has scale factors and belongs to "
                  "d41f_mega_moe_fp8 (and d41f_mega_moe_fp8_ref), not d41f_mega_moe_ref");
        return D41F_ERR_UNSUPPORTED;
    }
    return mega_moe_ref_impl(args, nullptr);
}

extern "C" int32_t d41f_mega_moe_fp8_ref(const d41f_mega_moe_args *args,
                                         const d41f_moe_weight_sf *weight_sf, void *stream) {
    (void)stream;
    const int32_t status =
        d41f_int_mega_moe_fp8_validate(args, weight_sf, nullptr, nullptr, nullptr, nullptr);
    if (status != D41F_OK) {
        return status;
    }
    return mega_moe_ref_impl(args, weight_sf);
}

#ifndef D41F_WITH_VENDOR
/* Vendor builds get these symbols from d41f_lib_vendor.cpp instead. The gate runs
 * first so the mock and vendor builds reject exactly the same calls, and only
 * then does the missing backend get reported. */
extern "C" const char *d41f_mla_original_owner(uint64_t *prefill, uint64_t *decode, uint64_t *sparse_without_lengths) {
    if (prefill) *prefill = 0;
    if (decode) *decode = 0;
    if (sparse_without_lengths) *sparse_without_lengths = 0;
    return nullptr;
}

extern "C" int32_t d41f_mla_prefill_fused(const d41f_mla_prefill_fused_args *args, void *stream) {
    (void)stream;
    const int32_t status = d41f_int_mla_prefill_validate(args, nullptr);
    if (status != D41F_OK) {
        return status;
    }
    set_error("mla prefill (fused norm+rope+attn+rope+cast) requires the vendor backend: build "
              "with DS41F_WITH_VENDOR=1 and link FlashMLA's fused_norm_rope_attn_rope_cast_fwd");
    return D41F_ERR_BACKEND;
}

extern "C" int32_t d41f_mla_prefill_fused_owned(
    const d41f_mla_prefill_fused_args *, void *, d41f_tensor[3], uint64_t *) {
    set_error("mla prefill owned context requires the vendor Torch backend");
    return D41F_ERR_BACKEND;
}

extern "C" int32_t d41f_mla_prefill_release_owned(uint64_t, void *) {
    set_error("mla prefill owned context requires the vendor Torch backend");
    return D41F_ERR_BACKEND;
}

extern "C" int32_t d41f_mla_decode_fused(const d41f_mla_decode_fused_args *args, void *stream) {
    (void)stream;
    const int32_t status = d41f_int_mla_decode_validate(args, nullptr);
    if (status != D41F_OK) {
        return status;
    }
    set_error("mla decode (fused norm+rope+attn+rope+cast) requires the vendor backend: build "
              "with DS41F_WITH_VENDOR=1 and link FlashMLA's fused_norm_rope_attn_rope_cast_decode");
    return D41F_ERR_BACKEND;
}
extern "C" int32_t d41f_mla_decode_fused_owned(
    const d41f_mla_decode_fused_args *, void *, int32_t, d41f_tensor[3], uint64_t *) {
    set_error("mla decode owned context requires the vendor Torch graph backend");
    return D41F_ERR_BACKEND;
}

extern "C" int32_t d41f_mla_decode_release_owned(uint64_t, void *) {
    set_error("mla decode owned context requires the vendor Torch graph backend");
    return D41F_ERR_BACKEND;
}
#endif
#ifndef D41F_WITH_VENDOR
/* Vendor builds get these symbols from d41f_lib_vendor.cpp instead. The gate
 * runs first, so a mock build rejects exactly what a vendor build rejects and
 * only a well-formed call reports the missing backend. */
extern "C" int32_t d41f_moe_gate(const d41f_moe_gate_args *args, void *stream) {
    (void)stream;
    const int32_t status = d41f_int_moe_gate_validate(args, nullptr, nullptr, nullptr, nullptr);
    if (status != D41F_OK) {
        return status;
    }
    set_error("moe gate requires the vendor backend: build with DS41F_WITH_VENDOR=1 and call "
              "d41f_backend_init first");
    return D41F_ERR_BACKEND;
}

extern "C" int32_t d41f_moe_gate_image(const d41f_moe_gate_args *args, const d41f_tensor *image_bias,
                                       const d41f_tensor *image_mask, void *stream) {
    (void)stream;
    if (!image_bias || !image_mask) return D41F_ERR_INVALID;
    const int32_t status = d41f_int_moe_gate_validate(args, nullptr, nullptr, nullptr, nullptr);
    if (status != D41F_OK) return status;
    return D41F_ERR_BACKEND;
}

extern "C" int32_t d41f_mega_moe(const d41f_mega_moe_args *args, void *stream) {
    (void)stream;
    const int32_t status = d41f_int_mega_moe_validate(args, nullptr, nullptr, nullptr, nullptr);
    if (status != D41F_OK) {
        return status;
    }
    if (args->sym_buffer->config.with_sf == 1) {
        set_error("sym_buffer: with_sf is 1, so this call belongs to d41f_mega_moe_fp8; the bf16 "
                  "entry never reads an fp8 buffer");
        return D41F_ERR_UNSUPPORTED;
    }
    set_error("mega_moe requires the vendor backend: build with DS41F_WITH_VENDOR=1 and call "
              "d41f_backend_init first");
    return D41F_ERR_BACKEND;
}

extern "C" int32_t d41f_mega_moe_fp8(const d41f_mega_moe_args *args,
                                     const d41f_moe_weight_sf *weight_sf, void *stream) {
    (void)stream;
    const int32_t status =
        d41f_int_mega_moe_fp8_validate(args, weight_sf, nullptr, nullptr, nullptr, nullptr);
    if (status != D41F_OK) {
        return status;
    }
    set_error("mega_moe (fp8/fp4) requires the vendor backend: build with DS41F_WITH_VENDOR=1 and "
              "call d41f_backend_init first");
    return D41F_ERR_BACKEND;
}
extern "C" int32_t d41f_mega_moe_fp8_direct_inputs(
    const d41f_mega_moe_args *, const d41f_moe_weight_sf *, void *) {
    set_error("MegaMoE direct inputs require the vendor Torch graph backend");
    return D41F_ERR_BACKEND;
}
extern "C" int32_t d41f_original_moe_eplb_step(
    d41f_tensor *, d41f_tensor *, int32_t, int64_t, float *, void *) {
    set_error("Original EPLB needs the vendor Torch backend");
    return D41F_ERR_BACKEND;
}
extern "C" int32_t d41f_original_moe_gate(
    const d41f_moe_gate_args *, const d41f_tensor *, const d41f_tensor *, const d41f_tensor *, void *) {
    set_error("Original MegaGate requires the vendor Torch backend");
    return D41F_ERR_BACKEND;
}
extern "C" int32_t d41f_original_sym_moe_shared_sf(
    const d41f_sym_buffer *, d41f_tensor *, void *) {
    set_error("Original shared MegaMoE SF requires the vendor Torch backend");
    return D41F_ERR_BACKEND;
}
extern "C" int32_t d41f_mega_moe_fp8_original_inputs(
    const d41f_mega_moe_args *, const d41f_moe_weight_sf *, const d41f_tensor *,
    const d41f_tensor *, void *) {
    set_error("Original MegaMoE inputs require the vendor Torch backend");
    return D41F_ERR_BACKEND;
}
#endif

// ===========================================================================
// Vision: the biased bf16 GEMM, and the missing aligner activation.
//
// Two host references and one shared gate each. The gates live here, in the
// always-compiled translation unit, so the mock stub, the host oracle and the
// vendor binding reject exactly the same calls (the block GEMM's rule).
//
// The bias epilogue's order is the whole point of the entry, so it is written
// once, here, and nowhere else:
//
//     d[i, j] = bf16_rne( double_sum_k(a[i, k] * b[j, k]) + bias[j] )
//
// The accumulator is double in the *oracle* only (the kernel accumulates in
// f32); the epilogue order -- bias on the accumulator, one rounding at the end
// -- is what the entry promises. `bias_is_added_before_the_bf16_rounding` in
// src/d41f_lib.rs is the red test for it.
//
// Upstream: vit.py:37-51 `_linear` (`torch.addmm(bias, x, w.T)` at :40) and
// mlp_projector.py:19,21 (`nn.GELU()`, approximate='none'). Contract:
// csrc/d41f_abi_lib.h.
// ===========================================================================

namespace {

// The f32 constant in ATen's calc_gelu for approximate='none': M_SQRT1_2.
constexpr float kGeluSqrtHalf = 0.70710678118654752440f;

int32_t require_bf16_descriptor(const d41f_tensor *tensor, const char *role) {
    if (tensor == nullptr) {
        set_error("%s: descriptor is null", role);
        return D41F_ERR_INVALID;
    }
    if (tensor->data == nullptr) {
        set_error("%s: data is null", role);
        return D41F_ERR_INVALID;
    }
    if (tensor->dtype != D41F_DTYPE_BF16) {
        set_error("%s: dtype %d must be bf16 (%d)", role, static_cast<int>(tensor->dtype),
                  D41F_DTYPE_BF16);
        return D41F_ERR_UNSUPPORTED;
    }
    return D41F_OK;
}

/* K-major, contiguous, exactly [rows, cols]. */
int32_t require_bf16_k_major(const d41f_tensor *tensor, const char *role, int64_t rows,
                             int64_t cols) {
    if (tensor->ndim != 2) {
        set_error("%s: rank %d must be 2", role, static_cast<int>(tensor->ndim));
        return D41F_ERR_SHAPE;
    }
    if (tensor->shape[0] != rows || tensor->shape[1] != cols) {
        set_error("%s: shape [%lld, %lld] must be [%lld, %lld]", role,
                  static_cast<long long>(tensor->shape[0]), static_cast<long long>(tensor->shape[1]),
                  static_cast<long long>(rows), static_cast<long long>(cols));
        return D41F_ERR_SHAPE;
    }
    if (tensor->stride[1] != 1 || tensor->stride[0] != cols) {
        set_error("%s: strides [%lld, %lld] must be K-major and contiguous ([%lld, 1])", role,
                  static_cast<long long>(tensor->stride[0]),
                  static_cast<long long>(tensor->stride[1]), static_cast<long long>(cols));
        return D41F_ERR_SHAPE;
    }
    return D41F_OK;
}

}  // namespace

extern "C" int32_t d41f_int_bf16_gemm_bias_validate(const d41f_tensor *a, const d41f_tensor *b,
                                                    const d41f_tensor *bias, const d41f_tensor *d,
                                                    int64_t *m, int64_t *n, int64_t *k) {
    int32_t status = require_bf16_descriptor(a, "a");
    if (status == D41F_OK) {
        status = require_bf16_descriptor(b, "b");
    }
    if (status == D41F_OK) {
        status = require_bf16_descriptor(d, "d");
    }
    if (status == D41F_OK && bias != nullptr) {
        status = require_bf16_descriptor(bias, "bias");
    }
    if (status != D41F_OK) {
        return status;
    }

    // Extents first, so a stride message never hides a shape disagreement.
    if (a->ndim != 2 || b->ndim != 2 || d->ndim != 2) {
        set_error("a/b/d: ranks %d/%d/%d must all be 2", static_cast<int>(a->ndim),
                  static_cast<int>(b->ndim), static_cast<int>(d->ndim));
        return D41F_ERR_SHAPE;
    }
    const int64_t rows = a->shape[0];
    const int64_t cols = b->shape[0];
    const int64_t depth = a->shape[1];
    if (b->shape[1] != depth) {
        set_error("a/b: K %lld must equal K %lld", static_cast<long long>(depth),
                  static_cast<long long>(b->shape[1]));
        return D41F_ERR_SHAPE;
    }
    if (d->shape[0] != rows || d->shape[1] != cols) {
        set_error("d: shape [%lld, %lld] must be [M, N] = [%lld, %lld]",
                  static_cast<long long>(d->shape[0]), static_cast<long long>(d->shape[1]),
                  static_cast<long long>(rows), static_cast<long long>(cols));
        return D41F_ERR_SHAPE;
    }
    if (rows < 0 || cols < 0 || depth < 0) {
        set_error("a/b/d: negative extent (M %lld, N %lld, K %lld)", static_cast<long long>(rows),
                  static_cast<long long>(cols), static_cast<long long>(depth));
        return D41F_ERR_INVALID;
    }
    if (bias != nullptr && (bias->ndim != 1 || bias->shape[0] != cols)) {
        set_error("bias: rank %d and extent %lld must be 1 and N = %lld",
                  static_cast<int>(bias->ndim), static_cast<long long>(bias->shape[0]),
                  static_cast<long long>(cols));
        return D41F_ERR_SHAPE;
    }
    if (bias != nullptr && bias->stride[0] != 1) {
        set_error("bias: stride[0] %lld must be 1", static_cast<long long>(bias->stride[0]));
        return D41F_ERR_SHAPE;
    }

    status = require_bf16_k_major(a, "a", rows, depth);
    if (status != D41F_OK) {
        return status;
    }
    status = require_bf16_k_major(b, "b", cols, depth);
    if (status != D41F_OK) {
        return status;
    }
    // d is N-major with tight rows: the result of torch.addmm (vit.py:40), which
    // is what the vision tower holds.
    if (d->stride[1] != 1 || d->stride[0] != cols) {
        set_error("d: strides [%lld, %lld] must be N-major and tight ([%lld, 1])",
                  static_cast<long long>(d->stride[0]), static_cast<long long>(d->stride[1]),
                  static_cast<long long>(cols));
        return D41F_ERR_SHAPE;
    }
    if (m != nullptr) {
        *m = rows;
    }
    if (n != nullptr) {
        *n = cols;
    }
    if (k != nullptr) {
        *k = depth;
    }
    return D41F_OK;
}

extern "C" int32_t d41f_gemm_nt_bf16_bias_ref(const d41f_tensor *a, const d41f_tensor *b,
                                              const d41f_tensor *bias, d41f_tensor *d,
                                              void *stream) {
    (void)stream;  // the oracle is host code; the stream is part of the ABI shape

    int64_t rows = 0;
    int64_t cols = 0;
    int64_t depth = 0;
    const int32_t status =
        d41f_int_bf16_gemm_bias_validate(a, b, bias, d, &rows, &cols, &depth);
    if (status != D41F_OK) {
        return status;
    }

    const auto *a_data = static_cast<const uint16_t *>(a->data);
    const auto *b_data = static_cast<const uint16_t *>(b->data);
    auto *d_data = static_cast<uint16_t *>(d->data);

    // The bias is widened exactly (bf16 -> f32 -> double loses nothing) and kept
    // aside: it is an epilogue operand, not part of the reduction.
    std::vector<double> bias_row(static_cast<size_t>(cols), 0.0);
    if (bias != nullptr) {
        const auto *bias_data = static_cast<const uint16_t *>(bias->data);
        for (int64_t j = 0; j < cols; ++j) {
            bias_row[static_cast<size_t>(j)] = static_cast<double>(bf16_to_f32(bias_data[j]));
        }
    }

    for (int64_t i = 0; i < rows; ++i) {
        const uint16_t *a_row = a_data + i * depth;
        for (int64_t j = 0; j < cols; ++j) {
            const uint16_t *b_row = b_data + j * depth;
            double accumulator = 0.0;
            for (int64_t t = 0; t < depth; ++t) {
                accumulator += static_cast<double>(bf16_to_f32(a_row[t])) *
                               static_cast<double>(bf16_to_f32(b_row[t]));
            }
            // The epilogue: bias on the accumulator, then exactly one rounding.
            accumulator += bias_row[static_cast<size_t>(j)];
            const uint16_t bits = f32_to_bf16(static_cast<float>(accumulator));
            d_data[i * d->stride[0] + j * d->stride[1]] = bits;
        }
    }
    return D41F_OK;
}

extern "C" int32_t d41f_int_gelu_validate(const d41f_tensor *x, const d41f_tensor *y,
                                          int64_t *count) {
    int32_t status = require_bf16_descriptor(x, "x");
    if (status == D41F_OK) {
        status = require_bf16_descriptor(y, "y");
    }
    if (status != D41F_OK) {
        return status;
    }
    if (x->data == y->data) {
        set_error("gelu: x and y alias; the entry is out of place (nn.GELU is too)");
        return D41F_ERR_INVALID;
    }
    if (x->ndim != y->ndim || x->ndim < 1 || x->ndim > 4) {
        set_error("gelu: ranks %d/%d must be equal and in 1..4", static_cast<int>(x->ndim),
                  static_cast<int>(y->ndim));
        return D41F_ERR_SHAPE;
    }
    int64_t elements = 1;
    int64_t expected_stride = 1;
    for (int32_t dim = x->ndim - 1; dim >= 0; --dim) {
        if (x->shape[dim] != y->shape[dim]) {
            set_error("gelu: y extent %lld at dim %d must equal x extent %lld",
                      static_cast<long long>(y->shape[dim]), static_cast<int>(dim),
                      static_cast<long long>(x->shape[dim]));
            return D41F_ERR_SHAPE;
        }
        if (x->shape[dim] < 0) {
            set_error("gelu: negative extent %lld at dim %d",
                      static_cast<long long>(x->shape[dim]), static_cast<int>(dim));
            return D41F_ERR_INVALID;
        }
        if (x->stride[dim] != expected_stride || y->stride[dim] != expected_stride) {
            set_error("gelu: strides at dim %d are %lld/%lld, contiguous needs %lld",
                      static_cast<int>(dim), static_cast<long long>(x->stride[dim]),
                      static_cast<long long>(y->stride[dim]),
                      static_cast<long long>(expected_stride));
            return D41F_ERR_SHAPE;
        }
        elements *= x->shape[dim];
        expected_stride *= x->shape[dim];
    }
    if (count != nullptr) {
        *count = elements;
    }
    return D41F_OK;
}

extern "C" int32_t d41f_gelu_ref(const d41f_tensor *x, d41f_tensor *y, void *stream) {
    (void)stream;

    int64_t count = 0;
    const int32_t status = d41f_int_gelu_validate(x, y, &count);
    if (status != D41F_OK) {
        return status;
    }

    const auto *src = static_cast<const uint16_t *>(x->data);
    auto *dst = static_cast<uint16_t *>(y->data);
    for (int64_t index = 0; index < count; ++index) {
        const float value = bf16_to_f32(src[index]);
        // ATen's calc_gelu for approximate='none', in f32, same order:
        // (x * 0.5) * (1 + erf(x * M_SQRT1_2)).
        //
        // `::erff` is explicit on purpose: this reference has to sit on the same
        // path the device takes (f32 opmath, f32 erf, one bf16 rounding). A
        // double-precision erf here would make the reference *more* accurate than
        // ATen, and the gate exists to align with ATen, not with mathematics --
        // it also moves 564 of the 4096 sweep elements of the device-test fixture, all
        // in the `1 + erf` cancellation tail, which would be an artefact of the
        // reference rather than a device difference.
        const float activated = (value * 0.5f) * (1.0f + ::erff(value * kGeluSqrtHalf));
        dst[index] = f32_to_bf16(activated);
    }
    return D41F_OK;
}

#ifndef D41F_WITH_VENDOR
/* Vendor builds get these symbols from d41f_lib_vendor.cpp instead. The gate runs
 * first, so the mock and vendor builds agree on every rejection; only a
 * well-formed call reaches the difference, which is that a non-NULL bias needs a
 * device backend (ATen's addmm) the mock build does not have. */
extern "C" int32_t d41f_gemm_nt_bf16_bias(const d41f_tensor *a, const d41f_tensor *b,
                                          const d41f_tensor *bias, d41f_tensor *d, void *stream) {
    const int32_t status = d41f_int_bf16_gemm_bias_validate(a, b, bias, d, nullptr, nullptr, nullptr);
    if (status != D41F_OK) {
        return status;
    }
    if (bias != nullptr) {
        set_error("bf16 gemm with bias requires the vendor backend: build with DS41F_WITH_VENDOR=1 "
                  "and call d41f_backend_init first (the host reference is "
                  "d41f_gemm_nt_bf16_bias_ref)");
        return D41F_ERR_BACKEND;
    }
    // bias == NULL is the existing entry, by call.
    return d41f_gemm_nt_bf16(a, b, d, stream);
}

extern "C" int32_t d41f_gelu(const d41f_tensor *x, d41f_tensor *y, void *stream) {
    (void)stream;
    const int32_t status = d41f_int_gelu_validate(x, y, nullptr);
    if (status != D41F_OK) {
        return status;
    }
    set_error("gelu requires the vendor backend: build with DS41F_WITH_VENDOR=1 and call "
              "d41f_backend_init first (the host reference is d41f_gelu_ref)");
    return D41F_ERR_BACKEND;
}
#endif

// ===========================================================================
// The mHC prenorm GEMM.
//
// Upstream: mhc_ops.py:105-118 calls `deep_gemm.tf32_hc_prenorm_gemm(a, fn, ...,
// num_splits=16)` and hands the result to `mhc_reduce_partials_and_rmsnorm`
// (mHC entry 6, csrc/mhc_ops.cpp). The vendor contract is
// vendor/DeepGEMM/csrc/apis/hyperconnection.hpp:10-51; the arithmetic is in
// deep_gemm/include/deep_gemm/impls/sm{90,100}_tf32_hc_prenorm_gemm.cuh. This
// block is the always-compiled half: one argument gate (called by the vendor
// binding too, so the accept set cannot differ) and the host oracle.
//
// Why the split count and the layout are arguments rather than constants: the
// consumer's epilogue only ever ADDS the partials up, so a producer and a
// consumer that disagree about either one produce a plausible-looking number
// from the wrong summation tree. They are checked against the declared extents
// here, before the first write.
// ===========================================================================

namespace {

// One dense f32 output: exact rank, exact extents, exact (contiguous) strides.
// The mHC consumer's tensors are contiguous, and the vendor requires a
// contiguous batch (`major_check<kRequireContiguousBatch>`), so a padded output
// is a caller bug rather than a layout choice.
int32_t require_dense_f32(const d41f_tensor *tensor, const char *role, int32_t rank,
                          const int64_t *extents, const int64_t *strides) {
    if (tensor == nullptr) {
        set_error("%s: descriptor is null", role);
        return D41F_ERR_INVALID;
    }
    if (tensor->ndim != rank) {
        set_error("%s: expected %d-D, got ndim %d", role, static_cast<int>(rank),
                  static_cast<int>(tensor->ndim));
        return D41F_ERR_SHAPE;
    }
    if (tensor->data == nullptr) {
        set_error("%s: data is null", role);
        return D41F_ERR_INVALID;
    }
    if (tensor->dtype != D41F_DTYPE_F32) {
        set_error("%s: dtype %d is not %d (f32)", role, static_cast<int>(tensor->dtype),
                  D41F_DTYPE_F32);
        return D41F_ERR_UNSUPPORTED;
    }
    for (int32_t i = 0; i < rank; ++i) {
        if (tensor->shape[i] != extents[i]) {
            set_error("%s: extent %d is %lld, expected %lld", role, static_cast<int>(i),
                      static_cast<long long>(tensor->shape[i]),
                      static_cast<long long>(extents[i]));
            return D41F_ERR_SHAPE;
        }
    }
    for (int32_t i = 0; i < rank; ++i) {
        if (tensor->stride[i] != strides[i]) {
            set_error("%s: stride %d is %lld, expected %lld (dense row-major)", role,
                      static_cast<int>(i), static_cast<long long>(tensor->stride[i]),
                      static_cast<long long>(strides[i]));
            return D41F_ERR_SHAPE;
        }
    }
    return D41F_OK;
}

/* The tf32 quantization of the f32 `fn` operand -- the arithmetic the vendor
 * kernel actually performs on it, and therefore part of the oracle's contract.
 *
 * Why TRUNCATION is the rule: the sm100/sm90 kernels stage `fn` with a TMA copy
 * straight into shared memory as raw 32-bit values
 * (csrc/jit_kernels/impls/sm{90,100}_tf32_hc_prenorm_gemm.hpp build the B
 * descriptor from the f32 tensor; the .cuh never converts B) and hand that
 * shared-memory tile to `SM100_MMA_TF32_TS` / the sm90 GMMA as a tf32 operand.
 * A tf32 operand is a 32-bit slot whose low 13 mantissa bits the tensor core
 * ignores, so the effective multiplier is `bits & 0xffffe000`. There is no
 * `cvt.rn.tf32.f32` (or any other conversion) anywhere in that path: CUTLASS
 * ships the converter (cutlass/numeric_conversion.h:610-637,
 * `NumericConverter<tfloat32_t, float, round_to_nearest>`) precisely because
 * software that *wants* rounding has to apply it before staging.
 *
 * The A operand needs no quantization: it is bf16 (8 mantissa bits) widened to
 * f32 exactly, which is already representable in tf32's 10 bits.
 *
 * NaN/Inf are passed through unchanged so that masking cannot turn a NaN with a
 * low mantissa bit into an infinity. Every value a caller can sensibly pass
 * here is finite (the sandbox and the device-test fixtures both are). */
float tf32_truncate(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7f800000u) != 0x7f800000u) {
        bits &= 0xffffe000u;
    }
    float result = 0.0f;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

/* The other candidate rule, spelled exactly as CUTLASS's
 * `NumericConverter<tfloat32_t, float, round_to_nearest>` software fallback:
 * round to nearest, ties to even, on the 13-bit boundary, then drop the bits.
 * Exposed only through the diagnostic oracle below, so a device run can say
 * which of the two rules the hardware applies instead of guessing. */
float tf32_round_to_nearest(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7f800000u) != 0x7f800000u) {
        const bool mantissa_bit = (bits & (1u << 13)) != 0u;
        const bool round_bit = (bits & (1u << 12)) != 0u;
        const bool sticky_bit = (bits & ((1u << 12) - 1u)) != 0u;
        if ((round_bit && sticky_bit) || (round_bit && mantissa_bit)) {
            bits += (1u << 13);
        }
        bits &= 0xffffe000u;
    }
    float result = 0.0f;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

float hc_prenorm_quantize(float value, int32_t tf32_rounding) {
    return tf32_rounding == D41F_HC_TF32_ROUND_NEAREST ? tf32_round_to_nearest(value)
                                                       : tf32_truncate(value);
}

}  // namespace

extern "C" int32_t d41f_int_hc_prenorm_gemm_validate(
    const d41f_tensor *a, const d41f_tensor *fn, const d41f_tensor *out_mul_splitted,
    const d41f_tensor *sqrsum_splitted, int32_t num_splits, int32_t splits_layout,
    int64_t *tokens, int64_t *cols, int64_t *depth) {
    // The two convention words come first, exactly like the FP8 GEMM's recipe:
    // a caller that split at another count, or that names another layout, must
    // be told that rather than have the request read as a shape error.
    if (splits_layout != D41F_HC_SPLITS_LAYOUT_SMN && splits_layout != D41F_HC_SPLITS_LAYOUT_SM1N) {
        set_error("hc prenorm gemm: splits_layout %d is neither %d (partials [S, tokens, cols], "
                  "sqrsum [S, tokens]) nor %d (partials [S, tokens, 1, cols], sqrsum "
                  "[S, tokens, 1])",
                  static_cast<int>(splits_layout), D41F_HC_SPLITS_LAYOUT_SMN,
                  D41F_HC_SPLITS_LAYOUT_SM1N);
        return D41F_ERR_UNSUPPORTED;
    }
    if (num_splits < 1) {
        set_error("hc prenorm gemm: num_splits %d must be at least 1", static_cast<int>(num_splits));
        return D41F_ERR_SHAPE;
    }

    int32_t status = require_2d(a, "a", D41F_DTYPE_BF16);
    if (status != D41F_OK) {
        return status;
    }
    status = require_2d(fn, "fn", D41F_DTYPE_F32);
    if (status != D41F_OK) {
        return status;
    }
    if (a->shape[1] != fn->shape[1]) {
        set_error("hc prenorm gemm: K mismatch, a is [%lld, %lld] and fn is [%lld, %lld]",
                  static_cast<long long>(a->shape[0]), static_cast<long long>(a->shape[1]),
                  static_cast<long long>(fn->shape[0]), static_cast<long long>(fn->shape[1]));
        return D41F_ERR_SHAPE;
    }
    const int64_t rows = a->shape[0];
    const int64_t width = fn->shape[0];
    const int64_t depth_ = a->shape[1];

    // cols is the vendor's `n`. sm100 asserts `n <= 128 and n % 8 == 0`, sm90
    // `n <= 32 and n % 8 == 0`; this entry promises only the intersection, so a
    // 64-column call fails here with the reason instead of on an sm90 device.
    if (width % 8 != 0 || width > 32) {
        set_error("hc prenorm gemm: cols %lld must be a multiple of 8 and at most 32 (the "
                  "intersection of the vendor's sm90 and sm100 asserts; V4.1 needs 24)",
                  static_cast<long long>(width));
        return D41F_ERR_SHAPE;
    }

    // The K partition: whole 64-element blocks, shared evenly. See the block
    // comment in d41f_abi_lib.h for why a remainder partition is rejected.
    if (depth_ % D41F_HC_PRENORM_K_BLOCK != 0) {
        set_error("hc prenorm gemm: K %lld is not a multiple of the vendor's %d-element block_k",
                  static_cast<long long>(depth_), D41F_HC_PRENORM_K_BLOCK);
        return D41F_ERR_SHAPE;
    }
    const int64_t blocks = depth_ / D41F_HC_PRENORM_K_BLOCK;
    if (blocks % num_splits != 0) {
        set_error("hc prenorm gemm: K %lld is %lld blocks of %d, which does not divide evenly "
                  "into num_splits %d (each split must cover the same number of K blocks)",
                  static_cast<long long>(depth_), static_cast<long long>(blocks),
                  D41F_HC_PRENORM_K_BLOCK, static_cast<int>(num_splits));
        return D41F_ERR_SHAPE;
    }

    const int64_t splits = num_splits;
    const int64_t split_stride = rows * width;
    const bool sm1n = splits_layout == D41F_HC_SPLITS_LAYOUT_SM1N;
    /* OM_1N names the consumer's unit extent; the two spellings describe the
     * same dense bytes, so the strides differ only where the extra 1 sits. */
    const int64_t om_extents[4] = {splits, rows, sm1n ? 1 : width, width};
    const int64_t om_strides[4] = {split_stride, width, sm1n ? width : 1, 1};
    const int64_t ss_extents[4] = {splits, rows, 1, 0};
    const int64_t ss_strides[4] = {rows, 1, 1, 0};
    status = require_dense_f32(out_mul_splitted, "out_mul_splitted", sm1n ? 4 : 3, om_extents,
                              om_strides);
    if (status != D41F_OK) {
        return status;
    }
    status = require_dense_f32(sqrsum_splitted, "sqrsum_splitted", sm1n ? 3 : 2, ss_extents,
                              ss_strides);
    if (status != D41F_OK) {
        return status;
    }

    if (tokens != nullptr) {
        *tokens = rows;
    }
    if (cols != nullptr) {
        *cols = width;
    }
    if (depth != nullptr) {
        *depth = depth_;
    }
    return D41F_OK;
}

namespace {

int32_t hc_prenorm_ref_body(const d41f_tensor *a, const d41f_tensor *fn,
                            d41f_tensor *out_mul_splitted, d41f_tensor *sqrsum_splitted,
                            int32_t num_splits, int32_t splits_layout, int32_t tf32_rounding) {
    int64_t rows = 0;
    int64_t width = 0;
    int64_t depth = 0;
    const int32_t status = d41f_int_hc_prenorm_gemm_validate(
        a, fn, out_mul_splitted, sqrsum_splitted, num_splits, splits_layout, &rows, &width,
        &depth);
    if (status != D41F_OK) {
        return status;
    }

    const auto *a_data = static_cast<const uint16_t *>(a->data);
    const auto *fn_data = static_cast<const float *>(fn->data);
    float *partials = static_cast<float *>(out_mul_splitted->data);
    float *sqrsum = static_cast<float *>(sqrsum_splitted->data);
    const int64_t inner_stride = out_mul_splitted->stride[out_mul_splitted->ndim - 1];
    const int64_t per_split = depth / num_splits;

    // A's rows are widened once per (split, token) and reused across the 24 fn
    // rows. `fn` is quantized to tf32 first (see tf32_truncate above); the
    // accumulation is then double and each partial gets exactly one f32
    // rounding, so a parity tolerance covers only the device's f32 association,
    // never the operand quantization.
    std::vector<double> a_values(static_cast<size_t>(per_split));
    for (int64_t s = 0; s < num_splits; ++s) {
        const int64_t k_begin = s * per_split;
        for (int64_t t = 0; t < rows; ++t) {
            const uint16_t *a_row = a_data + t * a->stride[0] + k_begin;
            double sum_of_squares = 0.0;
            for (int64_t kk = 0; kk < per_split; ++kk) {
                const double value = static_cast<double>(bf16_to_f32(a_row[kk]));
                a_values[static_cast<size_t>(kk)] = value;
                sum_of_squares += value * value;
            }
            sqrsum[s * sqrsum_splitted->stride[0] + t * sqrsum_splitted->stride[1]] =
                static_cast<float>(sum_of_squares);
            for (int64_t c = 0; c < width; ++c) {
                const float *fn_row = fn_data + c * fn->stride[0] + k_begin;
                double accumulator = 0.0;
                for (int64_t kk = 0; kk < per_split; ++kk) {
                    accumulator += a_values[static_cast<size_t>(kk)] *
                                   static_cast<double>(hc_prenorm_quantize(fn_row[kk],
                                                                           tf32_rounding));
                }
                partials[s * out_mul_splitted->stride[0] + t * out_mul_splitted->stride[1] +
                         c * inner_stride] = static_cast<float>(accumulator);
            }
        }
    }
    return D41F_OK;
}

}  // namespace

extern "C" int32_t d41f_hc_prenorm_gemm_ref(const d41f_tensor *a, const d41f_tensor *fn,
                                            d41f_tensor *out_mul_splitted,
                                            d41f_tensor *sqrsum_splitted, int32_t num_splits,
                                            int32_t splits_layout, void *stream) {
    (void)stream;  // the oracle is host code; the stream is part of the ABI shape
    return hc_prenorm_ref_body(a, fn, out_mul_splitted, sqrsum_splitted, num_splits,
                               splits_layout, D41F_HC_TF32_TRUNCATE);
}

/* Diagnostic oracle: the same body with the tf32 rule selected. Declared in
 * d41f_abi_lib.h next to the validate gate; the on-device parity test is its only
 * caller, so the ABI surface keeps a single oracle semantics (truncation). */
extern "C" int32_t d41f_int_hc_prenorm_gemm_ref_rounding(
    const d41f_tensor *a, const d41f_tensor *fn, d41f_tensor *out_mul_splitted,
    d41f_tensor *sqrsum_splitted, int32_t num_splits, int32_t splits_layout,
    int32_t tf32_rounding, void *stream) {
    (void)stream;
    if (tf32_rounding != D41F_HC_TF32_TRUNCATE && tf32_rounding != D41F_HC_TF32_ROUND_NEAREST) {
        set_error("hc prenorm gemm oracle: tf32_rounding %d is neither %d (truncate) nor %d "
                  "(round to nearest even)",
                  static_cast<int>(tf32_rounding), D41F_HC_TF32_TRUNCATE,
                  D41F_HC_TF32_ROUND_NEAREST);
        return D41F_ERR_UNSUPPORTED;
    }
    return hc_prenorm_ref_body(a, fn, out_mul_splitted, sqrsum_splitted, num_splits,
                               splits_layout, tf32_rounding);
}

#ifndef D41F_WITH_VENDOR
/* Vendor builds get this symbol from d41f_lib_vendor.cpp instead. The gate runs
 * first, so the mock and vendor builds reject exactly the same calls, and only
 * then does the missing backend get reported. */
extern "C" int32_t d41f_hc_prenorm_gemm(const d41f_tensor *a, const d41f_tensor *fn,
                                        d41f_tensor *out_mul_splitted,
                                        d41f_tensor *sqrsum_splitted, int32_t num_splits,
                                        int32_t splits_layout, void *stream) {
    (void)stream;
    const int32_t status = d41f_int_hc_prenorm_gemm_validate(
        a, fn, out_mul_splitted, sqrsum_splitted, num_splits, splits_layout, nullptr, nullptr,
        nullptr);
    if (status != D41F_OK) {
        return status;
    }
    set_error("hc prenorm gemm requires the vendor backend: build with DS41F_WITH_VENDOR=1 and "
              "call d41f_backend_init first (the host reference is d41f_hc_prenorm_gemm_ref)");
    return D41F_ERR_BACKEND;
}
#endif

// ===========================================================================
// The WV einsum, `fp8_einsum("bhr,hdr->bhd")`.
//
// Upstream: deepinfer/model_executor/models/v4_modules/attn.py:215-221, inside
// `_wv_and_o_proj` (:191-225). The operands are the fused attention's per-32 fp8
// context (the FlashMLA entry above emits it: out_fp8 [tokens, n_wv_group,
// wv_group_size*d_v] plus a packed-ue8m0 out_sf) and the WV weight, which the
// loader already viewed as [n_wv_group, o_head_dim, wv_group_size*d_v] and whose
// scale factors went through `transform_sf_into_required_layout(recipe=(1,1,32),
// is_sfa=False)` (attn.py:136-143). The output is the FP8 pair (attn.py:204-212).
//
// Contract: csrc/d41f_abi_lib.h.
// This file holds:
//   1. `d41f_int_fp8_einsum_validate`, the one gate both paths call;
//   2. `d41f_fp8_einsum_ref`, the oracle: exact dequantisation of both operands,
//      a double-precision contraction, then the vendor epilogue's own two steps
//      (round the accumulator to bf16, then quantise per 32 with the ue8m0 rule).
//
// Where the oracle differs from the tensor core, stated once, here:
//   - operand values: none. e4m3 decodes exactly and every ue8m0 scale is a
//     power of two, so the dequantised operands are exact in double;
//   - the product: exact in both (e4m3 x e4m3 has 7 significant bits, and the
//     power-of-two scale keeps it exact);
//   - the sum: the kernel accumulates the K = r products in f32, in its own
//     (hardware) order; the oracle sums in double and rounds once to f32. That
//     is the only value-level difference, and it is a few f32 ulps;
//   - there is NO truncation step in this path (unlike the tf32 prenorm GEMM,
//     where the tensor core drops the low 13 mantissa bits of an f32 operand).
//     e4m3 operands are exact in the MMA, the accumulator rounds to nearest, and
//     the only exponent rounding is the OUTPUT scale's ceil, which the oracle
//     reproduces bit for bit (math.cuh:120-145);
//   - the epilogue rounds the f32 accumulator to bf16 BEFORE choosing the output
//     scale and quantising (epilogue/operators.cuh:158-160). The oracle does the
//     same, because a model that quantises the f32 value directly can land one
//     e4m3 code away for small elements.
// ===========================================================================

namespace {

constexpr int64_t kEinsumSfGran = 32;      // one ue8m0 byte per 32 r values
constexpr int64_t kEinsumSfPerWord = 4;    // four ue8m0 bytes per int32 word
constexpr int64_t kEinsumKvGranBytes = 128;  // 4 words: r and h*d must be 128-aligned

int64_t einsum_align4(int64_t value) {
    return (value + 3) / 4 * 4;
}

// DeepGEMM's `get_ue8m0_sf_exp` for a bf16 input (math.cuh:120-145): the biased
// exponent of the smallest power of two >= amax / 448, floored at 2^-22 (0x69)
// for an all-zero block. The bit arithmetic is the vendor's, not a re-derivation:
// kMantissaBits = 7, kMantissaMask = 0x7F, kQuantMaxMantissa = 0x60 (1.75),
// kQuantMaxExponent = 8 (448 = 1.75 * 2^8), kMinSFExponent = 105.
uint32_t einsum_ue8m0_exponent(float amax) {
    const uint16_t bits = f32_to_bf16(std::fabs(amax));
    const uint32_t rounded = (static_cast<uint32_t>(bits) + (0x7Fu - 0x60u)) >> 7;
    return std::max(rounded, 105u + 8u) - 8u;
}

int32_t einsum_require(const d41f_tensor *tensor, const char *role, int64_t ndim, int32_t dtype) {
    if (tensor == nullptr) {
        set_error("%s: descriptor is null", role);
        return D41F_ERR_INVALID;
    }
    const int32_t status = d41f_check_tensor(tensor);
    if (status != D41F_OK) {
        set_error("%s: %s", role, d41f_last_error());
        return status;
    }
    if (tensor->ndim != ndim) {
        set_error("%s: expected %lld-D, got ndim %lld", role, static_cast<long long>(ndim),
                  static_cast<long long>(tensor->ndim));
        return D41F_ERR_SHAPE;
    }
    if (tensor->dtype != dtype) {
        set_error("%s: dtype %d is not %d", role, static_cast<int>(tensor->dtype),
                  static_cast<int>(dtype));
        return D41F_ERR_UNSUPPORTED;
    }
    return D41F_OK;
}

int32_t einsum_require_extent(const d41f_tensor *tensor, const char *role, int64_t dim,
                              int64_t expected) {
    if (tensor->shape[dim] != expected) {
        set_error("%s: extent[%lld] is %lld, expected %lld", role, static_cast<long long>(dim),
                  static_cast<long long>(tensor->shape[dim]), static_cast<long long>(expected));
        return D41F_ERR_SHAPE;
    }
    return D41F_OK;
}

}  // namespace

extern "C" int32_t d41f_int_fp8_einsum_validate(const d41f_fp8_einsum_args *args,
                                                int64_t *tokens, int64_t *n_wv_group,
                                                int64_t *out_dim, int64_t *contract_dim) {
    if (args == nullptr) {
        set_error("fp8 einsum: args is null");
        return D41F_ERR_INVALID;
    }

    // The layout comes first: a caller that reached for another vendor
    // expression must be told that, not handed a shape error from an expression
    // it did not ask for.
    if (args->layout == D41F_EINSUM_LAYOUT_BMK_BNK_MN ||
        args->layout == D41F_EINSUM_LAYOUT_BHD_HDR_BHR) {
        set_error("fp8 einsum: layout %d is \"%s\", not the layer's \"bhr,hdr->bhd\" "
                  "(recipe/layout are explicit so this cannot be reinterpreted)",
                  static_cast<int>(args->layout),
                  args->layout == D41F_EINSUM_LAYOUT_BMK_BNK_MN ? "bmk,bnk->mn" : "bhd,hdr->bhr");
        return D41F_ERR_UNSUPPORTED;
    }
    if (args->layout != D41F_EINSUM_LAYOUT_BHR_HDR_BHD) {
        set_error("fp8 einsum: layout %d is neither %d (bhr,hdr->bhd), %d (bmk,bnk->mn) nor "
                  "%d (bhd,hdr->bhr)",
                  static_cast<int>(args->layout), D41F_EINSUM_LAYOUT_BHR_HDR_BHD,
                  D41F_EINSUM_LAYOUT_BMK_BNK_MN, D41F_EINSUM_LAYOUT_BHD_HDR_BHR);
        return D41F_ERR_UNSUPPORTED;
    }

    // Recipe second, for the reason the block GEMM's gate documents: the
    // operators are already post-transform int32 SFs, so gran_mn = gran_k = 1 is the only triple the
    // kernel can read here, and a (1, 128, 128) caller must hear "recipe", not
    // "shape".
    if (args->recipe_gran_mn_a != 1 || args->recipe_gran_mn_b != 1 ||
        args->recipe_gran_k != static_cast<int32_t>(kEinsumSfGran)) {
        set_error("fp8 einsum: recipe (%d, %d, %d) is not (1, 1, %d); the operands are packed "
                  "per-row ue8m0 scale factors (attn.py:215-221 passes recipe=(1, 1, gran))",
                  static_cast<int>(args->recipe_gran_mn_a),
                  static_cast<int>(args->recipe_gran_mn_b),
                  static_cast<int>(args->recipe_gran_k), static_cast<int>(kEinsumSfGran));
        return D41F_ERR_UNSUPPORTED;
    }

    int32_t status = einsum_require(args->a, "a", 3, D41F_DTYPE_FP8_E4M3);
    if (status != D41F_OK) return status;
    status = einsum_require(args->b, "b", 3, D41F_DTYPE_FP8_E4M3);
    if (status != D41F_OK) return status;
    status = einsum_require(args->d, "d", 3, D41F_DTYPE_FP8_E4M3);
    if (status != D41F_OK) return status;
    status = einsum_require(args->sfa, "sfa", 3, D41F_DTYPE_I32);
    if (status != D41F_OK) return status;
    status = einsum_require(args->sfb, "sfb", 3, D41F_DTYPE_I32);
    if (status != D41F_OK) return status;
    status = einsum_require(args->sfd, "sfd", 2, D41F_DTYPE_I32);
    if (status != D41F_OK) return status;

    const int64_t b = args->a->shape[0];
    const int64_t h = args->a->shape[1];
    const int64_t r = args->a->shape[2];
    const int64_t o = args->b->shape[1];
    if (r % kEinsumKvGranBytes != 0) {
        set_error("a: contract extent r=%lld must be a multiple of %lld (one ue8m0 word per four "
                  "32-wide chunks)",
                  static_cast<long long>(r), static_cast<long long>(kEinsumKvGranBytes));
        return D41F_ERR_SHAPE;
    }
    if (o % kEinsumKvGranBytes != 0) {
        set_error("b: output extent d=%lld must be a multiple of %lld (the packed output scale "
                  "factor word must not cross a column group)",
                  static_cast<long long>(o), static_cast<long long>(kEinsumKvGranBytes));
        return D41F_ERR_SHAPE;
    }
    const int64_t words = r / kEinsumKvGranBytes;

    status = einsum_require_extent(args->b, "b", 0, h);
    if (status != D41F_OK) return status;
    status = einsum_require_extent(args->b, "b", 2, r);
    if (status != D41F_OK) return status;
    status = einsum_require_extent(args->d, "d", 0, b);
    if (status != D41F_OK) return status;
    status = einsum_require_extent(args->d, "d", 1, h);
    if (status != D41F_OK) return status;
    status = einsum_require_extent(args->d, "d", 2, o);
    if (status != D41F_OK) return status;

    // a, b and d are the operands of a K-major MMA; the producer (FlashMLA) and
    // the weight permutation both hand over contiguous tensors, so a padded
    // operand is a caller bug, not a layout choice.
    if (args->a->stride[1] != r || args->a->stride[0] != h * r) {
        set_error("a: strides (%lld, %lld, %lld) must be contiguous for [%lld, %lld, %lld]",
                  static_cast<long long>(args->a->stride[0]),
                  static_cast<long long>(args->a->stride[1]),
                  static_cast<long long>(args->a->stride[2]), static_cast<long long>(b),
                  static_cast<long long>(h), static_cast<long long>(r));
        return D41F_ERR_SHAPE;
    }
    if (args->a->stride[2] != 1 || args->b->stride[2] != 1 || args->d->stride[2] != 1) {
        set_error("a/b/d: last stride must be 1");
        return D41F_ERR_SHAPE;
    }
    if (args->b->stride[1] != r || args->b->stride[0] != o * r) {
        set_error("b: strides (%lld, %lld, %lld) must be contiguous for [%lld, %lld, %lld]",
                  static_cast<long long>(args->b->stride[0]),
                  static_cast<long long>(args->b->stride[1]),
                  static_cast<long long>(args->b->stride[2]), static_cast<long long>(h),
                  static_cast<long long>(o), static_cast<long long>(r));
        return D41F_ERR_SHAPE;
    }
    if (args->d->stride[1] != o || args->d->stride[0] != h * o) {
        set_error("d: strides (%lld, %lld, %lld) must be contiguous for [%lld, %lld, %lld]",
                  static_cast<long long>(args->d->stride[0]),
                  static_cast<long long>(args->d->stride[1]),
                  static_cast<long long>(args->d->stride[2]), static_cast<long long>(b),
                  static_cast<long long>(h), static_cast<long long>(o));
        return D41F_ERR_SHAPE;
    }

    // sfa: the FlashMLA out_sf view. Token index fastest within a word, the
    // (group, word) plane above it: stride[0] == 1, stride[1] == words *
    // stride[2], stride[2] the TMA-aligned transaction stride.
    const int64_t sfa_stride = args->sfa->stride[2];
    if (args->sfa->stride[0] != 1 || sfa_stride % 4 != 0 ||
        sfa_stride < einsum_align4(b) ||
        args->sfa->stride[1] != words * sfa_stride) {
        set_error("sfa: strides (%lld, %lld, %lld) are not the packed col-major view "
                  "(1, words*aligned, aligned) with aligned >= align4(%lld) and a multiple of 4",
                  static_cast<long long>(args->sfa->stride[0]),
                  static_cast<long long>(args->sfa->stride[1]),
                  static_cast<long long>(args->sfa->stride[2]), static_cast<long long>(b));
        return D41F_ERR_SHAPE;
    }
    status = einsum_require_extent(args->sfa, "sfa", 0, b);
    if (status != D41F_OK) return status;
    status = einsum_require_extent(args->sfa, "sfa", 1, h);
    if (status != D41F_OK) return status;
    status = einsum_require_extent(args->sfa, "sfa", 2, words);
    if (status != D41F_OK) return status;

    // sfb: the transformed WV weight scales, MN-major TMA aligned.
    const int64_t sfb_stride = args->sfb->stride[2];
    if (args->sfb->stride[1] != 1 || sfb_stride % 4 != 0 ||
        sfb_stride < einsum_align4(o) || args->sfb->stride[0] != words * sfb_stride) {
        set_error("sfb: strides (%lld, %lld, %lld) are not the packed MN-major view "
                  "(words*aligned, 1, aligned) with aligned >= align4(%lld) and a multiple of 4",
                  static_cast<long long>(args->sfb->stride[0]),
                  static_cast<long long>(args->sfb->stride[1]),
                  static_cast<long long>(args->sfb->stride[2]), static_cast<long long>(o));
        return D41F_ERR_SHAPE;
    }
    status = einsum_require_extent(args->sfb, "sfb", 0, h);
    if (status != D41F_OK) return status;
    status = einsum_require_extent(args->sfb, "sfb", 1, o);
    if (status != D41F_OK) return status;
    status = einsum_require_extent(args->sfb, "sfb", 2, words);
    if (status != D41F_OK) return status;

    // sfd: one ue8m0 byte per 32 elements of d.flatten(1, 2).
    const int64_t sfd_words = h * o / kEinsumKvGranBytes;
    if (args->sfd->stride[0] != 1 || args->sfd->stride[1] % 4 != 0 ||
        args->sfd->stride[1] < einsum_align4(b)) {
        set_error("sfd: strides (%lld, %lld) are not the packed col-major view (1, aligned) with "
                  "aligned >= align4(%lld) and a multiple of 4",
                  static_cast<long long>(args->sfd->stride[0]),
                  static_cast<long long>(args->sfd->stride[1]), static_cast<long long>(b));
        return D41F_ERR_SHAPE;
    }
    status = einsum_require_extent(args->sfd, "sfd", 0, b);
    if (status != D41F_OK) return status;
    status = einsum_require_extent(args->sfd, "sfd", 1, sfd_words);
    if (status != D41F_OK) return status;

    // An in-place call would make the kernel read a row it has already
    // overwritten; upstream never aliases them.
    if (args->d->data == args->a->data || args->d->data == args->b->data ||
        args->sfd->data == args->sfa->data || args->sfd->data == args->sfb->data) {
        set_error("fp8 einsum: the output aliases an operand");
        return D41F_ERR_INVALID;
    }

    if (tokens != nullptr) *tokens = b;
    if (n_wv_group != nullptr) *n_wv_group = h;
    if (out_dim != nullptr) *out_dim = o;
    if (contract_dim != nullptr) *contract_dim = r;
    return D41F_OK;
}

extern "C" int32_t d41f_fp8_einsum_ref(const d41f_fp8_einsum_args *args, void *stream) {
    (void)stream;
    int64_t b = 0, h = 0, o = 0, r = 0;
    const int32_t status = d41f_int_fp8_einsum_validate(args, &b, &h, &o, &r);
    if (status != D41F_OK) {
        return status;
    }

    const int64_t words = r / kEinsumKvGranBytes;
    const auto *a_data = static_cast<const uint8_t *>(args->a->data);
    const auto *b_data = static_cast<const uint8_t *>(args->b->data);
    const auto *sfa_words = static_cast<const uint32_t *>(args->sfa->data);
    const auto *sfb_words = static_cast<const uint32_t *>(args->sfb->data);
    auto *d_data = static_cast<uint8_t *>(args->d->data);
    auto *sfd_words = static_cast<uint32_t *>(args->sfd->data);

    // Dequantise the whole weight operand once per WV group: O(h*d*r) doubles.
    // The layer's shape is 8*1024*4096 = 33.5 M entries (268 MB), which is why
    // the on-device parity test uses a scaled-down fixture; the sandbox tests use
    // small extents. The value is exact either way.
    std::vector<double> b_deq(static_cast<size_t>(o * r));
    std::vector<double> a_row(static_cast<size_t>(r));
    std::vector<float> acc(static_cast<size_t>(o));

    for (int64_t group = 0; group < h; ++group) {
        for (int64_t col = 0; col < o; ++col) {
            double *row = b_deq.data() + static_cast<size_t>(col * r);
            const uint8_t *codes = b_data + static_cast<size_t>((group * o + col) * r);
            for (int64_t kk = 0; kk < r; ++kk) {
                const int64_t chunk = kk / kEinsumSfGran;
                const uint32_t word =
                    sfb_words[group * args->sfb->stride[0] + col + (chunk / kEinsumSfPerWord) *
                                                                     args->sfb->stride[2]];
                const uint32_t byte = (word >> (8 * (chunk % kEinsumSfPerWord))) & 0xFFu;
                row[kk] = static_cast<double>(e4m3_to_f32(codes[kk])) *
                          std::ldexp(1.0, static_cast<int>(byte) - 127);
            }
        }
        for (int64_t token = 0; token < b; ++token) {
            const uint8_t *codes = a_data + static_cast<size_t>((token * h + group) * r);
            for (int64_t kk = 0; kk < r; ++kk) {
                const int64_t chunk = kk / kEinsumSfGran;
                const uint32_t word =
                    sfa_words[token * args->sfa->stride[0] + group * args->sfa->stride[1] +
                              (chunk / kEinsumSfPerWord) * args->sfa->stride[2]];
                const uint32_t byte = (word >> (8 * (chunk % kEinsumSfPerWord))) & 0xFFu;
                a_row[kk] = static_cast<double>(e4m3_to_f32(codes[kk])) *
                            std::ldexp(1.0, static_cast<int>(byte) - 127);
            }
            for (int64_t col = 0; col < o; ++col) {
                const double *row = b_deq.data() + static_cast<size_t>(col * r);
                double sum = 0.0;
                for (int64_t kk = 0; kk < r; ++kk) {
                    sum += a_row[kk] * row[kk];
                }
                // The epilogue's first step: f32 accumulator -> bf16, nearest even
                // (epilogue/operators.cuh:158-160).
                acc[static_cast<size_t>(col)] = bf16_to_f32(f32_to_bf16(static_cast<float>(sum)));
            }

            uint8_t *out = d_data + static_cast<size_t>((token * h + group) * o);
            for (int64_t base = 0; base < o; base += kEinsumSfGran) {
                float amax = 0.0f;
                for (int64_t i = 0; i < kEinsumSfGran; ++i) {
                    amax = std::max(amax, std::fabs(acc[static_cast<size_t>(base + i)]));
                }
                const uint32_t exponent = einsum_ue8m0_exponent(amax);
                const float inverse = std::ldexp(1.0f, static_cast<int>(127 - exponent));
                for (int64_t i = 0; i < kEinsumSfGran; ++i) {
                    out[base + i] = mla_f32_to_e4m3(acc[static_cast<size_t>(base + i)] * inverse);
                }
                // One byte per 32 consecutive elements of d.flatten(1, 2); the
                // 32-group cannot cross a group boundary because o % 128 == 0.
                const int64_t flat = group * o + base;
                const int64_t sf_index = flat / kEinsumSfGran;
                uint32_t *word = sfd_words + token * args->sfd->stride[0] +
                                 (sf_index / kEinsumSfPerWord) * args->sfd->stride[1];
                const uint32_t shift = static_cast<uint32_t>(8 * (sf_index % kEinsumSfPerWord));
                *word = (*word & ~(0xFFu << shift)) | (exponent << shift);
            }
        }
    }
    return D41F_OK;
}

#ifndef D41F_WITH_VENDOR
/* Vendor builds get this symbol from d41f_lib_vendor.cpp instead. The gate runs
 * first, so the mock and vendor builds reject exactly the same calls, and only
 * then does the missing backend get reported. */
extern "C" int32_t d41f_fp8_einsum(const d41f_fp8_einsum_args *args, void *stream) {
    (void)stream;
    const int32_t status = d41f_int_fp8_einsum_validate(args, nullptr, nullptr, nullptr, nullptr);
    if (status != D41F_OK) {
        return status;
    }
    set_error("fp8 einsum (bhr,hdr->bhd) requires the vendor backend: build with "
              "DS41F_WITH_VENDOR=1 and call d41f_backend_init first");
    return D41F_ERR_BACKEND;
}
#endif


extern "C" int32_t d41f_sym_buffer_input_offsets(const d41f_sym_buffer_config *config,
                                                 d41f_sym_buffer_inputs *out, void *stream) {
    (void)stream;
    if (out == nullptr) {
        set_error("sym_buffer input offsets: output pointer is null");
        return D41F_ERR_INVALID;
    }
    const int32_t status = d41f_int_sym_buffer_validate(config, nullptr);
    if (status != D41F_OK) {
        return status;
    }
    /* The same arithmetic as d41f_int_sym_buffer_validate's byte layout, walked
     * in the order MegaMoEBuffer's constructor lays the buffers out
     * (deep_gemm/include/deep_gemm/layout/mega_moe.cuh:396-412). */
    const bool with_sf = config->with_sf == 1;
    const int64_t num_experts_per_rank = config->num_experts / config->num_ranks;
    const int64_t num_tokens = config->num_max_tokens_per_rank;
    const int64_t hidden = config->hidden;
    const int64_t pool_tokens = num_max_pool_tokens(config->num_ranks, num_tokens,
                                                    config->num_topk, num_experts_per_rank);
    int64_t cursor = mega_moe_signals_bytes();
    cursor += static_cast<int64_t>(config->num_experts) * num_tokens * 4;
    cursor += pool_tokens * 12;
    cursor = align_up(cursor, 16);

    const int64_t token_bytes = hidden * (with_sf ? 1 : 2);
    out->token_offset = cursor;
    out->token_bytes = token_bytes * num_tokens;
    cursor += out->token_bytes;

    const int64_t sf_bytes_per_token = with_sf ? hidden / 32 : 0;
    out->sf_offset = with_sf ? cursor : -1;
    out->sf_bytes = sf_bytes_per_token * num_tokens;
    cursor += out->sf_bytes;

    out->topk_idx_offset = cursor;
    out->topk_idx_bytes = static_cast<int64_t>(config->num_topk) * 8 * num_tokens;
    cursor += out->topk_idx_bytes;

    out->topk_weights_offset = cursor;
    out->topk_weights_bytes = static_cast<int64_t>(config->num_topk) * 4 * num_tokens;
    return D41F_OK;
}

#ifndef D41F_WITH_VENDOR
extern "C" int32_t d41f_device_bytes_equal(const d41f_byte_span *, size_t, void *, uint8_t *) {
    d41f_internal_set_error("device byte comparison requires the Torch CUDA backend");
    return D41F_ERR_BACKEND;
}
#endif

#ifndef D41F_WITH_VENDOR
extern "C" int32_t d41f_r10_gather_index_k_latent(
    const d41f_tensor *, const d41f_tensor *, const d41f_tensor *, void *) {
    d41f_internal_set_error("gather index K latent: the vendor backend is required");
    return D41F_ERR_UNSUPPORTED;
}
extern "C" int32_t d41f_r10_publish_index_k_row(
    const d41f_tensor *, int32_t, const d41f_tensor *, const d41f_tensor *, const d41f_tensor *,
    const d41f_tensor *, const d41f_tensor *, void *) {
    d41f_internal_set_error("publish index K row: the vendor backend is required");
    return D41F_ERR_UNSUPPORTED;
}
extern "C" int32_t d41f_r10_native_index_q(
    const char *, const void *, const void *, const void *, void *, void *, int32_t, void *) {
    d41f_internal_set_error("native index Q: the vendor backend is required");
    return D41F_ERR_UNSUPPORTED;
}
extern "C" int32_t d41f_r10_native_index_q_strided(
    const char *, const void *, const void *, const void *, void *, void *, int32_t, int32_t, void *) {
    d41f_internal_set_error("native strided index Q: the vendor backend is required");
    return D41F_ERR_UNSUPPORTED;
}
extern "C" int32_t d41f_r10_native_index_convert(
    const char *, const void *, const void *, void *, int32_t, int32_t, void *) {
    d41f_internal_set_error("native index slot conversion: the vendor backend is required");
    return D41F_ERR_UNSUPPORTED;
}
extern "C" int32_t d41f_r10_native_swa_index(
    const char *, const void *, void *, int32_t, void *) {
    d41f_internal_set_error("native decode SWA index: the vendor backend is required");
    return D41F_ERR_UNSUPPORTED;
}
extern "C" int32_t d41f_r10_native_index_k(
    const char *, const void *, const void *, const void *,
    const void *, const void *, void *, int32_t, int32_t, int32_t, int32_t, void *) {
    d41f_internal_set_error("native index K: the vendor backend is required");
    return D41F_ERR_UNSUPPORTED;
}
#endif

#ifndef D41F_WITH_VENDOR
extern "C" int32_t d41f_original_index_weights_bf16(
    const d41f_tensor *, d41f_tensor *, void **, void *) {
    d41f_internal_set_error("original index BF16 cast requires the vendor Torch backend");
    return D41F_ERR_UNSUPPORTED;
}

extern "C" void d41f_original_index_weights_bf16_drop(void *) {}
#endif

#ifndef D41F_WITH_NATIVE_PAGED_INDEX
extern "C" int32_t d41f_logprob_topk(const d41f_tensor *, const d41f_tensor *, const d41f_tensor *,
                                     int32_t, void *) {
    d41f_internal_set_error("logprob top-k requires DS41F_WITH_NATIVE_PAGED_INDEX=1");
    return D41F_ERR_UNSUPPORTED;
}
extern "C" int32_t d41f_r10_prefill_candidates(
    const char *, const char *, const d41f_tensor *, const d41f_tensor *, void **, void *) {
    d41f_internal_set_error("native prefill candidates require DS41F_WITH_NATIVE_PAGED_INDEX=1");
    return D41F_ERR_UNSUPPORTED;
}
extern "C" void d41f_r10_prefill_candidates_drop(void *) {}
extern "C" int32_t d41f_r10_prefill_sparse_select(
    const void *, const char *, const d41f_tensor *, const d41f_tensor *, const d41f_tensor *,
    const d41f_tensor *, const d41f_tensor *, const d41f_tensor *, void *) {
    d41f_internal_set_error("native prefill sparse select requires DS41F_WITH_NATIVE_PAGED_INDEX=1");
    return D41F_ERR_UNSUPPORTED;
}
extern "C" int32_t d41f_r10_prefill_index_select(
    const d41f_indexer_args *, int32_t, int32_t, const char *, const char *, void **, void *) {
    d41f_internal_set_error("native prefill index select requires DS41F_WITH_NATIVE_PAGED_INDEX=1");
    return D41F_ERR_UNSUPPORTED;
}

extern "C" int32_t d41f_r10_packed_prefill_index_select(
    const d41f_indexer_args *, int32_t, int32_t, const char *, const char *, void **, void *) {
    d41f_internal_set_error("packed prefill index select requires DS41F_WITH_NATIVE_PAGED_INDEX=1");
    return D41F_ERR_UNSUPPORTED;
}

extern "C" int32_t d41f_r10_prefill_candidates_fingerprint(const void *, uint64_t *, void *) {
    d41f_internal_set_error("native prefill candidates require DS41F_WITH_NATIVE_PAGED_INDEX=1");
    return D41F_ERR_UNSUPPORTED;
}

extern "C" int32_t d41f_r10_paged_index_select(
    const d41f_tensor *, const d41f_tensor *, const d41f_tensor *,
    const d41f_tensor *, const d41f_tensor *, const d41f_tensor *,
    const d41f_tensor *, const d41f_tensor *, int32_t, int32_t, int32_t,
    const d41f_tensor *, void *) {
    d41f_internal_set_error("native paged index select requires DS41F_WITH_NATIVE_PAGED_INDEX=1");
    return D41F_ERR_UNSUPPORTED;
}

extern "C" int32_t d41f_r10_paged_index_select_cached(
    const d41f_tensor *q, const d41f_tensor *q_sf, const d41f_tensor *weights,
    const d41f_tensor *pages, const d41f_tensor *block_table, const d41f_tensor *query_index,
    const d41f_tensor *length, const d41f_tensor *candidates, int32_t page_rows,
    int32_t max_context_len, int32_t candidate_block_size, const d41f_tensor *output,
    void **, uint8_t *, void *stream) {
    return d41f_r10_paged_index_select(q, q_sf, weights, pages, block_table, query_index,
        length, candidates, page_rows, max_context_len, candidate_block_size, output, stream);
}

extern "C" int32_t d41f_r10_paged_index_select_original_candidates(
    const d41f_tensor *, const d41f_tensor *, const d41f_tensor *,
    const d41f_tensor *, const d41f_tensor *, const d41f_tensor *,
    const d41f_tensor *, int32_t, int32_t, int32_t, const d41f_tensor *,
    void **, uint8_t *, void *, void *) {
    d41f_internal_set_error("original paged candidates require DS41F_WITH_NATIVE_PAGED_INDEX=1");
    return D41F_ERR_UNSUPPORTED;
}

extern "C" void d41f_r10_paged_index_schedules_drop(void *) {}
#endif
