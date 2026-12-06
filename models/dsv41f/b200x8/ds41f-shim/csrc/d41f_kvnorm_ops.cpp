// d41f_kvnorm_ops.cpp - kv-side RMSNorm + RoPE for the prefill window.
//
// Contract: csrc/d41f_abi_kvnorm.h. Upstream source of the pipeline:
// deepinfer/model_executor/models/v4_modules/attn.py:404-437 (the one call that
// builds the prefill kv tensor) on top of
// deepinfer/model_executor/layers/tilelang_ops/fused_transform.py.
//
// This file contains **no arithmetic**. The norm, the interleaved rope, the
// bf16 rounding points and the e4m3/ue8m0 cast_back round trip are the
// port `d41f_fused_transform` (reference: csrc/w4c_fused2_ops.cpp, device:
// csrc/cuda/w4c_fused2_cuda.cu) - the very entry upstream calls for this step.
// This entry narrows it to the eight scalars the kv path pins and fixes the tensor
// roles, so a caller cannot reach the attention with a half-specified
// transform. Writing a second norm/rope here would have been a third
// implementation of the same per-element expressions (the fused_transform port
// is the first), and each per-element expression is implemented exactly once.
//
// The gate is split in two: d41f_int_kv_norm_rope_validate is descriptor-only
// and is shared with the CUDA launcher, while d41f_int_kv_norm_rope_check_positions
// reads positions and is called by the oracle only. A CUDA launch cannot read
// device buffers (csrc/cuda/w4c_fused2_cuda.cu:64-67), and doing it anyway is a
// host-side SIGSEGV - a device run died exactly there.
//
// Two things this entry pins that a symmetric reading of the query side would
// get wrong (both read from the source, see the header):
//   * rope_offset is 448 (head_dim - rope_dim), not 384: the kv norm covers the
//     whole 512-wide row, so the rotated suffix starts after 448 columns;
//   * cast_back defaults to the upstream prompt behaviour, where the bf16 the
//     attention reads is the e4m3 round trip of the normed+roped row.

#include "d41f_abi.h"
#include "d41f_abi_kvnorm.h"
#include "d41f_abi_w4c_fused.h"
#include "d41f_internal.h"

#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

constexpr int32_t kDtypeF32 = D41F_DTYPE_F32;
constexpr int32_t kDtypeBF16 = D41F_DTYPE_BF16;
constexpr int32_t kDtypeI32 = D41F_DTYPE_I32;
constexpr int32_t kDtypeU8 = D41F_DTYPE_U8;
constexpr int32_t kDtypeFP8E4M3 = D41F_DTYPE_FP8_E4M3;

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
        case kDtypeI32:
            return "i32";
        default:
            return "other";
    }
}

bool desc_ok(const d41f_tensor *tensor) {
    return tensor != nullptr && tensor->data != nullptr && tensor->ndim > 0 &&
           tensor->ndim <= 4;
}

// Rank, dtype and dense last axis, in the order the fused_transform entry
// checks them, so a rejected call is attributed to the same field by both entries.
int32_t require_tensor(const d41f_tensor *tensor, const char *name, int32_t ndim,
                       int32_t dtype) {
    if (tensor == nullptr) {
        return failf(D41F_ERR_INVALID, "kv_norm_rope: %s is null", name);
    }
    if (tensor->data == nullptr) {
        return failf(D41F_ERR_INVALID, "kv_norm_rope: %s data is null", name);
    }
    if (tensor->ndim != ndim) {
        return failf(D41F_ERR_SHAPE, "kv_norm_rope: %s must be %d-D, got ndim %d", name, ndim,
                     static_cast<int>(tensor->ndim));
    }
    if (tensor->dtype != dtype) {
        return failf(D41F_ERR_UNSUPPORTED, "kv_norm_rope: %s dtype %s is not %s", name,
                     dtype_name(tensor->dtype), dtype_name(dtype));
    }
    return D41F_OK;
}

}  // namespace

int32_t d41f_int_kv_norm_rope_validate(const d41f_kv_norm_rope_args *args,
                                       d41f_kv_norm_rope_plan *plan) {
    if (plan == nullptr) {
        return failf(D41F_ERR_INVALID, "kv_norm_rope: plan is null");
    }
    if (args == nullptr) {
        return failf(D41F_ERR_INVALID, "kv_norm_rope: args is null");
    }
    // The plan is an out-parameter with implicit tail padding; clear the whole
    // struct so the padding is defined.
    std::memset(plan, 0, sizeof(*plan));

    // --- fixed scalars first: a format error must not be reported as a shape
    // --- error by the descriptor checks that follow (same order as FlashMLA's).
    if (args->head_dim != D41F_KV_NORM_ROPE_HEAD_DIM) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "kv_norm_rope: head_dim %d is not %d; the fused prefill reader is "
                     "d_qk == d_v == 512 (fused_norm_rope_attn_rope_cast_fwd.cpp:105-106)",
                     static_cast<int>(args->head_dim), D41F_KV_NORM_ROPE_HEAD_DIM);
    }
    if (args->rope_dim != D41F_KV_NORM_ROPE_ROPE_DIM) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "kv_norm_rope: rope_dim %d is not %d; the cache the query side reads has "
                     "%d columns (fused_norm_rope_attn_rope_cast_fwd.cpp:108, "
                     "rotary_embedding.py:35-38)",
                     static_cast<int>(args->rope_dim), D41F_KV_NORM_ROPE_ROPE_DIM,
                     D41F_KV_NORM_ROPE_ROPE_DIM);
    }
    if (args->rope_offset != args->head_dim - args->rope_dim) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "kv_norm_rope: rope_offset %d is not head_dim - rope_dim (%d); upstream "
                     "passes offset = qk_head_dim - qk_rope_head_dim (attn.py:412-420) and the "
                     "rotated window ends at head_dim",
                     static_cast<int>(args->rope_offset),
                     static_cast<int>(args->head_dim - args->rope_dim));
    }
    if (args->is_neox != 0) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "kv_norm_rope: is_neox %d is not 0; the kv pairs are interleaved "
                     "(cos=first half, sin=second half, pairs (2j, 2j+1) inside [448, 512)) - "
                     "kernel.cuh:27-33, :561-562 and the q-side gate "
                     "is_rope_neox_style == false (fused_norm_rope_attn_rope_cast_fwd.cpp:108)",
                     static_cast<int>(args->is_neox));
    }
    if (args->cast_back != 0 && args->cast_back != 1) {
        return failf(D41F_ERR_INVALID, "kv_norm_rope: cast_back %d must be 0 or 1",
                     static_cast<int>(args->cast_back));
    }
    const int32_t wanted_group = args->cast_back != 0 ? D41F_KV_NORM_ROPE_CAST_GROUP : 0;
    if (args->num_per_channels != wanted_group) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "kv_norm_rope: num_per_channels %d is not %d; the upstream prompt path "
                     "casts e4m3 per 32 channels with a ue8m0 scale and no cast is requested "
                     "when cast_back is 0 (attn.py:404-427, "
                     "model_metadata_utils.py:37-39)",
                     static_cast<int>(args->num_per_channels), static_cast<int>(wanted_group));
    }
    if (!(args->norm_eps >= 0.0f) || std::isnan(args->norm_eps)) {
        return failf(D41F_ERR_INVALID, "kv_norm_rope: norm_eps %g must be finite and >= 0",
                     static_cast<double>(args->norm_eps));
    }

    // --- kv: [n, 1, 512] bf16, 16-byte-aligned rows (fused_transform's own gate,
    // --- plus the fused attention's tensor-map requirement on the same rows).
    int32_t rc = require_tensor(args->kv, "kv", 3, kDtypeBF16);
    if (rc != D41F_OK) return rc;
    if (args->kv->shape[1] != 1 || args->kv->shape[2] != D41F_KV_NORM_ROPE_HEAD_DIM) {
        return failf(D41F_ERR_SHAPE, "kv_norm_rope: kv shape is [%lld, %lld, %lld], expected "
                     "[*, 1, %d] (h_kv == 1 is the MQA contract of the reader)",
                     static_cast<long long>(args->kv->shape[0]),
                     static_cast<long long>(args->kv->shape[1]),
                     static_cast<long long>(args->kv->shape[2]),
                     D41F_KV_NORM_ROPE_HEAD_DIM);
    }
    if (args->kv->shape[0] < 0) {
        return failf(D41F_ERR_SHAPE, "kv_norm_rope: kv has %lld tokens",
                     static_cast<long long>(args->kv->shape[0]));
    }
    if (args->kv->stride[2] != 1) {
        return failf(D41F_ERR_UNSUPPORTED, "kv_norm_rope: kv last axis must be dense, stride[2] "
                     "is %lld", static_cast<long long>(args->kv->stride[2]));
    }
    if (args->kv->stride[1] < D41F_KV_NORM_ROPE_HEAD_DIM || args->kv->stride[1] % 16 != 0) {
        return failf(D41F_ERR_UNSUPPORTED, "kv_norm_rope: kv stride[1] %lld must be at least %d "
                     "and a multiple of 16", static_cast<long long>(args->kv->stride[1]),
                     D41F_KV_NORM_ROPE_HEAD_DIM);
    }
    if (args->kv->stride[0] % 16 != 0 || args->kv->stride[0] < args->kv->stride[1]) {
        return failf(D41F_ERR_UNSUPPORTED, "kv_norm_rope: kv stride[0] %lld must be a multiple "
                     "of 16 and cover one head of stride %lld",
                     static_cast<long long>(args->kv->stride[0]),
                     static_cast<long long>(args->kv->stride[1]));
    }
    if (reinterpret_cast<uintptr_t>(args->kv->data) % 16u != 0u) {
        return failf(D41F_ERR_UNSUPPORTED, "kv_norm_rope: kv base pointer is not 16-byte "
                     "aligned");
    }
    const int64_t n = args->kv->shape[0];
    plan->n = n;
    plan->in_stride0 = args->kv->stride[0];
    plan->in_stride1 = args->kv->stride[1];

    // --- weight: [512] bf16 contiguous. The norm covers the whole row, rope
    // --- dims included (mla_attn.py:232-247).
    rc = require_tensor(args->weight, "weight", 1, kDtypeBF16);
    if (rc != D41F_OK) return rc;
    if (args->weight->shape[0] != D41F_KV_NORM_ROPE_HEAD_DIM || args->weight->stride[0] != 1) {
        return failf(D41F_ERR_SHAPE, "kv_norm_rope: weight must be [%d] contiguous, got [%lld] "
                     "with stride[0] %lld", D41F_KV_NORM_ROPE_HEAD_DIM,
                     static_cast<long long>(args->weight->shape[0]),
                     static_cast<long long>(args->weight->stride[0]));
    }

    // --- positions: [n] i32 contiguous, inside the cache.
    rc = require_tensor(args->positions, "positions", 1, kDtypeI32);
    if (rc != D41F_OK) return rc;
    if (args->positions->shape[0] != n || args->positions->stride[0] != 1) {
        return failf(D41F_ERR_SHAPE, "kv_norm_rope: positions must be [%lld] i32 contiguous, "
                     "got [%lld] with stride[0] %lld", static_cast<long long>(n),
                     static_cast<long long>(args->positions->shape[0]),
                     static_cast<long long>(args->positions->stride[0]));
    }

    // --- cos/sin cache: [n_pos, rope_dim] f32, last axis dense.
    rc = require_tensor(args->cos_sin_cache, "cos_sin_cache", 2, kDtypeF32);
    if (rc != D41F_OK) return rc;
    if (args->cos_sin_cache->shape[1] != D41F_KV_NORM_ROPE_ROPE_DIM) {
        return failf(D41F_ERR_SHAPE, "kv_norm_rope: cos_sin_cache has %lld columns, expected "
                     "rope_dim %d (cos in the first half, sin in the second)",
                     static_cast<long long>(args->cos_sin_cache->shape[1]),
                     D41F_KV_NORM_ROPE_ROPE_DIM);
    }
    if (args->cos_sin_cache->stride[1] != 1) {
        return failf(D41F_ERR_UNSUPPORTED, "kv_norm_rope: cos_sin_cache last axis must be "
                     "dense, stride[1] is %lld",
                     static_cast<long long>(args->cos_sin_cache->stride[1]));
    }
    if (args->cos_sin_cache->shape[0] <= 0) {
        return failf(D41F_ERR_SHAPE, "kv_norm_rope: cos_sin_cache has %lld rows",
                     static_cast<long long>(args->cos_sin_cache->shape[0]));
    }
    plan->n_pos = args->cos_sin_cache->shape[0];
    plan->cache_stride0 = args->cos_sin_cache->stride[0];
    if (plan->cache_stride0 < D41F_KV_NORM_ROPE_ROPE_DIM) {
        return failf(D41F_ERR_SHAPE, "kv_norm_rope: cos_sin_cache row stride %lld is smaller "
                     "than rope_dim %d", static_cast<long long>(plan->cache_stride0),
                     D41F_KV_NORM_ROPE_ROPE_DIM);
    }
    // The position *values* are checked by d41f_int_kv_norm_rope_check_positions,
    // which only the oracle calls: this gate is shared with the CUDA launcher,
    // and a launch cannot read device buffers (the rule in
    // csrc/cuda/w4c_fused2_cuda.cu:64-67). Reading them here was the host-side
    // SIGSEGV seen on the device.

    // --- out: [n, 1, 512] bf16 dense, 16-byte-aligned base.
    if (args->out == nullptr) {
        return failf(D41F_ERR_INVALID, "kv_norm_rope: out is null");
    }
    rc = require_tensor(args->out, "out", 3, kDtypeBF16);
    if (rc != D41F_OK) return rc;
    // With an `out_row_offset` the rows land somewhere inside a larger
    // block, so the host-side gate can only require room for them - the offset is a
    // device value this gate must not read (the rule below), and the caller
    // contract is `offset + n <= out->shape[0]`. Without one the shape is exactly
    // the n rows, as before.
    if (args->out_row_offset != nullptr) {
        rc = require_tensor(args->out_row_offset, "out_row_offset", 1, kDtypeI32);
        if (rc != D41F_OK) return rc;
        if (args->out_row_offset->shape[0] != 1 || args->out_row_offset->data == nullptr) {
            return failf(D41F_ERR_SHAPE,
                         "kv_norm_rope: out_row_offset must be one i32 element, got [%lld]",
                         static_cast<long long>(args->out_row_offset->shape[0]));
        }
        if (args->out->shape[0] < n) {
            return failf(D41F_ERR_SHAPE,
                         "kv_norm_rope: out has %lld rows but the call writes %lld of them plus "
                         "the device out_row_offset",
                         static_cast<long long>(args->out->shape[0]), static_cast<long long>(n));
        }
    } else if (args->out->shape[0] != n || args->out->shape[1] != 1 ||
        args->out->shape[2] != D41F_KV_NORM_ROPE_HEAD_DIM) {
        return failf(D41F_ERR_SHAPE, "kv_norm_rope: out shape is [%lld, %lld, %lld], expected "
                     "[%lld, 1, %d]", static_cast<long long>(args->out->shape[0]),
                     static_cast<long long>(args->out->shape[1]),
                     static_cast<long long>(args->out->shape[2]), static_cast<long long>(n),
                     D41F_KV_NORM_ROPE_HEAD_DIM);
    }
    if (args->out->stride[2] != 1 || args->out->stride[1] != D41F_KV_NORM_ROPE_HEAD_DIM ||
        args->out->stride[0] != D41F_KV_NORM_ROPE_HEAD_DIM) {
        return failf(D41F_ERR_UNSUPPORTED, "kv_norm_rope: out must be dense (%d, %d, 1), got "
                     "(%lld, %lld, %lld); a padded row stride is accepted by the fused "
                     "attention but not by d41f_fused_transform's dense-output gate",
                     D41F_KV_NORM_ROPE_HEAD_DIM, D41F_KV_NORM_ROPE_HEAD_DIM,
                     static_cast<long long>(args->out->stride[0]),
                     static_cast<long long>(args->out->stride[1]),
                     static_cast<long long>(args->out->stride[2]));
    }
    if (reinterpret_cast<uintptr_t>(args->out->data) % 16u != 0u) {
        return failf(D41F_ERR_UNSUPPORTED, "kv_norm_rope: out base pointer is not 16-byte "
                     "aligned");
    }
    // The fused attention maps kv through a tensor map whose global stride is
    // out->stride[0] bytes (kernel.cuh:1657-1661); 512 bf16 is 1024 B, a 16 B
    // multiple, but assert it here so a future widening cannot silently break
    // the consumer.
    if (args->out->stride[0] * 2 % 16 != 0) {
        return failf(D41F_ERR_SHAPE, "kv_norm_rope: out row stride %lld bytes is not a "
                     "multiple of 16 (the fused prefill tensor map requires it, "
                     "kernel.cuh:1657-1661)",
                     static_cast<long long>(args->out->stride[0] * 2));
    }

    plan->cast_back = args->cast_back;
    plan->norm_eps = args->norm_eps;

    // --- optional decode store: the token-interleaved 528-byte record. All five
    // --- fields are absent together on the prefill path; when present the entry
    // --- writes the e4m3 value bytes and the ue8m0 scales of this step's tokens.
    const bool any_cache = args->cache_quant != nullptr || args->cache_sf != nullptr ||
                           args->slot_mapping != nullptr || args->cache_num_blocks != 0 ||
                           args->cache_block_size != 0;
    if (!any_cache) {
        plan->store = 0;
        plan->cache_num_blocks = 0;
        plan->cache_block_size = 0;
        plan->cache_block_stride = 0;
        plan->cache_token_stride = 0;
        plan->cache_sf_token_stride = 0;
        return D41F_OK;
    }
    if (args->cache_quant == nullptr || args->cache_sf == nullptr ||
        args->slot_mapping == nullptr) {
        return failf(D41F_ERR_INVALID,
                     "kv_norm_rope: the decode store needs cache_quant, cache_sf and "
                     "slot_mapping together");
    }
    if (args->cast_back == 0) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "kv_norm_rope: a cache store requires cast_back != 0; the store writes the "
                     "e4m3 cast's own bytes");
    }
    if (args->cache_num_blocks <= 0 || args->cache_block_size <= 0) {
        return failf(D41F_ERR_SHAPE,
                     "kv_norm_rope: cache_num_blocks %d and cache_block_size %d must both be "
                     "positive", static_cast<int>(args->cache_num_blocks),
                     static_cast<int>(args->cache_block_size));
    }
    rc = require_tensor(args->cache_quant, "cache_quant", 3, kDtypeFP8E4M3);
    if (rc != D41F_OK) return rc;
    rc = require_tensor(args->cache_sf, "cache_sf", 3, kDtypeU8);
    if (rc != D41F_OK) return rc;
    if (args->cache_quant->shape[0] != args->cache_num_blocks ||
        args->cache_sf->shape[0] != args->cache_num_blocks) {
        return failf(D41F_ERR_SHAPE,
                     "kv_norm_rope: cache slot counts are %lld / %lld, cache_num_blocks is %d",
                     static_cast<long long>(args->cache_quant->shape[0]),
                     static_cast<long long>(args->cache_sf->shape[0]),
                     static_cast<int>(args->cache_num_blocks));
    }
    if (args->cache_quant->shape[1] != args->cache_block_size ||
        args->cache_sf->shape[1] != args->cache_block_size) {
        return failf(D41F_ERR_SHAPE,
                     "kv_norm_rope: cache ring rows are %lld / %lld, cache_block_size is %d",
                     static_cast<long long>(args->cache_quant->shape[1]),
                     static_cast<long long>(args->cache_sf->shape[1]),
                     static_cast<int>(args->cache_block_size));
    }
    if (args->cache_quant->shape[2] != D41F_KV_NORM_ROPE_HEAD_DIM ||
        args->cache_sf->shape[2] !=
            D41F_KV_NORM_ROPE_HEAD_DIM / D41F_KV_NORM_ROPE_CAST_GROUP) {
        return failf(D41F_ERR_SHAPE,
                     "kv_norm_rope: cache value/scale widths are %lld / %lld, expected %d / %d",
                     static_cast<long long>(args->cache_quant->shape[2]),
                     static_cast<long long>(args->cache_sf->shape[2]),
                     D41F_KV_NORM_ROPE_HEAD_DIM,
                     D41F_KV_NORM_ROPE_HEAD_DIM / D41F_KV_NORM_ROPE_CAST_GROUP);
    }
    if (args->cache_quant->stride[2] != 1 || args->cache_sf->stride[2] != 1) {
        return failf(D41F_ERR_UNSUPPORTED, "kv_norm_rope: cache last axes must be dense");
    }
    if (args->cache_quant->stride[1] != 528) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "kv_norm_rope: cache value token stride is %lld, expected 528; a token "
                     "record is [512 e4m3 | 16 ue8m0] (cache_common.py:104-116)",
                     static_cast<long long>(args->cache_quant->stride[1]));
    }
    // Two accepted shapes for the scale view, and both address the same bytes of
    // the one record:
    //   * dense:  a stand-alone [slots, ring, 16] scale plane, token stride 16;
    //   * record: a view *inside* the token-interleaved record (base = the value
    //             base + 512), token stride 528, so token t's sixteen scale bytes
    //             are at 512 + 528*t -- the bytes the decode store keeps
    //             (cache_common.py:104-116).
    // The record shape is what a captured decode step needs: the destination is
    // then a function of this token's slot inside the kernel, instead of a
    // host-computed offset baked into a captured device-to-device memcpy.
    const int64_t scale_dense_stride =
        D41F_KV_NORM_ROPE_HEAD_DIM / D41F_KV_NORM_ROPE_CAST_GROUP; /* 16 */
    const int64_t scale_record_stride = args->cache_quant->stride[1]; /* 528 */
    if (args->cache_sf->stride[1] != scale_dense_stride &&
        args->cache_sf->stride[1] != scale_record_stride) {
        return failf(D41F_ERR_SHAPE,
                     "kv_norm_rope: cache scale token stride is %lld, expected %lld (a dense "
                     "scale plane) or %lld (the scale bytes inside the 528-byte record, at "
                     "offset %d)",
                     static_cast<long long>(args->cache_sf->stride[1]),
                     static_cast<long long>(scale_dense_stride),
                     static_cast<long long>(scale_record_stride),
                     D41F_KV_NORM_ROPE_HEAD_DIM);
    }
    if (args->cache_sf->stride[1] == scale_record_stride &&
        static_cast<const uint8_t *>(args->cache_sf->data) !=
            static_cast<const uint8_t *>(args->cache_quant->data) + D41F_KV_NORM_ROPE_HEAD_DIM) {
        return failf(D41F_ERR_SHAPE,
                     "kv_norm_rope: a record-internal cache scale view must start at the value "
                     "base + %d (the record's value/scale split); the two views are %lld bytes "
                     "apart",
                     D41F_KV_NORM_ROPE_HEAD_DIM,
                     static_cast<long long>(static_cast<const uint8_t *>(args->cache_sf->data) -
                                            static_cast<const uint8_t *>(args->cache_quant->data)));
    }
    if (args->cache_sf->stride[0] != args->cache_quant->stride[0]) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "kv_norm_rope: cache block strides differ (%lld vs %lld); the ue8m0 scale "
                     "is one byte, so the two views of one record must agree",
                     static_cast<long long>(args->cache_quant->stride[0]),
                     static_cast<long long>(args->cache_sf->stride[0]));
    }
    if (args->cache_sf->stride[0] % 32 != 0) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "kv_norm_rope: cache block stride %lld bytes is not a multiple of 32; the "
                     "store stages whole scale rows (cache_engine.py:257-262)",
                     static_cast<long long>(args->cache_sf->stride[0]));
    }
    rc = require_tensor(args->slot_mapping, "slot_mapping", 1, kDtypeI32);
    if (rc != D41F_OK) return rc;
    if (args->slot_mapping->shape[0] != n || args->slot_mapping->stride[0] != 1) {
        return failf(D41F_ERR_SHAPE,
                     "kv_norm_rope: slot_mapping must be [%lld] i32 contiguous, got [%lld] with "
                     "stride[0] %lld", static_cast<long long>(n),
                     static_cast<long long>(args->slot_mapping->shape[0]),
                     static_cast<long long>(args->slot_mapping->stride[0]));
    }
    if (static_cast<int64_t>(args->cache_num_blocks) * args->cache_block_size > 0x7FFFFFFFll) {
        return failf(D41F_ERR_INVALID,
                     "kv_norm_rope: cache_num_blocks * cache_block_size exceeds i32");
    }
    plan->store = 1;
    plan->cache_num_blocks = args->cache_num_blocks;
    plan->cache_block_size = args->cache_block_size;
    plan->cache_block_stride = args->cache_quant->stride[0];
    plan->cache_token_stride = args->cache_quant->stride[1];
    plan->cache_sf_token_stride = args->cache_sf->stride[1];
    return D41F_OK;
}

// Value checks: host-only, because they read tensor *data*. Nothing in the
// device path may call this (a CUDA launch cannot read device buffers, see the
// top of this file). The oracle runs it
// before the first write, so a rejected call still leaves `out` untouched.
int32_t d41f_int_kv_norm_rope_check_positions(const d41f_kv_norm_rope_args *args,
                                              const d41f_kv_norm_rope_plan *plan) {
    if (args == nullptr || plan == nullptr || args->positions == nullptr) {
        return failf(D41F_ERR_INVALID, "kv_norm_rope: check_positions needs args, plan and "
                     "positions");
    }
    const int32_t *positions = static_cast<const int32_t *>(args->positions->data);
    for (int64_t token = 0; token < plan->n; ++token) {
        const int64_t position = static_cast<int64_t>(positions[token]);
        if (position < 0 || position >= plan->n_pos) {
            return failf(D41F_ERR_INVALID, "kv_norm_rope: position %lld of token %lld is "
                         "outside [0, %lld)", static_cast<long long>(position),
                         static_cast<long long>(token), static_cast<long long>(plan->n_pos));
        }
    }
    return D41F_OK;
}

// Expand the narrowed call into the fused_transform call it pins. Every field is
// constant except the descriptors, so the mapping is auditable against the
// header's table and against attn.py:404-437.
namespace {

void build_transform_args(const d41f_kv_norm_rope_args *args,
                          const d41f_kv_norm_rope_plan *plan, d41f_fused_transform_args *out,
                          d41f_tensor *cos, d41f_tensor *sin) {
    const int64_t half = D41F_KV_NORM_ROPE_ROPE_DIM / 2;
    std::memset(cos, 0, sizeof(*cos));
    std::memset(sin, 0, sizeof(*sin));
    cos->data = args->cos_sin_cache->data;
    cos->shape[0] = args->cos_sin_cache->shape[0];
    cos->shape[1] = half;
    cos->stride[0] = args->cos_sin_cache->stride[0];
    cos->stride[1] = 1;
    cos->ndim = 2;
    cos->dtype = D41F_DTYPE_F32;
    sin->data = static_cast<float *>(args->cos_sin_cache->data) + half;
    sin->shape[0] = args->cos_sin_cache->shape[0];
    sin->shape[1] = half;
    sin->stride[0] = args->cos_sin_cache->stride[0];
    sin->stride[1] = 1;
    sin->ndim = 2;
    sin->dtype = D41F_DTYPE_F32;

    std::memset(out, 0, sizeof(*out));
    out->x = args->kv;
    out->weight = args->weight;
    out->positions = args->positions;
    out->cos = cos;
    out->sin = sin;
    out->out_bf16 = args->out;
    out->num_heads = 1;
    out->head_dim = D41F_KV_NORM_ROPE_HEAD_DIM;
    out->do_norm = 1;
    out->norm_eps = args->norm_eps;
    out->do_rope = 1;
    out->rotary_dim = D41F_KV_NORM_ROPE_ROPE_DIM;
    out->rope_offset = D41F_KV_NORM_ROPE_OFFSET;
    out->is_neox = 0;
    out->conjugate = 0;
    out->do_hadamard = 0;
    out->hadamard_scale = 1.0f;
    if (args->cast_back != 0) {
        out->cast_fmt = D41F_CAST_FMT_E4M3;
        out->num_per_channels = D41F_KV_NORM_ROPE_CAST_GROUP;
        out->round_sf = 1;
        out->sf_format = D41F_SF_FORMAT_UE8M0;
        out->bf16_stage = D41F_BF16_STAGE_CAST_BACK;
    } else {
        out->cast_fmt = D41F_CAST_FMT_NONE;
        out->num_per_channels = 0;
        out->round_sf = 0;
        out->sf_format = D41F_SF_FORMAT_NONE;
        out->bf16_stage = D41F_BF16_STAGE_TRANSFORM;
    }
    out->return_bf16 = 1;
    out->return_quant = 0;
    out->cache_quantized_dtype = 0;
    out->cache_quantized_elements = 0;
    out->cache_elements_per_sf = 0;
    out->cache_bf16_elements = 0;
    out->cache_do_cast = 0;
    out->cache_sf_format = D41F_SF_FORMAT_NONE;
    out->cache_token_interleaved = 0;
    out->block_size = 0;
    out->small_batch = 0;
    out->slot_mapping = nullptr;
    if (plan->store != 0) {
        // The decode branch of the same upstream call: out_args is the cache
        // instead of (well, in addition to) the bf16 tensor. Every scalar is the
        // cast's own value; the block size is the caller's ring, not a constant.
        out->cache_quant = args->cache_quant;
        out->cache_sf = args->cache_sf;
        out->slot_mapping = args->slot_mapping;
        out->cache_quantized_dtype = D41F_CAST_FMT_E4M3;
        out->cache_quantized_elements = D41F_KV_NORM_ROPE_HEAD_DIM;
        out->cache_elements_per_sf = D41F_KV_NORM_ROPE_CAST_GROUP;
        out->cache_bf16_elements = 0;
        out->cache_do_cast = 1;
        out->cache_sf_format = D41F_SF_FORMAT_UE8M0;
        out->cache_token_interleaved = 1;
        out->block_size = plan->cache_block_size;
    }
}

}  // namespace

int32_t d41f_kv_norm_rope_ref(const d41f_kv_norm_rope_args *args, void *stream) {
    (void)stream;
    d41f_kv_norm_rope_plan plan{};
    int32_t rc = d41f_int_kv_norm_rope_validate(args, &plan);
    if (rc == D41F_OK) {
        rc = d41f_int_kv_norm_rope_check_positions(args, &plan);
    }
    if (rc != D41F_OK) {
        return rc;
    }
    d41f_tensor cos;
    d41f_tensor sin;
    d41f_fused_transform_args transform;
    build_transform_args(args, &plan, &transform, &cos, &sin);
    return d41f_fused_transform_ref(&transform, nullptr);
}

/* Weak fallback for the dispatching entry, the same convention as
 * csrc/w4c_fused2_ops.cpp: without DS41F_WITH_CUDA_OPS=1 (and therefore without
 * csrc/cuda/w5_kvnorm_cuda.cu) the entry *is* the host reference, so a build
 * without CUDA operators can never silently run half a device path. */
#if defined(__GNUC__) || defined(__clang__)
#define D41F_WEAK_ORACLE __attribute__((weak))
#else
#define D41F_WEAK_ORACLE
#endif

D41F_WEAK_ORACLE int32_t d41f_kv_norm_rope(const d41f_kv_norm_rope_args *args, void *stream) {
    return d41f_kv_norm_rope_ref(args, stream);
}

D41F_WEAK_ORACLE int32_t d41f_kv_norm_rope_mode(const d41f_kv_norm_rope_args *args,
                                              void *stream, int32_t native_rsqrt) {
    if (native_rsqrt != 0 && native_rsqrt != 1) {
        return failf(D41F_ERR_INVALID, "kv_norm_rope_mode: native_rsqrt must be 0 or 1");
    }
    if (native_rsqrt == 1) {
        return failf(D41F_ERR_BACKEND, "kv_norm_rope_mode: native rsqrt requires the CUDA entry");
    }
    return d41f_kv_norm_rope(args, stream);
}


/* Present so a reference to the probe links in a build without CUDA operators;
 * the CUDA translation unit's strong definition returns 1 instead. */
D41F_WEAK_ORACLE int32_t d41f_kv_norm_rope_device_active(void) { return 0; }

/* ------------------------------------------------------------------------- *
 * d41f_kv_norm_pre_rope - the compressor's pre-RoPE RMSNorm, in the host
 * loop's summation order. csrc/d41f_abi_kvnorm.h states why the order is the
 * contract; this body is that loop, expression for expression.
 * ------------------------------------------------------------------------- */

namespace {

/* The host loop's two roundings, kept as two roundings.
 *
 * `sum = sum + x[d] * x[d]` rounds the product and then the add. A GNU C++
 * build contracts that pair into one fma by default (-ffp-contract=fast), which
 * rounds once and changes the sum. The volatile store is what stops the
 * contraction; it is also the only portable way to say "round here" without
 * depending on the compiler's flags. This body is the oracle, not a hot path,
 * so the store is cheap next to being wrong. */
float pre_rope_mul(float a, float b) {
    volatile float product = a * b;
    return product;
}

float pre_rope_add(float a, float b) {
    volatile float sum = a + b;
    return sum;
}

float pre_rope_bf16_to_f32(uint16_t bits) {
    const uint32_t word = static_cast<uint32_t>(bits) << 16;
    float value = 0.0f;
    std::memcpy(&value, &word, sizeof(value));
    return value;
}

/* tapio::f32_to_bf16 (ds41f-cli/src/tapio.rs), bit for bit: round to nearest
 * even, and quiet a NaN instead of letting the carry run into the exponent.
 * The host loop this entry reproduces calls that function. */
uint16_t pre_rope_f32_to_bf16(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    const uint32_t round = 0x7FFFu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>((bits + round) >> 16);
}

int32_t require_pre_rope_tensor(const d41f_tensor *tensor, const char *name, int32_t ndim,
                                int32_t dtype) {
    if (tensor == nullptr) {
        return failf(D41F_ERR_INVALID, "kv_norm_pre_rope: %s is null", name);
    }
    if (tensor->data == nullptr) {
        return failf(D41F_ERR_INVALID, "kv_norm_pre_rope: %s data is null", name);
    }
    if (tensor->ndim != ndim) {
        return failf(D41F_ERR_SHAPE, "kv_norm_pre_rope: %s must be %d-D, got ndim %d", name,
                     static_cast<int>(ndim), static_cast<int>(tensor->ndim));
    }
    if (tensor->dtype != dtype) {
        return failf(D41F_ERR_UNSUPPORTED, "kv_norm_pre_rope: %s dtype %s is not %s", name,
                     dtype_name(tensor->dtype), dtype_name(dtype));
    }
    return D41F_OK;
}

bool pre_rope_aligned(const d41f_tensor *tensor) {
    return reinterpret_cast<uintptr_t>(tensor->data) % 16u == 0u;
}

}  // namespace

int32_t d41f_int_kv_norm_pre_rope_validate(const d41f_kv_norm_pre_rope_args *args,
                                           d41f_kv_norm_pre_rope_plan *plan) {
    if (plan == nullptr) {
        return failf(D41F_ERR_INVALID, "kv_norm_pre_rope: plan is null");
    }
    if (args == nullptr) {
        return failf(D41F_ERR_INVALID, "kv_norm_pre_rope: args is null");
    }
    std::memset(plan, 0, sizeof(*plan));
    if (!(args->norm_eps >= 0.0f) || std::isnan(args->norm_eps)) {
        return failf(D41F_ERR_INVALID, "kv_norm_pre_rope: norm_eps %g must be finite and >= 0",
                     static_cast<double>(args->norm_eps));
    }

    int32_t rc = require_pre_rope_tensor(args->x, "x", 3, kDtypeBF16);
    if (rc != D41F_OK) {
        return rc;
    }
    if (args->x->shape[1] != 1 ||
        args->x->shape[2] != D41F_KV_NORM_PRE_ROPE_HEAD_DIM) {
        return failf(D41F_ERR_SHAPE, "kv_norm_pre_rope: x shape is [%lld, %lld, %lld], expected "
                     "[*, 1, %d]", static_cast<long long>(args->x->shape[0]),
                     static_cast<long long>(args->x->shape[1]),
                     static_cast<long long>(args->x->shape[2]),
                     static_cast<int>(D41F_KV_NORM_PRE_ROPE_HEAD_DIM));
    }
    if (args->x->shape[0] < 0) {
        return failf(D41F_ERR_INVALID, "kv_norm_pre_rope: x has %lld rows",
                     static_cast<long long>(args->x->shape[0]));
    }
    if (args->x->stride[2] != 1) {
        return failf(D41F_ERR_UNSUPPORTED, "kv_norm_pre_rope: x last axis must be dense, "
                     "stride[2] %lld is not 1", static_cast<long long>(args->x->stride[2]));
    }
    if (args->x->stride[1] < D41F_KV_NORM_PRE_ROPE_HEAD_DIM) {
        return failf(D41F_ERR_UNSUPPORTED, "kv_norm_pre_rope: x row stride %lld is shorter than "
                     "the %d-wide row", static_cast<long long>(args->x->stride[1]),
                     static_cast<int>(D41F_KV_NORM_PRE_ROPE_HEAD_DIM));
    }
    if (args->x->stride[0] < args->x->stride[1]) {
        return failf(D41F_ERR_UNSUPPORTED, "kv_norm_pre_rope: x row-to-row stride %lld is "
                     "smaller than its head stride %lld",
                     static_cast<long long>(args->x->stride[0]),
                     static_cast<long long>(args->x->stride[1]));
    }
    if ((args->x->stride[0] * 2) % 16 != 0 || (args->x->stride[1] * 2) % 16 != 0) {
        return failf(D41F_ERR_UNSUPPORTED, "kv_norm_pre_rope: x row strides %lld/%lld are not "
                     "16-byte multiples", static_cast<long long>(args->x->stride[0] * 2),
                     static_cast<long long>(args->x->stride[1] * 2));
    }
    if (!pre_rope_aligned(args->x)) {
        return failf(D41F_ERR_UNSUPPORTED, "kv_norm_pre_rope: x base pointer is not 16-byte "
                     "aligned");
    }

    rc = require_pre_rope_tensor(args->weight, "weight", 1, kDtypeBF16);
    if (rc != D41F_OK) {
        return rc;
    }
    if (args->weight->shape[0] != D41F_KV_NORM_PRE_ROPE_HEAD_DIM ||
        args->weight->stride[0] != 1) {
        return failf(D41F_ERR_SHAPE, "kv_norm_pre_rope: weight must be [%d] contiguous, got "
                     "[%lld] stride[0] %lld", static_cast<int>(D41F_KV_NORM_PRE_ROPE_HEAD_DIM),
                     static_cast<long long>(args->weight->shape[0]),
                     static_cast<long long>(args->weight->stride[0]));
    }
    if (!pre_rope_aligned(args->weight)) {
        return failf(D41F_ERR_UNSUPPORTED, "kv_norm_pre_rope: weight base pointer is not "
                     "16-byte aligned");
    }

    rc = require_pre_rope_tensor(args->out, "out", 3, kDtypeBF16);
    if (rc != D41F_OK) {
        return rc;
    }
    if (args->out->shape[1] != 1 || args->out->shape[2] != D41F_KV_NORM_PRE_ROPE_HEAD_DIM) {
        return failf(D41F_ERR_SHAPE, "kv_norm_pre_rope: out shape is [%lld, %lld, %lld], "
                     "expected [*, 1, %d]", static_cast<long long>(args->out->shape[0]),
                     static_cast<long long>(args->out->shape[1]),
                     static_cast<long long>(args->out->shape[2]),
                     static_cast<int>(D41F_KV_NORM_PRE_ROPE_HEAD_DIM));
    }
    if (args->out->shape[0] < args->x->shape[0]) {
        return failf(D41F_ERR_SHAPE, "kv_norm_pre_rope: out holds %lld rows but x has %lld",
                     static_cast<long long>(args->out->shape[0]),
                     static_cast<long long>(args->x->shape[0]));
    }
    if (args->out->stride[2] != 1 ||
        args->out->stride[1] != D41F_KV_NORM_PRE_ROPE_HEAD_DIM ||
        args->out->stride[0] != D41F_KV_NORM_PRE_ROPE_HEAD_DIM) {
        return failf(D41F_ERR_UNSUPPORTED, "kv_norm_pre_rope: out must be dense ([%d, %d, 1]), "
                     "got strides [%lld, %lld, %lld]",
                     static_cast<int>(D41F_KV_NORM_PRE_ROPE_HEAD_DIM),
                     static_cast<int>(D41F_KV_NORM_PRE_ROPE_HEAD_DIM),
                     static_cast<long long>(args->out->stride[0]),
                     static_cast<long long>(args->out->stride[1]),
                     static_cast<long long>(args->out->stride[2]));
    }
    if (!pre_rope_aligned(args->out)) {
        return failf(D41F_ERR_UNSUPPORTED, "kv_norm_pre_rope: out base pointer is not 16-byte "
                     "aligned");
    }

    if (args->row_scale != nullptr) {
        rc = require_pre_rope_tensor(args->row_scale, "row_scale", 1, kDtypeF32);
        if (rc != D41F_OK) {
            return rc;
        }
        if (args->row_scale->shape[0] < args->x->shape[0]) {
            return failf(D41F_ERR_SHAPE, "kv_norm_pre_rope: row_scale holds %lld rows but x has "
                         "%lld", static_cast<long long>(args->row_scale->shape[0]),
                         static_cast<long long>(args->x->shape[0]));
        }
        if (args->row_scale->stride[0] != 1) {
            return failf(D41F_ERR_UNSUPPORTED, "kv_norm_pre_rope: row_scale must be contiguous, "
                         "stride[0] %lld is not 1",
                         static_cast<long long>(args->row_scale->stride[0]));
        }
        if (!pre_rope_aligned(args->row_scale)) {
            return failf(D41F_ERR_UNSUPPORTED, "kv_norm_pre_rope: row_scale base pointer is not "
                         "16-byte aligned");
        }
    }

    plan->n = args->x->shape[0];
    plan->in_stride0 = args->x->stride[0];
    plan->norm_eps = args->norm_eps;
    return D41F_OK;
}

int32_t d41f_kv_norm_pre_rope_ref(const d41f_kv_norm_pre_rope_args *args, void *stream) {
    (void)stream;
    d41f_kv_norm_pre_rope_plan plan{};
    const int32_t rc = d41f_int_kv_norm_pre_rope_validate(args, &plan);
    if (rc != D41F_OK) {
        return rc;
    }
    const uint16_t *x = static_cast<const uint16_t *>(args->x->data);
    const uint16_t *weight = static_cast<const uint16_t *>(args->weight->data);
    uint16_t *out = static_cast<uint16_t *>(args->out->data);
    float *row_scale =
        args->row_scale != nullptr ? static_cast<float *>(args->row_scale->data) : nullptr;
    for (int64_t row = 0; row < plan.n; ++row) {
        const uint16_t *x_row = x + row * plan.in_stride0;
        float sum = 0.0f;
        for (int32_t d = 0; d < D41F_KV_NORM_PRE_ROPE_HEAD_DIM; ++d) {
            const float value = pre_rope_bf16_to_f32(x_row[d]);
            sum = pre_rope_add(sum, pre_rope_mul(value, value));
        }
        const float mean =
            sum / static_cast<float>(D41F_KV_NORM_PRE_ROPE_HEAD_DIM);
        const float rstd = 1.0f / std::sqrt(mean + plan.norm_eps);
        if (row_scale != nullptr) {
            row_scale[row] = rstd;
        }
        uint16_t *out_row = out + row * D41F_KV_NORM_PRE_ROPE_HEAD_DIM;
        for (int32_t d = 0; d < D41F_KV_NORM_PRE_ROPE_HEAD_DIM; ++d) {
            const float xv = pre_rope_bf16_to_f32(x_row[d]);
            const float wv = pre_rope_bf16_to_f32(weight[d]);
            out_row[d] = pre_rope_f32_to_bf16(pre_rope_mul(pre_rope_mul(xv, rstd), wv));
        }
    }
    return D41F_OK;
}

/* Weak fallback, same convention as the entry above: without
 * DS41F_WITH_CUDA_OPS=1 (and therefore without csrc/cuda/w5_kvnorm_cuda.cu) this
 * entry *is* the host reference. */
D41F_WEAK_ORACLE int32_t d41f_kv_norm_pre_rope(const d41f_kv_norm_pre_rope_args *args,
                                               void *stream) {
    return d41f_kv_norm_pre_rope_ref(args, stream);
}

/* Present so a reference to the probe links in a build without CUDA operators;
 * the CUDA translation unit's strong definition returns 1 instead. The linkage
 * is `extern "C"` here (the sibling probe above is C++-mangled, so Rust cannot
 * call it on this arm): the weak definition is what the sandbox's dispatch
 * probe resolves to, and a CUDA-ops build resolves the strong one first. */
extern "C" {
D41F_WEAK_ORACLE int32_t d41f_kv_norm_pre_rope_device_active(void) { return 0; }
}
