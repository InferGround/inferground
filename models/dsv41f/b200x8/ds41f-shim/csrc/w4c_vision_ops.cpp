// w4c_vision_ops.cpp - host reference for the "vision" operator group.
//
// Upstream module (DeepInfer
// deepinfer/model_executor/layers/tilelang_ops/cuda/image_embed_ops.py):
//   replace_input_embeds_tl(hidden)                 -> d41f_vision_replace_input_embeds
//   rgb_pad_to_patches_tl(patch_size)               -> d41f_vision_rgb_pad_to_patches
//   batch_downsample_tl(ratio, dim, do_downsample, dtype)
//                                                   -> d41f_vision_batch_downsample
//
// Contract: csrc/d41f_abi_w4c_vision.h (read it first: it fixes the dtypes, the
// int64-as-u8-byte-view convention, the centering / patch-order rules and the
// "a rejected call writes nothing" rule).
//
// These bodies are the host oracle: they reproduce the TileLang kernels element
// for element, so a parity harness can compare them on any machine. Each entry
// names the kernel that replaces its loops once the CUDA backing lands; the
// entry name, the signature and every per-element expression stay unchanged at
// that point. Every check runs before the first write, so a rejected call
// leaves the output untouched.
//
// CUDA takeover:
//   d41f_vision_replace_input_embeds -> replace_input_embeds_tl, grid
//     num_tokens, 128 threads, one row per CTA; the offset / pad validation stays
//     on the host (it is a pre-pass, not part of the copy).
//   d41f_vision_rgb_pad_to_patches -> rgb_pad_to_patches_tl, grid total_patches,
//     128 threads, 3 * patch_size^2 elements per CTA with 128-aligned striding;
//     --fmad=false keeps the normalization sequence bit-identical to this file.
//   d41f_vision_batch_downsample -> batch_downsample_tl, grid
//     num_downsampled_patch, 256 threads, d * d x dim window tiles; the prefix /
//     image-id consistency pre-pass stays on the host.

#include "d41f_abi.h"
#include "d41f_abi_w4c_vision.h"
#include "d41f_internal.h"

#include <algorithm>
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

// Formats the reason and leaves it in the shim's single thread-local slot.
int32_t failf(int32_t code, const char *format, ...) {
    char message[256];
    va_list args;
    va_start(args, format);
    std::vsnprintf(message, sizeof(message), format, args);
    va_end(args);
    d41f_internal_set_error(message);
    return code;
}

// Non-null, well formed, non-negative extents and strides, non-null data. A zero
// extent is legal in this group: a text-only merge has no images row and an
// all-cached batch has no downsampled patch, so the extent policy is per entry.
int32_t require_desc(const d41f_tensor *tensor, const char *role) {
    if (tensor == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: descriptor is null", role);
    }
    if (tensor->ndim < 1 || tensor->ndim > 4) {
        return failf(D41F_ERR_INVALID, "%s: ndim %d out of range", role,
                     static_cast<int>(tensor->ndim));
    }
    for (int32_t axis = 0; axis < tensor->ndim; ++axis) {
        if (tensor->shape[axis] < 0) {
            return failf(D41F_ERR_SHAPE, "%s: shape[%d] is %lld", role,
                         static_cast<int>(axis), static_cast<long long>(tensor->shape[axis]));
        }
        if (tensor->stride[axis] < 0) {
            return failf(D41F_ERR_INVALID, "%s: stride[%d] must be non-negative", role,
                         static_cast<int>(axis));
        }
    }
    if (tensor->data == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: data is null", role);
    }
    return D41F_OK;
}

// Every extent of the first `ndim` axes must be positive.
int32_t require_positive(const d41f_tensor *tensor, const char *role) {
    const int32_t rc = require_desc(tensor, role);
    if (rc != D41F_OK) {
        return rc;
    }
    for (int32_t axis = 0; axis < tensor->ndim; ++axis) {
        if (tensor->shape[axis] == 0) {
            return failf(D41F_ERR_SHAPE, "%s: shape[%d] must be positive", role,
                         static_cast<int>(axis));
        }
    }
    return D41F_OK;
}

int32_t require_dtype(const d41f_tensor *tensor, const char *role, int32_t dtype_code,
                      const char *dtype_name) {
    if (tensor->dtype != dtype_code) {
        return failf(D41F_ERR_UNSUPPORTED, "%s: dtype %d is not %s (%d)", role,
                     static_cast<int>(tensor->dtype), dtype_name, static_cast<int>(dtype_code));
    }
    return D41F_OK;
}

// 1-D, contiguous, of the expected length.
int32_t require_vector(const d41f_tensor *tensor, const char *role, int32_t dtype_code,
                       const char *dtype_name, int64_t len) {
    int32_t rc = require_desc(tensor, role);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_dtype(tensor, role, dtype_code, dtype_name);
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
        return failf(D41F_ERR_UNSUPPORTED, "%s: must be contiguous, stride[0] is %lld", role,
                     static_cast<long long>(tensor->stride[0]));
    }
    return D41F_OK;
}

// Row-major 2-D: innermost stride 1 and a row stride that covers the columns (the
// row pad is never read). `zero_rows_ok` covers the empty-image / empty-batch
// calls the wrappers forward.
int32_t require_matrix(const d41f_tensor *tensor, const char *role, int32_t dtype_code,
                       const char *dtype_name, int64_t rows, int64_t cols, bool zero_rows_ok) {
    int32_t rc = require_desc(tensor, role);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_dtype(tensor, role, dtype_code, dtype_name);
    if (rc != D41F_OK) {
        return rc;
    }
    if (tensor->ndim != 2) {
        return failf(D41F_ERR_SHAPE, "%s: expected 2-D, got ndim %d", role,
                     static_cast<int>(tensor->ndim));
    }
    if (tensor->shape[0] != rows || tensor->shape[1] != cols) {
        return failf(D41F_ERR_SHAPE, "%s: expected (%lld, %lld), got (%lld, %lld)", role,
                     static_cast<long long>(rows), static_cast<long long>(cols),
                     static_cast<long long>(tensor->shape[0]),
                     static_cast<long long>(tensor->shape[1]));
    }
    if (rows == 0 && !zero_rows_ok) {
        return failf(D41F_ERR_SHAPE, "%s: must have at least one row", role);
    }
    if (tensor->stride[1] != 1) {
        return failf(D41F_ERR_UNSUPPORTED, "%s: must be row-major (stride[1] == 1), got %lld",
                     role, static_cast<long long>(tensor->stride[1]));
    }
    if (tensor->stride[0] < cols) {
        return failf(D41F_ERR_SHAPE, "%s: row stride %lld is below %lld (overlapping rows)", role,
                     static_cast<long long>(tensor->stride[0]),
                     static_cast<long long>(cols));
    }
    return D41F_OK;
}

// An upstream int64 vector crosses as the u8 byte view (8 * len, stride 1).
int32_t require_i64_vector(const d41f_tensor *tensor, const char *role, int64_t *out_len) {
    int32_t rc = require_desc(tensor, role);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_dtype(tensor, role, kDtypeU8, "u8 (int64 byte view)");
    if (rc != D41F_OK) {
        return rc;
    }
    if (tensor->ndim != 1) {
        return failf(D41F_ERR_SHAPE, "%s: int64 byte view must be 1-D, got ndim %d", role,
                     static_cast<int>(tensor->ndim));
    }
    if (tensor->shape[0] % 8 != 0) {
        return failf(D41F_ERR_SHAPE, "%s: byte extent %lld is not a multiple of 8", role,
                     static_cast<long long>(tensor->shape[0]));
    }
    if (tensor->stride[0] != 1) {
        return failf(D41F_ERR_UNSUPPORTED, "%s: byte view must be contiguous, stride[0] is %lld",
                     role, static_cast<long long>(tensor->stride[0]));
    }
    *out_len = tensor->shape[0] / 8;
    return D41F_OK;
}

// A (rows, 2) int64 table crosses as the u8 byte view (rows, 16).
int32_t require_i64_pair_table(const d41f_tensor *tensor, const char *role, int64_t rows) {
    int32_t rc = require_desc(tensor, role);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_dtype(tensor, role, kDtypeU8, "u8 (int64 byte view)");
    if (rc != D41F_OK) {
        return rc;
    }
    if (tensor->ndim != 2) {
        return failf(D41F_ERR_SHAPE, "%s: int64 byte view must be 2-D, got ndim %d", role,
                     static_cast<int>(tensor->ndim));
    }
    if (tensor->shape[0] != rows || tensor->shape[1] != 16) {
        return failf(D41F_ERR_SHAPE, "%s: expected (%lld, 16) bytes, got (%lld, %lld)", role,
                     static_cast<long long>(rows), static_cast<long long>(tensor->shape[0]),
                     static_cast<long long>(tensor->shape[1]));
    }
    if (tensor->stride[1] != 1) {
        return failf(D41F_ERR_UNSUPPORTED, "%s: byte view must be row-major, stride[1] is %lld",
                     role, static_cast<long long>(tensor->stride[1]));
    }
    if (tensor->stride[0] < 16) {
        return failf(D41F_ERR_SHAPE, "%s: row stride %lld is below 16 (overlapping rows)", role,
                     static_cast<long long>(tensor->stride[0]));
    }
    return D41F_OK;
}

int64_t load_i64_at(const d41f_tensor *tensor, int64_t index) {
    int64_t value;
    std::memcpy(&value, static_cast<const uint8_t *>(tensor->data) + index * 8, sizeof(value));
    return value;
}

void load_i64_pair_at(const d41f_tensor *tensor, int64_t row, int64_t *first, int64_t *second) {
    const uint8_t *base = static_cast<const uint8_t *>(tensor->data) + row * tensor->stride[0];
    std::memcpy(first, base, sizeof(*first));
    std::memcpy(second, base + 8, sizeof(*second));
}

// bf16 is carried as its raw 16 bits (the same u16 convention as the bf16 GEMM).
inline float bf16_to_f32(uint16_t bits) {
    const uint32_t widened = static_cast<uint32_t>(bits) << 16;
    float value;
    std::memcpy(&value, &widened, sizeof(value));
    return value;
}

// Round-half-to-even f32 -> bf16, the PTX `cvt.rn.bf16.f32` rounding.
inline uint16_t f32_to_bf16(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7F800000u) == 0x7F800000u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    const uint32_t rounding_bias = 0x7FFFu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>((bits + rounding_bias) >> 16);
}

// Python banker's rounding of (grid - real) * 0.5, spelled the way the upstream
// kernel spells it (integer half, bumped only on an odd half).
int64_t centered_offset(int64_t gap) {
    int64_t offset = gap / 2;
    if ((gap % 2) == 1 && (offset % 2) == 1) {
        offset += 1;
    }
    return offset;
}

// `(byte / 255 - mean) / std` in f32, evaluated as the source expression does.
inline float normalize_byte(uint8_t byte, float mean, float std) {
    return (static_cast<float>(byte) / 255.0f - mean) / std;
}

}  // namespace

extern "C" {

int32_t d41f_vision_replace_input_embeds_ref(d41f_tensor *input_embeds,
                                             const d41f_tensor *input_ids,
                                             const d41f_tensor *images_embeds,
                                             const d41f_tensor *image_token_offset,
                                             const d41f_tensor *image_pad_token_ids,
                                             const d41f_tensor *image_pad_embeds,
                                             int32_t image_token_id, int32_t hidden,
                                             void *stream) {
    (void)stream;

    if (hidden < 1) {
        return failf(D41F_ERR_INVALID, "replace_input_embeds: hidden must be >= 1, got %d",
                     hidden);
    }
    if ((image_pad_token_ids == nullptr) != (image_pad_embeds == nullptr)) {
        return failf(D41F_ERR_INVALID,
                     "replace_input_embeds: image_pad_token_ids and image_pad_embeds must be "
                     "absent or present together");
    }

    int32_t rc = require_positive(input_embeds, "replace_input_embeds: input_embeds");
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_dtype(input_embeds, "replace_input_embeds: input_embeds", kDtypeBF16, "bf16");
    if (rc != D41F_OK) {
        return rc;
    }
    if (input_embeds->ndim != 2) {
        return failf(D41F_ERR_SHAPE, "replace_input_embeds: input_embeds must be 2-D, got ndim %d",
                     static_cast<int>(input_embeds->ndim));
    }
    if (input_embeds->shape[1] != hidden) {
        return failf(D41F_ERR_SHAPE,
                     "replace_input_embeds: input_embeds has %lld columns but hidden is %d",
                     static_cast<long long>(input_embeds->shape[1]), hidden);
    }
    if (input_embeds->stride[1] != 1) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "replace_input_embeds: input_embeds must be row-major (stride[1] == 1), got "
                     "%lld",
                     static_cast<long long>(input_embeds->stride[1]));
    }
    if (input_embeds->stride[0] < hidden) {
        return failf(D41F_ERR_SHAPE,
                     "replace_input_embeds: input_embeds row stride %lld is below hidden %d "
                     "(overlapping rows)",
                     static_cast<long long>(input_embeds->stride[0]), hidden);
    }
    const int64_t num_tokens = input_embeds->shape[0];

    rc = require_vector(input_ids, "replace_input_embeds: input_ids", kDtypeI32, "i32",
                        num_tokens);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_vector(image_token_offset, "replace_input_embeds: image_token_offset", kDtypeI32,
                        "i32", num_tokens);
    if (rc != D41F_OK) {
        return rc;
    }

    rc = require_desc(images_embeds, "replace_input_embeds: images_embeds");
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_dtype(images_embeds, "replace_input_embeds: images_embeds", kDtypeBF16, "bf16");
    if (rc != D41F_OK) {
        return rc;
    }
    if (images_embeds->ndim != 2) {
        return failf(D41F_ERR_SHAPE,
                     "replace_input_embeds: images_embeds must be 2-D, got ndim %d",
                     static_cast<int>(images_embeds->ndim));
    }
    if (images_embeds->shape[1] != hidden) {
        return failf(D41F_ERR_SHAPE,
                     "replace_input_embeds: images_embeds has %lld columns but hidden is %d",
                     static_cast<long long>(images_embeds->shape[1]), hidden);
    }
    if (images_embeds->stride[1] != 1 || images_embeds->stride[0] < hidden) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "replace_input_embeds: images_embeds must be row-major with a row stride >= "
                     "hidden, got (%lld, %lld)",
                     static_cast<long long>(images_embeds->stride[0]),
                     static_cast<long long>(images_embeds->stride[1]));
    }
    const int64_t img_rows = images_embeds->shape[0];

    int64_t pad_rows = 0;
    if (image_pad_token_ids != nullptr) {
        rc = require_positive(image_pad_token_ids, "replace_input_embeds: image_pad_token_ids");
        if (rc != D41F_OK) {
            return rc;
        }
        rc = require_dtype(image_pad_token_ids, "replace_input_embeds: image_pad_token_ids",
                           kDtypeI32, "i32");
        if (rc != D41F_OK) {
            return rc;
        }
        if (image_pad_token_ids->ndim != 1) {
            return failf(D41F_ERR_SHAPE,
                         "replace_input_embeds: image_pad_token_ids must be 1-D, got ndim %d",
                         static_cast<int>(image_pad_token_ids->ndim));
        }
        if (image_pad_token_ids->stride[0] != 1) {
            return failf(D41F_ERR_UNSUPPORTED,
                         "replace_input_embeds: image_pad_token_ids must be contiguous, stride[0] "
                         "is %lld",
                         static_cast<long long>(image_pad_token_ids->stride[0]));
        }
        pad_rows = image_pad_token_ids->shape[0];
        rc = require_matrix(image_pad_embeds, "replace_input_embeds: image_pad_embeds", kDtypeBF16,
                            "bf16", pad_rows, hidden, false);
        if (rc != D41F_OK) {
            return rc;
        }
    }

    const int32_t *ids = static_cast<const int32_t *>(input_ids->data);
    const int32_t *offsets = static_cast<const int32_t *>(image_token_offset->data);

    // The offset table must be the wrapper's canonical inclusive prefix count:
    // unchanged on a non-image token, exactly +1 on an image token. That rejects a
    // zero-based (off-by-one) table, a stale table, a repeated rank (overlap), a
    // rank beyond images_embeds and a gap that would leave a row unused.
    int64_t prefix = 0;
    for (int64_t token = 0; token < num_tokens; ++token) {
        const bool is_image = ids[token] == image_token_id;
        const int64_t expected = prefix + (is_image ? 1 : 0);
        if (static_cast<int64_t>(offsets[token]) != expected) {
            return failf(D41F_ERR_SHAPE,
                         "replace_input_embeds: image_token_offset[%lld] is %d but the inclusive "
                         "prefix count of the image-token positions is %lld",
                         static_cast<long long>(token), static_cast<int>(offsets[token]),
                         static_cast<long long>(expected));
        }
        if (is_image) {
            if (expected > img_rows) {
                return failf(D41F_ERR_SHAPE,
                             "replace_input_embeds: image rank %lld reaches past the %lld rows of "
                             "images_embeds",
                             static_cast<long long>(expected - 1),
                             static_cast<long long>(img_rows));
            }
            prefix = expected;
        }
    }
    if (prefix != img_rows) {
        return failf(D41F_ERR_SHAPE,
                     "replace_input_embeds: the sequence holds %lld image tokens but "
                     "images_embeds has %lld rows",
                     static_cast<long long>(prefix), static_cast<long long>(img_rows));
    }

    const int32_t *pad_ids =
        image_pad_token_ids != nullptr ? static_cast<const int32_t *>(image_pad_token_ids->data)
                                       : nullptr;
    for (int64_t i = 0; i < pad_rows; ++i) {
        if (pad_ids[i] == image_token_id) {
            return failf(D41F_ERR_INVALID,
                         "replace_input_embeds: image_pad_token_ids[%lld] repeats "
                         "image_token_id %d",
                         static_cast<long long>(i), image_token_id);
        }
        for (int64_t j = 0; j < i; ++j) {
            if (pad_ids[j] == pad_ids[i]) {
                return failf(D41F_ERR_INVALID,
                             "replace_input_embeds: image_pad_token_ids[%lld] and [%lld] are both "
                             "%d (overlapping writes)",
                             static_cast<long long>(j), static_cast<long long>(i),
                             static_cast<int>(pad_ids[i]));
            }
        }
    }

    // Writes start here: every check above ran first.
    uint8_t *dst = static_cast<uint8_t *>(input_embeds->data);
    const int64_t dst_stride = input_embeds->stride[0];
    const uint8_t *src = static_cast<const uint8_t *>(images_embeds->data);
    const int64_t src_stride = images_embeds->stride[0];
    const size_t row_bytes = static_cast<size_t>(hidden) * sizeof(uint16_t);

    for (int64_t token = 0; token < num_tokens; ++token) {
        if (ids[token] != image_token_id) {
            continue;
        }
        const int64_t rank = static_cast<int64_t>(offsets[token]) - 1;
        std::memcpy(dst + token * dst_stride * 2, src + rank * src_stride * 2, row_bytes);
    }
    if (pad_rows > 0) {
        const uint8_t *pad_src = static_cast<const uint8_t *>(image_pad_embeds->data);
        const int64_t pad_stride = image_pad_embeds->stride[0];
        for (int64_t token = 0; token < num_tokens; ++token) {
            for (int64_t i = 0; i < pad_rows; ++i) {
                if (ids[token] == pad_ids[i]) {
                    std::memcpy(dst + token * dst_stride * 2, pad_src + i * pad_stride * 2,
                                row_bytes);
                }
            }
        }
    }
    return D41F_OK;
}

int32_t d41f_vision_rgb_pad_to_patches_ref(const d41f_tensor *image_raw_concat,
                                           const d41f_tensor *cu_raw_bytes,
                                           const d41f_tensor *image_real_sizes,
                                           const d41f_tensor *images_spatial_crop,
                                           const d41f_tensor *cu_seqlens_vit, d41f_tensor *output,
                                           int32_t patch_size, float mean, float std,
                                           float pad_color, void *stream) {
    (void)stream;

    if (patch_size < 1 || patch_size > 4096) {
        return failf(D41F_ERR_INVALID, "rgb_pad_to_patches: patch_size must be in 1..4096, got %d",
                     patch_size);
    }
    if (!std::isfinite(mean)) {
        return failf(D41F_ERR_INVALID, "rgb_pad_to_patches: mean must be finite");
    }
    if (!std::isfinite(std) || !(std > 0.0f)) {
        return failf(D41F_ERR_INVALID, "rgb_pad_to_patches: std must be finite and > 0, got %g",
                     static_cast<double>(std));
    }
    if (!std::isfinite(pad_color) || pad_color < 0.0f || pad_color > 255.0f ||
        std::trunc(pad_color) != pad_color) {
        return failf(D41F_ERR_INVALID,
                     "rgb_pad_to_patches: pad_color must be a finite integral value in [0, 255], "
                     "got %g",
                     static_cast<double>(pad_color));
    }

    int32_t rc = require_positive(image_raw_concat, "rgb_pad_to_patches: image_raw_concat");
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_dtype(image_raw_concat, "rgb_pad_to_patches: image_raw_concat", kDtypeU8, "u8");
    if (rc != D41F_OK) {
        return rc;
    }
    if (image_raw_concat->ndim != 1) {
        return failf(D41F_ERR_SHAPE,
                     "rgb_pad_to_patches: image_raw_concat must be 1-D, got ndim %d",
                     static_cast<int>(image_raw_concat->ndim));
    }
    if (image_raw_concat->stride[0] != 1) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "rgb_pad_to_patches: image_raw_concat must be contiguous, stride[0] is %lld",
                     static_cast<long long>(image_raw_concat->stride[0]));
    }
    const int64_t raw_len = image_raw_concat->shape[0];

    int64_t cu_raw_len = 0;
    rc = require_i64_vector(cu_raw_bytes, "rgb_pad_to_patches: cu_raw_bytes", &cu_raw_len);
    if (rc != D41F_OK) {
        return rc;
    }
    if (cu_raw_len < 2) {
        return failf(D41F_ERR_SHAPE,
                     "rgb_pad_to_patches: cu_raw_bytes holds %lld elements, need num_imgs + 1 >= 2",
                     static_cast<long long>(cu_raw_len));
    }
    const int64_t num_imgs = cu_raw_len - 1;

    rc = require_matrix(image_real_sizes, "rgb_pad_to_patches: image_real_sizes", kDtypeI32, "i32",
                        num_imgs, 2, false);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_matrix(images_spatial_crop, "rgb_pad_to_patches: images_spatial_crop", kDtypeI32,
                        "i32", num_imgs, 2, false);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_vector(cu_seqlens_vit, "rgb_pad_to_patches: cu_seqlens_vit", kDtypeI32, "i32",
                        num_imgs + 1);
    if (rc != D41F_OK) {
        return rc;
    }

    rc = require_positive(output, "rgb_pad_to_patches: output");
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_dtype(output, "rgb_pad_to_patches: output", kDtypeBF16, "bf16");
    if (rc != D41F_OK) {
        return rc;
    }
    if (output->ndim != 4) {
        return failf(D41F_ERR_SHAPE, "rgb_pad_to_patches: output must be 4-D, got ndim %d",
                     static_cast<int>(output->ndim));
    }
    const int64_t side = patch_size;
    const int64_t channel_elems = side * side;
    const int64_t patch_elems = 3 * channel_elems;
    if (output->shape[1] != 3 || output->shape[2] != side || output->shape[3] != side) {
        return failf(D41F_ERR_SHAPE,
                     "rgb_pad_to_patches: output must be (total_patches, 3, %lld, %lld), got "
                     "(..., %lld, %lld, %lld)",
                     static_cast<long long>(side), static_cast<long long>(side),
                     static_cast<long long>(output->shape[1]),
                     static_cast<long long>(output->shape[2]),
                     static_cast<long long>(output->shape[3]));
    }
    if (output->stride[1] != channel_elems || output->stride[2] != side ||
        output->stride[3] != 1 || output->stride[0] != patch_elems) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "rgb_pad_to_patches: output must be dense row-major, got strides (%lld, %lld, "
                     "%lld, %lld)",
                     static_cast<long long>(output->stride[0]),
                     static_cast<long long>(output->stride[1]),
                     static_cast<long long>(output->stride[2]),
                     static_cast<long long>(output->stride[3]));
    }
    const int64_t total_patches = output->shape[0];

    const int32_t *real = static_cast<const int32_t *>(image_real_sizes->data);
    const int64_t real_stride = image_real_sizes->stride[0];
    const int32_t *crop = static_cast<const int32_t *>(images_spatial_crop->data);
    const int64_t crop_stride = images_spatial_crop->stride[0];
    const int32_t *vit = static_cast<const int32_t *>(cu_seqlens_vit->data);

    // Geometry pre-pass: raw byte counts, crops, both prefix tables and the output
    // extent must all agree before a single output element is written.
    if (load_i64_at(cu_raw_bytes, 0) != 0) {
        return failf(D41F_ERR_SHAPE, "rgb_pad_to_patches: cu_raw_bytes[0] must be 0, got %lld",
                     static_cast<long long>(load_i64_at(cu_raw_bytes, 0)));
    }
    if (vit[0] != 0) {
        return failf(D41F_ERR_SHAPE, "rgb_pad_to_patches: cu_seqlens_vit[0] must be 0, got %d",
                     static_cast<int>(vit[0]));
    }
    int64_t raw_cursor = 0;
    int64_t patch_cursor = 0;
    for (int64_t image = 0; image < num_imgs; ++image) {
        const int64_t real_w = real[image * real_stride];
        const int64_t real_h = real[image * real_stride + 1];
        const int64_t n_vit_w = crop[image * crop_stride];
        const int64_t n_vit_h = crop[image * crop_stride + 1];
        if (n_vit_w < 1 || n_vit_h < 1) {
            return failf(D41F_ERR_SHAPE,
                         "rgb_pad_to_patches: images_spatial_crop[%lld] = (%lld, %lld) must be "
                         "positive",
                         static_cast<long long>(image), static_cast<long long>(n_vit_w),
                         static_cast<long long>(n_vit_h));
        }
        const int64_t grid_w = n_vit_w * side;
        const int64_t grid_h = n_vit_h * side;
        if (real_w < 1 || real_h < 1 || real_w > grid_w || real_h > grid_h) {
            return failf(D41F_ERR_SHAPE,
                         "rgb_pad_to_patches: image_real_sizes[%lld] = (%lld, %lld) is outside the "
                         "1..(%lld, %lld) grid",
                         static_cast<long long>(image), static_cast<long long>(real_w),
                         static_cast<long long>(real_h), static_cast<long long>(grid_w),
                         static_cast<long long>(grid_h));
        }
        const int64_t next_raw = load_i64_at(cu_raw_bytes, image + 1);
        const int64_t expect_raw = real_w * real_h * 3;
        if (next_raw - raw_cursor != expect_raw) {
            return failf(D41F_ERR_SHAPE,
                         "rgb_pad_to_patches: cu_raw_bytes[%lld] - cu_raw_bytes[%lld] is %lld but "
                         "image %lld needs real_w * real_h * 3 = %lld bytes",
                         static_cast<long long>(image + 1), static_cast<long long>(image),
                         static_cast<long long>(next_raw - raw_cursor),
                         static_cast<long long>(image), static_cast<long long>(expect_raw));
        }
        raw_cursor = next_raw;

        const int64_t next_vit = vit[image + 1];
        if (next_vit - patch_cursor != n_vit_w * n_vit_h) {
            return failf(D41F_ERR_SHAPE,
                         "rgb_pad_to_patches: cu_seqlens_vit[%lld] - cu_seqlens_vit[%lld] is %lld "
                         "but n_vit_w * n_vit_h is %lld",
                         static_cast<long long>(image + 1), static_cast<long long>(image),
                         static_cast<long long>(next_vit - patch_cursor),
                         static_cast<long long>(n_vit_w * n_vit_h));
        }
        patch_cursor = next_vit;
    }
    if (raw_cursor != raw_len) {
        return failf(D41F_ERR_SHAPE,
                     "rgb_pad_to_patches: cu_raw_bytes[num_imgs] is %lld but image_raw_concat has "
                     "%lld bytes",
                     static_cast<long long>(raw_cursor), static_cast<long long>(raw_len));
    }
    if (patch_cursor != total_patches) {
        return failf(D41F_ERR_SHAPE,
                     "rgb_pad_to_patches: cu_seqlens_vit[num_imgs] is %lld but output has %lld "
                     "patches",
                     static_cast<long long>(patch_cursor), static_cast<long long>(total_patches));
    }

    // Writes start here.
    const uint8_t *raw = static_cast<const uint8_t *>(image_raw_concat->data);
    uint16_t *out = static_cast<uint16_t *>(output->data);
    const float pad_val = normalize_byte(static_cast<uint8_t>(pad_color), mean, std);

    for (int64_t patch = 0; patch < total_patches; ++patch) {
        int64_t image = 0;
        for (int64_t k = 0; k < num_imgs; ++k) {
            if (patch >= static_cast<int64_t>(vit[k + 1])) {
                image = k + 1;
            }
        }
        const int64_t local = patch - static_cast<int64_t>(vit[image]);
        const int64_t n_vit_w = crop[image * crop_stride];
        const int64_t n_vit_h = crop[image * crop_stride + 1];
        const int64_t real_w = real[image * real_stride];
        const int64_t real_h = real[image * real_stride + 1];
        const int64_t tile_row = local / n_vit_w;
        const int64_t tile_col = local % n_vit_w;
        const int64_t left = centered_offset(n_vit_w * side - real_w);
        const int64_t top = centered_offset(n_vit_h * side - real_h);
        const int64_t raw_base = load_i64_at(cu_raw_bytes, image);

        uint16_t *patch_out = out + patch * patch_elems;
        for (int64_t c = 0; c < 3; ++c) {
            for (int64_t ph = 0; ph < side; ++ph) {
                for (int64_t pw = 0; pw < side; ++pw) {
                    const int64_t pixel_row = tile_row * side + ph;
                    const int64_t pixel_col = tile_col * side + pw;
                    const int64_t src_row = pixel_row - top;
                    const int64_t src_col = pixel_col - left;
                    uint16_t value;
                    if (src_row >= 0 && src_row < real_h && src_col >= 0 && src_col < real_w) {
                        const int64_t offset = raw_base + (src_row * real_w + src_col) * 3 + c;
                        const float normalized = normalize_byte(raw[offset], mean, std);
                        value = f32_to_bf16(normalized);
                    } else {
                        value = f32_to_bf16(pad_val);
                    }
                    patch_out[c * channel_elems + ph * side + pw] = value;
                }
            }
        }
    }
    return D41F_OK;
}

int32_t d41f_vision_batch_downsample_ref(const d41f_tensor *images_feature,
                                         const d41f_tensor *images_id,
                                         const d41f_tensor *images_spatial_crop,
                                         const d41f_tensor *cu_seqlen_downsp,
                                         const d41f_tensor *cu_seqlen, d41f_tensor *images_embeds,
                                         d41f_tensor *images_embeds_sum,
                                         int32_t downsample_ratio, int32_t dim,
                                         int32_t do_downsample, void *stream) {
    (void)stream;

    if (downsample_ratio < 1) {
        return failf(D41F_ERR_INVALID, "batch_downsample: downsample_ratio must be >= 1, got %d",
                     downsample_ratio);
    }
    if (dim < 1) {
        return failf(D41F_ERR_INVALID, "batch_downsample: dim must be >= 1, got %d", dim);
    }
    if (do_downsample != 0 && do_downsample != 1) {
        return failf(D41F_ERR_INVALID, "batch_downsample: do_downsample must be 0 or 1, got %d",
                     do_downsample);
    }
    if ((images_embeds == nullptr) == (images_embeds_sum == nullptr)) {
        return failf(D41F_ERR_INVALID,
                     "batch_downsample: exactly one sink must be present (images_embeds_sum for "
                     "do_downsample == 1, images_embeds for do_downsample == 0)");
    }

    int32_t rc = require_desc(images_feature, "batch_downsample: images_feature");
    if (rc != D41F_OK) {
        return rc;
    }
    if (images_feature->dtype != kDtypeF32 && images_feature->dtype != kDtypeBF16) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "batch_downsample: images_feature dtype %d is neither f32 (0) nor bf16 (1)",
                     static_cast<int>(images_feature->dtype));
    }
    const int32_t elem_dtype = images_feature->dtype;
    const bool is_f32 = elem_dtype == kDtypeF32;
    if (images_feature->ndim != 2) {
        return failf(D41F_ERR_SHAPE, "batch_downsample: images_feature must be 2-D, got ndim %d",
                     static_cast<int>(images_feature->ndim));
    }
    if (images_feature->shape[1] != dim) {
        return failf(D41F_ERR_SHAPE,
                     "batch_downsample: images_feature has %lld columns but dim is %d",
                     static_cast<long long>(images_feature->shape[1]), dim);
    }
    if (images_feature->stride[1] != 1) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "batch_downsample: images_feature must be row-major (stride[1] == 1), got %lld",
                     static_cast<long long>(images_feature->stride[1]));
    }
    if (images_feature->stride[0] < dim) {
        return failf(D41F_ERR_SHAPE,
                     "batch_downsample: images_feature row stride %lld is below dim %d "
                     "(overlapping rows)",
                     static_cast<long long>(images_feature->stride[0]), dim);
    }
    const int64_t num_patches = images_feature->shape[0];

    int64_t num_out = 0;
    rc = require_i64_vector(images_id, "batch_downsample: images_id", &num_out);
    if (rc != D41F_OK) {
        return rc;
    }
    int64_t num_cu = 0;
    rc = require_i64_vector(cu_seqlen, "batch_downsample: cu_seqlen", &num_cu);
    if (rc != D41F_OK) {
        return rc;
    }
    if (num_cu < 2) {
        return failf(D41F_ERR_SHAPE,
                     "batch_downsample: cu_seqlen holds %lld elements, need num_img + 1 >= 2",
                     static_cast<long long>(num_cu));
    }
    const int64_t num_img = num_cu - 1;
    rc = require_i64_pair_table(images_spatial_crop, "batch_downsample: images_spatial_crop",
                                num_img);
    if (rc != D41F_OK) {
        return rc;
    }
    int64_t num_cu_downsp = 0;
    rc = require_i64_vector(cu_seqlen_downsp, "batch_downsample: cu_seqlen_downsp", &num_cu_downsp);
    if (rc != D41F_OK) {
        return rc;
    }
    if (num_cu_downsp != num_img + 1) {
        return failf(D41F_ERR_SHAPE,
                     "batch_downsample: cu_seqlen_downsp holds %lld elements, expected num_img + 1 "
                     "= %lld",
                     static_cast<long long>(num_cu_downsp), static_cast<long long>(num_img + 1));
    }

    const int64_t ratio = downsample_ratio;
    const int64_t aspect = ratio * ratio;
    const int64_t dim_out = is_f32 ? 4 : 2;

    if (do_downsample != 0) {
        if (images_embeds != nullptr) {
            return failf(D41F_ERR_INVALID,
                         "batch_downsample: images_embeds must be null when do_downsample == 1");
        }
        rc = require_matrix(images_embeds_sum, "batch_downsample: images_embeds_sum", elem_dtype,
                            is_f32 ? "f32" : "bf16", num_out, dim, true);
        if (rc != D41F_OK) {
            return rc;
        }
    } else {
        if (images_embeds_sum != nullptr) {
            return failf(D41F_ERR_INVALID,
                         "batch_downsample: images_embeds_sum must be null when do_downsample == 0");
        }
        rc = require_desc(images_embeds, "batch_downsample: images_embeds");
        if (rc != D41F_OK) {
            return rc;
        }
        rc = require_dtype(images_embeds, "batch_downsample: images_embeds", elem_dtype,
                           is_f32 ? "f32" : "bf16");
        if (rc != D41F_OK) {
            return rc;
        }
        if (images_embeds->ndim != 4) {
            return failf(D41F_ERR_SHAPE,
                         "batch_downsample: images_embeds must be 4-D, got ndim %d",
                         static_cast<int>(images_embeds->ndim));
        }
        if (images_embeds->shape[0] != num_out || images_embeds->shape[1] != dim ||
            images_embeds->shape[2] != ratio || images_embeds->shape[3] != ratio) {
            return failf(D41F_ERR_SHAPE,
                         "batch_downsample: images_embeds must be (%lld, %d, %lld, %lld), got "
                         "(%lld, %lld, %lld, %lld)",
                         static_cast<long long>(num_out), dim, static_cast<long long>(ratio),
                         static_cast<long long>(ratio),
                         static_cast<long long>(images_embeds->shape[0]),
                         static_cast<long long>(images_embeds->shape[1]),
                         static_cast<long long>(images_embeds->shape[2]),
                         static_cast<long long>(images_embeds->shape[3]));
        }
        if (images_embeds->stride[1] != aspect || images_embeds->stride[2] != ratio ||
            images_embeds->stride[3] != 1 || images_embeds->stride[0] != dim * aspect) {
            return failf(D41F_ERR_UNSUPPORTED,
                         "batch_downsample: images_embeds must be dense row-major, got strides "
                         "(%lld, %lld, %lld, %lld)",
                         static_cast<long long>(images_embeds->stride[0]),
                         static_cast<long long>(images_embeds->stride[1]),
                         static_cast<long long>(images_embeds->stride[2]),
                         static_cast<long long>(images_embeds->stride[3]));
        }
    }

    // Prefix / crop / id consistency pre-pass. The upstream wrapper derives both
    // prefix tables and images_id from the crops with cumsum + searchsorted; this
    // re-derives them and rejects a stale table or a mis-pointed id instead of
    // reading a feature row of the wrong image.
    if (load_i64_at(cu_seqlen, 0) != 0) {
        return failf(D41F_ERR_SHAPE, "batch_downsample: cu_seqlen[0] must be 0, got %lld",
                     static_cast<long long>(load_i64_at(cu_seqlen, 0)));
    }
    if (load_i64_at(cu_seqlen_downsp, 0) != 0) {
        return failf(D41F_ERR_SHAPE, "batch_downsample: cu_seqlen_downsp[0] must be 0, got %lld",
                     static_cast<long long>(load_i64_at(cu_seqlen_downsp, 0)));
    }
    int64_t patch_cursor = 0;
    int64_t out_cursor = 0;
    for (int64_t image = 0; image < num_img; ++image) {
        int64_t width = 0;
        int64_t height = 0;
        load_i64_pair_at(images_spatial_crop, image, &width, &height);
        if (width < 0 || height < 0) {
            return failf(D41F_ERR_SHAPE,
                         "batch_downsample: images_spatial_crop[%lld] = (%lld, %lld) is negative",
                         static_cast<long long>(image), static_cast<long long>(width),
                         static_cast<long long>(height));
        }
        const int64_t downsp_w = (width + ratio - 1) / ratio;
        const int64_t downsp_h = (height + ratio - 1) / ratio;
        const int64_t next_patch = load_i64_at(cu_seqlen, image + 1);
        if (next_patch - patch_cursor != width * height) {
            return failf(D41F_ERR_SHAPE,
                         "batch_downsample: cu_seqlen[%lld] - cu_seqlen[%lld] is %lld but image %lld "
                         "has w * h = %lld patches",
                         static_cast<long long>(image + 1), static_cast<long long>(image),
                         static_cast<long long>(next_patch - patch_cursor),
                         static_cast<long long>(image), static_cast<long long>(width * height));
        }
        patch_cursor = next_patch;
        const int64_t next_out = load_i64_at(cu_seqlen_downsp, image + 1);
        if (next_out - out_cursor != downsp_w * downsp_h) {
            return failf(D41F_ERR_SHAPE,
                         "batch_downsample: cu_seqlen_downsp[%lld] - cu_seqlen_downsp[%lld] is %lld "
                         "but image %lld has ceil(w/d) * ceil(h/d) = %lld downsampled patches",
                         static_cast<long long>(image + 1), static_cast<long long>(image),
                         static_cast<long long>(next_out - out_cursor),
                         static_cast<long long>(image),
                         static_cast<long long>(downsp_w * downsp_h));
        }
        out_cursor = next_out;
    }
    if (patch_cursor != num_patches) {
        return failf(D41F_ERR_SHAPE,
                     "batch_downsample: cu_seqlen[num_img] is %lld but images_feature has %lld rows",
                     static_cast<long long>(patch_cursor),
                     static_cast<long long>(num_patches));
    }
    if (out_cursor != num_out) {
        return failf(D41F_ERR_SHAPE,
                     "batch_downsample: cu_seqlen_downsp[num_img] is %lld but images_id has %lld "
                     "elements",
                     static_cast<long long>(out_cursor), static_cast<long long>(num_out));
    }
    for (int64_t patch = 0; patch < num_out; ++patch) {
        const int64_t image = load_i64_at(images_id, patch);
        if (image < 0 || image >= num_img) {
            return failf(D41F_ERR_SHAPE,
                         "batch_downsample: images_id[%lld] = %lld is outside 0..%lld",
                         static_cast<long long>(patch), static_cast<long long>(image),
                         static_cast<long long>(num_img - 1));
        }
        const int64_t lo = load_i64_at(cu_seqlen_downsp, image);
        const int64_t hi = load_i64_at(cu_seqlen_downsp, image + 1);
        if (patch < lo || patch >= hi) {
            return failf(D41F_ERR_SHAPE,
                         "batch_downsample: images_id[%lld] = %lld but that image owns the output "
                         "range [%lld, %lld)",
                         static_cast<long long>(patch), static_cast<long long>(image),
                         static_cast<long long>(lo), static_cast<long long>(hi));
        }
    }

    // Writes start here.
    const int64_t feature_stride = images_feature->stride[0];
    const uint8_t *feature = static_cast<const uint8_t *>(images_feature->data);
    uint8_t *out_embeds = images_embeds != nullptr ? static_cast<uint8_t *>(images_embeds->data)
                                                   : nullptr;
    uint8_t *out_sum = images_embeds_sum != nullptr
                           ? static_cast<uint8_t *>(images_embeds_sum->data)
                           : nullptr;

    for (int64_t patch = 0; patch < num_out; ++patch) {
        const int64_t image = load_i64_at(images_id, patch);
        int64_t width = 0;
        int64_t height = 0;
        load_i64_pair_at(images_spatial_crop, image, &width, &height);
        const int64_t downsp_w = (width + ratio - 1) / ratio;
        const int64_t downsp_id = patch - load_i64_at(cu_seqlen_downsp, image);
        const int64_t downsp_hid = downsp_id / downsp_w;
        const int64_t downsp_wid = downsp_id % downsp_w;
        const int64_t base_patch = load_i64_at(cu_seqlen, image);

        if (do_downsample != 0) {
            const int64_t valid_h = std::min(ratio, height - downsp_hid * ratio);
            const int64_t valid_w = std::min(ratio, width - downsp_wid * ratio);
            const float inv = 1.0f / static_cast<float>(valid_h * valid_w);
            for (int64_t k = 0; k < dim; ++k) {
                float acc = 0.0f;
                for (int64_t a = 0; a < ratio; ++a) {
                    for (int64_t b = 0; b < ratio; ++b) {
                        const int64_t hid = downsp_hid * ratio + a;
                        const int64_t wid = downsp_wid * ratio + b;
                        if (hid < height && wid < width) {
                            const uint8_t *row = feature +
                                (base_patch + hid * width + wid) * feature_stride * dim_out;
                            if (is_f32) {
                                float value;
                                std::memcpy(&value, row + k * 4, sizeof(value));
                                acc += value;
                            } else {
                                uint16_t bits;
                                std::memcpy(&bits, row + k * 2, sizeof(bits));
                                acc += bf16_to_f32(bits);
                            }
                        }
                    }
                }
                const float value = acc * inv;
                uint8_t *dst = out_sum + (patch * dim + k) * dim_out;
                if (is_f32) {
                    std::memcpy(dst, &value, sizeof(value));
                } else {
                    const uint16_t bits = f32_to_bf16(value);
                    std::memcpy(dst, &bits, sizeof(bits));
                }
            }
        } else {
            for (int64_t k = 0; k < dim; ++k) {
                for (int64_t a = 0; a < ratio; ++a) {
                    for (int64_t b = 0; b < ratio; ++b) {
                        const int64_t hid = downsp_hid * ratio + a;
                        const int64_t wid = downsp_wid * ratio + b;
                        uint8_t *dst =
                            out_embeds + ((patch * dim + k) * aspect + a * ratio + b) * dim_out;
                        if (hid < height && wid < width) {
                            const uint8_t *src = feature +
                                (base_patch + hid * width + wid) * feature_stride * dim_out + k * dim_out;
                            std::memcpy(dst, src, static_cast<size_t>(dim_out));
                        } else {
                            std::memset(dst, 0, static_cast<size_t>(dim_out));
                        }
                    }
                }
            }
        }
    }
    return D41F_OK;
}

/* Weak oracle fallbacks for the three dispatching entries.
 *
 * A CUDA launcher TU (csrc/cuda/w4c_vision_cuda.cu) defines them strongly under
 * DS41F_WITH_CUDA_OPS=1; the linker then drops these weak definitions, so a call
 * either reaches a compiled TileLang kernel or returns D41F_ERR_UNSUPPORTED
 * naming the requested descriptor tuple. It never silently runs the host
 * reference while a kernel is compiled in. Without a CUDA TU this weak
 * definition is the only one, so the entry is exactly the host reference the
 * mock build and the oracle unit tests use. The switch is link-time; there is
 * no runtime fallback from a compiled kernel to the oracle.
 */
#if defined(__GNUC__) || defined(__clang__)
#define D41F_WEAK_ORACLE __attribute__((weak))
#else
#define D41F_WEAK_ORACLE
#endif

D41F_WEAK_ORACLE int32_t d41f_vision_replace_input_embeds(
    d41f_tensor *input_embeds, const d41f_tensor *input_ids, const d41f_tensor *images_embeds,
    const d41f_tensor *image_token_offset, const d41f_tensor *image_pad_token_ids,
    const d41f_tensor *image_pad_embeds, int32_t image_token_id, int32_t hidden, void *stream) {
    return d41f_vision_replace_input_embeds_ref(input_embeds, input_ids, images_embeds,
                                                image_token_offset, image_pad_token_ids,
                                                image_pad_embeds, image_token_id, hidden, stream);
}

D41F_WEAK_ORACLE int32_t d41f_vision_rgb_pad_to_patches(
    const d41f_tensor *image_raw_concat, const d41f_tensor *cu_raw_bytes,
    const d41f_tensor *image_real_sizes, const d41f_tensor *images_spatial_crop,
    const d41f_tensor *cu_seqlens_vit, d41f_tensor *output, int32_t patch_size, float mean,
    float std, float pad_color, void *stream) {
    return d41f_vision_rgb_pad_to_patches_ref(image_raw_concat, cu_raw_bytes, image_real_sizes,
                                              images_spatial_crop, cu_seqlens_vit, output,
                                              patch_size, mean, std, pad_color, stream);
}

D41F_WEAK_ORACLE int32_t d41f_vision_batch_downsample(
    const d41f_tensor *images_feature, const d41f_tensor *images_id,
    const d41f_tensor *images_spatial_crop, const d41f_tensor *cu_seqlen_downsp,
    const d41f_tensor *cu_seqlen, d41f_tensor *images_embeds, d41f_tensor *images_embeds_sum,
    int32_t downsample_ratio, int32_t dim, int32_t do_downsample, void *stream) {
    return d41f_vision_batch_downsample_ref(images_feature, images_id, images_spatial_crop,
                                            cu_seqlen_downsp, cu_seqlen, images_embeds,
                                            images_embeds_sum, downsample_ratio, dim,
                                            do_downsample, stream);
}

}  // extern "C"
