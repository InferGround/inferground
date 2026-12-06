/* prefill_attn_ops.cpp - the shared gate, the host oracle and the dispatching
 * entry of a build without the device translation unit.
 *
 * Contract: csrc/d41f_abi_prefill_attn.h. The device body is
 * csrc/cuda/prefill_attn_cuda.cu; build.rs defines `D41F_PREFILL_ATTN_DEVICE`
 * when that translation unit is compiled, and this file then defines neither the
 * dispatcher nor its dispatch-kind probe, so exactly one body of
 * `d41f_prefill_attn_index` exists in the archive.
 *
 * The arithmetic is the composition of the two upstream TileLang entries the
 * port would otherwise call (expand_swa_index_tl(width=128) and
 * kv_index_cat_tl(window=128, topk=512, out_stride=640)), with the same int32
 * modular behaviour: the swa expansion wraps offset+col and len1+len2, and the
 * ca rebase wraps value+total_k+total_k_swa. `-1` is a sentinel and never
 * rebased.
 */

#include <cstdarg>
#include <cstdint>
#include <cstdio>

#include "d41f_abi.h"
#include "d41f_abi_prefill_attn.h"
#include "d41f_internal.h"

namespace {

constexpr int32_t kDtypeI32 = 5;

int32_t failf(int32_t code, const char *format, ...) {
    char message[256];
    va_list args;
    va_start(args, format);
    std::vsnprintf(message, sizeof(message), format, args);
    va_end(args);
    d41f_internal_set_error(message);
    return code;
}

/* The kernels compute in int32 and the upstream swa oracle feeds offsets that
 * deliberately overflow, so the host body must wrap instead of promoting. */
int32_t i32_add(int32_t lhs, int32_t rhs) {
    return static_cast<int32_t>(static_cast<uint32_t>(lhs) + static_cast<uint32_t>(rhs));
}

int32_t i32_sub(int32_t lhs, int32_t rhs) {
    return static_cast<int32_t>(static_cast<uint32_t>(lhs) - static_cast<uint32_t>(rhs));
}

/* Row-major i32 matrix: rank two, positive extents, inner stride one and a row
 * stride that covers the row. `role` names the argument in the rejection. */
int32_t require_i32_matrix(const d41f_tensor *tensor, const char *role) {
    if (tensor == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: descriptor is null", role);
    }
    if (tensor->ndim != 2) {
        return failf(D41F_ERR_SHAPE, "%s: expected 2-D, got ndim %d", role,
                     static_cast<int>(tensor->ndim));
    }
    if (tensor->dtype != kDtypeI32) {
        return failf(D41F_ERR_UNSUPPORTED, "%s: dtype %d is not int32 (%d)", role,
                     static_cast<int>(tensor->dtype), static_cast<int>(kDtypeI32));
    }
    if (tensor->data == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: data is null", role);
    }
    if (tensor->shape[0] <= 0 || tensor->shape[1] <= 0) {
        return failf(D41F_ERR_SHAPE, "%s: extents (%lld,%lld) must be positive", role,
                     static_cast<long long>(tensor->shape[0]),
                     static_cast<long long>(tensor->shape[1]));
    }
    if (tensor->stride[1] != 1 || tensor->stride[0] < tensor->shape[1]) {
        return failf(D41F_ERR_SHAPE,
                     "%s: row-major layout required, got stride (%lld,%lld) for shape[1] %lld",
                     role, static_cast<long long>(tensor->stride[0]),
                     static_cast<long long>(tensor->stride[1]),
                     static_cast<long long>(tensor->shape[1]));
    }
    return D41F_OK;
}

}  // namespace

extern "C" int32_t d41f_int_prefill_attn_index_validate(
    const d41f_tensor *pivots, const d41f_tensor *topk, const d41f_tensor *index,
    int32_t out_stride, int32_t total_k_swa, int32_t total_k,
    d41f_prefill_attn_index_geometry *geometry) {
    (void)total_k_swa;
    (void)total_k;

    int32_t rc = require_i32_matrix(pivots, "prefill_attn_index: pivots");
    if (rc == D41F_OK) {
        rc = require_i32_matrix(topk, "prefill_attn_index: topk");
    }
    if (rc == D41F_OK) {
        rc = require_i32_matrix(index, "prefill_attn_index: index");
    }
    if (rc != D41F_OK) {
        return rc;
    }
    if (pivots->shape[1] != 4) {
        return failf(D41F_ERR_SHAPE, "prefill_attn_index: pivots must be [rows,4], got [%lld,%lld]",
                     static_cast<long long>(pivots->shape[0]),
                     static_cast<long long>(pivots->shape[1]));
    }
    const int64_t rows = pivots->shape[0];
    if (topk->shape[0] != rows || index->shape[0] != rows) {
        return failf(D41F_ERR_SHAPE,
                     "prefill_attn_index: row counts disagree (pivots %lld, topk %lld, index %lld)",
                     static_cast<long long>(rows), static_cast<long long>(topk->shape[0]),
                     static_cast<long long>(index->shape[0]));
    }
    if (rows > 2147483647LL) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "prefill_attn_index: %lld rows do not fit the kernel's int32 row index",
                     static_cast<long long>(rows));
    }
    const int64_t topk_cols = topk->shape[1];
    const int64_t cols = index->shape[1];
    if (cols < static_cast<int64_t>(D41F_PREFILL_ATTN_WINDOW) + topk_cols) {
        return failf(D41F_ERR_SHAPE,
                     "prefill_attn_index: index width %lld is narrower than window %d + topk %lld",
                     static_cast<long long>(cols), D41F_PREFILL_ATTN_WINDOW,
                     static_cast<long long>(topk_cols));
    }
    if (out_stride <= 0) {
        return failf(D41F_ERR_INVALID, "prefill_attn_index: out_stride %d must be positive",
                     static_cast<int>(out_stride));
    }
    if (index->stride[0] != static_cast<int64_t>(out_stride)) {
        return failf(D41F_ERR_SHAPE,
                     "prefill_attn_index: out_stride %d does not match index->stride[0] %lld",
                     static_cast<int>(out_stride), static_cast<long long>(index->stride[0]));
    }
    if (static_cast<int64_t>(out_stride) < cols) {
        return failf(D41F_ERR_SHAPE,
                     "prefill_attn_index: out_stride %d is narrower than the row %lld",
                     static_cast<int>(out_stride), static_cast<long long>(cols));
    }
    if (geometry != nullptr) {
        geometry->rows = rows;
        geometry->window = D41F_PREFILL_ATTN_WINDOW;
        geometry->topk_cols = topk_cols;
        geometry->cols = cols;
        geometry->out_stride = out_stride;
    }
    return D41F_OK;
}

extern "C" int32_t d41f_prefill_attn_index_ref(const d41f_tensor *pivots, const d41f_tensor *topk,
                                               d41f_tensor *index, int32_t out_stride,
                                               int32_t total_k_swa, int32_t total_k,
                                               void *stream) {
    (void)stream;  // host code; the stream is part of the ABI shape

    d41f_prefill_attn_index_geometry geometry{};
    const int32_t status = d41f_int_prefill_attn_index_validate(
        pivots, topk, index, out_stride, total_k_swa, total_k, &geometry);
    if (status != D41F_OK) {
        return status;
    }

    const int32_t *pivot_data = static_cast<const int32_t *>(pivots->data);
    const int32_t *topk_data = static_cast<const int32_t *>(topk->data);
    int32_t *index_data = static_cast<int32_t *>(index->data);
    const int32_t shift = i32_add(total_k, total_k_swa);
    for (int64_t row = 0; row < geometry.rows; ++row) {
        const int32_t *pivot = pivot_data + row * pivots->stride[0];
        const int32_t offset1 = pivot[0];
        const int32_t len1 = pivot[1];
        const int32_t offset2 = pivot[2];
        const int32_t len2 = pivot[3];
        // The kernel compares against the int32 sum, so a wrapped len1+len2 must
        // clip exactly the same columns here.
        const int32_t second_end = i32_add(len1, len2);
        const int32_t second_base = i32_sub(offset2, len1);
        int32_t *row_out = index_data + row * geometry.out_stride;
        for (int64_t col = 0; col < geometry.window; ++col) {
            const int32_t column = static_cast<int32_t>(col);
            if (col < static_cast<int64_t>(len1)) {
                row_out[col] = i32_add(offset1, column);
            } else if (col < static_cast<int64_t>(second_end)) {
                row_out[col] = i32_add(second_base, column);
            } else {
                row_out[col] = -1;
            }
        }
        const int32_t *topk_row = topk_data + row * topk->stride[0];
        for (int64_t col = 0; col < geometry.topk_cols; ++col) {
            const int32_t value = topk_row[col];
            row_out[geometry.window + col] = (value == -1) ? -1 : i32_add(value, shift);
        }
        for (int64_t col = geometry.window + geometry.topk_cols; col < geometry.cols; ++col) {
            row_out[col] = -1;
        }
    }
    d41f_internal_set_error("");
    return D41F_OK;
}

#if defined(D41F_PREFILL_ATTN_DEVICE)

/* csrc/cuda/prefill_attn_cuda.cu is in this build and is the only definition of
 * `d41f_prefill_attn_index` and `d41f_prefill_attn_index_dispatch_kind`.
 * Defining either here would put two bodies of one entry in the archive, and GNU
 * ld resolves an archive member by the first one that defines the symbol. */

#elif defined(DS41F_WITH_CUDA_OPS) || defined(D41F_WITH_VENDOR)

/* A device build without the translated launcher: refuse by name. The oracle
 * would dereference cudaMalloc memory on the CPU, which is a dead process rather
 * than a status code, so falling back to it is not a legal option here. */
extern "C" int32_t d41f_prefill_attn_index_dispatch_kind(void) { return 0; }

extern "C" int32_t d41f_prefill_attn_index(const d41f_tensor *pivots, const d41f_tensor *topk,
                                           d41f_tensor *index, int32_t out_stride,
                                           int32_t total_k_swa, int32_t total_k, void *stream) {
    (void)pivots;
    (void)topk;
    (void)index;
    (void)out_stride;
    (void)total_k_swa;
    (void)total_k;
    (void)stream;
    return failf(D41F_ERR_BACKEND,
                 "d41f_prefill_attn_index: this is a device build with no compiled prefill "
                 "attention index kernel (csrc/cuda/prefill_attn_cuda.cu is absent, and the "
                 "build did not select the host oracle: it would read device memory on the "
                 "CPU)");
}

#else

/* The host build: the entry IS the oracle, under the same shared gate. A host
 * build has no device memory, so its operands are host memory by construction. */
extern "C" int32_t d41f_prefill_attn_index_dispatch_kind(void) { return 0; }

extern "C" int32_t d41f_prefill_attn_index(const d41f_tensor *pivots, const d41f_tensor *topk,
                                           d41f_tensor *index, int32_t out_stride,
                                           int32_t total_k_swa, int32_t total_k, void *stream) {
    return d41f_prefill_attn_index_ref(pivots, topk, index, out_stride, total_k_swa, total_k,
                                       stream);
}

#endif
