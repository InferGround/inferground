// w4a_idx_ops.cpp - host reference for the index/metadata operator group.
//
// Upstream modules (DeepInfer deepinfer/model_executor/layers/tilelang_ops/cuda):
//   swa_index.py             expand_swa_index_tl(width)       -> d41f_swa_index_expand
//   kv_index_cat.py          kv_index_cat_tl(...)             -> d41f_kv_index_cat
//   compute_seqlens_k_zos.py compute_seqlens_k_zos_tl(nextn)  -> d41f_seqlens_k_zos
//
// Contract: csrc/d41f_abi_w4a_idx.h. These bodies are the host
// oracle: they use the same int32 modular arithmetic as the device kernels, so a
// parity harness can compare them element by element on any machine. Each entry
// names the TileLang kernel that will replace its loops once the CUDA backing
// lands; the entry name and signature do not change at that point.

#include "d41f_abi.h"
#include "d41f_internal.h"

#include <cstdarg>
#include <cstdio>

namespace {

// Element type of every tensor in this group (see d41f_abi.h: 5 = i32).
constexpr int32_t kDtypeI32 = 5;

void set_error(const char *format, ...) {
    char message[256];
    va_list args;
    va_start(args, format);
    std::vsnprintf(message, sizeof(message), format, args);
    va_end(args);
    d41f_internal_set_error(message);
}

// The device kernels compute in int32 and the upstream swa_index oracle feeds
// offsets that deliberately overflow (e.g. offset1 = 2147483645, width = 4096),
// so the host reference must wrap instead of promoting to int64 and saturating.
// Unsigned arithmetic makes the wrap well defined; the final cast back to int32
// is two's complement on every compiler this tree supports.
int32_t i32_add(int32_t lhs, int32_t rhs) {
    return static_cast<int32_t>(static_cast<uint32_t>(lhs) + static_cast<uint32_t>(rhs));
}

int32_t i32_sub(int32_t lhs, int32_t rhs) {
    return static_cast<int32_t>(static_cast<uint32_t>(lhs) - static_cast<uint32_t>(rhs));
}

// Shared per-argument gate: descriptor well formed, group dtype, and the layout
// documented in the header. `ndim` is 1 (contiguous) or 2 (row-major, row pad
// allowed). `role` names the argument so a four-tensor entry says which one is
// wrong.
int32_t require_index_tensor(const d41f_tensor *tensor, const char *role, int32_t ndim) {
    if (tensor == nullptr) {
        set_error("%s: descriptor is null", role);
        return D41F_ERR_INVALID;
    }
    if (tensor->ndim < 1 || tensor->ndim > 4) {
        set_error("%s: ndim %d out of range", role, static_cast<int>(tensor->ndim));
        return D41F_ERR_INVALID;
    }
    for (int32_t axis = 0; axis < tensor->ndim; ++axis) {
        if (tensor->shape[axis] <= 0) {
            set_error("%s: shape[%d] must be positive", role, static_cast<int>(axis));
            return D41F_ERR_SHAPE;
        }
        if (tensor->stride[axis] < 0) {
            set_error("%s: stride[%d] must be non-negative", role, static_cast<int>(axis));
            return D41F_ERR_INVALID;
        }
    }
    if (tensor->data == nullptr) {
        set_error("%s: data is null", role);
        return D41F_ERR_INVALID;
    }
    if (tensor->ndim != ndim) {
        set_error("%s: expected %d-D, got ndim %d", role, static_cast<int>(ndim),
                  static_cast<int>(tensor->ndim));
        return D41F_ERR_SHAPE;
    }
    if (tensor->dtype != kDtypeI32) {
        set_error("%s: dtype %d is not int32 (5)", role, static_cast<int>(tensor->dtype));
        return D41F_ERR_UNSUPPORTED;
    }
    if (ndim == 1) {
        if (tensor->stride[0] != 1) {
            set_error("%s: 1-D tensors must be contiguous, stride[0] is %lld", role,
                      static_cast<long long>(tensor->stride[0]));
            return D41F_ERR_SHAPE;
        }
    } else if (tensor->stride[1] != 1 || tensor->stride[0] < tensor->shape[1]) {
        set_error("%s: row-major layout required, got stride (%lld,%lld) for shape[1] %lld", role,
                  static_cast<long long>(tensor->stride[0]),
                  static_cast<long long>(tensor->stride[1]),
                  static_cast<long long>(tensor->shape[1]));
        return D41F_ERR_SHAPE;
    }
    return D41F_OK;
}

}  // namespace

extern "C" {

int32_t d41f_swa_index_expand_ref(const d41f_tensor *pivots, d41f_tensor *output, int32_t width,
                              void *stream) {
    // Host reference: the stream is inert here, but it stays in the signature so
    // the CUDA backing can consume it without an ABI change.
    (void)stream;

    int32_t rc = require_index_tensor(pivots, "swa_index_expand: pivots", 2);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_index_tensor(output, "swa_index_expand: output", 2);
    if (rc != D41F_OK) {
        return rc;
    }
    if (pivots->shape[1] != 4) {
        set_error("swa_index_expand: pivots must be [n,4], got [%lld,%lld]",
                  static_cast<long long>(pivots->shape[0]),
                  static_cast<long long>(pivots->shape[1]));
        return D41F_ERR_SHAPE;
    }
    if (width <= 0) {
        set_error("swa_index_expand: width must be positive, got %d", static_cast<int>(width));
        return D41F_ERR_INVALID;
    }
    if (output->shape[0] != pivots->shape[0]) {
        set_error("swa_index_expand: output has %lld rows, pivots has %lld",
                  static_cast<long long>(output->shape[0]),
                  static_cast<long long>(pivots->shape[0]));
        return D41F_ERR_SHAPE;
    }
    if (output->shape[1] != static_cast<int64_t>(width)) {
        set_error("swa_index_expand: width %d does not match output->shape[1] %lld",
                  static_cast<int>(width), static_cast<long long>(output->shape[1]));
        return D41F_ERR_SHAPE;
    }

    const int64_t rows = pivots->shape[0];
    const int64_t cols = static_cast<int64_t>(width);
    const int32_t *pivot_data = static_cast<const int32_t *>(pivots->data);
    int32_t *output_data = static_cast<int32_t *>(output->data);

    // CUDA backing: expand_swa_index_tl(width) takes over here with
    // T.Kernel(ceildiv(n,4), ceildiv(width, cols_per_tile), threads=128),
    // cols_per_tile = min(1024, next_pow2(width)); the per-column arithmetic
    // below is the body of that kernel. rows_per_tile = 4 stays a grid detail.
    for (int64_t row = 0; row < rows; ++row) {
        const int32_t *pivot = pivot_data + row * pivots->stride[0];
        const int32_t offset1 = pivot[0];
        const int32_t len1 = pivot[1];
        const int32_t offset2 = pivot[2];
        const int32_t len2 = pivot[3];
        // The kernel compares against the int32 sum, so a wrapped len1+len2 must
        // clip exactly the same columns here.
        const int32_t second_end = i32_add(len1, len2);
        const int32_t second_base = i32_sub(offset2, len1);
        int32_t *row_out = output_data + row * output->stride[0];
        for (int64_t col = 0; col < cols; ++col) {
            const int32_t column = static_cast<int32_t>(col);
            if (col < static_cast<int64_t>(len1)) {
                row_out[col] = i32_add(offset1, column);
            } else if (col < static_cast<int64_t>(second_end)) {
                row_out[col] = i32_add(second_base, column);
            } else {
                row_out[col] = -1;
            }
        }
    }

    d41f_internal_set_error("");
    return D41F_OK;
}

int32_t d41f_kv_index_cat_ref(const d41f_tensor *kv_index, const d41f_tensor *kv_ca_index,
                          d41f_tensor *kv_index_out, d41f_tensor *kv_ca_index_out,
                          int32_t total_k_swa, int32_t total_k, void *stream) {
    (void)stream;  // see d41f_swa_index_expand

    int32_t rc = require_index_tensor(kv_index, "kv_index_cat: kv_index", 2);
    if (rc == D41F_OK) {
        rc = require_index_tensor(kv_ca_index, "kv_index_cat: kv_ca_index", 2);
    }
    if (rc == D41F_OK) {
        rc = require_index_tensor(kv_index_out, "kv_index_cat: kv_index_out", 2);
    }
    if (rc == D41F_OK) {
        rc = require_index_tensor(kv_ca_index_out, "kv_index_cat: kv_ca_index_out", 2);
    }
    if (rc != D41F_OK) {
        return rc;
    }

    const int64_t total_q = kv_index->shape[0];
    const int64_t window_size = kv_index->shape[1];
    const int64_t topk_tokens = kv_ca_index->shape[1];
    if (kv_ca_index->shape[0] != total_q) {
        set_error("kv_index_cat: kv_ca_index has %lld rows, kv_index has %lld",
                  static_cast<long long>(kv_ca_index->shape[0]),
                  static_cast<long long>(total_q));
        return D41F_ERR_SHAPE;
    }
    if (kv_index_out->shape[0] != total_q || kv_index_out->shape[1] != window_size) {
        set_error("kv_index_cat: kv_index_out must be [%lld,%lld], got [%lld,%lld]",
                  static_cast<long long>(total_q), static_cast<long long>(window_size),
                  static_cast<long long>(kv_index_out->shape[0]),
                  static_cast<long long>(kv_index_out->shape[1]));
        return D41F_ERR_SHAPE;
    }
    if (kv_ca_index_out->shape[0] != total_q || kv_ca_index_out->shape[1] != topk_tokens) {
        set_error("kv_index_cat: kv_ca_index_out must be [%lld,%lld], got [%lld,%lld]",
                  static_cast<long long>(total_q), static_cast<long long>(topk_tokens),
                  static_cast<long long>(kv_ca_index_out->shape[0]),
                  static_cast<long long>(kv_ca_index_out->shape[1]));
        return D41F_ERR_SHAPE;
    }
    // out_stride is only carried by the descriptors: require_index_tensor already
    // enforced stride[0] >= shape[1] per output, so the row pad is writable and
    // the rows never overlap.

    // The kernel adds `total_k + total_k_swa` as one int32 term and wraps like the
    // device does; -1 is a sentinel and must stay -1.
    const int32_t shift = i32_add(total_k, total_k_swa);
    const int32_t *swa_in = static_cast<const int32_t *>(kv_index->data);
    const int32_t *ca_in = static_cast<const int32_t *>(kv_ca_index->data);
    int32_t *swa_out = static_cast<int32_t *>(kv_index_out->data);
    int32_t *ca_out = static_cast<int32_t *>(kv_ca_index_out->data);

    // CUDA backing: kv_index_cat_tl(dtype, window_size, topk_tokens, out_stride)
    // replaces these two loops. The long-row branch (max(next_pow2) >= 512) runs
    // two pipelined copies, the short-row branch one fused pipeline; both write
    // the same elements, so the host oracle covers either branch.
    for (int64_t row = 0; row < total_q; ++row) {
        const int32_t *src = swa_in + row * kv_index->stride[0];
        int32_t *dst = swa_out + row * kv_index_out->stride[0];
        for (int64_t col = 0; col < window_size; ++col) {
            dst[col] = src[col];
        }
    }
    for (int64_t row = 0; row < total_q; ++row) {
        const int32_t *src = ca_in + row * kv_ca_index->stride[0];
        int32_t *dst = ca_out + row * kv_ca_index_out->stride[0];
        for (int64_t col = 0; col < topk_tokens; ++col) {
            const int32_t value = src[col];
            dst[col] = (value == -1) ? -1 : i32_add(value, shift);
        }
    }

    d41f_internal_set_error("");
    return D41F_OK;
}

int32_t d41f_seqlens_k_zos_ref(d41f_tensor *seqlens_k, const d41f_tensor *seqlens_q,
                           const d41f_tensor *remap, const d41f_tensor *prev_num_accepted_tokens,
                           int32_t nextn, void *stream) {
    (void)stream;  // see d41f_swa_index_expand

    int32_t rc = require_index_tensor(seqlens_k, "seqlens_k_zos: seqlens_k", 1);
    if (rc == D41F_OK) {
        rc = require_index_tensor(seqlens_q, "seqlens_k_zos: seqlens_q", 1);
    }
    if (rc == D41F_OK) {
        rc = require_index_tensor(remap, "seqlens_k_zos: remap", 1);
    }
    if (rc == D41F_OK) {
        rc = require_index_tensor(prev_num_accepted_tokens,
                                  "seqlens_k_zos: prev_num_accepted_tokens", 1);
    }
    if (rc != D41F_OK) {
        return rc;
    }

    const int64_t n_seq = seqlens_k->shape[0];
    if (seqlens_q->shape[0] != n_seq || remap->shape[0] != n_seq) {
        set_error("seqlens_k_zos: seqlens_q/remap need %lld elements, got %lld/%lld",
                  static_cast<long long>(n_seq), static_cast<long long>(seqlens_q->shape[0]),
                  static_cast<long long>(remap->shape[0]));
        return D41F_ERR_SHAPE;
    }
    if (nextn < 1) {
        set_error("seqlens_k_zos: nextn must be >= 1, got %d", static_cast<int>(nextn));
        return D41F_ERR_INVALID;
    }

    const int64_t n_prev_seq = prev_num_accepted_tokens->shape[0];
    int32_t *sk = static_cast<int32_t *>(seqlens_k->data);
    const int32_t *sq = static_cast<const int32_t *>(seqlens_q->data);
    const int32_t *rm = static_cast<const int32_t *>(remap->data);
    const int32_t *prev = static_cast<const int32_t *>(prev_num_accepted_tokens->data);

    // Validate remap before writing: the device kernel would read out of bounds,
    // the host oracle rejects instead, and must not leave seqlens_k half updated.
    for (int64_t i = 0; i < n_seq; ++i) {
        const int32_t prev_index = rm[i];
        if (prev_index != -1 &&
            (prev_index < 0 || static_cast<int64_t>(prev_index) >= n_prev_seq)) {
            set_error("seqlens_k_zos: remap[%lld]=%d is outside [-1,%lld)",
                      static_cast<long long>(i), static_cast<int>(prev_index),
                      static_cast<long long>(n_prev_seq));
            return D41F_ERR_INVALID;
        }
    }

    // CUDA backing: compute_seqlens_k_zos_tl(nextn) takes over here with
    // T.Kernel(ceildiv(n_seq,128), threads=128); one lane per sequence, and the
    // `remap != -1` branch is the only per-element divergence.
    for (int64_t i = 0; i < n_seq; ++i) {
        int32_t value = i32_add(sk[i], sq[i]);
        const int32_t prev_index = rm[i];
        if (prev_index != -1) {
            value = i32_add(value, i32_sub(prev[prev_index], nextn));
        }
        sk[i] = value;
    }

    d41f_internal_set_error("");
    return D41F_OK;
}

/* Weak oracle fallbacks for the three dispatching entries.
 *
 * The CUDA launcher TU (csrc/cuda/w4a_idx_kv_cuda.cu) defines these entries
 * strongly under DS41F_WITH_CUDA_OPS=1; the linker then drops these weak
 * definitions, so a call either reaches a compiled CUDA kernel or returns
 * D41F_ERR_UNSUPPORTED naming the requested variant. Without the CUDA TU these
 * weak definitions are the only ones, so the entry is exactly the host
 * reference that the mock build and the oracle unit tests use. The switch is
 * link-time; there is no runtime fallback from a compiled kernel to the oracle.
 */
#if defined(__GNUC__) || defined(__clang__)
#define D41F_WEAK_ORACLE __attribute__((weak))
#else
#define D41F_WEAK_ORACLE
#endif

D41F_WEAK_ORACLE int32_t d41f_swa_index_expand(const d41f_tensor *pivots, d41f_tensor *output,
                                              int32_t width, void *stream) {
    return d41f_swa_index_expand_ref(pivots, output, width, stream);
}

D41F_WEAK_ORACLE int32_t d41f_kv_index_cat(const d41f_tensor *kv_index,
                                           const d41f_tensor *kv_ca_index,
                                           d41f_tensor *kv_index_out,
                                           d41f_tensor *kv_ca_index_out, int32_t total_k_swa,
                                           int32_t total_k, void *stream) {
    return d41f_kv_index_cat_ref(kv_index, kv_ca_index, kv_index_out, kv_ca_index_out,
                                 total_k_swa, total_k, stream);
}

D41F_WEAK_ORACLE int32_t d41f_seqlens_k_zos(d41f_tensor *seqlens_k, const d41f_tensor *seqlens_q,
                                            const d41f_tensor *remap,
                                            const d41f_tensor *prev_num_accepted_tokens,
                                            int32_t nextn, void *stream) {
    return d41f_seqlens_k_zos_ref(seqlens_k, seqlens_q, remap, prev_num_accepted_tokens, nextn,
                                  stream);
}

}  // extern "C"
