// w4b_gather_ops.cpp - host reference for the "gather" operator group.
//
// Upstream modules (DeepInfer deepinfer/model_executor/layers/tilelang_ops/cuda):
//   gather.py                   gather_tl(D, dtype, index_dtype, x_stride, threads)
//                               -> d41f_gather
//   gather_engram_tokens_zos.py gather_engram_tokens_zos_tl(max_seqlen_q, max_ngram_size,
//                                   engram_compressed_pad_token, image_sentinel)
//                               -> d41f_gather_engram_tokens_zos
//   gather_input_ids_zos.py     gather_input_ids_zos_tl(max_seqlen_q)
//                               -> d41f_gather_input_ids_zos
//
// Contract: csrc/d41f_abi_w4b_gather.h (read it first: it fixes the byte-width
// gather, the inclusive cu_seqlens_q convention and the rejection rules).
//
// These bodies are the host oracle: they reproduce the TileLang kernels element
// for element, including the per-(seq, token) image-sentinel cascade, so a
// parity harness can compare on any machine. Each entry names the kernel that
// replaces its loops once the CUDA backing lands; the entry name, the signature
// and every per-element expression stay unchanged at that point. Every check
// runs before the first write, so a rejected call leaves the output untouched.
//
// Each body is exported as d41f_<op>_ref (the oracle, always compiled) and the
// dispatching name d41f_<op> is a WEAK alias of it (see the bottom of the file).
// csrc/cuda/w4b_gather_kvcache_cuda.cu gives d41f_<op> a strong definition under
// DS41F_WITH_CUDA_OPS=1, so the linker drops the weak alias and a call either
// reaches a compiled kernel or returns D41F_ERR_UNSUPPORTED naming the argument
// tuple. The switch is link-time; there is no runtime fallback.

#include "d41f_abi.h"
#include "d41f_abi_w4b_gather.h"
#include "d41f_internal.h"

#include <cstdarg>
#include <cstdint>
#include <cstdio>

namespace {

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

// Shared per-argument gate: descriptor well formed, group dtype, rank and the
// layout documented in the header (row-major with a row pad for 2-D, contiguous
// for 1-D). `allow_zero` is set for the previous-batch inputs, whose shapes may
// be zero along an axis the kernel skips (prev_n_seq == 0, nextn == 0).
// `role` names the argument so a ten-tensor entry says which one is wrong.
int32_t require_tensor(const d41f_tensor *tensor, const char *role, int32_t dtype_code,
                       const char *dtype_name, int32_t ndim, bool allow_zero) {
    if (tensor == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: descriptor is null", role);
    }
    if (tensor->ndim < 1 || tensor->ndim > 4) {
        return failf(D41F_ERR_INVALID, "%s: ndim %d out of range", role,
                     static_cast<int>(tensor->ndim));
    }
    if (tensor->ndim != ndim) {
        return failf(D41F_ERR_SHAPE, "%s: expected %d-D, got ndim %d", role,
                     static_cast<int>(ndim), static_cast<int>(tensor->ndim));
    }
    if (tensor->dtype != dtype_code) {
        return failf(D41F_ERR_UNSUPPORTED, "%s: dtype %d is not %s (%d)", role,
                     static_cast<int>(tensor->dtype), dtype_name, static_cast<int>(dtype_code));
    }
    for (int32_t axis = 0; axis < tensor->ndim; ++axis) {
        if (tensor->shape[axis] < 0) {
            return failf(D41F_ERR_SHAPE, "%s: shape[%d] is negative", role,
                         static_cast<int>(axis));
        }
        if (tensor->shape[axis] == 0 && !allow_zero) {
            return failf(D41F_ERR_SHAPE, "%s: shape[%d] must be positive", role,
                         static_cast<int>(axis));
        }
        if (tensor->stride[axis] < 0) {
            return failf(D41F_ERR_INVALID, "%s: stride[%d] must be non-negative", role,
                         static_cast<int>(axis));
        }
    }
    if (tensor->data == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: data is null", role);
    }
    if (ndim == 1) {
        if (tensor->stride[0] != 1) {
            return failf(D41F_ERR_SHAPE, "%s: 1-D tensors must be contiguous, stride[0] is %lld",
                         role, static_cast<long long>(tensor->stride[0]));
        }
    } else if (tensor->stride[1] != 1 || tensor->stride[0] < tensor->shape[1]) {
        return failf(D41F_ERR_SHAPE,
                     "%s: row-major layout required, got stride (%lld,%lld) for shape[1] %lld",
                     role, static_cast<long long>(tensor->stride[0]),
                     static_cast<long long>(tensor->stride[1]),
                     static_cast<long long>(tensor->shape[1]));
    }
    return D41F_OK;
}

int32_t require_i32(const d41f_tensor *tensor, const char *role, int32_t ndim) {
    return require_tensor(tensor, role, kDtypeI32, "int32", ndim, false);
}

int32_t require_i32_skippable(const d41f_tensor *tensor, const char *role, int32_t ndim) {
    return require_tensor(tensor, role, kDtypeI32, "int32", ndim, true);
}

// Upstream `gather()` views both operands as int8, so this entry moves bytes.
int32_t require_bytes(const d41f_tensor *tensor, const char *role, int32_t ndim) {
    return require_tensor(tensor, role, kDtypeU8, "u8 (raw byte)", ndim, false);
}

// Re-derives the inclusive prefix of seqlens_q and cross-checks it against the
// caller-supplied cu_seqlens_q and the output row count, in the style of the
// prepare_cp_mirror rule ("a stale table is rejected, not read"). Writes
// nothing. cu_seqlens_q[s] == sum_{k <= s} seqlens_q[k] and total_q == cu[last].
int32_t check_packed_seqlens(const int32_t *seqlens_q, const int32_t *cu_seqlens_q,
                             int64_t n_seq, int64_t total_q, int32_t max_seqlen_q,
                             const char *entry) {
    int64_t running = 0;
    for (int64_t s = 0; s < n_seq; ++s) {
        const int32_t seqlens = seqlens_q[s];
        if (seqlens < 0 || seqlens > max_seqlen_q) {
            return failf(D41F_ERR_INVALID, "%s: seqlens_q[%lld]=%d is outside [0,%d]", entry,
                         static_cast<long long>(s), static_cast<int>(seqlens),
                         static_cast<int>(max_seqlen_q));
        }
        running += static_cast<int64_t>(seqlens);
        if (static_cast<int64_t>(cu_seqlens_q[s]) != running) {
            return failf(D41F_ERR_SHAPE,
                         "%s: cu_seqlens_q[%lld]=%d is not the inclusive prefix %lld", entry,
                         static_cast<long long>(s), static_cast<int>(cu_seqlens_q[s]),
                         static_cast<long long>(running));
        }
    }
    if (running != total_q) {
        return failf(D41F_ERR_SHAPE, "%s: total_q %lld does not match cu_seqlens_q[%lld]=%lld",
                     entry, static_cast<long long>(total_q), static_cast<long long>(n_seq - 1),
                     static_cast<long long>(running));
    }
    return D41F_OK;
}

// remap holds -1 (fresh sequence) or an index into the previous batch. The
// device kernel loads unchecked; the host oracle refuses, and does so before
// any write.
int32_t check_remap(const int32_t *remap, int64_t n_seq, int64_t n_prev_seq,
                    const char *entry) {
    for (int64_t s = 0; s < n_seq; ++s) {
        const int32_t previous = remap[s];
        if (previous < -1 || static_cast<int64_t>(previous) >= n_prev_seq) {
            return failf(D41F_ERR_INVALID, "%s: remap[%lld]=%d is outside [-1,%lld)", entry,
                         static_cast<long long>(s), static_cast<int>(previous),
                         static_cast<long long>(n_prev_seq));
        }
    }
    return D41F_OK;
}

}  // namespace

extern "C" {

int32_t d41f_gather_ref(const d41f_tensor *x, const d41f_tensor *index, d41f_tensor *y, int32_t d,
                    int32_t threads, void *stream) {
    // Host reference: the stream is inert here, but it stays in the signature so
    // the CUDA backing can consume it without an ABI change.
    (void)stream;

    int32_t rc = require_bytes(x, "gather: x", 2);
    if (rc == D41F_OK) {
        rc = require_i32(index, "gather: index", 1);
    }
    if (rc == D41F_OK) {
        rc = require_bytes(y, "gather: y", 2);
    }
    if (rc != D41F_OK) {
        return rc;
    }
    if (d < 1) {
        return failf(D41F_ERR_INVALID, "gather: d must be >= 1, got %d", static_cast<int>(d));
    }
    if (threads < 32 || threads > 1024 || (threads % 32) != 0) {
        return failf(D41F_ERR_INVALID,
                     "gather: threads %d must be a multiple of 32 inside [32,1024]",
                     static_cast<int>(threads));
    }
    const int64_t width = static_cast<int64_t>(d);
    if (x->shape[1] != width || y->shape[1] != width) {
        return failf(D41F_ERR_SHAPE,
                     "gather: d %d disagrees with x->shape[1] %lld / y->shape[1] %lld",
                     static_cast<int>(d), static_cast<long long>(x->shape[1]),
                     static_cast<long long>(y->shape[1]));
    }
    const int64_t n = x->shape[0];
    const int64_t m = index->shape[0];
    if (y->shape[0] != m) {
        return failf(D41F_ERR_SHAPE, "gather: y has %lld rows, index has %lld",
                     static_cast<long long>(y->shape[0]), static_cast<long long>(m));
    }

    const uint8_t *x_bytes = static_cast<const uint8_t *>(x->data);
    const int32_t *index_data = static_cast<const int32_t *>(index->data);
    uint8_t *y_bytes = static_cast<uint8_t *>(y->data);

    // CUDA backing: gather_tl(d, u8, i32, x->stride[0], threads) takes over here
    // with T.Kernel(nbd * nbm, threads=threads), BD = min(next_pow2(d), C) and
    // nbd/nbm from the C branch documented in the header. Every block writes one
    // (row block, column block) tile; the guarded load below is the body of that
    // tile copy, and the zero branch is what keeps an out-of-range index from
    // reading a row.
    for (int64_t i = 0; i < m; ++i) {
        const int32_t row = index_data[i];
        const uint8_t *src = nullptr;
        if (row >= 0 && static_cast<int64_t>(row) < n) {
            src = x_bytes + static_cast<int64_t>(row) * x->stride[0];
        }
        uint8_t *dst = y_bytes + i * y->stride[0];
        for (int64_t b = 0; b < width; ++b) {
            dst[b] = (src != nullptr) ? src[b] : static_cast<uint8_t>(0);
        }
    }

    d41f_internal_set_error("");
    return D41F_OK;
}

int32_t d41f_gather_engram_tokens_zos_ref(
    const d41f_tensor *win_compressed, const d41f_tensor *curr_fresh,
    const d41f_tensor *prev_sampled_token_ids, const d41f_tensor *prev_predict_token_ids,
    const d41f_tensor *prev_num_accepted_tokens, const d41f_tensor *remap,
    const d41f_tensor *lookup_table, const d41f_tensor *seqlens_q,
    const d41f_tensor *cu_seqlens_q, d41f_tensor *out_ngram_token_ids, int32_t max_seqlen_q,
    int32_t max_ngram_size, int32_t engram_compressed_pad_token, int32_t image_sentinel,
    void *stream) {
    (void)stream;  // see d41f_gather_ref

    const char *entry = "gather_engram_tokens_zos";
    int32_t rc = require_i32(win_compressed, "gather_engram_tokens_zos: win_compressed", 2);
    if (rc == D41F_OK) {
        rc = require_i32(curr_fresh, "gather_engram_tokens_zos: curr_fresh", 2);
    }
    if (rc == D41F_OK) {
        rc = require_i32_skippable(prev_sampled_token_ids,
                                   "gather_engram_tokens_zos: prev_sampled_token_ids", 1);
    }
    if (rc == D41F_OK) {
        rc = require_i32_skippable(prev_predict_token_ids,
                                   "gather_engram_tokens_zos: prev_predict_token_ids", 2);
    }
    if (rc == D41F_OK) {
        rc = require_i32_skippable(prev_num_accepted_tokens,
                                   "gather_engram_tokens_zos: prev_num_accepted_tokens", 1);
    }
    if (rc == D41F_OK) {
        rc = require_i32(remap, "gather_engram_tokens_zos: remap", 1);
    }
    if (rc == D41F_OK) {
        rc = require_i32(lookup_table, "gather_engram_tokens_zos: lookup_table", 1);
    }
    if (rc == D41F_OK) {
        rc = require_i32(seqlens_q, "gather_engram_tokens_zos: seqlens_q", 1);
    }
    if (rc == D41F_OK) {
        rc = require_i32(cu_seqlens_q, "gather_engram_tokens_zos: cu_seqlens_q", 1);
    }
    if (rc == D41F_OK) {
        rc = require_i32(out_ngram_token_ids, "gather_engram_tokens_zos: out_ngram_token_ids", 2);
    }
    if (rc != D41F_OK) {
        return rc;
    }

    if (max_seqlen_q < 1) {
        return failf(D41F_ERR_INVALID, "%s: max_seqlen_q must be >= 1, got %d", entry,
                     static_cast<int>(max_seqlen_q));
    }
    if (max_ngram_size < 1) {
        return failf(D41F_ERR_INVALID, "%s: max_ngram_size must be >= 1, got %d", entry,
                     static_cast<int>(max_ngram_size));
    }
    const int32_t nextn = static_cast<int32_t>(max_seqlen_q) - 1;
    // window_size = nextn + max_ngram_size - 1, the upstream window of the
    // compressed history; int64 so an extreme factory pair cannot wrap before
    // the descriptor comparison below rejects it.
    const int64_t window_size =
        static_cast<int64_t>(nextn) + static_cast<int64_t>(max_ngram_size) - 1;
    if (window_size > static_cast<int64_t>(INT32_MAX)) {
        return failf(D41F_ERR_INVALID, "%s: window_size %lld does not fit in int32", entry,
                     static_cast<long long>(window_size));
    }

    const int64_t n_seq = win_compressed->shape[0];
    if (curr_fresh->shape[0] != n_seq || remap->shape[0] != n_seq ||
        seqlens_q->shape[0] != n_seq || cu_seqlens_q->shape[0] != n_seq) {
        return failf(D41F_ERR_SHAPE,
                     "%s: curr_fresh/remap/seqlens_q/cu_seqlens_q row counts %lld/%lld/%lld/%lld "
                     "disagree with win_compressed %lld",
                     entry, static_cast<long long>(curr_fresh->shape[0]),
                     static_cast<long long>(remap->shape[0]),
                     static_cast<long long>(seqlens_q->shape[0]),
                     static_cast<long long>(cu_seqlens_q->shape[0]),
                     static_cast<long long>(n_seq));
    }
    if (win_compressed->shape[1] != window_size) {
        return failf(D41F_ERR_SHAPE,
                     "%s: win_compressed is %lld wide, window_size = nextn + max_ngram_size - 1 "
                     "= %lld",
                     entry, static_cast<long long>(win_compressed->shape[1]),
                     static_cast<long long>(window_size));
    }
    if (curr_fresh->shape[1] != static_cast<int64_t>(max_seqlen_q)) {
        return failf(D41F_ERR_SHAPE, "%s: curr_fresh is %lld wide, max_seqlen_q is %d", entry,
                     static_cast<long long>(curr_fresh->shape[1]),
                     static_cast<int>(max_seqlen_q));
    }
    const int64_t n_prev_seq = prev_sampled_token_ids->shape[0];
    if (prev_num_accepted_tokens->shape[0] != n_prev_seq ||
        prev_predict_token_ids->shape[0] != n_prev_seq) {
        return failf(D41F_ERR_SHAPE,
                     "%s: prev_n_seq %lld disagrees across prev_sampled/prev_predict/"
                     "prev_num_accepted (%lld/%lld)",
                     entry, static_cast<long long>(n_prev_seq),
                     static_cast<long long>(prev_predict_token_ids->shape[0]),
                     static_cast<long long>(prev_num_accepted_tokens->shape[0]));
    }
    if (prev_predict_token_ids->shape[1] != static_cast<int64_t>(nextn)) {
        return failf(D41F_ERR_SHAPE, "%s: prev_predict_token_ids is %lld wide, nextn is %d", entry,
                     static_cast<long long>(prev_predict_token_ids->shape[1]),
                     static_cast<int>(nextn));
    }
    if (out_ngram_token_ids->shape[1] != static_cast<int64_t>(max_ngram_size)) {
        return failf(D41F_ERR_SHAPE, "%s: out_ngram_token_ids is %lld wide, max_ngram_size is %d",
                     entry, static_cast<long long>(out_ngram_token_ids->shape[1]),
                     static_cast<int>(max_ngram_size));
    }
    const int64_t total_q = out_ngram_token_ids->shape[0];
    const int64_t vocab = lookup_table->shape[0];

    const int32_t *sq = static_cast<const int32_t *>(seqlens_q->data);
    const int32_t *cu = static_cast<const int32_t *>(cu_seqlens_q->data);
    const int32_t *rm = static_cast<const int32_t *>(remap->data);

    rc = check_packed_seqlens(sq, cu, n_seq, total_q, max_seqlen_q, entry);
    if (rc == D41F_OK) {
        rc = check_remap(rm, n_seq, n_prev_seq, entry);
    }
    if (rc != D41F_OK) {
        return rc;
    }

    const int32_t *sampled = static_cast<const int32_t *>(prev_sampled_token_ids->data);
    const int32_t *nacc = static_cast<const int32_t *>(prev_num_accepted_tokens->data);
    const int32_t *predict = static_cast<const int32_t *>(prev_predict_token_ids->data);
    const int64_t predict_stride = prev_predict_token_ids->stride[0];

    // Both guarded ranges are load indices into memory the kernel reads without a
    // check: prev_num_accepted_tokens moves `base` inside the window, and the
    // table indices must stay inside lookup_table. Scan every referenced row
    // before the first write so a rejected call writes nothing.
    for (int64_t s = 0; s < n_seq; ++s) {
        const int32_t pidx = rm[s];
        if (pidx < 0) {
            continue;
        }
        const int32_t accepted = nacc[pidx];
        if (accepted < 0 || accepted > nextn) {
            return failf(D41F_ERR_INVALID,
                         "%s: prev_num_accepted_tokens[%d]=%d is outside [0,%d]", entry,
                         static_cast<int>(pidx), static_cast<int>(accepted),
                         static_cast<int>(nextn));
        }
        if (sq[s] == 0) {
            continue;
        }
        const int32_t sampled_id = sampled[pidx];
        if (sampled_id < 0 || static_cast<int64_t>(sampled_id) >= vocab) {
            return failf(D41F_ERR_INVALID,
                         "%s: prev_sampled_token_ids[%d]=%d is outside [0,%lld)", entry,
                         static_cast<int>(pidx), static_cast<int>(sampled_id),
                         static_cast<long long>(vocab));
        }
        // (s, j) reads prev_predict_token_ids[pidx, j-1] for j = 1..sq-1, so at
        // most sq-1 entries of that row (and never more than the row holds).
        const int64_t n_read = (static_cast<int64_t>(sq[s]) - 1 < nextn)
                                   ? static_cast<int64_t>(sq[s]) - 1
                                   : static_cast<int64_t>(nextn);
        for (int64_t k = 0; k < n_read; ++k) {
            const int32_t predict_id = predict[static_cast<int64_t>(pidx) * predict_stride + k];
            if (predict_id < 0 || static_cast<int64_t>(predict_id) >= vocab) {
                return failf(D41F_ERR_INVALID,
                             "%s: prev_predict_token_ids[%d,%lld]=%d is outside [0,%lld)", entry,
                             static_cast<int>(pidx), static_cast<long long>(k),
                             static_cast<int>(predict_id), static_cast<long long>(vocab));
            }
        }
    }

    const int32_t *win = static_cast<const int32_t *>(win_compressed->data);
    const int32_t *fresh = static_cast<const int32_t *>(curr_fresh->data);
    const int32_t *lookup = static_cast<const int32_t *>(lookup_table->data);
    int32_t *out = static_cast<int32_t *>(out_ngram_token_ids->data);
    const int64_t win_stride = win_compressed->stride[0];
    const int64_t fresh_stride = curr_fresh->stride[0];
    const int64_t out_stride = out_ngram_token_ids->stride[0];

    // CUDA backing: gather_engram_tokens_zos_tl(max_seqlen_q, max_ngram_size,
    // pad, sentinel) takes over here with T.Kernel(n_seq, threads=32); one CTA
    // per sequence and the j/r walks below are the body of that CTA. The
    // per-(seq, token) `hit_image` flag is the only loop-carried state.
    for (int64_t s = 0; s < n_seq; ++s) {
        const int32_t length = sq[s];
        const int64_t q_base = (s == 0) ? 0 : static_cast<int64_t>(cu[s - 1]);
        const int32_t pidx = rm[s];
        const int32_t nr = (pidx >= 0) ? nextn - nacc[pidx] : nextn;
        const int32_t base = static_cast<int32_t>(window_size) - nr;
        const int32_t *win_row = win + s * win_stride;
        const int32_t *fresh_row = fresh + s * fresh_stride;
        for (int32_t j = 0; j < length; ++j) {
            int32_t *out_row = out + (q_base + j) * out_stride;
            bool hit_image = false;
            for (int32_t r = 0; r < max_ngram_size; ++r) {
                if (hit_image) {
                    out_row[r] = engram_compressed_pad_token;
                    continue;
                }
                int32_t token = 0;
                if (j >= r) {
                    const int32_t c = j - r;
                    if (pidx >= 0) {
                        const int32_t raw = (c == 0)
                                                ? sampled[pidx]
                                                : predict[static_cast<int64_t>(pidx) *
                                                              predict_stride +
                                                          (c - 1)];
                        token = lookup[raw];
                    } else {
                        token = fresh_row[c];
                    }
                } else {
                    token = win_row[base + j - r];
                }
                if (token == image_sentinel) {
                    hit_image = true;
                    out_row[r] = engram_compressed_pad_token;
                } else {
                    out_row[r] = token;
                }
            }
        }
    }

    d41f_internal_set_error("");
    return D41F_OK;
}

int32_t d41f_gather_input_ids_zos_ref(const d41f_tensor *fresh_tokens,
                                  const d41f_tensor *prev_sampled_token_ids,
                                  const d41f_tensor *prev_predict_token_ids,
                                  const d41f_tensor *remap, const d41f_tensor *seqlens_q,
                                  const d41f_tensor *cu_seqlens_q, d41f_tensor *out_input_ids,
                                  int32_t max_seqlen_q, void *stream) {
    (void)stream;  // see d41f_gather_ref

    const char *entry = "gather_input_ids_zos";
    int32_t rc = require_i32(fresh_tokens, "gather_input_ids_zos: fresh_tokens", 2);
    if (rc == D41F_OK) {
        rc = require_i32_skippable(prev_sampled_token_ids,
                                   "gather_input_ids_zos: prev_sampled_token_ids", 1);
    }
    if (rc == D41F_OK) {
        rc = require_i32_skippable(prev_predict_token_ids,
                                   "gather_input_ids_zos: prev_predict_token_ids", 2);
    }
    if (rc == D41F_OK) {
        rc = require_i32(remap, "gather_input_ids_zos: remap", 1);
    }
    if (rc == D41F_OK) {
        rc = require_i32(seqlens_q, "gather_input_ids_zos: seqlens_q", 1);
    }
    if (rc == D41F_OK) {
        rc = require_i32(cu_seqlens_q, "gather_input_ids_zos: cu_seqlens_q", 1);
    }
    if (rc == D41F_OK) {
        rc = require_i32(out_input_ids, "gather_input_ids_zos: out_input_ids", 1);
    }
    if (rc != D41F_OK) {
        return rc;
    }

    if (max_seqlen_q < 1) {
        return failf(D41F_ERR_INVALID, "%s: max_seqlen_q must be >= 1, got %d", entry,
                     static_cast<int>(max_seqlen_q));
    }
    const int32_t nextn = static_cast<int32_t>(max_seqlen_q) - 1;

    const int64_t n_seq = fresh_tokens->shape[0];
    if (remap->shape[0] != n_seq || seqlens_q->shape[0] != n_seq ||
        cu_seqlens_q->shape[0] != n_seq) {
        return failf(D41F_ERR_SHAPE,
                     "%s: remap/seqlens_q/cu_seqlens_q row counts %lld/%lld/%lld disagree with "
                     "fresh_tokens %lld",
                     entry, static_cast<long long>(remap->shape[0]),
                     static_cast<long long>(seqlens_q->shape[0]),
                     static_cast<long long>(cu_seqlens_q->shape[0]),
                     static_cast<long long>(n_seq));
    }
    if (fresh_tokens->shape[1] != static_cast<int64_t>(max_seqlen_q)) {
        return failf(D41F_ERR_SHAPE, "%s: fresh_tokens is %lld wide, max_seqlen_q is %d", entry,
                     static_cast<long long>(fresh_tokens->shape[1]),
                     static_cast<int>(max_seqlen_q));
    }
    const int64_t n_prev_seq = prev_sampled_token_ids->shape[0];
    if (prev_predict_token_ids->shape[0] != n_prev_seq) {
        return failf(D41F_ERR_SHAPE,
                     "%s: prev_n_seq %lld disagrees between prev_sampled and prev_predict (%lld)",
                     entry, static_cast<long long>(n_prev_seq),
                     static_cast<long long>(prev_predict_token_ids->shape[0]));
    }
    if (prev_predict_token_ids->shape[1] != static_cast<int64_t>(nextn)) {
        return failf(D41F_ERR_SHAPE, "%s: prev_predict_token_ids is %lld wide, nextn is %d", entry,
                     static_cast<long long>(prev_predict_token_ids->shape[1]),
                     static_cast<int>(nextn));
    }
    const int64_t total_q = out_input_ids->shape[0];

    const int32_t *sq = static_cast<const int32_t *>(seqlens_q->data);
    const int32_t *cu = static_cast<const int32_t *>(cu_seqlens_q->data);
    const int32_t *rm = static_cast<const int32_t *>(remap->data);

    rc = check_packed_seqlens(sq, cu, n_seq, total_q, max_seqlen_q, entry);
    if (rc == D41F_OK) {
        rc = check_remap(rm, n_seq, n_prev_seq, entry);
    }
    if (rc != D41F_OK) {
        return rc;
    }

    const int32_t *sampled = static_cast<const int32_t *>(prev_sampled_token_ids->data);
    const int32_t *predict = static_cast<const int32_t *>(prev_predict_token_ids->data);
    const int32_t *fresh = static_cast<const int32_t *>(fresh_tokens->data);
    int32_t *out = static_cast<int32_t *>(out_input_ids->data);
    const int64_t fresh_stride = fresh_tokens->stride[0];
    const int64_t predict_stride = prev_predict_token_ids->stride[0];

    // CUDA backing: gather_input_ids_zos_tl(max_seqlen_q) takes over here with
    // T.Kernel(n_seq, threads=128); one CTA per sequence, one lane per j, and
    // the three-way branch below is the body of that lane.
    for (int64_t s = 0; s < n_seq; ++s) {
        const int32_t length = sq[s];
        const int64_t q_base = (s == 0) ? 0 : static_cast<int64_t>(cu[s - 1]);
        const int32_t pidx = rm[s];
        const int32_t *fresh_row = fresh + s * fresh_stride;
        for (int32_t j = 0; j < length; ++j) {
            int32_t value = 0;
            if (pidx < 0) {
                value = fresh_row[j];
            } else if (j == 0) {
                value = sampled[pidx];
            } else {
                value = predict[static_cast<int64_t>(pidx) * predict_stride + (j - 1)];
            }
            out[q_base + j] = value;
        }
    }

    d41f_internal_set_error("");
    return D41F_OK;
}

/* Weak oracle fallbacks for the three dispatching entries.
 *
 * The CUDA launcher TU (csrc/cuda/w4b_gather_kvcache_cuda.cu) defines these
 * entries strongly under DS41F_WITH_CUDA_OPS=1; the linker then drops these weak
 * definitions, so a call either reaches a compiled CUDA kernel or returns
 * D41F_ERR_UNSUPPORTED naming the requested variant. Without the CUDA TU these
 * weak definitions are the only ones, so the entry is exactly the host
 * reference that the mock build and the oracle unit tests use.
 */
#if defined(__GNUC__) || defined(__clang__)
#define D41F_WEAK_ORACLE __attribute__((weak))
#else
#define D41F_WEAK_ORACLE
#endif

D41F_WEAK_ORACLE int32_t d41f_gather(const d41f_tensor *x, const d41f_tensor *index,
                                     d41f_tensor *y, int32_t d, int32_t threads, void *stream) {
    return d41f_gather_ref(x, index, y, d, threads, stream);
}

D41F_WEAK_ORACLE int32_t d41f_gather_engram_tokens_zos(
    const d41f_tensor *win_compressed, const d41f_tensor *curr_fresh,
    const d41f_tensor *prev_sampled_token_ids, const d41f_tensor *prev_predict_token_ids,
    const d41f_tensor *prev_num_accepted_tokens, const d41f_tensor *remap,
    const d41f_tensor *lookup_table, const d41f_tensor *seqlens_q,
    const d41f_tensor *cu_seqlens_q, d41f_tensor *out_ngram_token_ids, int32_t max_seqlen_q,
    int32_t max_ngram_size, int32_t engram_compressed_pad_token, int32_t image_sentinel,
    void *stream) {
    return d41f_gather_engram_tokens_zos_ref(
        win_compressed, curr_fresh, prev_sampled_token_ids, prev_predict_token_ids,
        prev_num_accepted_tokens, remap, lookup_table, seqlens_q, cu_seqlens_q,
        out_ngram_token_ids, max_seqlen_q, max_ngram_size, engram_compressed_pad_token,
        image_sentinel, stream);
}

D41F_WEAK_ORACLE int32_t d41f_gather_input_ids_zos(
    const d41f_tensor *fresh_tokens, const d41f_tensor *prev_sampled_token_ids,
    const d41f_tensor *prev_predict_token_ids, const d41f_tensor *remap,
    const d41f_tensor *seqlens_q, const d41f_tensor *cu_seqlens_q, d41f_tensor *out_input_ids,
    int32_t max_seqlen_q, void *stream) {
    return d41f_gather_input_ids_zos_ref(fresh_tokens, prev_sampled_token_ids,
                                         prev_predict_token_ids, remap, seqlens_q, cu_seqlens_q,
                                         out_input_ids, max_seqlen_q, stream);
}

}  // extern "C"
