// w4a_yoco_ops.cpp - host reference for the "yoco" group.
//
// Upstream modules (DeepInfer deepinfer/model_executor/layers/tilelang_ops/cuda):
//   prepare_cp_mirror.py  yoco_cp_boundary_fused_tl(cp_size)
//                         -> d41f_yoco_cp_boundary_fused
//   flash_mla_utils.py    convert_kv_index_tl(s, k, n, block_size)
//                         -> d41f_convert_kv_index
//
// Contract: csrc/d41f_abi_w4a_yoco.h (which pins the parts upstream leaves
// unannotated: the exclusive-prefix convention, the private cu_lens layout and
// the bounds of the KV index mapping).
//
// These bodies are host loops that mirror the TileLang kernels element for
// element, because the mock build has no CUDA backend. The per-element
// expressions, the validation and the ABI stay unchanged when the CUDA body
// replaces them. CUDA takeover points are marked on every write loop: the yoco
// entry maps to the two upstream kernels of one prim_func (the prefix scan with
// cp_size + 1 CTAs and 256 threads, then the output-parallel scatter with
// nb_rev + nb_out CTAs and 256 threads), and the KV index entry maps to the
// upstream grid s x b with 128 threads per CTA. The yoco table is private
// storage in both bodies: the ABI does not expose it, so the CUDA body must keep
// it internal (per-call or cached device scratch) and the same visible contract.
// Each entry validates the complete call first, so a rejection leaves every
// output descriptor untouched.

#include "d41f_abi.h"
#include "d41f_abi_w4a_yoco.h"
#include "d41f_internal.h"

#include <algorithm>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

// Element type of this group (see d41f_abi.h).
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

// Group layout rule: innermost stride 1, inner dimensions packed, optional row
// pad on axis 0 only.
bool padded_rows(const d41f_tensor *tensor) {
    const int32_t ndim = tensor->ndim;
    if (ndim < 1) {
        return false;
    }
    if (tensor->stride[ndim - 1] != 1) {
        return false;
    }
    for (int32_t axis = 1; axis + 1 < ndim; ++axis) {
        if (tensor->stride[axis] != tensor->shape[axis + 1] * tensor->stride[axis + 1]) {
            return false;
        }
    }
    if (ndim == 1) {
        return true;
    }
    return tensor->stride[0] >= tensor->shape[1] * tensor->stride[1];
}

int32_t require_tensor(const d41f_tensor *tensor, const char *role, int32_t ndim) {
    if (tensor == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: descriptor is null", role);
    }
    if (tensor->ndim != ndim) {
        return failf(D41F_ERR_SHAPE, "%s: expected %d-D, got ndim %d", role, static_cast<int>(ndim),
                     static_cast<int>(tensor->ndim));
    }
    if (tensor->dtype != kDtypeI32) {
        return failf(D41F_ERR_UNSUPPORTED, "%s: dtype %d is not int32 (5)", role,
                     static_cast<int>(tensor->dtype));
    }
    for (int32_t axis = 0; axis < ndim; ++axis) {
        if (tensor->shape[axis] <= 0) {
            return failf(D41F_ERR_SHAPE, "%s: shape[%d] must be positive", role,
                         static_cast<int>(axis));
        }
    }
    if (tensor->data == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: data is null", role);
    }
    if (!padded_rows(tensor)) {
        return failf(D41F_ERR_SHAPE, "%s: expected packed inner strides with an optional row pad",
                     role);
    }
    return D41F_OK;
}

// Non-negative, non-decreasing, starts at 0 (an exclusive prefix sum).
int32_t require_prefix(const d41f_tensor *tensor, const char *role) {
    const int32_t *data = static_cast<const int32_t *>(tensor->data);
    if (data[0] != 0) {
        return failf(D41F_ERR_INVALID, "%s: first entry is %d, expected 0", role,
                     static_cast<int>(data[0]));
    }
    for (int64_t i = 1; i < tensor->shape[0]; ++i) {
        if (data[i] < data[i - 1]) {
            return failf(D41F_ERR_INVALID, "%s: entry %lld = %d is below the previous one", role,
                         static_cast<long long>(i), static_cast<int>(data[i]));
        }
    }
    return D41F_OK;
}

// Largest i in [0, batch) with prefix[i] <= target; the upstream binary search,
// valid because prefix[0] == 0 <= target and prefix is non-decreasing.
int64_t segment_of(const int32_t *prefix, int64_t batch, int64_t target) {
    int64_t seg = 0;
    int64_t hi = batch;
    while (seg < hi) {
        const int64_t mid = (seg + hi + 1) / 2;
        if (static_cast<int64_t>(prefix[mid]) <= target) {
            seg = mid;
        } else {
            hi = mid - 1;
        }
    }
    return seg;
}

}  // namespace

extern "C" {

int32_t d41f_yoco_cp_boundary_fused_ref(const d41f_tensor *cu_seqlens_q,
                                        const d41f_tensor *cu_seqlens_q_c,
                                        d41f_tensor *yoco_contrib_index,
                                        d41f_tensor *yoco_gathered_reverse_index, int32_t cp_size,
                                        int32_t cp_rank, void *stream) {
    (void)stream;  // host reference: the stream is inert, kept for the CUDA body

    int32_t rc = require_tensor(cu_seqlens_q, "yoco_cp_boundary: cu_seqlens_q", 1);
    if (rc == D41F_OK) {
        rc = require_tensor(cu_seqlens_q_c, "yoco_cp_boundary: cu_seqlens_q_c", 1);
    }
    if (rc == D41F_OK) {
        rc = require_tensor(yoco_contrib_index, "yoco_cp_boundary: yoco_contrib_index", 1);
    }
    if (rc == D41F_OK) {
        rc = require_tensor(yoco_gathered_reverse_index,
                            "yoco_cp_boundary: yoco_gathered_reverse_index", 1);
    }
    if (rc != D41F_OK) {
        return rc;
    }
    if (cp_size < 1) {
        return failf(D41F_ERR_INVALID, "yoco_cp_boundary: cp_size %d must be >= 1",
                     static_cast<int>(cp_size));
    }
    if (cp_size > INT32_MAX / 2) {
        return failf(D41F_ERR_INVALID, "yoco_cp_boundary: cp_size %d is too large",
                     static_cast<int>(cp_size));
    }
    const int64_t cp2 = 2 * static_cast<int64_t>(cp_size);
    if (cp_rank < 0 || static_cast<int64_t>(cp_rank) >= cp_size) {
        return failf(D41F_ERR_INVALID, "yoco_cp_boundary: cp_rank %d is outside [0,%d)",
                     static_cast<int>(cp_rank), static_cast<int>(cp_size));
    }
    const int64_t batch = cu_seqlens_q->shape[0] - 1;
    if (batch < 1) {
        return failf(D41F_ERR_SHAPE, "yoco_cp_boundary: batch_size %lld must be >= 1",
                     static_cast<long long>(batch));
    }
    if (cu_seqlens_q_c->shape[0] != batch + 1) {
        return failf(D41F_ERR_SHAPE,
                     "yoco_cp_boundary: cu_seqlens_q_c has %lld entries, cu_seqlens_q %lld",
                     static_cast<long long>(cu_seqlens_q_c->shape[0]),
                     static_cast<long long>(cu_seqlens_q->shape[0]));
    }
    rc = require_prefix(cu_seqlens_q, "yoco_cp_boundary: cu_seqlens_q");
    if (rc == D41F_OK) {
        rc = require_prefix(cu_seqlens_q_c, "yoco_cp_boundary: cu_seqlens_q_c");
    }
    if (rc != D41F_OK) {
        return rc;
    }

    const int32_t *cu_q = static_cast<const int32_t *>(cu_seqlens_q->data);
    const int32_t *cu_c = static_cast<const int32_t *>(cu_seqlens_q_c->data);
    const int64_t total_q_c = yoco_gathered_reverse_index->shape[0];
    const int64_t contrib_pad_len = yoco_contrib_index->shape[0];

    // A compact layout never keeps more tokens than the full one. This is also
    // what keeps ps = ceil(sq / cp2) >= 1 on every segment the reverse pass can
    // index, so the division below is never by zero.
    for (int64_t i = 0; i < batch; ++i) {
        const int64_t sq = static_cast<int64_t>(cu_q[i + 1]) - cu_q[i];
        const int64_t sq_c = static_cast<int64_t>(cu_c[i + 1]) - cu_c[i];
        if (sq_c > sq) {
            return failf(D41F_ERR_INVALID,
                         "yoco_cp_boundary: sequence %lld keeps %lld tokens, full length is %lld",
                         static_cast<long long>(i), static_cast<long long>(sq_c),
                         static_cast<long long>(sq));
        }
    }
    // The reverse output covers exactly the compact tokens: a longer one would
    // binary-search with seg == batch and read one entry past cu_seqlens_q.
    if (static_cast<int64_t>(cu_c[batch]) != total_q_c) {
        return failf(D41F_ERR_SHAPE,
                     "yoco_cp_boundary: yoco_gathered_reverse_index has %lld entries, "
                     "cu_seqlens_q_c ends at %d",
                     static_cast<long long>(total_q_c), static_cast<int>(cu_c[batch]));
    }
    if (static_cast<int64_t>(cp_size) * contrib_pad_len > INT32_MAX) {
        return failf(D41F_ERR_INVALID,
                     "yoco_cp_boundary: cp_size * contrib_pad_len = %lld does not fit in int32",
                     static_cast<long long>(static_cast<int64_t>(cp_size) * contrib_pad_len));
    }

    // The private cu_lens table: one row per rank plus the full-mirror row, one
    // column per sequence plus the row total. Upstream computes it with a
    // 256-wide shared-tile cumsum; the host reference computes the same
    // exclusive prefix directly (the tile tail is zero-filled, so it adds
    // nothing). CUDA takeover: kernel _yoco_cp_boundary_fused_kernel,
    // grid = cp_size + 1, block = 256, dyn_smem = 1024.
    const int64_t cols = batch + 1;
    std::vector<int32_t> lens(static_cast<size_t>(cp_size + 1) * static_cast<size_t>(cols));
    for (int64_t row = 0; row <= cp_size; ++row) {
        int64_t acc = 0;
        for (int64_t i = 0; i < batch; ++i) {
            lens[row * cols + i] = static_cast<int32_t>(acc);
            const int64_t sq = static_cast<int64_t>(cu_q[i + 1]) - cu_q[i];
            const int64_t sq_c = static_cast<int64_t>(cu_c[i + 1]) - cu_c[i];
            const int64_t clip = sq - sq_c;
            const int64_t ps = (sq + cp2 - 1) / cp2;
            if (row == cp_size) {
                acc += 2 * ps;
            } else {
                const int64_t mirror_row = cp2 - 1 - row;
                const int64_t kept0 =
                    std::max<int64_t>(0, std::min(ps * (row + 1), sq) - std::max(ps * row, clip));
                const int64_t kept1 = std::max<int64_t>(
                    0, std::min(ps * (mirror_row + 1), sq) - std::max(ps * mirror_row, clip));
                acc += kept0 + kept1;
            }
            if (acc > INT32_MAX) {
                return failf(D41F_ERR_INVALID,
                             "yoco_cp_boundary: row %lld total does not fit in int32",
                             static_cast<long long>(row));
            }
        }
        lens[row * cols + batch] = static_cast<int32_t>(acc);
    }
    // contrib_pad_len is the maximum contribution count over the ranks, so
    // every rank row must fit it. A smaller value would silently truncate a
    // rank's slice, so refuse it instead of writing a partial table. The
    // full-mirror row (cp_size) is a sequence-length total, not a contribution
    // count, and is deliberately not bounded here.
    for (int64_t row = 0; row < cp_size; ++row) {
        if (static_cast<int64_t>(lens[row * cols + batch]) > contrib_pad_len) {
            return failf(D41F_ERR_INVALID,
                         "yoco_cp_boundary: row %lld has %d contributions, contrib_pad_len is %lld",
                         static_cast<long long>(row),
                         static_cast<int>(lens[row * cols + batch]),
                         static_cast<long long>(contrib_pad_len));
        }
    }

    // CUDA takeover: the second upstream kernel reads the table from device
    // memory: _yoco_cp_boundary_fused_kernel_1, grid = nb_rev + nb_out with
    // 256 threads, bx < nb_rev fills the reverse index, the rest the contributions.
    int32_t *reverse_out = static_cast<int32_t *>(yoco_gathered_reverse_index->data);
    for (int64_t g = 0; g < total_q_c; ++g) {
        const int64_t seg = segment_of(cu_c, batch, g);
        const int64_t sq = static_cast<int64_t>(cu_q[seg + 1]) - cu_q[seg];
        const int64_t sq_c = static_cast<int64_t>(cu_c[seg + 1]) - cu_c[seg];
        const int64_t clip = sq - sq_c;
        const int64_t ps = (sq + cp2 - 1) / cp2;
        const int64_t local = clip + (g - cu_c[seg]);
        const int64_t blk = local / ps;
        const int64_t half = blk / cp_size;
        const int64_t rank = blk + half * (cp2 - 1 - 2 * blk);
        const int64_t kept0 =
            std::max<int64_t>(0, std::min(ps * (rank + 1), sq) - std::max(ps * rank, clip));
        const int64_t ordinal =
            lens[rank * cols + seg] + half * kept0 + (local - std::max(ps * blk, clip));
        reverse_out[g] = static_cast<int32_t>(rank * contrib_pad_len + ordinal);
    }

    const int64_t rank_total = lens[static_cast<int64_t>(cp_rank) * cols + batch];
    const int32_t *rank_prefix = lens.data() + static_cast<int64_t>(cp_rank) * cols;
    int32_t *contrib_out = static_cast<int32_t *>(yoco_contrib_index->data);
    for (int64_t pos = 0; pos < contrib_pad_len; ++pos) {
        if (pos >= rank_total) {
            contrib_out[pos] = -1;
            continue;
        }
        const int64_t seg = segment_of(rank_prefix, batch, pos);
        const int64_t sq = static_cast<int64_t>(cu_q[seg + 1]) - cu_q[seg];
        const int64_t sq_c = static_cast<int64_t>(cu_c[seg + 1]) - cu_c[seg];
        const int64_t clip = sq - sq_c;
        const int64_t ps = (sq + cp2 - 1) / cp2;
        const int64_t off = pos - rank_prefix[seg];
        const int64_t kept0 = std::max<int64_t>(
            0, std::min(ps * (static_cast<int64_t>(cp_rank) + 1), sq) -
                   std::max(ps * static_cast<int64_t>(cp_rank), clip));
        const int64_t half = off < kept0 ? 0 : 1;
        const int64_t blk =
            cp_rank + half * (cp2 - 1 - 2 * static_cast<int64_t>(cp_rank));
        const int64_t local =
            std::max(ps * blk, clip) + (off - half * kept0);
        contrib_out[pos] = static_cast<int32_t>(lens[cp_size * cols + seg] + half * ps +
                                                (local - ps * blk));
    }

    d41f_internal_set_error("");
    return D41F_OK;
}

int32_t d41f_convert_kv_index_ref(const d41f_tensor *context_lens,
                                  const d41f_tensor *block_tables, d41f_tensor *topk_idxs,
                                  int32_t s, int32_t k, int32_t n, int32_t block_size,
                                  void *stream) {
    (void)stream;  // host reference: the stream is inert, kept for the CUDA body

    int32_t rc = require_tensor(context_lens, "convert_kv_index: context_lens", 2);
    if (rc == D41F_OK) {
        rc = require_tensor(block_tables, "convert_kv_index: block_tables", 2);
    }
    if (rc == D41F_OK) {
        rc = require_tensor(topk_idxs, "convert_kv_index: topk_idxs", 3);
    }
    if (rc != D41F_OK) {
        return rc;
    }
    if (block_size < 1) {
        return failf(D41F_ERR_INVALID, "convert_kv_index: block_size %d must be >= 1",
                     static_cast<int>(block_size));
    }
    const int64_t b = topk_idxs->shape[0];
    if (s < 1 || k < 1 || n < 1) {
        return failf(D41F_ERR_INVALID, "convert_kv_index: s/k/n = %d/%d/%d must all be >= 1",
                     static_cast<int>(s), static_cast<int>(k), static_cast<int>(n));
    }
    if (topk_idxs->shape[1] != s || topk_idxs->shape[2] != k) {
        return failf(D41F_ERR_SHAPE,
                     "convert_kv_index: topk_idxs must be [%lld,%d,%d], got [%lld,%lld,%lld]",
                     static_cast<long long>(b), static_cast<int>(s), static_cast<int>(k),
                     static_cast<long long>(topk_idxs->shape[0]),
                     static_cast<long long>(topk_idxs->shape[1]),
                     static_cast<long long>(topk_idxs->shape[2]));
    }
    if (context_lens->shape[0] != b || context_lens->shape[1] != s) {
        return failf(D41F_ERR_SHAPE,
                     "convert_kv_index: context_lens must be [%lld,%d], got [%lld,%lld]",
                     static_cast<long long>(b), static_cast<int>(s),
                     static_cast<long long>(context_lens->shape[0]),
                     static_cast<long long>(context_lens->shape[1]));
    }
    if (block_tables->shape[0] != b || block_tables->shape[1] != n) {
        return failf(D41F_ERR_SHAPE,
                     "convert_kv_index: block_tables must be [%lld,%d], got [%lld,%lld]",
                     static_cast<long long>(b), static_cast<int>(n),
                     static_cast<long long>(block_tables->shape[0]),
                     static_cast<long long>(block_tables->shape[1]));
    }

    const int64_t capacity = static_cast<int64_t>(n) * block_size;
    const int64_t cl_stride = context_lens->stride[0];
    const int64_t bt_stride = block_tables->stride[0];
    const int64_t topk_stride0 = topk_idxs->stride[0];
    const int64_t topk_stride1 = topk_idxs->stride[1];
    const int32_t *cl_data = static_cast<const int32_t *>(context_lens->data);
    const int32_t *bt_data = static_cast<const int32_t *>(block_tables->data);
    const int32_t *topk_data = static_cast<const int32_t *>(topk_idxs->data);

    // Pass 1: validate every live entry (and every context length) before the
    // in-place rewrite. A rejected call therefore writes nothing.
    for (int64_t bi = 0; bi < b; ++bi) {
        for (int64_t si = 0; si < s; ++si) {
            const int64_t row = bi * cl_stride + si;
            const int32_t cl = cl_data[row];
            if (cl < 0 || static_cast<int64_t>(cl) > capacity) {
                return failf(D41F_ERR_INVALID,
                             "convert_kv_index: context_lens[%lld][%lld] = %d is outside [0,%lld]",
                             static_cast<long long>(bi), static_cast<long long>(si),
                             static_cast<int>(cl), static_cast<long long>(capacity));
            }
            // Only the first k slots exist; a context length may legitimately
            // exceed k (upstream's generator writes k + 1), so clamp the scan.
            const int64_t live = std::min<int64_t>(cl, k);
            for (int64_t ki = 0; ki < live; ++ki) {
                const int32_t x =
                    topk_data[bi * topk_stride0 + si * topk_stride1 + ki];
                if (x < 0 || static_cast<int64_t>(x) >= capacity) {
                    return failf(D41F_ERR_INVALID,
                                 "convert_kv_index: topk_idxs[%lld][%lld][%lld] = %d is outside "
                                 "[0,%lld)",
                                 static_cast<long long>(bi), static_cast<long long>(si),
                                 static_cast<long long>(ki), static_cast<int>(x),
                                 static_cast<long long>(capacity));
                }
                const int64_t mapped =
                    static_cast<int64_t>(bt_data[bi * bt_stride + x / block_size]) * block_size +
                    x % block_size;
                if (mapped < 0 || mapped > INT32_MAX) {
                    return failf(D41F_ERR_INVALID,
                                 "convert_kv_index: block_tables[%lld][%d] maps to %lld, outside "
                                 "int32",
                                 static_cast<long long>(bi), static_cast<int>(x / block_size),
                                 static_cast<long long>(mapped));
                }
            }
        }
    }

    // CUDA takeover: upstream T.Kernel(s, b, threads=128), one CTA per (b, s)
    // row with the top-k vector in registers. Pass 1 becomes a device-side scan
    // that sets a sticky failure flag; the store pass only runs when it is clear.
    int32_t *out = static_cast<int32_t *>(topk_idxs->data);
    for (int64_t bi = 0; bi < b; ++bi) {
        for (int64_t si = 0; si < s; ++si) {
            const int64_t row = bi * cl_stride + si;
            const int32_t cl = cl_data[row];
            for (int64_t ki = 0; ki < k; ++ki) {
                int32_t *slot = out + bi * topk_stride0 + si * topk_stride1 + ki;
                if (ki < cl) {
                    const int32_t x = *slot;
                    *slot = bt_data[bi * bt_stride + x / block_size] * block_size + x % block_size;
                } else {
                    *slot = -1;
                }
            }
        }
    }

    d41f_internal_set_error("");
    return D41F_OK;
}

/* Weak oracle fallbacks for the two dispatching entries.
 *
 * A CUDA launcher TU (csrc/cuda/w4a_yoco_sched_cuda.cu) defines them strongly
 * under DS41F_WITH_CUDA_OPS=1; the linker then drops these weak definitions, so
 * a call either reaches a compiled TileLang kernel or returns
 * D41F_ERR_UNSUPPORTED naming the requested tuple. It never silently runs the
 * host reference while a kernel is compiled in. Without a CUDA TU this weak
 * definition is the only one, so the entry is exactly the host reference the
 * mock build and the oracle unit tests use. The switch is link-time; there is
 * no runtime fallback from a compiled kernel to the oracle.
 */
#if defined(__GNUC__) || defined(__clang__)
#define D41F_WEAK_ORACLE __attribute__((weak))
#else
#define D41F_WEAK_ORACLE
#endif

D41F_WEAK_ORACLE int32_t d41f_yoco_cp_boundary_fused(
    const d41f_tensor *cu_seqlens_q, const d41f_tensor *cu_seqlens_q_c,
    d41f_tensor *yoco_contrib_index, d41f_tensor *yoco_gathered_reverse_index, int32_t cp_size,
    int32_t cp_rank, void *stream) {
    return d41f_yoco_cp_boundary_fused_ref(cu_seqlens_q, cu_seqlens_q_c, yoco_contrib_index,
                                           yoco_gathered_reverse_index, cp_size, cp_rank, stream);
}

D41F_WEAK_ORACLE int32_t d41f_convert_kv_index(const d41f_tensor *context_lens,
                                               const d41f_tensor *block_tables,
                                               d41f_tensor *topk_idxs, int32_t s, int32_t k,
                                               int32_t n, int32_t block_size, void *stream) {
    return d41f_convert_kv_index_ref(context_lens, block_tables, topk_idxs, s, k, n, block_size,
                                     stream);
}

}  // extern "C"
