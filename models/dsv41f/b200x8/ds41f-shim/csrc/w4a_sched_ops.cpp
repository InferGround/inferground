// w4a_sched_ops.cpp - host reference for the "sched" operator group.
//
// Upstream module (DeepInfer deepinfer/model_executor/layers/tilelang_ops/cuda):
//   schedule_mtp_varlen.py
//     compute_seqlens_q_by_confidence_rates_tl(nextn)
//       -> d41f_seqlens_q_by_confidence_rates (one entry, two phases)
//
// Contract: csrc/d41f_abi_w4a_sched.h. These bodies are the host
// oracle: they reproduce the two upstream kernels element for element, in the
// same order, so a parity harness can compare them on any machine. The entry
// name and signature do not change once the CUDA backing lands; each phase
// names the exported kernel that replaces its loops.
//
// Upstream emits two T.Kernel bodies launched back to back by one host stub.
// The ABI keeps them one entry: phase 1 writes cum_rates, phase 2 reads it. On
// the host both phases are plain loops over the same buffer, which is exactly
// the sequential (PDL-free) semantics of the emitted launch order. Every
// descriptor, scalar and remap value is validated before phase 1 writes a
// single element, so a rejected call leaves both outputs untouched; the device
// kernels have no such pre-pass (a launcher cannot read remap values on the
// host), and the emitted kernel legalizes an out-of-range prev_idx load to 0.0
// instead of faulting.

#include "d41f_abi.h"
#include "d41f_abi_w4a_sched.h"
#include "d41f_internal.h"

#include <cstdarg>
#include <cstdio>
#include <cstdint>

namespace {

constexpr int32_t kDtypeF32 = 0;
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

// The device computes both scalars in int32: extra_budget is `total_q -
// num_seqs` and seqlens_q is `num_tokens + 1`. The host reference must wrap the
// same way instead of widening to int64.
int32_t i32_add(int32_t lhs, int32_t rhs) {
    return static_cast<int32_t>(static_cast<uint32_t>(lhs) + static_cast<uint32_t>(rhs));
}

int32_t i32_sub(int32_t lhs, int32_t rhs) {
    return static_cast<int32_t>(static_cast<uint32_t>(lhs) - static_cast<uint32_t>(rhs));
}

const char *dtype_label(int32_t dtype) {
    switch (dtype) {
        case kDtypeF32:
            return "f32 (0)";
        case kDtypeI32:
            return "i32 (5)";
        default:
            return "another dtype";
    }
}

// Shared per-argument gate: descriptor present, expected rank and dtype, every
// shape non-negative, and data present unless the tensor has zero elements.
// `allow_empty_rows` is true only for prev_confidence_rates, where
// n_prev_seq == 0 is a legal "no previous batch" call (the generated host stub
// has the same `n_prev_seq == 0 || data != NULL` rule).
int32_t require_tensor(const d41f_tensor *tensor, const char *role, int32_t dtype, int32_t ndim,
                       bool allow_empty_rows) {
    if (tensor == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: descriptor is null", role);
    }
    if (tensor->ndim != ndim) {
        return failf(D41F_ERR_SHAPE, "%s: expected %d-D, got ndim %d", role,
                     static_cast<int>(ndim), static_cast<int>(tensor->ndim));
    }
    if (tensor->dtype != dtype) {
        return failf(D41F_ERR_UNSUPPORTED, "%s: dtype %d is not %s", role,
                     static_cast<int>(tensor->dtype), dtype_label(dtype));
    }
    for (int32_t axis = 0; axis < tensor->ndim; ++axis) {
        const int64_t minimum = (axis == 0 && allow_empty_rows) ? 0 : 1;
        if (tensor->shape[axis] < minimum) {
            return failf(D41F_ERR_SHAPE, "%s: shape[%d] must be >= %lld, got %lld", role,
                         static_cast<int>(axis), static_cast<long long>(minimum),
                         static_cast<long long>(tensor->shape[axis]));
        }
    }
    // Contiguous only: the emitted kernels index `seq * nextn + pos` with
    // `nextn` baked in as a flat offset, so a row pad would be a silent misread
    // on device. The generated host stub asserts shape[1] == nextn and only
    // relaxes the packed-stride check for a single row. Zero-element tensors
    // are exempt because no stride is ever dereferenced.
    int64_t elements = 1;
    for (int32_t axis = 0; axis < tensor->ndim; ++axis) {
        elements *= tensor->shape[axis];
    }
    if (elements > 0) {
        if (tensor->stride[tensor->ndim - 1] != 1) {
            return failf(D41F_ERR_SHAPE, "%s: last stride must be 1, got %lld", role,
                         static_cast<long long>(tensor->stride[tensor->ndim - 1]));
        }
        for (int32_t axis = 0; axis + 1 < tensor->ndim; ++axis) {
            const int64_t expected = tensor->shape[axis + 1] * tensor->stride[axis + 1];
            if (tensor->stride[axis] != expected) {
                return failf(D41F_ERR_SHAPE,
                             "%s: descriptor is not contiguous: stride[%d] is %lld, expected "
                             "%lld (the emitted kernels index flat with nextn baked in)",
                             role, static_cast<int>(axis),
                             static_cast<long long>(tensor->stride[axis]),
                             static_cast<long long>(expected));
            }
        }
        if (tensor->data == nullptr) {
            return failf(D41F_ERR_INVALID, "%s: data is null", role);
        }
    }
    return D41F_OK;
}

}  // namespace

extern "C" {

int32_t d41f_seqlens_q_by_confidence_rates_ref(const d41f_tensor *remap,
                                               const d41f_tensor *prev_confidence_rates,
                                               d41f_tensor *cum_rates, d41f_tensor *seqlens_q,
                                               int32_t nextn, int32_t total_q, void *stream) {
    // Host reference: the stream is inert here, but it stays in the signature so
    // the CUDA backing can consume it without an ABI change.
    (void)stream;

    if (nextn < 1) {
        return failf(D41F_ERR_INVALID,
                     "seqlens_q_by_confidence_rates: nextn must be >= 1, got %d",
                     static_cast<int>(nextn));
    }

    int32_t rc =
        require_tensor(remap, "seqlens_q_by_confidence_rates: remap", kDtypeI32, 1, false);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_tensor(prev_confidence_rates,
                        "seqlens_q_by_confidence_rates: prev_confidence_rates", kDtypeF32, 2,
                        true);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_tensor(cum_rates, "seqlens_q_by_confidence_rates: cum_rates", kDtypeF32, 2,
                        false);
    if (rc != D41F_OK) {
        return rc;
    }
    rc = require_tensor(seqlens_q, "seqlens_q_by_confidence_rates: seqlens_q", kDtypeI32, 1,
                        false);
    if (rc != D41F_OK) {
        return rc;
    }

    const int64_t num_seqs = remap->shape[0];
    const int64_t n_prev_seq = prev_confidence_rates->shape[0];
    if (prev_confidence_rates->shape[1] != static_cast<int64_t>(nextn)) {
        return failf(D41F_ERR_SHAPE,
                     "seqlens_q_by_confidence_rates: prev_confidence_rates shape[1] is %lld, "
                     "nextn is %d",
                     static_cast<long long>(prev_confidence_rates->shape[1]),
                     static_cast<int>(nextn));
    }
    if (cum_rates->shape[0] != num_seqs || cum_rates->shape[1] != static_cast<int64_t>(nextn)) {
        return failf(D41F_ERR_SHAPE,
                     "seqlens_q_by_confidence_rates: cum_rates must be [%lld,%d], got [%lld,%lld]",
                     static_cast<long long>(num_seqs), static_cast<int>(nextn),
                     static_cast<long long>(cum_rates->shape[0]),
                     static_cast<long long>(cum_rates->shape[1]));
    }
    if (seqlens_q->shape[0] != num_seqs) {
        return failf(D41F_ERR_SHAPE,
                     "seqlens_q_by_confidence_rates: seqlens_q has %lld rows, remap has %lld",
                     static_cast<long long>(seqlens_q->shape[0]),
                     static_cast<long long>(num_seqs));
    }
    if (num_seqs > static_cast<int64_t>(INT32_MAX)) {
        return failf(D41F_ERR_INVALID,
                     "seqlens_q_by_confidence_rates: num_seqs %lld does not fit int32",
                     static_cast<long long>(num_seqs));
    }
    if (num_seqs > static_cast<int64_t>(INT32_MAX) / static_cast<int64_t>(nextn)) {
        return failf(D41F_ERR_INVALID,
                     "seqlens_q_by_confidence_rates: num_seqs * nextn = %lld * %d must fit int32 "
                     "(the device flat index and rank counter are int32)",
                     static_cast<long long>(num_seqs), static_cast<int>(nextn));
    }

    const int32_t *remap_data = static_cast<const int32_t *>(remap->data);
    const float *prev_rates = static_cast<const float *>(prev_confidence_rates->data);
    float *cum_data = static_cast<float *>(cum_rates->data);
    int32_t *seqlens_data = static_cast<int32_t *>(seqlens_q->data);

    // Value-domain pre-pass: remap is -1 (fresh) or a row of the previous
    // batch. This runs before phase 1 so a bad entry cannot leave a partially
    // written cum_rates behind. The device kernel would instead legalize the
    // load to 0.0 (TileLang bounds check) and keep going.
    for (int64_t seq = 0; seq < num_seqs; ++seq) {
        const int32_t prev_idx = remap_data[seq];
        if (prev_idx == -1) {
            continue;
        }
        if (prev_idx < 0 || static_cast<int64_t>(prev_idx) >= n_prev_seq) {
            return failf(D41F_ERR_INVALID,
                         "seqlens_q_by_confidence_rates: remap[%lld] is %d, expected -1 or an "
                         "index in [0,%lld) (prev_confidence_rates rows)",
                         static_cast<long long>(seq), static_cast<int>(prev_idx),
                         static_cast<long long>(n_prev_seq));
        }
    }

    // Phase 1: CUDA backing is
    // _compute_seqlens_q_by_confidence_rates_kernel from
    // compute_seqlens_q_by_confidence_rates_tl/nextn{1,3}/kernel.cu, launched on
    // grid (num_seqs,1,1), block (128,1,1), smem 0 with args {cum_rates,
    // prev_confidence_rates, remap, n_prev_seq, num_seqs}. The body below is
    // that kernel: one CTA per sequence, a cumulative product over the
    // remapped previous rates, and nextn zeros for a fresh sequence.
    for (int64_t seq = 0; seq < num_seqs; ++seq) {
        const int32_t prev_idx = remap_data[seq];
        float acc = 1.0f;
        if (prev_idx == -1) {
            acc = 0.0f;
        }
        const float *prev_row = (prev_idx == -1) ? nullptr : prev_rates + prev_idx * nextn;
        float *cum_row = cum_data + seq * nextn;
        for (int32_t pos = 0; pos < nextn; ++pos) {
            if (prev_idx != -1) {
                acc = acc * prev_row[pos];
            }
            cum_row[pos] = acc;
        }
    }

    // Phase 2: CUDA backing is
    // _compute_seqlens_q_by_confidence_rates_kernel_1 from the same variants,
    // launched after phase 1 on the same stream with grid (num_seqs,1,1), block
    // (128,1,1), smem 512 (the rank-reducer workspace) and args {cum_rates,
    // seqlens_q, num_seqs, total_q}. One CTA per sequence; within it all
    // threads jointly count every one of the num_seqs*nextn positions, so the
    // host loop below re-derives each rank directly from the finished
    // cum_rates. The total work is the same O((num_seqs*nextn)^2) as the device.
    const int32_t extra_budget = i32_sub(total_q, static_cast<int32_t>(num_seqs));
    for (int64_t seq = 0; seq < num_seqs; ++seq) {
        const float *my_row = cum_data + seq * nextn;
        int32_t num_tokens = 0;
        for (int32_t pos = 0; pos < nextn; ++pos) {
            const float my_rate = my_row[pos];
            const int64_t my_flat = seq * nextn + pos;
            int32_t rank = 0;
            for (int64_t other_seq = 0; other_seq < num_seqs; ++other_seq) {
                const float *other_row = cum_data + other_seq * nextn;
                const int64_t other_base = other_seq * nextn;
                for (int32_t other_pos = 0; other_pos < nextn; ++other_pos) {
                    const float other_rate = other_row[other_pos];
                    // Higher rate wins; an exact tie goes to the lower flat
                    // index (seq * nextn + pos, pos fastest). This ordering is
                    // the only deterministic behaviour of the entry.
                    const bool beats =
                        (other_rate > my_rate) ||
                        (other_rate == my_rate && other_base + other_pos < my_flat);
                    rank += beats ? 1 : 0;
                }
            }
            if (rank < extra_budget) {
                num_tokens = i32_add(num_tokens, 1);
            }
        }
        seqlens_data[seq] = i32_add(1, num_tokens);
    }

    d41f_internal_set_error("");
    return D41F_OK;
}

/* Weak oracle fallback for the dispatching entry.
 *
 * A CUDA launcher TU defines d41f_seqlens_q_by_confidence_rates strongly under
 * DS41F_WITH_CUDA_OPS=1; the linker then drops this weak definition, so a call
 * either reaches the compiled TileLang kernels or returns
 * D41F_ERR_UNSUPPORTED naming the requested nextn and the bound variants. It
 * never silently runs the host reference. Without a CUDA TU this weak
 * definition is the only one, so the entry is exactly the host reference that
 * the mock build and the oracle unit tests use. The switch is link-time; there
 * is no runtime fallback from a compiled kernel to the oracle.
 */
#if defined(__GNUC__) || defined(__clang__)
#define D41F_WEAK_ORACLE __attribute__((weak))
#else
#define D41F_WEAK_ORACLE
#endif

D41F_WEAK_ORACLE int32_t d41f_seqlens_q_by_confidence_rates(
    const d41f_tensor *remap, const d41f_tensor *prev_confidence_rates, d41f_tensor *cum_rates,
    d41f_tensor *seqlens_q, int32_t nextn, int32_t total_q, void *stream) {
    return d41f_seqlens_q_by_confidence_rates_ref(remap, prev_confidence_rates, cum_rates,
                                                  seqlens_q, nextn, total_q, stream);
}

}  // extern "C"
