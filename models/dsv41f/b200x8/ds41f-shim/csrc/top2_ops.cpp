/* top2_ops.cpp - the logits row's top-2: shared gate, host oracle and the
 * dispatching entry of a build without the device translation unit.
 *
 * Contract: csrc/d41f_abi_top2.h (semantics, descriptor rules, the absent
 * sentinel). The device body is csrc/cuda/top2_cuda.cu; build.rs defines
 * `D41F_TOP2_DEVICE` when that translation unit is compiled, and this file then
 * defines neither the dispatcher nor its dispatch-kind probe, so exactly one
 * body of `d41f_top2_row` exists in the archive.
 *
 * The oracle is the arithmetic baseline: it is what the device body must
 * reproduce bit for bit (two strictly-greater ascending scans over the exactly
 * widened row). The gate is shared, so the two bodies cannot disagree about
 * which descriptors they accept.
 */

#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>

#include "d41f_abi.h"
#include "d41f_abi_top2.h"
#include "d41f_internal.h"

namespace {

constexpr int32_t kDtypeF32 = 0;
constexpr int32_t kDtypeBf16 = 1;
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

/* bf16 -> f32 by placing the 16 bits in the top half: exact for every value,
 * including NaN, the infinities and the bf16 subnormals. A `__nv_bfloat16` cast
 * would be the same operation, but the header does not need the CUDA type. */
float widen(uint16_t bits) {
    const uint32_t word = static_cast<uint32_t>(bits) << 16;
    float value = 0.0f;
    static_assert(sizeof(value) == sizeof(word), "f32 is 32 bits");
    std::memcpy(&value, &word, sizeof(value));
    return value;
}

bool is_nonfinite(float value) { return !std::isfinite(value); }

/* One scalar output: exactly one element, contiguous, of the stated dtype. */
int32_t check_scalar(const char *name, const d41f_tensor *tensor, int32_t dtype) {
    if (tensor == nullptr) {
        return failf(D41F_ERR_INVALID, "top2 row: %s is null", name);
    }
    if (d41f_check_tensor(tensor) != D41F_OK) {
        return D41F_ERR_INVALID;
    }
    if (tensor->ndim != 1 || tensor->shape[0] != 1 || tensor->stride[0] != 1) {
        return failf(D41F_ERR_SHAPE,
                     "top2 row: %s is rank %d shape [%lld] stride [%lld]; a scalar output is "
                     "[1] with stride 1",
                     name, static_cast<int>(tensor->ndim),
                     static_cast<long long>(tensor->shape[0]),
                     static_cast<long long>(tensor->stride[0]));
    }
    if (tensor->dtype != dtype) {
        return failf(D41F_ERR_UNSUPPORTED, "top2 row: %s dtype is %d, expected %d", name,
                     static_cast<int>(tensor->dtype), static_cast<int>(dtype));
    }
    return D41F_OK;
}

}  // namespace

extern "C" int32_t d41f_int_top2_row_validate(const d41f_tensor *logits,
                                              const d41f_tensor *top1_index,
                                              const d41f_tensor *top2_index,
                                              const d41f_tensor *top1_value,
                                              const d41f_tensor *top2_value,
                                              const d41f_tensor *nonfinite, int64_t *n) {
    if (logits == nullptr) {
        return failf(D41F_ERR_INVALID, "top2 row: logits is null");
    }
    if (d41f_check_tensor(logits) != D41F_OK) {
        return D41F_ERR_INVALID;
    }
    if (logits->dtype != kDtypeBf16 && logits->dtype != kDtypeF32) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "top2 row: logits dtype is %d, expected bf16 or f32",
                     static_cast<int>(logits->dtype));
    }
    int64_t extent = 0;
    if (logits->ndim == 1) {
        if (logits->stride[0] != 1) {
            return failf(D41F_ERR_SHAPE, "top2 row: logits stride[0] is %lld, expected 1",
                         static_cast<long long>(logits->stride[0]));
        }
        extent = logits->shape[0];
    } else if (logits->ndim == 2) {
        if (logits->shape[0] != 1) {
            return failf(D41F_ERR_SHAPE,
                         "top2 row: logits is [%lld, %lld]; the entry serves one row",
                         static_cast<long long>(logits->shape[0]),
                         static_cast<long long>(logits->shape[1]));
        }
        if (logits->stride[1] != 1) {
            return failf(D41F_ERR_SHAPE, "top2 row: logits stride[1] is %lld, expected 1",
                         static_cast<long long>(logits->stride[1]));
        }
        extent = logits->shape[1];
    } else {
        return failf(D41F_ERR_SHAPE,
                     "top2 row: logits rank is %d, expected 1 ([n]) or 2 ([1, n])",
                     static_cast<int>(logits->ndim));
    }
    if (extent <= 0) {
        return failf(D41F_ERR_SHAPE, "top2 row: the row has %lld elements",
                     static_cast<long long>(extent));
    }
    if (extent > 0x7fffffffLL) {
        return failf(D41F_ERR_SHAPE,
                     "top2 row: the row has %lld elements; an index output is i32",
                     static_cast<long long>(extent));
    }
    int32_t status = check_scalar("top1_index", top1_index, kDtypeI32);
    if (status != D41F_OK) {
        return status;
    }
    status = check_scalar("top2_index", top2_index, kDtypeI32);
    if (status != D41F_OK) {
        return status;
    }
    status = check_scalar("top1_value", top1_value, kDtypeF32);
    if (status != D41F_OK) {
        return status;
    }
    status = check_scalar("top2_value", top2_value, kDtypeF32);
    if (status != D41F_OK) {
        return status;
    }
    status = check_scalar("nonfinite", nonfinite, kDtypeI32);
    if (status != D41F_OK) {
        return status;
    }
    if (n != nullptr) {
        *n = extent;
    }
    return D41F_OK;
}

extern "C" int32_t d41f_top2_row_ref(const d41f_tensor *logits, d41f_tensor *top1_index,
                                     d41f_tensor *top2_index, d41f_tensor *top1_value,
                                     d41f_tensor *top2_value, d41f_tensor *nonfinite,
                                     void *stream) {
    (void)stream;  // host code; the stream is part of the ABI shape
    int64_t n = 0;
    const int32_t status = d41f_int_top2_row_validate(logits, top1_index, top2_index, top1_value,
                                                     top2_value, nonfinite, &n);
    if (status != D41F_OK) {
        return status;
    }
    const auto load = [logits](int64_t i) {
        return logits->dtype == kDtypeF32 ? static_cast<const float *>(logits->data)[i]
            : widen(static_cast<const uint16_t *>(logits->data)[i]);
    };
    // Pass 1: the highest value, lowest index on an exact tie (strict `>` over an
    // ascending scan), and the non-finite count. The scan starts at index 0 with
    // -inf, so a row where nothing beats -inf reports index 0 with value -inf,
    // which is what the caller's host body reports.
    int64_t top1 = 0;
    float best = -INFINITY;
    int32_t nf = 0;
    for (int64_t i = 0; i < n; ++i) {
        const float value = load(i);
        if (is_nonfinite(value)) {
            ++nf;
        }
        if (value > best) {
            best = value;
            top1 = i;
        }
    }
    // Pass 2: the same comparison with top1's index skipped. `found` stays false
    // when no value beats -inf, which is the "no second candidate" case.
    int64_t top2 = -1;
    float second = -INFINITY;
    for (int64_t i = 0; i < n; ++i) {
        if (i == top1) {
            continue;
        }
        const float value = load(i);
        if (value > second) {
            second = value;
            top2 = i;
        }
    }
    *static_cast<int32_t *>(top1_index->data) = static_cast<int32_t>(top1);
    *static_cast<int32_t *>(top2_index->data) =
        top2 < 0 ? D41F_TOP2_ABSENT : static_cast<int32_t>(top2);
    *static_cast<float *>(top1_value->data) = best;
    *static_cast<float *>(top2_value->data) = second;
    *static_cast<int32_t *>(nonfinite->data) = nf;
    d41f_internal_set_error("");
    return D41F_OK;
}

#if defined(D41F_TOP2_DEVICE)

/* csrc/cuda/top2_cuda.cu is in this build and is the only definition of
 * `d41f_top2_row` and `d41f_top2_row_dispatch_kind`. Defining either here would
 * put two bodies of one entry in the archive, and GNU ld resolves an archive
 * member by the first one that defines the symbol. */

#elif defined(DS41F_WITH_CUDA_OPS) || defined(DS41F_WITH_VENDOR)

/* A device build without the translated launcher: refuse by name. The oracle
 * would dereference cudaMalloc memory on the CPU, which is a dead process rather
 * than a status code, so falling back to it is not a legal option here. */
extern "C" int32_t d41f_top2_row_dispatch_kind(void) { return 0; }

extern "C" int32_t d41f_top2_row(const d41f_tensor *logits, d41f_tensor *top1_index,
                                 d41f_tensor *top2_index, d41f_tensor *top1_value,
                                 d41f_tensor *top2_value, d41f_tensor *nonfinite, void *stream) {
    (void)logits;
    (void)top1_index;
    (void)top2_index;
    (void)top1_value;
    (void)top2_value;
    (void)nonfinite;
    (void)stream;
    return failf(D41F_ERR_BACKEND,
                 "d41f_top2_row: this is a device build with no compiled top-2 kernel "
                 "(csrc/cuda/top2_cuda.cu is absent, and the build did not select the host "
                 "oracle: it would read device memory on the CPU)");
}

#else

/* The host build: the entry IS the oracle, under the same shared gate. A host
 * build has no device memory, so its operands are host memory by construction. */
extern "C" int32_t d41f_top2_row_dispatch_kind(void) { return 0; }

extern "C" int32_t d41f_top2_row(const d41f_tensor *logits, d41f_tensor *top1_index,
                                 d41f_tensor *top2_index, d41f_tensor *top1_value,
                                 d41f_tensor *top2_value, d41f_tensor *nonfinite, void *stream) {
    return d41f_top2_row_ref(logits, top1_index, top2_index, top1_value, top2_value, nonfinite,
                             stream);
}

#endif
