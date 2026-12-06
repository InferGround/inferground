/* topk_dev_ops.cpp - the device top-k's shared gate, host oracle and the
 * dispatching entry of a build without the kernel translation unit.
 *
 * Contract: csrc/d41f_abi_topk_dev.h. The device body is
 * csrc/cuda/topk_dev_cuda.cu; build.rs defines `D41F_TOPKD_DEVICE` when that
 * translation unit is compiled, and this file then defines neither the
 * dispatcher nor its dispatch-kind probe.
 */

#include <cstdarg>
#include <cstdio>
#include <cstdlib>

#include "d41f_abi.h"
#include "d41f_abi_topk_dev.h"
#include "d41f_internal.h"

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

}  // namespace

extern "C" int32_t d41f_int_topk_f32_device_validate(const d41f_tensor *scores,
                                                     const d41f_tensor *values,
                                                     const d41f_tensor *indices, int32_t k) {
    if (scores == nullptr || values == nullptr || indices == nullptr) {
        return failf(D41F_ERR_INVALID, "topk device: a descriptor is null");
    }
    if (d41f_check_tensor(scores) != D41F_OK) {
        return D41F_ERR_INVALID;
    }
    if (d41f_check_tensor(values) != D41F_OK) {
        return D41F_ERR_INVALID;
    }
    if (d41f_check_tensor(indices) != D41F_OK) {
        return D41F_ERR_INVALID;
    }
    if (scores->ndim != 1 || values->ndim != 1 || indices->ndim != 1) {
        return failf(D41F_ERR_SHAPE, "topk device: the three tensors must be 1-D");
    }
    if (scores->dtype != kDtypeF32 || values->dtype != kDtypeF32) {
        return failf(D41F_ERR_UNSUPPORTED, "topk device: scores/values must be f32");
    }
    if (indices->dtype != kDtypeI32) {
        return failf(D41F_ERR_UNSUPPORTED, "topk device: indices must be i32");
    }
    const int64_t n = scores->shape[0];
    if (k <= 0 || static_cast<int64_t>(k) > n) {
        return failf(D41F_ERR_SHAPE, "topk device: k=%d outside [1, %lld]", static_cast<int>(k),
                     static_cast<long long>(n));
    }
    if (values->shape[0] != k || indices->shape[0] != k) {
        return failf(D41F_ERR_SHAPE, "topk device: outputs hold %lld/%lld, expected %d",
                     static_cast<long long>(values->shape[0]),
                     static_cast<long long>(indices->shape[0]), static_cast<int>(k));
    }
    if (scores->stride[0] < 1 || values->stride[0] < 1 || indices->stride[0] < 1) {
        return failf(D41F_ERR_SHAPE, "topk device: strides must be positive");
    }
    return D41F_OK;
}

// The host fallback is the entry only when the kernel translation unit is not built
// (`D41F_TOPKD_DEVICE` unset, build.rs); otherwise topk_dev_cuda.cu owns the symbol.
#if !defined(D41F_TOPKD_DEVICE)
extern "C" int32_t d41f_topk_f32_device(const d41f_tensor *scores, d41f_tensor *values,
                                        d41f_tensor *indices, int32_t k, void *stream) {
    (void)stream;
    const int32_t status = d41f_int_topk_f32_device_validate(scores, values, indices, k);
    if (status != D41F_OK) {
        return status;
    }
    const int64_t n = scores->shape[0];
    const float *ps = static_cast<const float *>(scores->data);
    float *pv = static_cast<float *>(values->data);
    int32_t *pi = static_cast<int32_t *>(indices->data);
    char *used = static_cast<char *>(std::calloc(static_cast<size_t>(n), sizeof(char)));
    if (used == nullptr) {
        return failf(D41F_ERR_BACKEND, "topk device: allocation failed");
    }
    for (int32_t t = 0; t < k; ++t) {
        int64_t best = -1;
        for (int64_t i = 0; i < n; ++i) {
            if (used[i]) {
                continue;
            }
            if (best < 0 || ps[i * scores->stride[0]] > ps[best * scores->stride[0]]) {
                best = i;
            }
        }
        used[best] = 1;
        pv[t * values->stride[0]] = ps[best * scores->stride[0]];
        pi[t * indices->stride[0]] = static_cast<int32_t>(best);
    }
    std::free(used);
    d41f_internal_set_error("");
    return D41F_OK;
}

extern "C" int32_t d41f_topk_f32_device_dispatch_kind(void) { return 0; }
#endif
