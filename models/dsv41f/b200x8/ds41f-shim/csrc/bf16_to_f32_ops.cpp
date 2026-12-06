/* bf16_to_f32_ops.cpp - the widening's shared gate, host oracle and the
 * dispatching entry of a build without the device translation unit.
 *
 * Contract: csrc/d41f_abi_bf16cast.h. The device body is
 * csrc/cuda/bf16_to_f32_cuda.cu; build.rs defines `D41F_BF16CAST_DEVICE` when
 * that translation unit is compiled, and this file then defines neither the
 * dispatcher nor its dispatch-kind probe, so exactly one body of
 * `d41f_bf16_to_f32` exists in the archive.
 */

#include <cstdarg>
#include <cstdio>
#include <cstring>

#include "d41f_abi.h"
#include "d41f_abi_bf16cast.h"
#include "d41f_internal.h"

namespace {

constexpr int32_t kDtypeF32 = 0;
constexpr int32_t kDtypeBf16 = 1;

int32_t failf(int32_t code, const char *format, ...) {
    char message[256];
    va_list args;
    va_start(args, format);
    std::vsnprintf(message, sizeof(message), format, args);
    va_end(args);
    d41f_internal_set_error(message);
    return code;
}

/* The element count of a contiguous tensor: the product of its extents. */
int64_t elements(const d41f_tensor *tensor) {
    int64_t n = 1;
    for (int32_t i = 0; i < tensor->ndim; ++i) {
        n *= tensor->shape[i];
    }
    return n;
}

}  // namespace

extern "C" int32_t d41f_int_bf16_to_f32_validate(const d41f_tensor *in, const d41f_tensor *out,
                                                 int64_t *n) {
    if (in == nullptr) {
        return failf(D41F_ERR_INVALID, "bf16_to_f32: input is null");
    }
    if (out == nullptr) {
        return failf(D41F_ERR_INVALID, "bf16_to_f32: output is null");
    }
    if (d41f_check_tensor(in) != D41F_OK) {
        return D41F_ERR_INVALID;
    }
    if (d41f_check_tensor(out) != D41F_OK) {
        return D41F_ERR_INVALID;
    }
    if (in->dtype != kDtypeBf16) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "bf16_to_f32: input dtype is %d, expected bf16 (%d)",
                     static_cast<int>(in->dtype), static_cast<int>(kDtypeBf16));
    }
    if (out->dtype != kDtypeF32) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "bf16_to_f32: output dtype is %d, expected f32 (%d)",
                     static_cast<int>(out->dtype), static_cast<int>(kDtypeF32));
    }
    if (in->ndim < 1 || out->ndim < 1) {
        return failf(D41F_ERR_SHAPE, "bf16_to_f32: rank 0 is not a tensor to widen");
    }
    const int64_t count = elements(in);
    if (elements(out) != count) {
        return failf(D41F_ERR_SHAPE,
                     "bf16_to_f32: input has %lld elements, output has %lld",
                     static_cast<long long>(count), static_cast<long long>(elements(out)));
    }
    if (in->data == out->data) {
        return failf(D41F_ERR_SHAPE, "bf16_to_f32: input and output alias");
    }
    if (n != nullptr) {
        *n = count;
    }
    return D41F_OK;
}

extern "C" int32_t d41f_bf16_to_f32_ref(const d41f_tensor *in, d41f_tensor *out) {
    int64_t n = 0;
    const int32_t status = d41f_int_bf16_to_f32_validate(in, out, &n);
    if (status != D41F_OK) {
        return status;
    }
    const uint16_t *source = static_cast<const uint16_t *>(in->data);
    uint32_t *target = static_cast<uint32_t *>(out->data);
    for (int64_t i = 0; i < n; ++i) {
        // bf16 is the top half of an f32: the widening is exact for every value.
        target[i] = static_cast<uint32_t>(source[i]) << 16;
    }
    d41f_internal_set_error("");
    return D41F_OK;
}

#if !defined(D41F_BF16CAST_DEVICE)
extern "C" int32_t d41f_bf16_to_f32_dispatch_kind(void) { return 0; }

extern "C" int32_t d41f_bf16_to_f32(const d41f_tensor *in, d41f_tensor *out, void *stream) {
    (void)stream;
    return d41f_bf16_to_f32_ref(in, out);
}
#endif
