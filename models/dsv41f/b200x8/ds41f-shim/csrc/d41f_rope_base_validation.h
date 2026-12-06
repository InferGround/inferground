// Descriptor-only validation for the native plain RoPE cache producer.
#pragma once
#include "d41f_abi.h"
#include <cmath>
#include <cstdint>
#include <limits>

namespace d41f_rope_base {
inline int32_t validate(const d41f_tensor* out, double base) {
    if (!out || !out->data || !std::isfinite(base) || base <= 0.0) return D41F_ERR_INVALID;
    if (out->dtype != D41F_DTYPE_F32 || out->ndim != 2 || out->shape[0] < 1 ||
        out->shape[0] > (1 << 21) || out->shape[1] != 64 ||
        out->stride[0] != 64 || out->stride[1] != 1) return D41F_ERR_SHAPE;
    const auto address = reinterpret_cast<uintptr_t>(out->data);
    const auto bytes = static_cast<uint64_t>(out->shape[0]) * 64 * sizeof(float);
    if (address % alignof(float) || address > std::numeric_limits<uintptr_t>::max() - bytes)
        return D41F_ERR_INVALID;
    return D41F_OK;
}
} // namespace d41f_rope_base
