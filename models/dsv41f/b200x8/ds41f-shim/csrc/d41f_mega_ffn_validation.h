// Caller-owned tensor validation for the dsv41f Mega mHC FFN boundary.
#pragma once
#include "d41f_abi.h"
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>

namespace d41f_mega_ffn {
inline bool tensor(const d41f_tensor* t, int dtype, std::initializer_list<int64_t> shape,
                   bool column_major = false) {
    if (!t || !t->data || t->dtype != dtype || t->ndim != static_cast<int>(shape.size())) return false;
    int i = 0;
    for (auto value : shape) if (t->shape[i++] != value) return false;
    int64_t stride = 1;
    for (i = 0; i < t->ndim; ++i) {
        const int dim = column_major ? i : t->ndim - 1 - i;
        if (t->stride[dim] != stride) return false;
        stride *= t->shape[dim];
    }
    return true;
}
inline uint64_t bytes(const d41f_tensor* t) {
    uint64_t count = 1;
    for (int i = 0; i < t->ndim; ++i) count *= static_cast<uint64_t>(t->shape[i]);
    return count * (t->dtype == D41F_DTYPE_BF16 ? 2 :
                    t->dtype == D41F_DTYPE_FP8_E4M3 ? 1 : 4);
}
inline bool overlap(const d41f_tensor* a, const d41f_tensor* b) {
    const auto x = reinterpret_cast<uintptr_t>(a->data), y = reinterpret_cast<uintptr_t>(b->data);
    const auto ax = bytes(a), by = bytes(b);
    if (x > std::numeric_limits<uintptr_t>::max() - ax ||
        y > std::numeric_limits<uintptr_t>::max() - by) return true;
    return x < y + by && y < x + ax;
}
inline int32_t validate(const d41f_tensor* const* in, int32_t ni,
                        d41f_tensor* const* out, int32_t no,
                        float hc_eps, float norm_eps, int32_t block_m) {
    if (!in || !out || ni != 9 || (no != 7 && no != 8)) return D41F_ERR_INVALID;
    const bool ffn = no == 8;
    for (int i = 0; i < ni; ++i) if (!in[i]) return D41F_ERR_INVALID;
    for (int i = 0; i < no; ++i) if (!out[i]) return D41F_ERR_INVALID;
    if (!std::isfinite(hc_eps) || !std::isfinite(norm_eps) || hc_eps <= 0 || norm_eps <= 0 ||
        (ffn ? (block_m <= 0 || block_m > 1024) : block_m != 0)) return D41F_ERR_INVALID;
    const int64_t n = in[0]->shape[0], h = 5120;
    if (n <= 0 || n > (1 << 20)) return D41F_ERR_SHAPE;
    const int64_t rows = ffn ? ((n + block_m - 1) / block_m) * ((block_m + 127) / 128 * 128) : (n + 3) / 4 * 4;
    if (!tensor(in[0], 1, {n,h}) || !tensor(in[1], 1, {n,4,h}) ||
        !tensor(in[2], 0, {n,4,1}) || !tensor(in[3], 0, {n,4,1}) ||
        !tensor(in[4], 0, {n,4,4}) || !tensor(in[5], 0, {24,4*h}) ||
        !tensor(in[6], 0, {3}) || !tensor(in[7], 0, {24}) || !tensor(in[8], 1, {h}) ||
        !tensor(out[0], 1, {n,4,h}) || !tensor(out[1], 0, {n,4,1}) ||
        !tensor(out[2], 0, {n,4,1}) || !tensor(out[3], 0, {n,4,4}) ||
        !tensor(out[4], 1, {n,h}) || !tensor(out[5], 2, {n,h})) return D41F_ERR_SHAPE;
    if (ffn) {
        const int64_t pitch = out[7]->shape[0];
        // The full original symmetric page can have more rows than this forward
        // writes. Its column pitch and complete backing range remain visible.
        if (pitch < rows || pitch > std::numeric_limits<int64_t>::max() / (h / 128) / 4 ||
            !tensor(out[6], 5, {n,h/128}) || !tensor(out[7], 5, {pitch,h/128}, true)) {
            return D41F_ERR_SHAPE;
        }
    }
    if (!ffn && !tensor(out[6], 5, {rows,h/128}, true)) return D41F_ERR_SHAPE;
    for (int i = 0; i < no; ++i) {
        for (int j = 0; j < ni; ++j) if (overlap(out[i],in[j])) return D41F_ERR_INVALID;
        for (int j = 0; j < i; ++j) if (overlap(out[i],out[j])) return D41F_ERR_INVALID;
    }
    return D41F_OK;
}
} // namespace d41f_mega_ffn
