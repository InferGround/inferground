// Descriptor-only validation for the independently qualified checkpoint YaRN producer.
#pragma once
#include "d41f_rope_base_validation.h"
#include <initializer_list>

namespace d41f_rope_yarn {
inline int32_t validate(const d41f_tensor* out, double base, double factor,
                        double beta_fast, double beta_slow, double original_max) {
    for (double value : {base, factor, beta_fast, beta_slow, original_max}) {
        if (!std::isfinite(value)) return D41F_ERR_INVALID;
    }
    if (base != 160000.0 || factor != 16.0 || beta_fast != 32.0 ||
        beta_slow != 1.0 || original_max != 65536.0) return D41F_ERR_INVALID;
    const auto status = d41f_rope_base::validate(out, base);
    if (status != D41F_OK) return status;
    // The checkpoint's YaRN range is factor x original_max = 1,048,576 positions; the Rust
    // caller bounds the rows by the admitted context.
    if (out->shape[0] > 2097152) return D41F_ERR_SHAPE;
    return D41F_OK;
}
} // namespace d41f_rope_yarn
