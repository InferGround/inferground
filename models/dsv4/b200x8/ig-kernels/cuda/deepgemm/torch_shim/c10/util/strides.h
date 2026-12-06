// S1 W-D: minimal torch shim -- c10::contiguous_strides.
// English-only code (gate: scripts/check-code-english.sh).
#pragma once

#include <c10/core/IntArrayRef.h>
#include <vector>

namespace c10 {

inline std::vector<int64_t> contiguous_strides(const IntArrayRef& sizes) {
    const std::size_t n = sizes.size();
    std::vector<int64_t> strides(n, 1);
    for (std::size_t i = n; i-- > 1;)
        strides[i - 1] = strides[i] * sizes[i];
    return strides;
}

}  // namespace c10
