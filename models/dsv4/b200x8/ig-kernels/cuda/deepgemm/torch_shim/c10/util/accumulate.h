// S1 W-D: minimal torch shim -- c10::multiply_integers.
// English-only code (gate: scripts/check-code-english.sh).
#pragma once

#include <c10/core/IntArrayRef.h>

namespace c10 {

inline int64_t multiply_integers(const IntArrayRef& sizes) {
    int64_t out = 1;
    for (std::size_t i = 0; i < sizes.size(); ++i)
        out *= sizes[i];
    return out;
}

}  // namespace c10
