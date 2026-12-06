// SPDX-License-Identifier: Apache-2.0
#include "pro_compressor_joined_8192.h"
#include <array>
#include <limits>

namespace {
int validate(const DsProJoined8192Buffers* buffers, uint32_t columns, size_t output_element_bytes,
             uint32_t rows = 8192) {
    if (!buffers) return 1;
    const std::array spans{buffers->input_bf16, buffers->weight_bf16, buffers->output_f32};
    const std::array<size_t, 3> lengths{
        static_cast<size_t>(rows) * 7168 * 2,
        static_cast<size_t>(7168) * columns * 2,
        static_cast<size_t>(rows) * columns * output_element_bytes,
    };
    for (size_t i = 0; i < spans.size(); ++i) {
        const auto begin = reinterpret_cast<uintptr_t>(spans[i].data);
        if (!begin || begin % 16 || spans[i].bytes != lengths[i] ||
            lengths[i] > std::numeric_limits<uintptr_t>::max() - begin) return 1;
        for (size_t j = 0; j < i; ++j) {
            const auto prior = reinterpret_cast<uintptr_t>(spans[j].data);
            if (begin < prior + spans[j].bytes && prior < begin + spans[i].bytes) return 1;
        }
    }
    return 0;
}
}  // namespace

extern "C" int ds_pro_joined_8192_validate(uint32_t columns, const DsProJoined8192Buffers* buffers) {
    if (columns != 512 && columns != 1024 && columns != 2048) return 1;
    return validate(buffers, columns, 4);
}

extern "C" int ds_pro_index_weights_8192_validate(const DsProJoined8192Buffers* buffers) {
    return validate(buffers, 64, 2);
}

extern "C" int ds_pro_rows_mm_f32_validate(uint32_t rows, uint32_t columns,
                                           const DsProJoined8192Buffers* buffers) {
    if (rows == 0 || rows > 8192 || rows % 16) return 1;
    if (columns != 384 && columns != 512 && columns != 1024 && columns != 2048) return 1;
    return validate(buffers, columns, 4, rows);
}
