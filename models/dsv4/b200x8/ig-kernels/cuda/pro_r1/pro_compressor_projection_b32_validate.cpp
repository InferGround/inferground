// SPDX-License-Identifier: Apache-2.0
#include "pro_compressor_projection_b32.h"
#include <array>
#include <limits>

extern "C" int ds_pro_projection_validate_rows(
    uint32_t rows, uint32_t columns, const DsProB32ProjectionBuffers* buffers) {
    switch (rows) {
        // R2 E-10: 64 is the MTP verify graph's single-pass projection (both lanes);
        // R3 9.38: 128 the four-lane verify graph's.
        case 1: case 2: case 4: case 8: case 12: case 16: case 24: case 32: case 64: case 128: break;
        default: return 1;
    }
    if (!buffers || (columns != 64 && columns != 512 && columns != 1024 && columns != 2048))
        return 1;
    constexpr size_t hidden = 7168;
    const std::array spans{buffers->input_bf16, buffers->weight_bf16, buffers->output};
    const std::array<size_t, 3> lengths{
        rows * hidden * 2, hidden * columns * 2, rows * columns * (columns == 64 ? 2u : 4u),
    };
    for (size_t i = 0; i < spans.size(); ++i) {
        const auto begin = reinterpret_cast<uintptr_t>(spans[i].data);
        if (!begin || begin % 16 != 0 || spans[i].bytes != lengths[i] ||
            lengths[i] > std::numeric_limits<uintptr_t>::max() - begin)
            return 1;
        for (size_t j = 0; j < i; ++j) {
            const auto prior = reinterpret_cast<uintptr_t>(spans[j].data);
            if (begin < prior + spans[j].bytes && prior < begin + spans[i].bytes)
                return 1;
        }
    }
    return 0;
}

extern "C" int ds_pro_b32_projection_validate(
    uint32_t columns, const DsProB32ProjectionBuffers* buffers) {
    return ds_pro_projection_validate_rows(32, columns, buffers);
}
