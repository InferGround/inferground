// SPDX-License-Identifier: Apache-2.0
// Full-row migration of SGLang's BF16 absorbed bmm and eager strided V out.
// Keep the existing cold weight preparation and stream-binding ABI intact.
// Rows of one call: 1,024, or the build's -DIG_MIMO26F_CAPACITY_ROWS (qualified value: 4,096).
#ifndef IG_MIMO26F_CAPACITY_ROWS
#define IG_MIMO26F_CAPACITY_ROWS 1024
#endif
#include "../r5_flashinfer/absorb.cc"
#include "absorbed_bmm.h"

extern "C" __attribute__((visibility("default")))
int mimo26f_capacity_absorb_bmm(const Mimo26fCapacityBmm *a) {
    if (!a || a->rank >= 8 || a->value_path > 1 || a->reserved)
        return IG_MIMO26F_BMM_GEOMETRY;
    if (!a->rows) return 0;
    if (!a->stream || a->rows > IG_MIMO26F_CAPACITY_ROWS) return IG_MIMO26F_BMM_GEOMETRY;
    const uint64_t source = a->value_path ? 512 : 256;
    const uint64_t inner = a->value_path ? 512 : 192;
    const uint64_t outer = a->value_path ? 256 : 512;
    const Mimo26fDsaBuffer buffers[] = {a->input, a->weight, a->output};
    const uint64_t bytes[] = {
        uint64_t(a->rows) * 64 * source * 2,
        64 * inner * outer * 2,
        uint64_t(a->rows) * 64 * outer * 2
    };
    for (unsigned i = 0; i < 3; ++i) {
        if (!mimo26f_dsa_extent(buffers[i], bytes[i], 16)) return IG_MIMO26F_BMM_EXTENT;
    }
    for (unsigned i = 0; i < 3; ++i)
        for (unsigned j = 0; j < i; ++j)
            if (mimo26f_dsa_overlap(buffers[i], buffers[j])) return IG_MIMO26F_BMM_ALIAS;
    if (a->stream != compute_stream || int(a->rank) != compute_rank)
        return IG_MIMO26F_BMM_NOT_READY;
    try {
        c10::cuda::CUDAStreamGuard guard(
            c10::cuda::getStreamFromExternal(compute_stream, a->rank));
        const auto bf16 = options(a->rank, at::kBFloat16);
        const int64_t n = a->rows, k = inner, v = outer, stride = source;
        const auto input = at::from_blob(a->input.data, {heads, n, k},
                                        {stride, heads * stride, 1}, bf16);
        const auto weight = at::from_blob(a->weight.data, {heads, k, v},
                                         {k * v, 1, k}, bf16);
        auto output = a->value_path
            ? at::from_blob(a->output.data, {heads, n, v}, {v, heads * v, 1}, bf16)
            : at::from_blob(a->output.data, {heads, n, v}, bf16);
        at::bmm_out(output, input, weight);
        return 0;
    } catch (const std::exception &error) {
        return fail(error.what());
    } catch (...) {
        return fail("Unexpected full-row absorbed BMM error");
    }
}
