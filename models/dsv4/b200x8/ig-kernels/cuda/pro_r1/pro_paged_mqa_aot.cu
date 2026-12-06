// SPDX-License-Identifier: MIT
// Pro FP8 paged MQA specialization of the SGLang packaged DeepGEMM template.
// Copyright (c) 2026 DeepSeek and contributors.

#include <deep_gemm/impls/sm100_mqa_logits.cuh>

using namespace deep_gemm;

static_assert(sizeof(layout::MQALogitsSharedStorage<
    64, 128, false, 2, 256, 3, 5, 3, cutlass::float_e4m3_t, float
>) == 220160, "Incorrect MQA logits shared-memory size");

static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&sm100_paged_mqa_logits<
        1, 64,
        128, 64,
        false, true, false,
        3, 5,
        256, 16,
        128, 256,
        cutlass::float_e4m3_t, float, float
    >);
};
