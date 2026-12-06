// SPDX-License-Identifier: Apache-2.0
#include "pro_c128_full_prefill.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>

namespace {
constexpr size_t kRows = DS_PRO_C128_FULL_ROWS;
constexpr size_t kCompressed = DS_PRO_C128_FULL_COMPLETIONS;
constexpr size_t kHead = DS_PRO_C128_FULL_HEAD_DIM;
constexpr size_t kRatio = kRows / kCompressed;
constexpr size_t kMaxPages = 2048;

struct alignas(16) CompressPlan {
    uint32_t seq_len;
    uint16_t ragged_id;
    uint16_t buffer_len;
    int32_t read_page_0;
    int32_t read_page_1;
};

static_assert(sizeof(CompressPlan) == 16);
static_assert(kRows <= std::numeric_limits<uint16_t>::max() && kRatio == 128);

struct ExpectedSpan {
    DsProC128FullSpan span;
    size_t bytes;
    size_t alignment;
};

bool valid_pages(uint32_t pages) {
    return pages >= kCompressed / DS_PRO_C128_FULL_PAGE_TOKENS && pages <= kMaxPages;
}
}  // namespace

extern "C" int ds_pro_c128_full_make_plan(
    uint32_t pages, const int32_t* physical_tokens, size_t count,
    void* plan_c, size_t plan_bytes, int64_t* out_loc, size_t loc_count) {
    if (!valid_pages(pages) || !physical_tokens || count != kCompressed ||
        !plan_c || plan_bytes != kCompressed * sizeof(CompressPlan) ||
        !out_loc || loc_count != kRows) {
        return 1;
    }
    std::array<CompressPlan, kCompressed> plans{};
    std::array<int64_t, kRows> locations{};
    locations.fill(-1);
    const auto token_limit = static_cast<int32_t>(pages * DS_PRO_C128_FULL_PAGE_TOKENS);
    for (size_t window = 0; window < kCompressed; ++window) {
        const auto token = physical_tokens[window];
        if (token < 0 || token >= token_limit ||
            std::find(physical_tokens, physical_tokens + window, token) != physical_tokens + window) {
            return 1;
        }
        const auto end = static_cast<uint32_t>((window + 1) * kRatio);
        // Match the upstream eager host PlanC and its device rewrite. That
        // rewrite leaves read_page_1 at batch_id 0 if buffer_len is 0.
        plans[window] = CompressPlan{end, static_cast<uint16_t>(end - 1), 0, -1, 0};
        locations[end - 1] = token;
    }
    std::memcpy(plan_c, plans.data(), sizeof(plans));
    std::memcpy(out_loc, locations.data(), sizeof(locations));
    return 0;
}

extern "C" int ds_pro_c128_full_validate(
    uint32_t pages, float epsilon, const DsProC128FullBuffers* buffers) {
    if (!buffers || !valid_pages(pages) || !std::isfinite(epsilon) || epsilon <= 0) return 1;
    const auto& b = *buffers;
    const std::array<ExpectedSpan, 9> spans{{
        {b.joined_f32, kRows * (2 * kHead) * sizeof(float), 16},
        {b.ring_f32, kRatio * (2 * kHead) * sizeof(float), 16},
        {b.pooled_f32, kCompressed * kHead * sizeof(float), 16},
        {b.ape_f32, kRatio * kHead * sizeof(float), 16},
        {b.plan_c_u8, kCompressed * sizeof(CompressPlan), alignof(CompressPlan)},
        {b.norm_f32, kHead * sizeof(float), 16},
        {b.rotary_f32, DS_PRO_C128_FULL_ROTARY_ROWS * 64 * sizeof(float), 16},
        {b.out_loc_i64, kRows * sizeof(int64_t), alignof(int64_t)},
        {b.pages_u8, static_cast<size_t>(pages) * DS_PRO_C128_FULL_PAGE_BYTES, 16},
    }};
    for (size_t i = 0; i < spans.size(); ++i) {
        const auto& expected = spans[i];
        const auto begin = reinterpret_cast<uintptr_t>(expected.span.data);
        if (!begin || expected.span.bytes != expected.bytes ||
            begin % expected.alignment || expected.bytes > std::numeric_limits<uintptr_t>::max() - begin) {
            return 1;
        }
        for (size_t j = 0; j < i; ++j) {
            const auto prior = reinterpret_cast<uintptr_t>(spans[j].span.data);
            if (begin < prior + spans[j].bytes && prior < begin + expected.bytes) return 1;
        }
    }
    return 0;
}
