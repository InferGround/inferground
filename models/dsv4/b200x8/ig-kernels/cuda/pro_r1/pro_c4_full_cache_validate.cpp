// SPDX-License-Identifier: Apache-2.0
#include "pro_c4_full_cache.h"

#include <array>
#include <bitset>
#include <cmath>
#include <cstring>
#include <limits>

namespace {
constexpr size_t kRows = DS_C4_FULL_ROWS;
constexpr size_t kCompressed = DS_C4_FULL_COMPRESSED;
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
static_assert(kRows <= std::numeric_limits<uint16_t>::max() && kRatio == 4);

struct ExpectedSpan {
    DsC4FullSpan span;
    size_t bytes;
    size_t alignment;
};

bool valid_pages(uint32_t pages) {
    return pages >= kCompressed / DS_C4_FULL_PAGE_TOKENS && pages <= kMaxPages;
}
}  // namespace

extern "C" int ds_pro_c4_full_make_plan(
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
    const auto token_limit = static_cast<int32_t>(pages * DS_C4_FULL_PAGE_TOKENS);
    std::bitset<kMaxPages * DS_C4_FULL_PAGE_TOKENS> seen;
    for (size_t window = 0; window < kCompressed; ++window) {
        const auto token = physical_tokens[window];
        if (token < 0 || token >= token_limit ||
            seen.test(static_cast<size_t>(token))) {
            return 1;
        }
        seen.set(static_cast<size_t>(token));
        const auto end = static_cast<uint32_t>((window + 1) * kRatio);
        // At seq_len==4 the previous four rows are masked. Bind the dummy
        // ring to page zero for both translated pointers of that first plan.
        // The pinned planner leaves -1/0 when later plans have buffer_len==0.
        plans[window] = CompressPlan{end, static_cast<uint16_t>(end - 1),
                                     static_cast<uint16_t>(window == 0 ? 4 : 0),
                                     window == 0 ? 0 : -1, 0};
        locations[end - 1] = token;
    }
    std::memcpy(plan_c, plans.data(), sizeof(plans));
    std::memcpy(out_loc, locations.data(), sizeof(locations));
    return 0;
}

extern "C" int ds_pro_c4_full_validate(
    uint32_t pages, uint32_t head, float epsilon, const DsC4FullBuffers* buffers) {
    if (!buffers || !valid_pages(pages) || (head != 128 && head != 512) ||
        !std::isfinite(epsilon) || epsilon <= 0) return 1;
    const auto& b = *buffers;
    const size_t page_bytes = head == 128 ? 8448 : 37440;
    const std::array<ExpectedSpan, 9> spans{{
        {b.joined_f32, kRows * 4 * head * sizeof(float), 16},
        {b.dummy_ring_f32, 8 * 4 * head * sizeof(float), 16},
        {b.pooled_f32, kCompressed * head * sizeof(float), 16},
        {b.ape_f32, 8 * head * sizeof(float), 16},
        {b.plan_c_u8, kCompressed * sizeof(CompressPlan), alignof(CompressPlan)},
        {b.norm_f32, head * sizeof(float), 16},
        {b.rotary_f32, DS_C4_FULL_ROTARY_ROWS * 64 * sizeof(float), 16},
        {b.out_loc_i64, kRows * sizeof(int64_t), alignof(int64_t)},
        {b.pages_u8, pages * page_bytes, 16},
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
