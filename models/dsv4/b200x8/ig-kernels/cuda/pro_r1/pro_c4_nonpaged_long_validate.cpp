// SPDX-License-Identifier: Apache-2.0
#include "pro_c4_nonpaged_long.h"

#include <array>
#include <limits>

namespace {
struct Extent {
    ig_c4_npl_span span;
    uint64_t bytes;
    uintptr_t alignment;
};

uint64_t round_up(uint64_t value, uint64_t step) {
    return (value + step - 1) / step * step;
}
}  // namespace

extern "C" int ds_pro_c4_npl_validate(const ig_c4_npl_shape* shape, const ig_c4_npl_buffers* b) {
    if (!shape || !b) return 1;
    const auto& s = *shape;
    if (s.rows < 1 || s.rows > DS_C4_NPL_MAX_ROWS || s.keys > DS_C4_NPL_MAX_KEYS
        || s.arena_pages < 1 || s.arena_pages > DS_C4_NPL_MAX_ARENA_PAGES
        || s.rows_per_block < 1 || s.rows_per_block > s.rows || s.logits_budget_bytes == 0)
        return 1;
    // SGLang's row chunking, with the logits sized for the whole key capacity on every call
    // (the bridge keeps one logits shape across a prompt's chunks): every row in one block when
    // they fit the budget, else as many rows as fit it (at least one).
    const uint64_t row_bytes = round_up(DS_C4_NPL_MAX_KEYS, DS_C4_NPL_LOGITS_ALIGN) * 4;
    const uint64_t fit = row_bytes ? s.logits_budget_bytes / row_bytes : s.rows;
    const uint64_t expected = uint64_t{s.rows} * row_bytes <= s.logits_budget_bytes
        ? s.rows : (fit < 1 ? 1 : (fit < s.rows ? fit : s.rows));
    if (s.rows_per_block != expected) return 1;
    constexpr uint64_t h = DS_C4_NPL_HEADS, d = DS_C4_NPL_HEAD_DIM;
    const uint64_t rows = s.rows;
    const std::array<Extent, 11> extents{{
        {b->cache, uint64_t{s.arena_pages} * DS_C4_NPL_PAGE_BYTES, 16},
        {b->request_table, uint64_t{DS_C4_NPL_TABLE} * 4, 16},
        {b->gather_length, 16, 16},
        {b->query, rows * h * d, 16},
        {b->weights, rows * h * 4, 16},
        {b->live, rows * 4, 4},
        {b->ks, rows * 4, 4},
        {b->key, uint64_t{DS_C4_NPL_MAX_KEYS} * d, 16},
        {b->scale, uint64_t{DS_C4_NPL_MAX_KEYS} * 4, 16},
        {b->topk_plan, uint64_t{DS_C4_NPL_MAX_ROWS + 1} * 8, 16},
        {b->ids, rows * DS_C4_NPL_TOPK * 4, 16},
    }};
    for (size_t i = 0; i < extents.size(); ++i) {
        const auto& part = extents[i];
        const auto start = reinterpret_cast<uintptr_t>(part.span.data);
        if (!start || start % part.alignment || part.span.bytes != part.bytes
            || part.bytes > std::numeric_limits<uintptr_t>::max() - start)
            return 1;
        for (size_t j = 0; j < i; ++j) {
            const auto other = reinterpret_cast<uintptr_t>(extents[j].span.data);
            if (start < other + extents[j].bytes && other < start + part.bytes) return 1;
        }
    }
    return 0;
}

extern "C" int ds_pro_c4_npl_score_stride(uint32_t keys, int64_t* stride) {
    if (!stride || keys > DS_C4_NPL_MAX_KEYS) return 1;
    // TopK V2 requires a row stride of at least its max_seq_len (the keys padded to the compressed
    // page). Scored calls read the full-capacity logits; trivial calls (up to TOPK keys) read no
    // logits, but the stride they pass must still cover their padded key count.
    const uint64_t padded = round_up(keys, DS_C4_NPL_PAGE);
    *stride = static_cast<int64_t>(keys > DS_C4_NPL_TOPK
        ? round_up(DS_C4_NPL_MAX_KEYS, DS_C4_NPL_LOGITS_ALIGN)
        : round_up(padded > 0 ? padded : 1, DS_C4_NPL_LOGITS_ALIGN));
    return 0;
}

extern "C" int ds_pro_c4_npl_limits(uint32_t* rows, uint32_t* keys, uint32_t* table, uint32_t* arena_pages) {
    if (!rows || !keys || !table || !arena_pages) return 1;
    *rows = DS_C4_NPL_MAX_ROWS;
    *keys = DS_C4_NPL_MAX_KEYS;
    *table = DS_C4_NPL_TABLE;
    *arena_pages = DS_C4_NPL_MAX_ARENA_PAGES;
    return 0;
}
