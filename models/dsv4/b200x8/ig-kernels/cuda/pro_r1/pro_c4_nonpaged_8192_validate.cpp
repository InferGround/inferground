// SPDX-License-Identifier: Apache-2.0
#include "pro_c4_nonpaged_8192.h"

#include <array>
#include <limits>

namespace {
int validate_spans(const ig_c4_np_span* spans, const uint64_t* sizes, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        const auto start = reinterpret_cast<uintptr_t>(spans[i].data);
        if (!start || start % 16 || spans[i].bytes != sizes[i] ||
            sizes[i] > std::numeric_limits<uintptr_t>::max() - start) return 1;
        for (size_t j = 0; j < i; ++j) {
            const auto other = reinterpret_cast<uintptr_t>(spans[j].data);
            if (start < other + sizes[j] && other < start + sizes[i]) return 1;
        }
    }
    return 0;
}

int validate(uint32_t arena_pages, const ig_c4_np_buffers* b, const ig_c4_np_span* logical) {
    if (!b || arena_pages < DS_C4_NP_TABLE || arena_pages > 2048) return 1;
    constexpr uint64_t q = DS_C4_NP_QUERIES, k = DS_C4_NP_KEYS;
    constexpr uint64_t h = DS_C4_NP_HEADS, d = DS_C4_NP_HEAD_DIM;
    const std::array spans{b->cache, b->query, b->weights, b->gather_length, b->request_table,
        b->row_table, b->live, b->ks, b->ke, b->key, b->scale, b->physical,
        logical ? *logical : ig_c4_np_span{}};
    constexpr uint64_t output_bytes = q * DS_C4_NP_TOPK * sizeof(int32_t);
    const std::array<uint64_t, 13> sizes{uint64_t{arena_pages} * DS_C4_NP_PAGE_BYTES, q*h*d,
        q*h*4, 4, DS_C4_NP_TABLE*4, q*DS_C4_NP_TABLE*4, q*4, q*4, q*4, k*d, k*4,
        output_bytes, output_bytes};
    const size_t count = logical ? spans.size() : spans.size() - 1;
    return validate_spans(spans.data(), sizes.data(), count);
}
}  // namespace

extern "C" int ds_pro_c4_np_validate(uint32_t arena_pages, const ig_c4_np_buffers* b) {
    return validate(arena_pages, b, nullptr);
}

extern "C" int ds_pro_c4_np_validate_dual(uint32_t arena_pages, const ig_c4_np_buffers* b,
                                        const ig_c4_np_span* logical) {
    return logical ? validate(arena_pages, b, logical) : 1;
}

extern "C" int ds_pro_c4_np_validate_bf16_indices(const ig_c4_np_span* logical,
                                                  const ig_c4_np_span* indices,
                                                  const ig_c4_np_span* lengths) {
    if (!logical || !indices || !lengths) return 1;
    constexpr uint64_t row_bytes = DS_C4_NP_QUERIES * sizeof(int32_t);
    constexpr std::array<uint64_t, 3> sizes{
        row_bytes * DS_C4_NP_TOPK, row_bytes * DS_C4_NP_BF16_WIDTH, row_bytes,
    };
    const std::array spans{*logical, *indices, *lengths};
    return validate_spans(spans.data(), sizes.data(), spans.size());
}
