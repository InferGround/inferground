// SPDX-License-Identifier: Apache-2.0
#ifndef INFERGROUND_PRO_C4_FULL_CACHE_H
#define INFERGROUND_PRO_C4_FULL_CACHE_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
enum {
    DS_C4_FULL_ROWS = 8192,
    DS_C4_FULL_COMPRESSED = 2048,
    DS_C4_FULL_ROTARY_ROWS = 9472,
    DS_C4_FULL_PAGE_TOKENS = 64,
};
typedef struct DsC4FullSpan {
    void* data;
    size_t bytes;
} DsC4FullSpan;

typedef struct DsC4FullBuffers {
    DsC4FullSpan joined_f32;
    DsC4FullSpan dummy_ring_f32;
    DsC4FullSpan pooled_f32;
    DsC4FullSpan ape_f32;
    DsC4FullSpan plan_c_u8;
    DsC4FullSpan norm_f32;
    DsC4FullSpan rotary_f32;
    DsC4FullSpan out_loc_i64;
    DsC4FullSpan pages_u8;
} DsC4FullBuffers;

// Fresh eager C4 PlanC and its logical-completion to physical-token map.
int ds_pro_c4_full_make_plan(uint32_t pages, const int32_t* physical, size_t count,
                            void* plan_c, size_t plan_bytes, int64_t* out_loc, size_t loc_count);
int ds_pro_c4_full_validate(uint32_t pages, uint32_t head, float epsilon, const DsC4FullBuffers* buffers);

// Reduce from the joined prompt and store to the given packed main or index
// arena. Native slot state is translated separately from the same projection.
// The caller owns all operands and must drain the stream even on failure.
int ds_pro_c4_full_enqueue(uint32_t pages, uint32_t head, float epsilon,
                          const DsC4FullBuffers* buffers, int32_t device, void* stream);

#ifdef __cplusplus
}
#endif
#endif
