// SPDX-License-Identifier: Apache-2.0
#ifndef INFERGROUND_PRO_C128_FULL_PREFILL_H
#define INFERGROUND_PRO_C128_FULL_PREFILL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    DS_PRO_C128_FULL_ROWS = 8192,
    DS_PRO_C128_FULL_COMPLETIONS = 64,
    DS_PRO_C128_FULL_HEAD_DIM = 512,
    DS_PRO_C128_FULL_ROTARY_ROWS = 9472,
    DS_PRO_C128_FULL_PAGE_BYTES = 1728,
    DS_PRO_C128_FULL_PAGE_TOKENS = 2,
};

typedef struct DsProC128FullSpan {
    void* data;
    size_t bytes;
} DsProC128FullSpan;

typedef struct DsProC128FullBuffers {
    DsProC128FullSpan joined_f32;
    DsProC128FullSpan ring_f32;
    DsProC128FullSpan pooled_f32;
    DsProC128FullSpan ape_f32;
    DsProC128FullSpan plan_c_u8;
    DsProC128FullSpan norm_f32;
    DsProC128FullSpan rotary_f32;
    DsProC128FullSpan out_loc_i64;
    DsProC128FullSpan pages_u8;
} DsProC128FullBuffers;

// PlanC[64,16] and out_loc[8192] for a fresh non-speculative extend at 0.
// Physical tokens are the 64 completed writes in logical window order.
// Returns CUDA status (0 success, 1 invalid argument), with no CUDA calls.
int ds_pro_c128_full_make_plan(uint32_t pages, const int32_t* physical_tokens, size_t count,
                              void* plan_c, size_t plan_bytes, int64_t* out_loc, size_t loc_count);

int ds_pro_c128_full_validate(uint32_t pages, float epsilon, const DsProC128FullBuffers* buffers);

// Joined BF16xBF16-to-F32 projection is supplied by the caller. No synchronizing
// or allocation here. Keep every span live until the stream drains, including on
// a reported launch failure, and upload an unchanged host plan before submitting.
int ds_pro_c128_full_enqueue(uint32_t pages, float epsilon, const DsProC128FullBuffers* buffers,
                             int32_t device, void* stream);

#ifdef __cplusplus
}
#endif
#endif
