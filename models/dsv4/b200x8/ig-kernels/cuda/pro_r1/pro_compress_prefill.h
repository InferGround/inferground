// SPDX-License-Identifier: Apache-2.0
#ifndef DS_PRO_COMPRESS_PREFILL_H
#define DS_PRO_COMPRESS_PREFILL_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// One prefill step of one compressor over every span of the step, with the
// pinned SGLang c4_v2 / c128_v2 prefill reducers. The ragged input holds the
// joined kv | score projection of all spans' rows ([num_q, 4 * head] for C4,
// [num_q, 2 * head] for C128, F32); the state buffer is the decode graph's
// paged kv | score layout (C4: 4-row pages, C128: 128-row pages); the output
// is compact, one row per CompressPlan. plan_c / plan_w are upstream
// CompressPlan[num_c] / WritePlan[num_w] in their final (stage 1) form.
typedef struct {
    const float* kv_input_f32;
    float* raw_state_f32;
    float* pooled_f32;
    const float* ape_f32;
    const void* plan_c;
    const void* plan_w;
} DsProCompressPrefill;

int ds_pro_compress_prefill(uint32_t ratio, uint32_t head, uint32_t num_q, uint32_t num_c,
                            uint32_t num_w, const DsProCompressPrefill* buffers, void* stream);

#ifdef __cplusplus
}
#endif
#endif
