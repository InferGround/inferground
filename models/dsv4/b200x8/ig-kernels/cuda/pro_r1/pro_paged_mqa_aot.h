// SPDX-License-Identifier: Apache-2.0
#ifndef DS_PRO_PAGED_MQA_AOT_H
#define DS_PRO_PAGED_MQA_AOT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct DsProPagedMqa;
struct DsProPagedMqaPlan;

struct DsProPagedMqaShape {
    uint32_t batch;
    uint32_t arena_pages;
    uint32_t table_pages;
    uint32_t logits_stride;
};

struct DsProPagedMqaSpan {
    void* data;
    uint64_t bytes;
};

struct DsProPagedMqaBuffers {
    struct DsProPagedMqaSpan q_fp8;       // [B,1,64,128] E4M3
    struct DsProPagedMqaSpan kv_u8;       // [P,64,1,132] view with planar scales
    struct DsProPagedMqaSpan weights_f32; // [B,64], Q scale already folded
    struct DsProPagedMqaSpan live_i32;    // [B,1], valid compressed lengths
    struct DsProPagedMqaSpan table_i32;   // [B,table_pages], physical page IDs
    struct DsProPagedMqaSpan schedule_i32; // [149,2], exact SGLang scheduler
    struct DsProPagedMqaSpan logits_f32;  // [B,logits_stride], only live values valid
};

// CPU-only admission. Returns 0 for exact, non-overlapping extents.
int ds_pro_paged_mqa_validate(const struct DsProPagedMqaShape* shape,
                             const struct DsProPagedMqaBuffers* buffers);

// The caller verifies the cubin file identity before passing its bytes.
// Open, bind and destroy require the owning CUDA context current on this thread.
int ds_pro_paged_mqa_open(struct DsProPagedMqa** output, const void* cubin, size_t bytes);
int ds_pro_paged_mqa_bind(struct DsProPagedMqaPlan** output, struct DsProPagedMqa* module,
                         const struct DsProPagedMqaShape* shape,
                         const struct DsProPagedMqaBuffers* buffers);

// Enqueue only on an explicit CUDA stream. Inputs are device resident and fixed
// for the plan lifetime. Lengths/pages must be admitted before schedule build.
// Publish only valid nonnegative lengths within table_pages*64 and valid
// physical page IDs in the live prefix, then order the schedule producer on
// this stream. Keep all owners live through graph destruction and drain.
int ds_pro_paged_mqa_enqueue(struct DsProPagedMqaPlan* plan, void* stream);
int ds_pro_paged_mqa_unbind(struct DsProPagedMqaPlan* plan);

// Long instance only (DS_PRO_C4_LONG=1): its admitted maxima, 65536 arena pages and 4096
// table pages (the short instance admits 2048 and 64).
int ds_pro_paged_mqa_limits(uint32_t* arena_pages, uint32_t* table_pages);
int ds_pro_paged_mqa_close(struct DsProPagedMqa* module);

#ifdef __cplusplus
}
#endif
#endif
