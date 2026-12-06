// SPDX-License-Identifier: Apache-2.0
#ifndef DS_PRO_C4_PAGED_METADATA_H
#define DS_PRO_C4_PAGED_METADATA_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct DsProC4PagedPlan;

struct DsProC4PagedSpan {
    void* data;
    uint64_t bytes;
};

// Rows are in 1..32. The original ABI fixes rows to 32.
// Short instance (default build) / long instance (DS_PRO_C4_LONG=1):
struct DsProC4PagedBuffers {
    struct DsProC4PagedSpan live_i32;       // [rows] values in 0..2368 / 0..262144
    struct DsProC4PagedSpan table_i32;      // [rows,37] / [rows,4096] live prefix has valid physical pages
    struct DsProC4PagedSpan logits_f32;     // [rows,2560] / [rows,262144] only live values consumed
    struct DsProC4PagedSpan schedule_i32;   // [149,2] DeepGEMM SM100 schedule
    struct DsProC4PagedSpan topk_plan_i32;  // [rows+1,2] SGLang plan, no cluster work at 2368
    struct DsProC4PagedSpan physical_i32;   // [rows,1024] paged or raw TopK output
};

// CPU-only validation for exact aligned and disjoint extents.
int ds_pro_c4_paged_validate_rows(uint32_t rows, const struct DsProC4PagedBuffers* buffers);
int ds_pro_c4_paged_validate(const struct DsProC4PagedBuffers* buffers);

// Bind on the current B200 context and keep all owners through stream drain
// and graph destruction. Buffer data can change between same-stream replays.
int ds_pro_c4_paged_bind_rows(struct DsProC4PagedPlan** output, uint32_t rows,
                             const struct DsProC4PagedBuffers* buffers);
int ds_pro_c4_paged_bind(struct DsProC4PagedPlan** output,
                       const struct DsProC4PagedBuffers* buffers);

// Explicit CUDA stream or per-thread sentinel 2, same thread and context.
// Sequence:
// write live/table -> schedule -> score into logits -> topk -> FlashMLA.
// These calls enqueue only, without allocations, host transfers or sync.
// The level-0 TopK does not consume its plan. Initialize once if its bytes
// will be inspected. Only the first two plan words have upstream meaning.
int ds_pro_c4_paged_init_topk(struct DsProC4PagedPlan* plan, void* stream);
int ds_pro_c4_paged_schedule(struct DsProC4PagedPlan* plan, void* stream);
// page*64+in_page or logical compressed rows, respectively. Both pad with -1.
int ds_pro_c4_paged_topk(struct DsProC4PagedPlan* plan, void* stream);
int ds_pro_c4_paged_topk_raw(struct DsProC4PagedPlan* plan, void* stream);
int ds_pro_c4_paged_unbind(struct DsProC4PagedPlan* plan);

// Long instance only: its compiled table width (4096) and logits row stride (262144). Its
// TopK is SGLang topk_v2's cluster dispatch for that width (rows <= 7: 16-block clusters,
// rows <= 32: 8-block clusters); schedule also runs SGLang's TopK plan, which writes plan
// words only for more than 33 rows. Bind refuses a device whose cluster capacity differs
// from the widths compiled in (33 eight-block, 7 sixteen-block clusters).
int ds_pro_c4_paged_geometry(uint32_t* table_pages, uint32_t* logits_stride);

#ifdef __cplusplus
}
#endif
#endif
