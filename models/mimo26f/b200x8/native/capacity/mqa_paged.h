#ifndef IG_MIMO26F_CAPACITY_MQA_PAGED_H
#define IG_MIMO26F_CAPACITY_MQA_PAGED_H
#include "packed_dsa.h"
#ifdef __cplusplus
extern "C" {
#endif

/* Decode-only paged indexer scores: one query row per sequence, read straight from the
 * fused page64 index-K cache (64 x 128 FP8 keys, then 64 f32 scales; 8448 B per page).
 * Row r is valid in columns [0, context_lens[r]); later columns hold stale or unwritten
 * data and must be cut by the caller's lengths. Every context_lens[r] must lie in
 * [1, max_context] and its first ceil(len / 64) page-table entries must be valid pages. */
typedef struct {
    void *stream;
    uint32_t rows;
    uint32_t max_context;
    uint32_t page_stride;
    uint32_t cache_pages;
    uint64_t logits_budget_bytes;
    Mimo26fDsaBuffer query_fp8;        /* [rows, 32, 128] e4m3 */
    Mimo26fDsaBuffer head_weights_f32; /* [rows, 32] */
    Mimo26fDsaBuffer context_lens_i32; /* [rows] */
    Mimo26fDsaBuffer page_table_i32;   /* [rows, page_stride] physical page64 ids */
    Mimo26fDsaBuffer cache;            /* [cache_pages, 8448] */
    Mimo26fDsaBuffer schedule_i32;     /* [149, 2] */
    Mimo26fDsaBuffer logits_f32;       /* [rows, logits_stride(max_context)] */
} Mimo26fMqaPaged;

int mimo26f_capacity_mqa_paged_preload(int rank);
int mimo26f_capacity_mqa_paged(const Mimo26fMqaPaged *args);
const char *mimo26f_capacity_mqa_paged_last_error(void);
uint64_t mimo26f_capacity_mqa_paged_shared_bytes(void);
uint64_t mimo26f_capacity_mqa_paged_schedule_bytes(void);
uint32_t mimo26f_capacity_mqa_paged_logits_stride(uint32_t max_context);
uint64_t mimo26f_capacity_mqa_paged_logits_bytes(uint32_t rows, uint32_t max_context);

#ifdef __cplusplus
}
#endif
#endif
