#ifndef GLM53_CAPACITY_MQA_PAGED_H
#define GLM53_CAPACITY_MQA_PAGED_H
#include "packed_dsa.h"
#ifdef __cplusplus
extern "C" {
#endif

/* Decode-only paged indexer scores, read straight from the fused page64 index-K cache
 * (64 x 128 FP8 keys, then 64 f32 scales; 8448 B per page). Every scan_rows consecutive
 * rows belong to one request and share one pass over its keys, so the page table has one
 * row a request; with scan_rows 1 every row has its own.
 * Row r is valid in columns [0, context_lens[r]); later columns hold stale or unwritten
 * data and must be cut by the caller's lengths. Every context_lens[r] must lie in
 * [1, max_context], the last row of a request has its longest, and the first
 * ceil(longest / 64) entries of the request's page-table row must be valid pages. */
#define GLM53_MQA_PAGED_SCAN_ROWS 8
typedef struct {
    void *stream;
    uint32_t rows;
    uint32_t max_context;
    uint32_t page_stride;
    uint32_t cache_pages;
    uint32_t scan_rows;              /* 1..8, divides rows */
    uint32_t reserved;
    uint64_t logits_budget_bytes;
    Glm53DsaBuffer query_fp8;        /* [rows, 32, 128] e4m3 */
    Glm53DsaBuffer head_weights_f32; /* [rows, 32] */
    Glm53DsaBuffer context_lens_i32; /* [rows] */
    Glm53DsaBuffer page_table_i32;   /* [rows / scan_rows, page_stride] physical page64 ids */
    Glm53DsaBuffer cache;            /* [cache_pages, 8448] */
    Glm53DsaBuffer schedule_i32;     /* [149, 2] */
    Glm53DsaBuffer logits_f32;       /* [rows, logits_stride(max_context)] */
} Glm53MqaPaged;

int glm53_capacity_mqa_paged_preload(int rank);
int glm53_capacity_mqa_paged(const Glm53MqaPaged *args);
const char *glm53_capacity_mqa_paged_last_error(void);
uint64_t glm53_capacity_mqa_paged_shared_bytes(void);
uint64_t glm53_capacity_mqa_paged_schedule_bytes(void);
uint32_t glm53_capacity_mqa_paged_logits_stride(uint32_t max_context);
uint64_t glm53_capacity_mqa_paged_logits_bytes(uint32_t rows, uint32_t max_context);

#ifdef __cplusplus
}
#endif
#endif
