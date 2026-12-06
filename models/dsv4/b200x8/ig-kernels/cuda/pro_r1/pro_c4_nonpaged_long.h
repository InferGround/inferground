// SPDX-License-Identifier: Apache-2.0
#ifndef DS_PRO_C4_NONPAGED_LONG_H
#define DS_PRO_C4_NONPAGED_LONG_H

#include <stddef.h>
#include <stdint.h>

// The long-geometry nonpaged C4 indexer: SGLang's nonpaged prefill indexer (one request's
// index K gathered once into a contiguous buffer, DeepGEMM fp8_mqa_logits over row blocks
// with per-row causal key ranges, topk_v2 per block) with runtime row and key counts.
enum {
    DS_C4_NPL_MAX_ROWS = 8192,
    DS_C4_NPL_HEADS = 64,
    DS_C4_NPL_HEAD_DIM = 128,
    DS_C4_NPL_TOPK = 1024,
    DS_C4_NPL_PAGE = 64,
    DS_C4_NPL_TABLE = 4096,
    DS_C4_NPL_MAX_ARENA_PAGES = 65536,
    DS_C4_NPL_GATHER_MAX_SHARED = 48 * 1024,
    DS_C4_NPL_PAGE_BYTES = DS_C4_NPL_PAGE * (DS_C4_NPL_HEAD_DIM + 4),
    // DeepGEMM pads the logits row stride to 1024 bytes (256 F32 columns).
    DS_C4_NPL_LOGITS_ALIGN = 256,
};
// The request table covers DS_C4_NPL_TABLE pages of DS_C4_NPL_PAGE entries.
#define DS_C4_NPL_MAX_KEYS (DS_C4_NPL_TABLE * DS_C4_NPL_PAGE)

typedef struct {
    void* data;
    uint64_t bytes;
} ig_c4_npl_span;

typedef struct {
    // Query rows of this call (one request's token rows of the varlen block), 1..8192 (a long
    // prefill block's request span; 2048 without the long blocks).
    uint32_t rows;
    // C4 entries gathered for the request: its live count at its last real row, 0..262144.
    // Every row's live count is at most this. Up to DS_C4_NPL_TOPK nothing is gathered or
    // scored: every row then takes TopK's trivial path.
    uint32_t keys;
    // Pages of the cache arena, 1..65536.
    uint32_t arena_pages;
    // Rows per DeepGEMM logits block and TopK launch, 1..rows: all rows, or as many as fit
    // logits_budget_bytes (at least one).
    uint32_t rows_per_block;
    // F32 logits bytes one block may take (rows x align256(round64(keys)) x 4).
    uint64_t logits_budget_bytes;
} ig_c4_npl_shape;

typedef struct {
    ig_c4_npl_span cache;          // U8 [arena_pages, 8448]: FP8 plane then F32 scales per page
    ig_c4_npl_span request_table;  // I32 [4096]: the request's pages, ceil(keys / 64) valid
    ig_c4_npl_span gather_length;  // I32 [4] workspace: the gather's length word (written here)
    ig_c4_npl_span query;          // E4M3 [rows, 64, 128]
    ig_c4_npl_span weights;        // F32 [rows, 64]
    // I32 [rows]: each row's causal live C4 count (0 for padding rows). It is TopK's length
    // and DeepGEMM's per-row key end.
    ig_c4_npl_span live;
    ig_c4_npl_span ks;             // I32 [rows] workspace: DeepGEMM's key starts (zeroed here)
    ig_c4_npl_span key;            // E4M3 [262144, 128] workspace: the gathered keys
    ig_c4_npl_span scale;          // F32 [262144] workspace: the gathered key scales
    ig_c4_npl_span topk_plan;      // I32 [2049, 2] workspace: SGLang's TopK plan
    // I32 [rows, 1024] output: raw request-local C4 ids, -1 tails (TopK's INDICES mode).
    ig_c4_npl_span ids;
} ig_c4_npl_buffers;

typedef struct ig_c4_npl_plan ig_c4_npl_plan;

#ifdef __cplusplus
extern "C" {
#endif

// CPU-only: exact extents, alignment, disjointness and the shape's bounds.
int ds_pro_c4_npl_validate(const ig_c4_npl_shape*, const ig_c4_npl_buffers*);
// Bind the pinned Triton gather cubin and resolve the TopK kernels on the current B200
// context; refuses a device whose cluster capacity differs from the compiled widths.
int ds_pro_c4_npl_open(ig_c4_npl_plan**, int device, const void* cubin, size_t bytes,
                       const char* kernel_name, uint32_t warps, uint32_t shared_bytes);
// Enqueue gather, scores and TopK on `stream` (eager only). Nothing drains: the logits are a
// Torch temporary of the stream's caching allocator, reused only by later work on it. The
// caller keeps every buffer alive until the stream passes this call.
int ds_pro_c4_npl_run(ig_c4_npl_plan*, const ig_c4_npl_shape*, const ig_c4_npl_buffers*, void* stream);
int ds_pro_c4_npl_close(ig_c4_npl_plan*);
// CPU-only: the TopK row stride a call with `keys` gathered keys passes (at least its keys
// padded to the compressed page; the full-capacity logits stride when it scores).
int ds_pro_c4_npl_score_stride(uint32_t keys, int64_t* stride);
// The compiled bounds: max rows, max keys, table pages, max arena pages.
int ds_pro_c4_npl_limits(uint32_t* rows, uint32_t* keys, uint32_t* table, uint32_t* arena_pages);
const char* ds_pro_c4_npl_last_error(void);

#ifdef __cplusplus
}
#endif
#endif
