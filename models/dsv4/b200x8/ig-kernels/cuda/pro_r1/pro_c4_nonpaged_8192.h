// SPDX-License-Identifier: Apache-2.0
#ifndef DS_PRO_C4_NONPAGED_8192_H
#define DS_PRO_C4_NONPAGED_8192_H

#include <stddef.h>
#include <stdint.h>

enum {
    DS_C4_NP_QUERIES = 8192,
    DS_C4_NP_KEYS = 2048,
    DS_C4_NP_HEADS = 64,
    DS_C4_NP_HEAD_DIM = 128,
    DS_C4_NP_TOPK = 1024,
    DS_C4_NP_SWA_WINDOW = 128,
    DS_C4_NP_BF16_WIDTH = DS_C4_NP_TOPK + DS_C4_NP_SWA_WINDOW,
    DS_C4_NP_PAGE = 64,
    DS_C4_NP_GATHER_MAX_SHARED = 48 * 1024,
    DS_C4_NP_PAGE_BYTES = DS_C4_NP_PAGE * (DS_C4_NP_HEAD_DIM + 4),
    DS_C4_NP_TABLE = DS_C4_NP_KEYS / DS_C4_NP_PAGE,
};

typedef struct {
    void* data;
    uint64_t bytes;
} ig_c4_np_span;

typedef struct {
    ig_c4_np_span cache;
    ig_c4_np_span query;
    ig_c4_np_span weights;
    ig_c4_np_span gather_length;
    ig_c4_np_span request_table;
    ig_c4_np_span row_table;
    ig_c4_np_span live;
    ig_c4_np_span ks;
    ig_c4_np_span ke;
    ig_c4_np_span key;
    ig_c4_np_span scale;
    ig_c4_np_span physical;
} ig_c4_np_buffers;

typedef struct ig_c4_np_plan ig_c4_np_plan;

#ifdef __cplusplus
extern "C" {
#endif

int ds_pro_c4_np_validate(uint32_t arena_pages, const ig_c4_np_buffers*);
int ds_pro_c4_np_validate_dual(uint32_t arena_pages, const ig_c4_np_buffers*,
                              const ig_c4_np_span* logical);
int ds_pro_c4_np_open(ig_c4_np_plan**, int device, const void* cubin, size_t bytes,
                     const char* kernel_name, uint32_t warps);
int ds_pro_c4_np_open_with_shared(ig_c4_np_plan**, int device, const void* cubin, size_t bytes,
                                 const char* kernel_name, uint32_t warps, uint32_t shared_bytes);
int ds_pro_c4_np_run(ig_c4_np_plan*, uint32_t arena_pages, const ig_c4_np_buffers*, void* stream);
// The optional dual-output entry returns logical IDs in the same selection
// order as physical IDs. The span is I32 [8192, 1024], with -1 in both tails.
int ds_pro_c4_np_run_dual(ig_c4_np_plan*, uint32_t arena_pages, const ig_c4_np_buffers*,
                          const ig_c4_np_span* logical, void* stream);
// Fixed one-request fresh-prefix BF16 workspace: 2048 chronological C4
// rows followed by 8192 chronological SWA rows. Writes dense I32 [8192, 1152]
// indices and I32 [8192] scan lengths on stream; operands outlive the launch.
int ds_pro_c4_np_validate_bf16_indices(const ig_c4_np_span* logical,
                                       const ig_c4_np_span* indices,
                                       const ig_c4_np_span* lengths);
int ds_pro_c4_np_combine_bf16_indices(ig_c4_np_plan*, const ig_c4_np_span* logical,
                                      const ig_c4_np_span* indices,
                                      const ig_c4_np_span* lengths, void* stream);
int ds_pro_c4_np_close(ig_c4_np_plan*);
const char* ds_pro_c4_np_last_error(void);

#ifdef __cplusplus
}
#endif
#endif
