// SPDX-License-Identifier: Apache-2.0
#ifndef DS_PRO_C4_INDEX_CACHE_H
#define DS_PRO_C4_INDEX_CACHE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    DS_PRO_C4_INDEX_PAGE_TOKENS = 64,
    DS_PRO_C4_INDEX_HEAD_DIM = 128,
    DS_PRO_C4_INDEX_PAGE_BYTES = 8448,
    DS_PRO_C4_INDEX_BAD_SLOT = 1,
    DS_PRO_C4_INDEX_NONFINITE = 2,
    DS_PRO_C4_INDEX_DUPLICATE = 4,
};

// Input BF16 [rows,128], slots/status I32 [rows], cache [pages,8448] U8.
// A slot of -1 performs no write and clears its status. Rows targeting the
// same valid slot are all rejected. Invalid rows never mutate cache bytes.
// Rows 1..32, pages 1..2048 (1..65536 in the long instance, DS_PRO_C4_LONG=1).
// Pack longer prefill writes into chunks.
// The caller owns resident spans on this stream's device through drain, checks
// status before scoring or commit, and discards failed worker state.
int ds_pro_c4_index_store_on_stream(void* cache, const void* bf16, const int32_t* slots,
                                    int32_t* status, uint32_t rows, uint32_t pages,
                                    void* stream);

// Long instance only: its admitted maximum pages (65536).
int ds_pro_c4_index_store_limits(uint32_t* pages);

#ifdef __cplusplus
}
#endif
#endif
