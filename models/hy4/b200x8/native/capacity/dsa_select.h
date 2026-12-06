#ifndef HY4_CAPACITY_DSA_SELECT_H
#define HY4_CAPACITY_DSA_SELECT_H
#include "packed_dsa.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    void *stream;
    uint32_t sequences;
    uint32_t total_keys;
    uint32_t max_sequence_tokens;
    uint32_t page_stride;
    uint32_t cache_tokens;
    uint32_t reserved;
    Hy4DsaBuffer cache;
    Hy4DsaBuffer page_table_i32;
    Hy4DsaBuffer cu_key_i32;
    Hy4DsaBuffer keys_fp8;
    Hy4DsaBuffer scales_f32;
} Hy4DsaGather;

typedef struct {
    void *stream;
    uint32_t rows;
    uint32_t key_tokens;
    uint32_t score_stride;
    uint32_t sequences;
    uint32_t page_stride;
    uint32_t cache_tokens;
    Hy4DsaBuffer scores_f32;
    Hy4DsaBuffer lengths_i32;
    Hy4DsaBuffer row_starts_i32;
    Hy4DsaBuffer zero_offsets_i32;
    Hy4DsaBuffer row_to_sequence_i32;
    Hy4DsaBuffer page_table_i32;
    Hy4DsaBuffer raw_indices_i32;
    Hy4DsaBuffer physical_indices_i32;
    Hy4DsaBuffer status_i32;
} Hy4DsaSelect;

enum { HY4_DSA_SELECT_NOT_PRELOADED=-1006 };
int hy4_capacity_gather_preload(int rank);
int hy4_capacity_select_preload(int rank);
int hy4_capacity_dsa_gather(const Hy4DsaGather *args);
int hy4_capacity_dsa_select(const Hy4DsaSelect *args);
const char *hy4_capacity_gather_last_error(void);
const char *hy4_capacity_select_last_error(void);
#ifdef __cplusplus
}
#endif
#endif
