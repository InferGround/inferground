#ifndef HY4F_CAPACITY_DSA_SELECT_H
#define HY4F_CAPACITY_DSA_SELECT_H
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
    Hy4fDsaBuffer cache;
    Hy4fDsaBuffer page_table_i32;
    Hy4fDsaBuffer cu_key_i32;
    Hy4fDsaBuffer keys_fp8;
    Hy4fDsaBuffer scales_f32;
} Hy4fDsaGather;

typedef struct {
    void *stream;
    uint32_t rows;
    uint32_t key_tokens;
    uint32_t score_stride;
    uint32_t sequences;
    uint32_t page_stride;
    uint32_t cache_tokens;
    Hy4fDsaBuffer scores_f32;
    Hy4fDsaBuffer lengths_i32;
    Hy4fDsaBuffer row_starts_i32;
    Hy4fDsaBuffer zero_offsets_i32;
    Hy4fDsaBuffer row_to_sequence_i32;
    Hy4fDsaBuffer page_table_i32;
    Hy4fDsaBuffer raw_indices_i32;
    Hy4fDsaBuffer physical_indices_i32;
    Hy4fDsaBuffer status_i32;
} Hy4fDsaSelect;

enum { HY4F_DSA_SELECT_NOT_PRELOADED=-1006 };
int hy4f_capacity_gather_preload(int rank);
int hy4f_capacity_select_preload(int rank);
int hy4f_capacity_dsa_gather(const Hy4fDsaGather *args);
int hy4f_capacity_dsa_select(const Hy4fDsaSelect *args);
const char *hy4f_capacity_gather_last_error(void);
const char *hy4f_capacity_select_last_error(void);
#ifdef __cplusplus
}
#endif
#endif
