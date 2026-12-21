#ifndef IG_MIMO26F_CAPACITY_DSA_SELECT_H
#define IG_MIMO26F_CAPACITY_DSA_SELECT_H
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
    Mimo26fDsaBuffer cache;
    Mimo26fDsaBuffer page_table_i32;
    Mimo26fDsaBuffer cu_key_i32;
    Mimo26fDsaBuffer keys_fp8;
    Mimo26fDsaBuffer scales_f32;
} Mimo26fDsaGather;

typedef struct {
    void *stream;
    uint32_t rows;
    uint32_t key_tokens;
    uint32_t score_stride;
    uint32_t sequences;
    uint32_t page_stride;
    uint32_t cache_tokens;
    Mimo26fDsaBuffer scores_f32;
    Mimo26fDsaBuffer lengths_i32;
    Mimo26fDsaBuffer row_starts_i32;
    Mimo26fDsaBuffer zero_offsets_i32;
    Mimo26fDsaBuffer row_to_sequence_i32;
    Mimo26fDsaBuffer page_table_i32;
    Mimo26fDsaBuffer raw_indices_i32;
    Mimo26fDsaBuffer physical_indices_i32;
    Mimo26fDsaBuffer status_i32;
} Mimo26fDsaSelect;

enum { IG_MIMO26F_DSA_SELECT_NOT_PRELOADED=-1006 };
int mimo26f_capacity_gather_preload(int rank);
int mimo26f_capacity_select_preload(int rank);
int mimo26f_capacity_dsa_gather(const Mimo26fDsaGather *args);
int mimo26f_capacity_dsa_select(const Mimo26fDsaSelect *args);
const char *mimo26f_capacity_gather_last_error(void);
const char *mimo26f_capacity_select_last_error(void);
#ifdef __cplusplus
}
#endif
#endif
