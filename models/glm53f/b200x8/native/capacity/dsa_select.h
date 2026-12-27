#ifndef GLM53F_CAPACITY_DSA_SELECT_H
#define GLM53F_CAPACITY_DSA_SELECT_H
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
    Glm53fDsaBuffer cache;
    Glm53fDsaBuffer page_table_i32;
    Glm53fDsaBuffer cu_key_i32;
    Glm53fDsaBuffer keys_fp8;
    Glm53fDsaBuffer scales_f32;
} Glm53fDsaGather;

typedef struct {
    void *stream;
    uint32_t rows;
    uint32_t key_tokens;
    uint32_t score_stride;
    uint32_t sequences;
    uint32_t page_stride;
    uint32_t cache_tokens;
    Glm53fDsaBuffer scores_f32;
    Glm53fDsaBuffer lengths_i32;
    Glm53fDsaBuffer row_starts_i32;
    Glm53fDsaBuffer zero_offsets_i32;
    Glm53fDsaBuffer row_to_sequence_i32;
    Glm53fDsaBuffer page_table_i32;
    Glm53fDsaBuffer raw_indices_i32;
    Glm53fDsaBuffer physical_indices_i32;
    Glm53fDsaBuffer status_i32;
} Glm53fDsaSelect;

enum { GLM53F_DSA_SELECT_NOT_PRELOADED=-1006 };
int glm53f_capacity_gather_preload(int rank);
int glm53f_capacity_select_preload(int rank);
int glm53f_capacity_dsa_gather(const Glm53fDsaGather *args);
int glm53f_capacity_dsa_select(const Glm53fDsaSelect *args);
const char *glm53f_capacity_gather_last_error(void);
const char *glm53f_capacity_select_last_error(void);
#ifdef __cplusplus
}
#endif
#endif
