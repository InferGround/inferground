#ifndef IG_MIMO26F_CAPACITY_MQA_SCORE_H
#define IG_MIMO26F_CAPACITY_MQA_SCORE_H
#include "packed_dsa.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    void *stream;
    uint32_t rows;
    uint32_t key_tokens;
    uint64_t logits_budget_bytes;
    Mimo26fDsaBuffer query_fp8;
    Mimo26fDsaBuffer keys_fp8;
    Mimo26fDsaBuffer key_scales_f32;
    Mimo26fDsaBuffer head_weights_f32;
    Mimo26fDsaBuffer row_starts_i32;
    Mimo26fDsaBuffer row_ends_i32;
    Mimo26fDsaBuffer schedule_i32;
    Mimo26fDsaBuffer logits_f32;
} Mimo26fMqaScore;

enum { IG_MIMO26F_MQA_NOT_PRELOADED = -1004, IG_MIMO26F_MQA_WRONG_DEVICE = -1005 };
int mimo26f_capacity_mqa_preload(int rank);
int mimo26f_capacity_mqa_score(const Mimo26fMqaScore *args);
const char *mimo26f_capacity_mqa_last_error(void);
uint32_t mimo26f_capacity_mqa_num_sms(void);
uint64_t mimo26f_capacity_mqa_shared_bytes(void);
uint64_t mimo26f_capacity_mqa_schedule_bytes(uint32_t rows);
uint32_t mimo26f_capacity_mqa_logits_stride(uint32_t key_tokens);
uint64_t mimo26f_capacity_mqa_logits_bytes(uint32_t rows, uint32_t key_tokens);

#ifdef __cplusplus
}
#endif
#endif
