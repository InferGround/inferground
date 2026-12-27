#ifndef GLM53F_CAPACITY_MQA_SCORE_H
#define GLM53F_CAPACITY_MQA_SCORE_H
#include "packed_dsa.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    void *stream;
    uint32_t rows;
    uint32_t key_tokens;
    uint64_t logits_budget_bytes;
    Glm53fDsaBuffer query_fp8;
    Glm53fDsaBuffer keys_fp8;
    Glm53fDsaBuffer key_scales_f32;
    Glm53fDsaBuffer head_weights_f32;
    Glm53fDsaBuffer row_starts_i32;
    Glm53fDsaBuffer row_ends_i32;
    Glm53fDsaBuffer schedule_i32;
    Glm53fDsaBuffer logits_f32;
} Glm53fMqaScore;

enum { GLM53F_MQA_NOT_PRELOADED = -1004, GLM53F_MQA_WRONG_DEVICE = -1005 };
int glm53f_capacity_mqa_preload(int rank);
int glm53f_capacity_mqa_score(const Glm53fMqaScore *args);
const char *glm53f_capacity_mqa_last_error(void);
uint32_t glm53f_capacity_mqa_num_sms(void);
uint64_t glm53f_capacity_mqa_shared_bytes(void);
uint64_t glm53f_capacity_mqa_schedule_bytes(uint32_t rows);
uint32_t glm53f_capacity_mqa_logits_stride(uint32_t key_tokens);
uint64_t glm53f_capacity_mqa_logits_bytes(uint32_t rows, uint32_t key_tokens);

#ifdef __cplusplus
}
#endif
#endif
