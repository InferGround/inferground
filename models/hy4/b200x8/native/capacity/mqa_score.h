#ifndef HY4_CAPACITY_MQA_SCORE_H
#define HY4_CAPACITY_MQA_SCORE_H
#include "packed_dsa.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    void *stream;
    uint32_t rows;
    uint32_t key_tokens;
    uint64_t logits_budget_bytes;
    Hy4DsaBuffer query_fp8;
    Hy4DsaBuffer keys_fp8;
    Hy4DsaBuffer key_scales_f32;
    Hy4DsaBuffer head_weights_f32;
    Hy4DsaBuffer row_starts_i32;
    Hy4DsaBuffer row_ends_i32;
    Hy4DsaBuffer schedule_i32;
    Hy4DsaBuffer logits_f32;
} Hy4MqaScore;

enum { HY4_MQA_NOT_PRELOADED = -1004, HY4_MQA_WRONG_DEVICE = -1005 };
int hy4_capacity_mqa_preload(int rank);
int hy4_capacity_mqa_score(const Hy4MqaScore *args);
const char *hy4_capacity_mqa_last_error(void);
uint32_t hy4_capacity_mqa_num_sms(void);
uint64_t hy4_capacity_mqa_shared_bytes(void);
uint64_t hy4_capacity_mqa_schedule_bytes(uint32_t rows);
uint32_t hy4_capacity_mqa_logits_stride(uint32_t key_tokens);
uint64_t hy4_capacity_mqa_logits_bytes(uint32_t rows, uint32_t key_tokens);

#ifdef __cplusplus
}
#endif
#endif
