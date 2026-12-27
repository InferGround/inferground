#ifndef HY4F_CAPACITY_MQA_SCORE_H
#define HY4F_CAPACITY_MQA_SCORE_H
#include "packed_dsa.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    void *stream;
    uint32_t rows;
    uint32_t key_tokens;
    uint64_t logits_budget_bytes;
    Hy4fDsaBuffer query_fp8;
    Hy4fDsaBuffer keys_fp8;
    Hy4fDsaBuffer key_scales_f32;
    Hy4fDsaBuffer head_weights_f32;
    Hy4fDsaBuffer row_starts_i32;
    Hy4fDsaBuffer row_ends_i32;
    Hy4fDsaBuffer schedule_i32;
    Hy4fDsaBuffer logits_f32;
} Hy4fMqaScore;

enum { HY4F_MQA_NOT_PRELOADED = -1004, HY4F_MQA_WRONG_DEVICE = -1005 };
int hy4f_capacity_mqa_preload(int rank);
int hy4f_capacity_mqa_score(const Hy4fMqaScore *args);
const char *hy4f_capacity_mqa_last_error(void);
uint32_t hy4f_capacity_mqa_num_sms(void);
uint64_t hy4f_capacity_mqa_shared_bytes(void);
uint64_t hy4f_capacity_mqa_schedule_bytes(uint32_t rows);
uint32_t hy4f_capacity_mqa_logits_stride(uint32_t key_tokens);
uint64_t hy4f_capacity_mqa_logits_bytes(uint32_t rows, uint32_t key_tokens);

#ifdef __cplusplus
}
#endif
#endif
