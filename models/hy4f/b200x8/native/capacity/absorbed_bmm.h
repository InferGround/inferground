#ifndef HY4F_CAPACITY_ABSORBED_BMM_H
#define HY4F_CAPACITY_ABSORBED_BMM_H
#include "packed_dsa.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Retain all device buffers and the bound stream through the final consumer.
 * Query output is head-major; value output is token-major. Both are BF16. */
typedef struct {
    void *stream;
    uint32_t rank, rows, value_path, reserved;
    Hy4fDsaBuffer input, weight, output;
} Hy4fCapacityBmm;
enum {
    HY4F_BMM_GEOMETRY = -1201, HY4F_BMM_EXTENT = -1202,
    HY4F_BMM_ALIAS = -1203, HY4F_BMM_NOT_READY = -1204
};
int hy4f_capacity_absorb_bmm(const Hy4fCapacityBmm *args);
int hy4f_capacity_absorb_bmm_heads(const Hy4fCapacityBmm *args, uint32_t num_heads);
/* Hy4f's BF16 kv_b_proj [num_heads * (192 + 256), 512] into the key bank [num_heads, 512, 192]
 * and the value bank [num_heads, 256, 512] on `stream` (a non-default stream of device `rank`). */
int hy4f_mla_prepare_absorb_bf16(int rank, void *stream, void *weight, void *key, void *value);
int hy4f_mla_prepare_absorb_bf16_heads(int rank, void *stream, int64_t num_heads, void *weight,
                                       void *key, void *value);
#ifdef __cplusplus
}
#endif
#endif
