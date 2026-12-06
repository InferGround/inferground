#ifndef HY4_CAPACITY_ABSORBED_BMM_H
#define HY4_CAPACITY_ABSORBED_BMM_H
#include "packed_dsa.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Retain all device buffers and the bound stream through the final consumer.
 * Query output is head-major; value output is token-major. Both are BF16. */
typedef struct {
    void *stream;
    uint32_t rank, rows, value_path, reserved;
    Hy4DsaBuffer input, weight, output;
} Hy4CapacityBmm;
enum {
    HY4_BMM_GEOMETRY = -1201, HY4_BMM_EXTENT = -1202,
    HY4_BMM_ALIAS = -1203, HY4_BMM_NOT_READY = -1204
};
int hy4_capacity_absorb_bmm(const Hy4CapacityBmm *args);
/* Hy4's BF16 kv_b_proj [64 * (192 + 256), 512] into the key bank [64, 512, 192] and the value
 * bank [64, 256, 512] on `stream` (a non-default stream of device `rank`): layout copies only.
 * 0, or 1 with the reason in r5_mla_absorb_last_error(). */
int hy4_mla_prepare_absorb_bf16(int rank, void *stream, void *weight, void *key, void *value);
#ifdef __cplusplus
}
#endif
#endif
