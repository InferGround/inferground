#ifndef IG_MIMO26F_CAPACITY_ABSORBED_BMM_H
#define IG_MIMO26F_CAPACITY_ABSORBED_BMM_H
#include "packed_dsa.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Retain all device buffers and the bound stream through the final consumer.
 * Query output is head-major; value output is token-major. Both are BF16. */
typedef struct {
    void *stream;
    uint32_t rank, rows, value_path, reserved;
    Mimo26fDsaBuffer input, weight, output;
} Mimo26fCapacityBmm;
enum {
    IG_MIMO26F_BMM_GEOMETRY = -1201, IG_MIMO26F_BMM_EXTENT = -1202,
    IG_MIMO26F_BMM_ALIAS = -1203, IG_MIMO26F_BMM_NOT_READY = -1204
};
int mimo26f_capacity_absorb_bmm(const Mimo26fCapacityBmm *args);
#ifdef __cplusplus
}
#endif
#endif
