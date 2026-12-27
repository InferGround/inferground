#ifndef GLM53F_CAPACITY_ABSORBED_BMM_H
#define GLM53F_CAPACITY_ABSORBED_BMM_H
#include "packed_dsa.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Retain all device buffers and the bound stream through the final consumer.
 * Query output is head-major; value output is token-major. Both are BF16. */
typedef struct {
    void *stream;
    uint32_t rank, rows, value_path, reserved;
    Glm53fDsaBuffer input, weight, output;
} Glm53fCapacityBmm;
enum {
    GLM53F_BMM_GEOMETRY = -1201, GLM53F_BMM_EXTENT = -1202,
    GLM53F_BMM_ALIAS = -1203, GLM53F_BMM_NOT_READY = -1204
};
int glm53f_capacity_absorb_bmm(const Glm53fCapacityBmm *args);
#ifdef __cplusplus
}
#endif
#endif
