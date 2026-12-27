// SPDX-License-Identifier: Apache-2.0
#ifndef GLM53F_CAPACITY_FP8_MAIN_H
#define GLM53F_CAPACITY_FP8_MAIN_H
#include "packed_dsa.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Unrotated BF16 inputs and original F32 RoPE; Q is raw FP8 e4m3; K staging has contiguous NoPE then PE planes.
 * Positions must be validated by the live owner before this borrowed call.
 * The owner retains every buffer and module through final stream completion. */
typedef struct {
    void *stream;
    uint32_t rows, model_context;
    Glm53fDsaBuffer query, kv_projection, latent, absorbed;
    Glm53fDsaBuffer positions, rope, query_output, kv_output;
} Glm53fFp8Main;
enum { GLM53F_FP8_GEOMETRY=-1201, GLM53F_FP8_EXTENT=-1202,
       GLM53F_FP8_ALIAS=-1203, GLM53F_FP8_NOT_READY=-1204 };
int glm53f_capacity_fp8_main_interleave(void);
int glm53f_capacity_fp8_main_preload(int rank);
int glm53f_capacity_fp8_main(const Glm53fFp8Main *args);
#ifdef __cplusplus
}
#endif
#endif
