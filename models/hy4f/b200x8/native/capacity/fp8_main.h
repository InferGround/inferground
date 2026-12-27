// SPDX-License-Identifier: Apache-2.0
#ifndef HY4F_CAPACITY_FP8_MAIN_H
#define HY4F_CAPACITY_FP8_MAIN_H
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
    Hy4fDsaBuffer query, kv_projection, latent, absorbed;
    Hy4fDsaBuffer positions, rope, query_output, kv_output;
} Hy4fFp8Main;
enum { HY4F_FP8_GEOMETRY=-1201, HY4F_FP8_EXTENT=-1202,
       HY4F_FP8_ALIAS=-1203, HY4F_FP8_NOT_READY=-1204 };
int hy4f_capacity_fp8_main_interleave(void);
int hy4f_capacity_fp8_main_preload(int rank);
int hy4f_capacity_fp8_main(const Hy4fFp8Main *args);
int hy4f_capacity_fp8_main_heads(const Hy4fFp8Main *args, uint32_t heads);
#ifdef __cplusplus
}
#endif
#endif
