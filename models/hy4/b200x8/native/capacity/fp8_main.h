// SPDX-License-Identifier: Apache-2.0
#ifndef HY4_CAPACITY_FP8_MAIN_H
#define HY4_CAPACITY_FP8_MAIN_H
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
    Hy4DsaBuffer query, kv_projection, latent, absorbed;
    Hy4DsaBuffer positions, rope, query_output, kv_output;
} Hy4Fp8Main;
enum { HY4_FP8_GEOMETRY=-1201, HY4_FP8_EXTENT=-1202,
       HY4_FP8_ALIAS=-1203, HY4_FP8_NOT_READY=-1204 };
int hy4_capacity_fp8_main_interleave(void);
int hy4_capacity_fp8_main_preload(int rank);
int hy4_capacity_fp8_main(const Hy4Fp8Main *args);
#ifdef __cplusplus
}
#endif
#endif
