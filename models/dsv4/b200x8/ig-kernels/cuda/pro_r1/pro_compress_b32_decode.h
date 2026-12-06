// SPDX-License-Identifier: Apache-2.0
#ifndef DS_PRO_COMPRESS_B32_DECODE_H
#define DS_PRO_COMPRESS_B32_DECODE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const float* joined_f32;
    float* raw_state_f32;
    float* pooled_f32;
    const float* ape_f32;
    const void* decode_plan;
    const float* norm_f32;
    const float* rotary_f32;
    const int64_t* out_loc_i64;
    uint8_t* pages_u8;
} DsProCompressB32Decode;

// All spans and the explicit owner stream are prevalidated and retained by
// the graph owner. The plan is upstream DecodePlan[rows], with safe ring addresses
// at every row and distinct output destinations on compression boundaries.
int ds_pro_compress_decode_bucket(uint32_t rows, uint32_t ratio, uint32_t head,
                                  float epsilon, const DsProCompressB32Decode* buffers, void* stream);
int ds_pro_compress_b32_decode(uint32_t ratio, uint32_t head, float epsilon,
                              const DsProCompressB32Decode* buffers, void* stream);

#ifdef __cplusplus
}
#endif
#endif
