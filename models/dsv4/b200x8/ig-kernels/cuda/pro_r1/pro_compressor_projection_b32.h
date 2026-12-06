// SPDX-License-Identifier: Apache-2.0
#ifndef INFERGROUND_PRO_COMPRESSOR_PROJECTION_B32_H
#define INFERGROUND_PRO_COMPRESSOR_PROJECTION_B32_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct DsProB32ProjectionSpan {
    void* data;
    size_t bytes;
} DsProB32ProjectionSpan;

typedef struct DsProB32ProjectionBuffers {
    DsProB32ProjectionSpan input_bf16;
    DsProB32ProjectionSpan weight_bf16;
    DsProB32ProjectionSpan output;
} DsProB32ProjectionBuffers;

// columns = 512/1024/2048 for F32 output, 64 for BF16 index weights.
int ds_pro_b32_projection_validate(uint32_t columns, const DsProB32ProjectionBuffers* buffers);

int ds_pro_projection_validate_rows(uint32_t rows, uint32_t columns,
                                    const DsProB32ProjectionBuffers* buffers);
int ds_pro_joined_decode_mm(uint32_t rows, uint32_t columns,
                           const DsProB32ProjectionBuffers* buffers, int32_t device, void* stream);
int ds_pro_index_weights_decode(uint32_t rows, uint32_t columns,
                                const DsProB32ProjectionBuffers* buffers, int32_t device, void* stream);

// Enqueue on a real rank-owned CUDA stream, with Torch-managed graph capture
// when active. Warm all launch shapes on that stream before capture.
int ds_pro_joined_b32_mm(uint32_t columns, const DsProB32ProjectionBuffers* buffers,
                        int32_t device, void* stream);
int ds_pro_index_weights_b32(uint32_t columns, const DsProB32ProjectionBuffers* buffers,
                            int32_t device, void* stream);

#ifdef __cplusplus
}
#endif
#endif
