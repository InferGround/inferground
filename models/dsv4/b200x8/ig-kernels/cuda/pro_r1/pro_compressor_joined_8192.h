// SPDX-License-Identifier: Apache-2.0
#ifndef INFERGROUND_PRO_COMPRESSOR_JOINED_8192_H
#define INFERGROUND_PRO_COMPRESSOR_JOINED_8192_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct DsProJoined8192Span {
    void* data;
    size_t bytes;
} DsProJoined8192Span;

typedef struct DsProJoined8192Buffers {
    DsProJoined8192Span input_bf16;
    DsProJoined8192Span weight_bf16;
    DsProJoined8192Span output_f32;
} DsProJoined8192Buffers;

int ds_pro_joined_8192_validate(uint32_t columns, const DsProJoined8192Buffers* buffers);
int ds_pro_index_weights_8192_validate(const DsProJoined8192Buffers* buffers);
int ds_pro_index_weights_8192(uint32_t columns, const DsProJoined8192Buffers* buffers,
                             int32_t device, void* stream);
// Status 3 means the owning worker must exit without dropping CUDA buffers.
int ds_pro_joined_8192_mm(uint32_t columns, const DsProJoined8192Buffers* buffers,
                         int32_t device, void* stream);
// Varlen prefill: the same SGLang linear_bf16_fp32 dispatch
// (aten::mm.dtype, BF16 operands, F32 output, the weight's [columns, 7168] strides)
// at the packed block's own row count, written straight into the caller's output.
// Columns: 384 (MoE gate) or a joined compressor width (512 / 1024 / 2048).
int ds_pro_rows_mm_f32_validate(uint32_t rows, uint32_t columns, const DsProJoined8192Buffers* buffers);
int ds_pro_rows_mm_f32(uint32_t rows, uint32_t columns, const DsProJoined8192Buffers* buffers,
                       int32_t device, void* stream);

#ifdef __cplusplus
}
#endif
#endif
