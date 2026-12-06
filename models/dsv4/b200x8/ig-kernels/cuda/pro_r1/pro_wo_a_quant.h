// SPDX-License-Identifier: Apache-2.0
#ifndef DS_PRO_WO_A_QUANT_H
#define DS_PRO_WO_A_QUANT_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct DsProWoAQuantShape {
    uint32_t rows;
    uint32_t input_row_stride_bf16;
};

struct DsProWoAQuantBuffers {
    const void* input_bf16; // [rows,16,4096], optional padding between token rows.
    void* codes_fp8;        // [rows,16,4096], contiguous E4M3.
    int32_t* scales;       // [16,8,align(rows,4)] physical group-major storage.
};

// Enqueue the original SGLang kernel on a real stream. Caller retains all
// disjoint resident buffers until drain and supplies only finite activations.
int ds_pro_wo_a_quant_on_stream(const struct DsProWoAQuantShape* shape,
                                const struct DsProWoAQuantBuffers* buffers, void* stream);

#ifdef __cplusplus
}
#endif
#endif
