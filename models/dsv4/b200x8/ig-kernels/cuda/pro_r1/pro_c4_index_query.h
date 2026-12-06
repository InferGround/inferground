// SPDX-License-Identifier: Apache-2.0
#ifndef DS_PRO_C4_INDEX_QUERY_H
#define DS_PRO_C4_INDEX_QUERY_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct DsProC4IndexQueryShape {
    uint32_t rows;
    uint32_t rotary_rows;
    uint32_t weight_stride_bf16;
    uint32_t position_bytes;
};

struct DsProC4IndexQueryBuffers {
    const void* query_bf16;     // [rows,64,128]
    const void* weight_bf16;    // [rows,64], stride given above
    const float* rotary_f32;   // [rotary_rows,64], interleaved cos/sin
    const void* positions;     // [rows], i32 or i64
    void* query_fp8;            // [rows,64,128] E4M3
    float* weight_f32;         // [rows,64], raw * Pro scale * query scale
};

// Return CUDA status from the unchanged SGLang kernel enqueue. The caller
// owns the explicit stream and non-overlapping resident spans through drain.
// All positions must have been admitted in [0,rotary_rows); all inputs finite.
int ds_pro_c4_index_query_on_stream(const struct DsProC4IndexQueryShape* shape,
                                     const struct DsProC4IndexQueryBuffers* buffers,
                                     void* stream);

// Long instance only (DS_PRO_C4_LONG=1): its admitted maximum rotary rows, 1048576 (the
// short instance admits 16384).
int ds_pro_c4_index_query_limits(uint32_t* rotary_rows);
// Long instance only: the same launch for one long prefill call of 1..8192 rows at once (the
// kernel is row-parallel; the B32 symbol above keeps its decode bound), and that row bound.
int ds_pro_c4_index_query_call_on_stream(const struct DsProC4IndexQueryShape* shape,
                                         const struct DsProC4IndexQueryBuffers* buffers,
                                         void* stream);
int ds_pro_c4_index_query_call_rows(uint32_t* rows);

// The same pinned launch for one exact M8192 prefill; the B32 symbol above
// retains its original limits. Validate geometry without CUDA calls.
int ds_pro_c4_index_query_m8192_validate(const struct DsProC4IndexQueryShape* shape,
                                         const struct DsProC4IndexQueryBuffers* buffers);
int ds_pro_c4_index_query_m8192_on_stream(const struct DsProC4IndexQueryShape* shape,
                                          const struct DsProC4IndexQueryBuffers* buffers,
                                          void* stream);

#ifdef __cplusplus
}
#endif
#endif
