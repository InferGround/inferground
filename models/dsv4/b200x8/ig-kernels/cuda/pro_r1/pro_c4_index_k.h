// SPDX-License-Identifier: Apache-2.0
#ifndef DS_PRO_C4_INDEX_K_H
#define DS_PRO_C4_INDEX_K_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct DsProC4IndexKShape {
    uint32_t rows;
    uint32_t rotary_rows;
    uint32_t pages;
    uint32_t element_bytes; // 4: pinned SGLang FP32; 2: native BF16 boundary
    float epsilon;
};

struct DsProC4IndexKBuffers {
    const void* pooled;      // [rows,128], before normalization
    const void* norm;        // [128], same dtype as pooled
    const float* rotary_f32; // [rotary_rows,64], interleaved cos/sin
    const void* plan;        // [rows,16] bytes, upstream CompressPlan
    const int64_t* slots;    // [rows], -1 only for an invalid plan row
    uint8_t* cache;          // [pages,8448] U8, planar E4M3 and F32 scale
};

// CPU-only. Encodes a compact CompressPlan from absolute window starts and
// physical slots. For -1 slots the position is ignored. Invalid input leaves
// the destination unchanged. The GPU launch must receive the admitted slots.
int ds_pro_c4_index_k_plan(const struct DsProC4IndexKShape* shape,
                            const uint32_t* window_starts, const int64_t* slots,
                            void* plan, size_t plan_bytes);

// CPU-only shape, pointer extent/alignment and overlap validation.
int ds_pro_c4_index_k_validate(const struct DsProC4IndexKShape* shape,
                                const struct DsProC4IndexKBuffers* buffers);

// Long instance only (DS_PRO_C4_LONG=1): its admitted maxima, 65536 pages and 1048576
// rotary rows (the short instance admits 2048 and 16384).
int ds_pro_c4_index_k_limits(uint32_t* pages, uint32_t* rotary_rows);

// Enqueue the unchanged SGLang kernel. The caller owns non-overlapping device
// buffers on the explicit stream through drain, validates plan/slots together
// before enqueue, and supplies finite pooled values, norm and frequencies.
int ds_pro_c4_index_k_on_stream(const struct DsProC4IndexKShape* shape,
                                 const struct DsProC4IndexKBuffers* buffers, void* stream);

#ifdef __cplusplus
}
#endif
#endif
