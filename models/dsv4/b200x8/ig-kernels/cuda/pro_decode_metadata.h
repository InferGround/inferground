/* Resident DeepSeek-V4-Pro decode metadata for the packed FlashMLA pools. */
/* SPDX-License-Identifier: Apache-2.0 */
#ifndef DS_PRO_DECODE_METADATA_H
#define DS_PRO_DECODE_METADATA_H

#include <stdint.h>

struct DsProDecodeMetaInput {
    const int32_t* swa_rows;  // [B,4]: position, first logical page, two physical pages.
    const int32_t* c128_page_table;  // [B,ceil(max_context/256)].
};

struct DsProDecodeMetaOutput {
    int64_t* positions;
    int32_t* swa_write_slots;
    int32_t* swa_indices;  // [B,128].
    int32_t* swa_lengths;
    int32_t* c128_write_slots;
    int32_t* c128_indices;  // [B,ceil(max_context/8192)*64].
    int32_t* c128_lengths;
    int32_t* status;
};

struct DsProDecodeMetaShape {
    uint32_t rows;
    uint32_t max_context;
    uint32_t swa_pages;
    uint32_t c128_pages;
};

enum DsProDecodeMetaStatus {
    DS_PRO_DECODE_META_BAD_POSITION = 1,
    DS_PRO_DECODE_META_BAD_SWA_PAGE = 2,
    DS_PRO_DECODE_META_BAD_C128_PAGE = 4
};

#ifdef __cplusplus
extern "C" {
#endif

/* The caller keeps this stream and all device spans alive. The host
 * descriptors need only survive this call. Writes are ordered on stream.
 * Idle/invalid rows emit position 0, indices/write slots -1, lengths 1.
 * C128 write slot -1 also denotes a valid row without a rollover. */
int ig_pro_decode_metadata_on_stream(const struct DsProDecodeMetaInput* input,
                                     const struct DsProDecodeMetaOutput* output,
                                     const struct DsProDecodeMetaShape* shape, void* stream);

#ifdef __cplusplus
}
#endif
#endif
