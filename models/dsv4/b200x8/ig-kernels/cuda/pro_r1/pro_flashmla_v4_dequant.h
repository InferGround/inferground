
#ifndef INFERGROUND_PRO_FLASHMLA_V4_DEQUANT_H
#define INFERGROUND_PRO_FLASHMLA_V4_DEQUANT_H

#include "pro_flashmla_v4_bridge.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct DsProFlashMlaV4DequantLayout {
    uint32_t abi_version;
    uint32_t struct_bytes;
    uint32_t rows;
    uint32_t page_tokens;
    uint32_t pages;
    uint32_t page_stride_bytes;
} DsProFlashMlaV4DequantLayout;

typedef struct DsProFlashMlaV4DequantBuffers {
    DsProFlashMlaV4DeviceSpan packed_u8;
    DsProFlashMlaV4DeviceSpan ids_i32;
    DsProFlashMlaV4DeviceSpan output_bf16;
    DsProFlashMlaV4DeviceSpan status_i32;
} DsProFlashMlaV4DequantBuffers;

/* Consume the selected device's borrowed eager stream and drain before return. The caller keeps
 * the buffers live until drain. The bridge clears and checks status_i32.
 * Invalid IDs set it without reading the source arena. An uncertain drain
 * requires worker teardown before the caller recycles any borrowed buffer. */
int ds_pro_flashmla_v4_dequant(
    const DsProFlashMlaV4DequantLayout *layout,
    const DsProFlashMlaV4DequantBuffers *buffers, int32_t device, void *stream,
    char *error, size_t error_bytes);

#ifdef __cplusplus
}
#endif

#endif
