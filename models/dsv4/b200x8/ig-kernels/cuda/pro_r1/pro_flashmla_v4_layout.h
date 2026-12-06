#ifndef INFERGROUND_PRO_FLASHMLA_V4_LAYOUT_H
#define INFERGROUND_PRO_FLASHMLA_V4_LAYOUT_H

#include <stddef.h>
#include <stdint.h>

typedef struct DsProFlashMlaV4PoolLayout {
    uint32_t pages;
    uint32_t page_tokens;
    uint32_t page_stride_bytes;
    uint32_t view_token_bytes;
    uint32_t data_stride_bytes;
    uint32_t scale_base_bytes;
    uint32_t scale_stride_bytes;
    uint32_t reserved;
} DsProFlashMlaV4PoolLayout;

/* InferGround-owned geometry. The launcher binds resident allocations separately. */
typedef struct DsProFlashMlaV4DecodeLayout {
    uint32_t abi_version;
    uint32_t struct_bytes;
    uint32_t batch;
    uint32_t query_tokens;
    uint32_t query_heads;
    uint32_t kv_heads;
    uint32_t qk_dim;
    uint32_t value_dim;
    uint32_t swa_width;
    uint32_t extra_width;
    uint32_t extra_ratio;
    uint32_t reserved;
    double softmax_scale;
    DsProFlashMlaV4PoolLayout swa;
    DsProFlashMlaV4PoolLayout extra;
} DsProFlashMlaV4DecodeLayout;

#if defined(__cplusplus)
#define DS_PRO_FLASHMLA_V4_ASSERT static_assert
#else
#define DS_PRO_FLASHMLA_V4_ASSERT _Static_assert
#endif

DS_PRO_FLASHMLA_V4_ASSERT(sizeof(DsProFlashMlaV4PoolLayout) == 32, "V4 pool layout size");
DS_PRO_FLASHMLA_V4_ASSERT(offsetof(DsProFlashMlaV4PoolLayout, view_token_bytes) == 12, "V4 view stride");
DS_PRO_FLASHMLA_V4_ASSERT(offsetof(DsProFlashMlaV4PoolLayout, scale_base_bytes) == 20, "V4 scale base");
DS_PRO_FLASHMLA_V4_ASSERT(sizeof(DsProFlashMlaV4DecodeLayout) == 120, "V4 decode layout size");
DS_PRO_FLASHMLA_V4_ASSERT(offsetof(DsProFlashMlaV4DecodeLayout, softmax_scale) == 48, "V4 scale offset");
DS_PRO_FLASHMLA_V4_ASSERT(offsetof(DsProFlashMlaV4DecodeLayout, swa) == 56, "V4 SWA offset");
DS_PRO_FLASHMLA_V4_ASSERT(offsetof(DsProFlashMlaV4DecodeLayout, extra) == 88, "V4 extra offset");
#undef DS_PRO_FLASHMLA_V4_ASSERT

#endif
