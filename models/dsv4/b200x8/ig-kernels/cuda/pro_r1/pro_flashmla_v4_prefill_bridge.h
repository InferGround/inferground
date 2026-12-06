
#ifndef INFERGROUND_PRO_FLASHMLA_V4_PREFILL_BRIDGE_H
#define INFERGROUND_PRO_FLASHMLA_V4_PREFILL_BRIDGE_H

#include "pro_flashmla_v4_bridge.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct DsProFlashMlaV4PrefillLayout {
    uint32_t abi_version;
    uint32_t struct_bytes;
    uint32_t query_rows;
    uint32_t kv_rows;
    uint32_t query_heads;
    uint32_t kv_heads;
    uint32_t qk_dim;
    uint32_t index_width;
    double softmax_scale;
} DsProFlashMlaV4PrefillLayout;

typedef struct DsProFlashMlaV4PrefillBuffers {
    DsProFlashMlaV4DeviceSpan q_bf16;          /* [Q,128,512] */
    DsProFlashMlaV4DeviceSpan kv_bf16;         /* [K,1,512] */
    DsProFlashMlaV4DeviceSpan indices_i32;     /* [Q,1,W] */
    DsProFlashMlaV4DeviceSpan lengths_i32;     /* [Q] */
    DsProFlashMlaV4DeviceSpan attn_sink_f32;   /* [128] */
    DsProFlashMlaV4DeviceSpan output_bf16;    /* [Q,128,512] */
    DsProFlashMlaV4DeviceSpan max_logits_f32; /* [Q,128], optional pair */
    DsProFlashMlaV4DeviceSpan lse_f32;        /* [Q,128], base 2 */
} DsProFlashMlaV4PrefillBuffers;

/* Pure host shape and span checks. Device index contents are caller-owned. */
int ds_pro_flashmla_v4_prefill_validate(
    const DsProFlashMlaV4PrefillLayout *layout,
    const DsProFlashMlaV4PrefillBuffers *buffers, char *error, size_t error_bytes);

/* Reuse the process-wide loader for the sealed, SHA-verified legacy wheel ELF. */
int ds_pro_flashmla_v4_prefill_open(int verified_legacy_fd, char *error, size_t error_bytes);

/* Caller supplies the gathered BF16 workspace and valid rebased indices.
 * The bridge borrows an eager CUDA stream and all spans until it drains.
 * WORK_UNCERTAIN requires caller teardown without reusing those allocations. */
int ds_pro_flashmla_v4_sparse_prefill(
    const DsProFlashMlaV4PrefillLayout *layout,
    const DsProFlashMlaV4PrefillBuffers *buffers,
    int32_t device, void *stream, char *error, size_t error_bytes);

/* R2 E: as above without copying the [Q,128,512] output into output_bf16:
 * on success *output points at the operator's own output, which *retained
 * keeps alive until ds_pro_flashmla_v4_sparse_prefill_release. Release on
 * the owner thread; later work on the same stream may reuse the bytes. */
int ds_pro_flashmla_v4_sparse_prefill_borrowed(
    const DsProFlashMlaV4PrefillLayout *layout,
    const DsProFlashMlaV4PrefillBuffers *buffers,
    int32_t device, void *stream, void **output, void **retained,
    char *error, size_t error_bytes);
void ds_pro_flashmla_v4_sparse_prefill_release(void *retained);

#ifdef IG_PRO_FLASHMLA_V4_LONG
/* Long bridge only: the sparse prefill without the operator's statistics (return_stats=false;
 * the statistics spans must be absent). With output and retained it returns the operator's own
 * output as the borrowed entry does (release it with ds_pro_flashmla_v4_sparse_prefill_release);
 * with both null it copies the output into output_bf16. */
int ds_pro_flashmla_v4_long_sparse_prefill(
    const DsProFlashMlaV4PrefillLayout *layout,
    const DsProFlashMlaV4PrefillBuffers *buffers,
    int32_t device, void *stream, void **output, void **retained,
    char *error, size_t error_bytes);
#endif

/* R3 9.25: FlashMLA fused Q norm + RoPE + attention + inverse RoPE + FP8 cast. */
typedef struct DsProFlashMlaV4MegaInputs {
    uint32_t abi_version;
    uint32_t struct_bytes;
    DsProFlashMlaV4DeviceSpan positions_i32;  /* [Q] */
    DsProFlashMlaV4DeviceSpan cos_sin_f32;    /* [cos_sin_rows, 64]: 32 cos then 32 sin */
    uint32_t cos_sin_rows;
    uint32_t groups;                          /* WoA groups (16) */
    float rms_norm_eps;
    uint32_t reserved;
} DsProFlashMlaV4MegaInputs;
int ds_pro_flashmla_v4_mega_available(void);
/* q_bf16 holds the permuted layout; output_bf16 is validated but unused and
 * the statistics spans must be absent. */
int ds_pro_flashmla_v4_mega_prefill_borrowed(
    const DsProFlashMlaV4PrefillLayout *layout,
    const DsProFlashMlaV4PrefillBuffers *buffers,
    const DsProFlashMlaV4MegaInputs *mega,
    int32_t device, void *stream, void **fp8, void **sf, void **retained,
    char *error, size_t error_bytes);
void ds_pro_flashmla_v4_mega_prefill_release(void *retained);

#ifdef __cplusplus
}
#endif

#endif
