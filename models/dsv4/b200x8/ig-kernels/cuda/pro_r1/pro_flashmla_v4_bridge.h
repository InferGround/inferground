#ifndef INFERGROUND_PRO_FLASHMLA_V4_BRIDGE_H
#define INFERGROUND_PRO_FLASHMLA_V4_BRIDGE_H

#include "pro_flashmla_v4_layout.h"

#ifdef __cplusplus
#include <cstdlib>
#include <cstring>
// R2 E-3 (`DS_PRO_FLASHMLA_ASYNC=1`): eager prefill gathers and sparse prefill
// launches stay stream ordered instead of draining after every call; the
// caller clears the gather status once per step and reads it after its drain.
inline bool ig_pro_flashmla_v4_async() {
    static const bool enabled = [] {
        const char *value = std::getenv("DS_PRO_FLASHMLA_ASYNC");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct DsProFlashMlaV4DeviceSpan {
    void *ptr;
    uint64_t bytes;
} DsProFlashMlaV4DeviceSpan;

typedef struct DsProFlashMlaV4Buffers {
    DsProFlashMlaV4DeviceSpan q_bf16;
    DsProFlashMlaV4DeviceSpan swa_u8;
    DsProFlashMlaV4DeviceSpan swa_indices_i32;
    DsProFlashMlaV4DeviceSpan swa_lengths_i32;
    DsProFlashMlaV4DeviceSpan attn_sink_f32;
    DsProFlashMlaV4DeviceSpan extra_u8;
    DsProFlashMlaV4DeviceSpan extra_indices_i32;
    DsProFlashMlaV4DeviceSpan extra_lengths_i32;
    DsProFlashMlaV4DeviceSpan output_bf16;
    DsProFlashMlaV4DeviceSpan output_lse_f32;
} DsProFlashMlaV4Buffers;

enum DsProFlashMlaV4Profile {
    DS_PRO_FLASHMLA_V4_NATIVE = 1,
    DS_PRO_FLASHMLA_V4_STAGE2_FIXTURE = 2,
    DS_PRO_FLASHMLA_V4_PAGED_NATIVE = 4,
    DS_PRO_FLASHMLA_V4_PAGED_WIDE = 5
};

enum DsProFlashMlaV4Status {
    DS_PRO_FLASHMLA_V4_OK = 0,
    DS_PRO_FLASHMLA_V4_INVALID = 1,
    DS_PRO_FLASHMLA_V4_RUNTIME = 2,
    DS_PRO_FLASHMLA_V4_WORK_UNCERTAIN = 3
};

/* Pure host shape and address-span checks. This does not dereference pointers. */
int ds_pro_flashmla_v4_validate(const DsProFlashMlaV4DecodeLayout *layout,
                              const DsProFlashMlaV4Buffers *buffers, uint32_t profile,
                              char *error, size_t error_bytes);

/* Takes a sealed memfd containing the verified legacy ELF. The bridge holds its
 * own fd and the op registration for the process lifetime. */
int ds_pro_flashmla_v4_open(int verified_legacy_fd, char *error, size_t error_bytes);

/* Borrows the current owner's stream and all device spans through stream drain.
 * The first bridge is eager. Output LSE is optional (null pointer, zero bytes). */
int ds_pro_flashmla_v4_decode(const DsProFlashMlaV4DecodeLayout *layout,
                            const DsProFlashMlaV4Buffers *buffers,
                            uint32_t profile, int32_t device, void *stream,
                            char *error, size_t error_bytes);

typedef struct DsProFlashMlaV4Graph DsProFlashMlaV4Graph;

/* Warm up and capture a private Torch graph using paged profile 4 or 5.
 * stream must be a real non-default side stream outside capture. The caller
 * retains every buffer and the stream through successful graph destruction.
 * WORK_UNCERTAIN requires worker teardown before releasing these resources. */
int ds_pro_flashmla_v4_graph_create(const DsProFlashMlaV4DecodeLayout *layout,
                                  const DsProFlashMlaV4Buffers *buffers,
                                  uint32_t profile, int32_t device, void *stream,
                                  DsProFlashMlaV4Graph **graph,
                                  char *error, size_t error_bytes);

/* Optional resident producers run once at warmup and once while recording.
 * Each successful call enqueues on stream and leaves all input memory live.
 * The callback and context are used only during this synchronous create call. */
typedef int (*DsProFlashMlaV4Prelude)(void *context, void *stream);
int ds_pro_flashmla_v4_graph_create_with_prelude(
    const DsProFlashMlaV4DecodeLayout *layout, const DsProFlashMlaV4Buffers *buffers,
    uint32_t profile, int32_t device, void *stream,
    DsProFlashMlaV4Prelude prelude, void *context, DsProFlashMlaV4Graph **graph,
    char *error, size_t error_bytes);

/* Capture one caller-owned block in the Torch allocator capture domain.
 * The callback runs once while recording. Warmup, restores, and EP barriers
 * are scheduled by the caller before entry. Replay never calls the callback.
 * Use only the callback's stream and retain all borrowed or Torch output
 * storage through graph destruction. */
int ds_pro_flashmla_v4_graph_create_block(
    int32_t device, void *stream, DsProFlashMlaV4Prelude enqueue, void *context,
    DsProFlashMlaV4Graph **graph, char *error, size_t error_bytes);

/* Fixed decode operands. Registration checks the views before capture.
 * The parent graph retains all boxed results and scheduler tensors. */
typedef struct DsProFlashMlaV4BlockDecode {
    DsProFlashMlaV4DecodeLayout layout;
    DsProFlashMlaV4Buffers buffers;
    uint32_t profile;
} DsProFlashMlaV4BlockDecode;

typedef struct DsProFlashMlaV4BlockCapture DsProFlashMlaV4BlockCapture;
typedef int (*DsProFlashMlaV4BlockEnqueue)(
    void *context, void *stream, DsProFlashMlaV4BlockCapture *capture);
int ds_pro_flashmla_v4_graph_create_block_with_decode(
    int32_t device, void *stream, const DsProFlashMlaV4BlockDecode *decode,
    size_t decode_count, DsProFlashMlaV4BlockEnqueue enqueue, void *context,
    DsProFlashMlaV4Graph **graph, char *error, size_t error_bytes);

/* R2 E: as above, and decodes with the same nonzero schedule_group share the
 * split-KV schedule of the group's first decode, as SGLang shares one
 * FlashMLASchedMeta per compression ratio. The caller guarantees equal shapes
 * and equal SWA and extra lengths within a group. */
typedef struct DsProFlashMlaV4BlockDecodeV2 {
    DsProFlashMlaV4BlockDecode decode;
    uint32_t schedule_group;
} DsProFlashMlaV4BlockDecodeV2;
int ds_pro_flashmla_v4_graph_create_block_with_decode_v2(
    int32_t device, void *stream, const DsProFlashMlaV4BlockDecodeV2 *decode,
    size_t decode_count, DsProFlashMlaV4BlockEnqueue enqueue, void *context,
    DsProFlashMlaV4Graph **graph, char *error, size_t error_bytes);

/* Only valid inside the block callback. Enqueue once in registration order.
 * No synchronization, pointer replacement or independent capture occurs. */
int ds_pro_flashmla_v4_block_enqueue_decode(
    DsProFlashMlaV4BlockCapture *capture, size_t index, void *stream,
    char *error, size_t error_bytes);

/* R2 E-16: as ds_pro_flashmla_v4_block_enqueue_decode, without the output D2D copy;
 * *output receives the op's own BF16 output, retained until graph destruction. */
int ds_pro_flashmla_v4_block_enqueue_decode_borrowed(
    DsProFlashMlaV4BlockCapture *capture, size_t index, void *stream, const void **output,
    char *error, size_t error_bytes);

/* Enqueue on the original stream. The caller orders content updates and reads
 * on this stream. No new pointers or sizes are accepted after capture. */
int ds_pro_flashmla_v4_graph_replay(DsProFlashMlaV4Graph *graph,
                                  char *error, size_t error_bytes);

/* Drain outside capture before releasing the graph and its private pool.
 * A failed drain preserves the handle and requires worker teardown. */
int ds_pro_flashmla_v4_graph_destroy(DsProFlashMlaV4Graph *graph,
                                   char *error, size_t error_bytes);

#ifdef __cplusplus
}
#endif

#endif
