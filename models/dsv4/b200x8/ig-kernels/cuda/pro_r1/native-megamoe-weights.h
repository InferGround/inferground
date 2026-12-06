/* Apply once during loading, before exposing a layer to MegaMoE. */
#ifndef DS_NATIVE_MEGAMOE_WEIGHTS_H
#define DS_NATIVE_MEGAMOE_WEIGHTS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    void* data;
    uint64_t bytes;
} ig_mm_weight_buffer;

typedef struct {
    ig_mm_weight_buffer gate_up, gate_up_scale, down, down_scale;
} ig_mm_routed_weight_storage;

typedef struct {
    ig_mm_weight_buffer gate, gate_scale, up, up_scale, down_scale;
} ig_mm_shared_a8_source;

typedef struct {
    ig_mm_weight_buffer gate_up, gate_up_scale, down_scale;
} ig_mm_shared_a8_destination;

uint64_t ds_mm_routed_weight_scratch_bytes(void);

/* Consumes the P1 layouts in place. W2 weight bytes are unchanged. All device
 * buffers remain caller-owned. Reuse the scratch across layers on one stream.
 * On failure, discard the partially converted layer. No capture permitted. */
int ds_mm_repack_routed_weights(int32_t mode, int32_t device,
                                const ig_mm_routed_weight_storage* layer,
                                ig_mm_weight_buffer scratch, void* cuda_stream);

/* Pack shared FP8 from native E4M3 bytes and MN-major packed 128x128 scales.
 * The caller retains W2 weight unchanged and owns every output allocation.
 * Native output sizes are 44040192, 1376256, and 688128 bytes respectively. */
int ds_mm_pack_shared_a8_weights(int32_t device, const ig_mm_shared_a8_source* input,
                                 const ig_mm_shared_a8_destination* output, void* cuda_stream);
const char* ds_mm_weight_last_error(void);

/* R3 hybrid: convert one resident routed layer's gate/up weights and scales in place between
 * the W4A8 and W4A4 layouts (to_mode is the target). Both layouts are fixed permutations of
 * the same rows inside 32-row weight windows and 128-row scale windows; W2 is identical.
 * Stream-ordered, no scratch, no capture permitted. */
int ds_mm_convert_routed_l1(int32_t to_mode, int32_t device, const ig_mm_routed_weight_storage* layer,
                            void* cuda_stream);

/* R3 hybrid: restore the canonical [W1; W3] FP8 rows (6144 x 7168) from the packed W4A8 shared
 * gate/up layout into a caller-owned buffer, for the separate shared FP8 GEMM. */
int ds_mm_unpack_shared_gate_up(int32_t device, ig_mm_weight_buffer packed, ig_mm_weight_buffer out,
                                void* cuda_stream);

/* Optional exact dense-loader preparation for the reference DeepGEMM branch.
 * Uses pinned Torch 2.14.1 ATen math. Process each shared FP8 matrix once before
 * ds_mm_pack_shared_a8_weights. Caller decides the reference requant branch. */
int ds_mm_requant_shared_fp8(int32_t device, int32_t rows, int32_t cols,
                            ig_mm_weight_buffer weight, ig_mm_weight_buffer scales,
                            void* cuda_stream);
const char* ds_mm_shared_requant_last_error(void);

#ifdef __cplusplus
}
#endif
#endif
