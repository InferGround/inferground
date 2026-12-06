#ifndef DEEP_EP_GLUE_H
#define DEEP_EP_GLUE_H
/* deep_ep_glue.h -- interface layer between our routing/combine shapes and the
 * DeepEP C ABI (deep_ep_cabi.h).
 *
 * Our engine's router returns per-token top-k expert ids as int32 (-1 = not
 * selected) and float32 weights; DeepEP's kernels expect int64 ids with the
 * same -1 convention and float32 weights. On the way back DeepEP's combine
 * emits bf16 while our accumulation is f32. This layer performs only those
 * shape/dtype adaptations; the device kernels are compiled here but not run by
 * the CPU-only A1 test.
 */
#include <stdint.h>
#include <cuda_runtime.h>

#include "deep_ep_cabi.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct deep_ep_glue_route {
    const int32_t* selected; /* host [num_tokens * num_topk], -1 = unselected */
    const float* weights;    /* host [num_tokens * num_topk] */
    int32_t num_tokens;
    int32_t num_topk;
} deep_ep_glue_route;

/* Host-only int32 -> int64 top-k packing (the CPU-side testable conversion).
 * out_weights may be NULL; -1 ids are passed through unchanged. */
deep_ep_status deep_ep_glue_pack_topk_host(const int32_t* selected, const float* weights,
                                           int32_t num_tokens, int32_t num_topk,
                                           int64_t* out_idx_i64, float* out_weights);

/* Device-side equivalent for route data that already lives on the GPU. */
deep_ep_status deep_ep_glue_pack_topk_device(const int32_t* selected_dev, const float* weights_dev,
                                             int64_t* out_idx_i64_dev, float* out_weights_dev,
                                             int64_t count, cudaStream_t stream);

/* Full route -> device handoff: packs on the host, then one H2D copy each. */
deep_ep_status deep_ep_glue_route_to_device(const deep_ep_glue_route* route,
                                            int64_t* topk_idx_dev, float* topk_weights_dev,
                                            cudaStream_t stream);

/* combine-side bf16 -> f32 conversion (host reference + device kernel). */
void deep_ep_glue_bf16_to_f32_host(const uint16_t* src, float* dst, int64_t count);
deep_ep_status deep_ep_glue_bf16_to_f32_device(const uint16_t* src, float* dst, int64_t count,
                                               cudaStream_t stream);

/* combine + dtype adaptation: writes bf16 into combined_bf16, then expands it
 * into combined_f32 for our f32 accumulation. */
deep_ep_status deep_ep_glue_combine_to_f32(deep_ep_buffer* buf, const void* x,
                                           const deep_ep_handle* handle, const void* bias_0,
                                           const void* bias_1, void* combined_bf16,
                                           float* combined_f32, cudaStream_t stream);

const char* deep_ep_glue_version(void);

#ifdef __cplusplus
}
#endif
#endif /* DEEP_EP_GLUE_H */
