/* deep_ep_glue.cpp -- routing/combine dtype adaptation over the DeepEP C ABI.
 *
 * See deep_ep_glue.h. The host conversions are exercised by the CPU-only A1
 * test; the __global__ kernels are compiled but never launched in A1.
 */
#include "deep_ep_glue.h"

#include <cstdlib>
#include <cstring>
#include <new>

namespace {

thread_local const char* g_last_error = "ok";

deep_ep_status glue_fail(const char* message) {
    g_last_error = message;
    return DEEP_EP_ERR_INVALID_ARG;
}

__global__ void pack_topk_kernel(const int32_t* selected, const float* weights, int64_t* out_idx,
                                 float* out_weights, int64_t count) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    out_idx[i] = static_cast<int64_t>(selected[i]);
    if (weights != nullptr && out_weights != nullptr) out_weights[i] = weights[i];
}

__global__ void bf16_to_f32_kernel(const uint16_t* src, float* dst, int64_t count) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const uint32_t bits = static_cast<uint32_t>(src[i]) << 16;
    float value;
    memcpy(&value, &bits, sizeof(value));
    dst[i] = value;
}

} // namespace

extern "C" {

deep_ep_status deep_ep_glue_pack_topk_host(const int32_t* selected, const float* weights,
                                           int32_t num_tokens, int32_t num_topk,
                                           int64_t* out_idx_i64, float* out_weights) {
    if (selected == nullptr || out_idx_i64 == nullptr) {
        return glue_fail("glue: pack_topk_host null argument");
    }
    if (num_tokens < 0 || num_topk < 0) {
        return glue_fail("glue: pack_topk_host negative shape");
    }
    const int64_t count = static_cast<int64_t>(num_tokens) * num_topk;
    for (int64_t i = 0; i < count; ++i) {
        out_idx_i64[i] = static_cast<int64_t>(selected[i]);
    }
    if (weights != nullptr && out_weights != nullptr) {
        memcpy(out_weights, weights, sizeof(float) * static_cast<size_t>(count));
    }
    g_last_error = "ok";
    return DEEP_EP_OK;
}

deep_ep_status deep_ep_glue_pack_topk_device(const int32_t* selected_dev, const float* weights_dev,
                                             int64_t* out_idx_i64_dev, float* out_weights_dev,
                                             int64_t count, cudaStream_t stream) {
    if (selected_dev == nullptr || out_idx_i64_dev == nullptr) {
        return glue_fail("glue: pack_topk_device null argument");
    }
    if (count < 0) {
        return glue_fail("glue: pack_topk_device negative count");
    }
    if (count == 0) return DEEP_EP_OK;
    const int threads = 256;
    const int blocks = static_cast<int>((count + threads - 1) / threads);
    pack_topk_kernel<<<blocks, threads, 0, stream>>>(selected_dev, weights_dev, out_idx_i64_dev,
                                                     out_weights_dev, count);
    if (cudaGetLastError() != cudaSuccess) {
        g_last_error = "glue: pack_topk_device launch failed";
        return DEEP_EP_ERR_CUDA;
    }
    g_last_error = "ok";
    return DEEP_EP_OK;
}

deep_ep_status deep_ep_glue_route_to_device(const deep_ep_glue_route* route,
                                            int64_t* topk_idx_dev, float* topk_weights_dev,
                                            cudaStream_t stream) {
    if (route == nullptr || route->selected == nullptr || topk_idx_dev == nullptr) {
        return glue_fail("glue: route_to_device null argument");
    }
    const int64_t count = static_cast<int64_t>(route->num_tokens) * route->num_topk;
    if (count == 0) return DEEP_EP_OK;
    int64_t* host_idx = static_cast<int64_t*>(malloc(sizeof(int64_t) * static_cast<size_t>(count)));
    float* host_weights =
        static_cast<float*>(malloc(sizeof(float) * static_cast<size_t>(count)));
    if (host_idx == nullptr || host_weights == nullptr) {
        free(host_idx);
        free(host_weights);
        return glue_fail("glue: route_to_device allocation failed");
    }
    deep_ep_status st = deep_ep_glue_pack_topk_host(route->selected, route->weights,
                                                    route->num_tokens, route->num_topk, host_idx,
                                                    host_weights);
    if (st == DEEP_EP_OK) {
        cudaMemcpyAsync(topk_idx_dev, host_idx, sizeof(int64_t) * static_cast<size_t>(count),
                        cudaMemcpyHostToDevice, stream);
        if (topk_weights_dev != nullptr) {
            cudaMemcpyAsync(topk_weights_dev, host_weights,
                            sizeof(float) * static_cast<size_t>(count), cudaMemcpyHostToDevice,
                            stream);
        }
    }
    free(host_idx);
    free(host_weights);
    return st;
}

void deep_ep_glue_bf16_to_f32_host(const uint16_t* src, float* dst, int64_t count) {
    if (src == nullptr || dst == nullptr || count <= 0) return;
    for (int64_t i = 0; i < count; ++i) {
        const uint32_t bits = static_cast<uint32_t>(src[i]) << 16;
        memcpy(&dst[i], &bits, sizeof(float));
    }
}

deep_ep_status deep_ep_glue_bf16_to_f32_device(const uint16_t* src, float* dst, int64_t count,
                                               cudaStream_t stream) {
    if ((src == nullptr || dst == nullptr) && count > 0) {
        return glue_fail("glue: bf16_to_f32_device null argument");
    }
    if (count <= 0) return DEEP_EP_OK;
    const int threads = 256;
    const int blocks = static_cast<int>((count + threads - 1) / threads);
    bf16_to_f32_kernel<<<blocks, threads, 0, stream>>>(src, dst, count);
    if (cudaGetLastError() != cudaSuccess) {
        g_last_error = "glue: bf16_to_f32_device launch failed";
        return DEEP_EP_ERR_CUDA;
    }
    return DEEP_EP_OK;
}

deep_ep_status deep_ep_glue_combine_to_f32(deep_ep_buffer* buf, const void* x,
                                           const deep_ep_handle* handle, const void* bias_0,
                                           const void* bias_1, void* combined_bf16,
                                           float* combined_f32, cudaStream_t stream) {
    if (combined_f32 == nullptr) {
        return glue_fail("glue: combine_to_f32 null f32 output");
    }
    deep_ep_combine_out out = {};
    out.combined_x = combined_bf16;
    out.combined_topk_weights = nullptr;
    deep_ep_status st = deep_ep_combine(buf, x, handle, bias_0, bias_1, &out, stream);
    if (st != DEEP_EP_OK) return st;

    int32_t num_tokens = 0;
    int32_t num_recv_tokens = 0;
    int32_t hidden = 0;
    int32_t num_topk = 0;
    int32_t num_channels = 0;
    st = deep_ep_handle_get_shapes(handle, &num_tokens, &num_recv_tokens, &hidden, &num_topk,
                                   &num_channels);
    if (st != DEEP_EP_OK) return st;
    const int64_t count = static_cast<int64_t>(num_tokens) * hidden;
    return deep_ep_glue_bf16_to_f32_device(static_cast<const uint16_t*>(combined_bf16), combined_f32,
                                           count, stream);
}

const char* deep_ep_glue_version(void) {
    return "dsv4-deepep-glue-a1";
}

} // extern "C"
