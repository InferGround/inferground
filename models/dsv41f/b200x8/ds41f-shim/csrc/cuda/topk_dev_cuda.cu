/* topk_dev_cuda.cu - the device body of d41f_topk_f32_device.
 *
 * Contract: csrc/d41f_abi_topk_dev.h. This file is the ONLY definition of
 * `d41f_topk_f32_device` and `d41f_topk_f32_device_dispatch_kind` in a build
 * that compiles it; build.rs passes `-DD41F_TOPKD_DEVICE=1` to the C++
 * translation units when it does, and csrc/topk_dev_ops.cpp then defines
 * neither.
 *
 * Shape of the kernel: one block, one thread, the oracle's serial double loop
 * verbatim (k strictly-greater scans with the lower-index tie rule, the used set
 * carried in shared memory). The point is not parallelism -- the rows are a few
 * thousand entries and the chain calls this twice per layer -- it is that the
 * selection happens where the scores are, so a captured decode step has no
 * read-back here.
 */

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>

#include "d41f_abi.h"
#include "d41f_abi_topk_dev.h"
#include "d41f_internal.h"

namespace {

/* The used set is one byte per column in dynamic shared memory. The decode
 * chain's rows are a few thousand entries; the bound keeps the launch legal
 * without an opt-in carveout. */
constexpr int64_t kMaxColumns = 32 * 1024;

__global__ void topk_serial_kernel(const float *scores, float *values, int32_t *indices,
                                   int64_t n, int k, int64_t score_stride, int64_t value_stride,
                                   int64_t index_stride) {
    extern __shared__ char used[];
    if (threadIdx.x != 0 || blockIdx.x != 0) {
        return;
    }
    for (int64_t i = 0; i < n; ++i) {
        used[i] = 0;
    }
    for (int t = 0; t < k; ++t) {
        int64_t best = -1;
        for (int64_t i = 0; i < n; ++i) {
            if (used[i]) {
                continue;
            }
            if (best < 0 || scores[i * score_stride] > scores[best * score_stride]) {
                best = i;
            }
        }
        used[best] = 1;
        values[t * value_stride] = scores[best * score_stride];
        indices[t * index_stride] = static_cast<int32_t>(best);
    }
}

int set_cuda_error(const char *where, cudaError_t code) {
    char message[256];
    std::snprintf(message, sizeof(message), "topk device: %s failed: %s (%d)", where,
                  cudaGetErrorString(code), static_cast<int>(code));
    d41f_internal_set_error(message);
    return D41F_ERR_BACKEND;
}

}  // namespace

extern "C" int32_t d41f_topk_f32_device_dispatch_kind(void) { return 1; }

extern "C" int32_t d41f_topk_f32_device(const d41f_tensor *scores, d41f_tensor *values,
                                        d41f_tensor *indices, int32_t k, void *stream) {
    const int32_t status = d41f_int_topk_f32_device_validate(scores, values, indices, k);
    if (status != D41F_OK) {
        return status;
    }
    const int64_t n = scores->shape[0];
    if (n > kMaxColumns) {
        char message[160];
        std::snprintf(message, sizeof(message),
                      "topk device: %lld columns exceed the %lld the shared used-set covers",
                      static_cast<long long>(n), static_cast<long long>(kMaxColumns));
        d41f_internal_set_error(message);
        return D41F_ERR_UNSUPPORTED;
    }
    auto stream_handle = reinterpret_cast<cudaStream_t>(stream);
    topk_serial_kernel<<<1, 1, static_cast<size_t>(n), stream_handle>>>(
        static_cast<const float *>(scores->data), static_cast<float *>(values->data),
        static_cast<int32_t *>(indices->data), n, k, scores->stride[0], values->stride[0],
        indices->stride[0]);
    const cudaError_t launched = cudaGetLastError();
    if (launched != cudaSuccess) {
        return set_cuda_error("launch", launched);
    }
    d41f_internal_set_error("");
    return D41F_OK;
}
