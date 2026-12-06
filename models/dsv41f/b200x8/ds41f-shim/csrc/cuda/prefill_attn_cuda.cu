/* prefill_attn_cuda.cu - the device body of d41f_prefill_attn_index.
 *
 * Contract and semantics: csrc/d41f_abi_prefill_attn.h. This file is the ONLY
 * definition of `d41f_prefill_attn_index` and its dispatch-kind probe in a build
 * that compiles it; build.rs passes `-DD41F_PREFILL_ATTN_DEVICE=1` to the C++
 * translation units when it does, and csrc/prefill_attn_ops.cpp then defines
 * neither.
 *
 * One CTA per row writes the complete packed index row: the 128 window columns
 * (the pivot expansion), the `topk_cols` compressed columns (rebased by
 * total_k + total_k_swa, -1 preserved) and any tail up to `cols` (-1). The row
 * stride is `out_stride`; the row pad is never written, so the kernel matches
 * the reference's kv_index_cat, which also leaves the pad untouched. Both the
 * pivot arithmetic and the rebase wrap in int32 like the TileLang bodies.
 */

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>

#include "d41f_abi.h"
#include "d41f_abi_prefill_attn.h"
#include "d41f_internal.h"

namespace {

constexpr int kThreads = 128;

int set_cuda_error(const char *where, cudaError_t code) {
    char message[256];
    std::snprintf(message, sizeof(message), "prefill_attn_index: %s failed: %s (%d)", where,
                  cudaGetErrorString(code), static_cast<int>(code));
    d41f_internal_set_error(message);
    return D41F_ERR_BACKEND;
}

__global__ void __launch_bounds__(kThreads, 1)
    prefill_attn_index_kernel(const int32_t *pivots, int64_t pivots_stride, const int32_t *topk,
                              int64_t topk_stride, int32_t *index, int64_t out_stride,
                              int32_t rows, int32_t window, int32_t topk_cols, int32_t cols,
                              int32_t shift) {
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const int32_t *pivot = pivots + static_cast<int64_t>(row) * pivots_stride;
    const int32_t offset1 = pivot[0];
    const int32_t len1 = pivot[1];
    const int32_t offset2 = pivot[2];
    const int32_t len2 = pivot[3];
    // The comparison is against the int32-wrapped sum, exactly like the host
    // oracle and expand_swa_index_tl.
    const int32_t second_end = static_cast<int32_t>(static_cast<uint32_t>(len1) +
                                                    static_cast<uint32_t>(len2));
    const int32_t second_base = static_cast<int32_t>(static_cast<uint32_t>(offset2) -
                                                     static_cast<uint32_t>(len1));
    const int32_t *topk_row = topk + static_cast<int64_t>(row) * topk_stride;
    int32_t *row_out = index + static_cast<int64_t>(row) * out_stride;
    for (int32_t col = static_cast<int32_t>(threadIdx.x); col < cols;
         col += static_cast<int32_t>(blockDim.x)) {
        int32_t value;
        if (col < window) {
            if (col < len1) {
                value = static_cast<int32_t>(static_cast<uint32_t>(offset1) +
                                             static_cast<uint32_t>(col));
            } else if (col < second_end) {
                value = static_cast<int32_t>(static_cast<uint32_t>(second_base) +
                                             static_cast<uint32_t>(col));
            } else {
                value = -1;
            }
        } else if (col < window + topk_cols) {
            const int32_t raw = topk_row[col - window];
            value = (raw == -1) ? -1
                                : static_cast<int32_t>(static_cast<uint32_t>(raw) +
                                                       static_cast<uint32_t>(shift));
        } else {
            value = -1;
        }
        row_out[col] = value;
    }
}

}  // namespace

extern "C" int32_t d41f_prefill_attn_index_dispatch_kind(void) { return 1; }

extern "C" int32_t d41f_prefill_attn_index(const d41f_tensor *pivots, const d41f_tensor *topk,
                                           d41f_tensor *index, int32_t out_stride,
                                           int32_t total_k_swa, int32_t total_k, void *stream) {
    d41f_prefill_attn_index_geometry geometry{};
    // The shared gate runs first, so every descriptor rejection is named the same
    // way on both bodies and nothing is written before it passes.
    const int32_t status = d41f_int_prefill_attn_index_validate(
        pivots, topk, index, out_stride, total_k_swa, total_k, &geometry);
    if (status != D41F_OK) {
        return status;
    }
    const int32_t shift = static_cast<int32_t>(static_cast<uint32_t>(total_k) +
                                               static_cast<uint32_t>(total_k_swa));
    auto stream_handle = reinterpret_cast<cudaStream_t>(stream);
    prefill_attn_index_kernel<<<dim3(static_cast<unsigned>(geometry.rows), 1u, 1u), kThreads, 0,
                                stream_handle>>>(
        static_cast<const int32_t *>(pivots->data), pivots->stride[0],
        static_cast<const int32_t *>(topk->data), topk->stride[0],
        static_cast<int32_t *>(index->data), geometry.out_stride,
        static_cast<int32_t>(geometry.rows), static_cast<int32_t>(geometry.window),
        static_cast<int32_t>(geometry.topk_cols), static_cast<int32_t>(geometry.cols), shift);
    const cudaError_t launched = cudaGetLastError();
    if (launched != cudaSuccess) {
        return set_cuda_error("launch", launched);
    }
    d41f_internal_set_error("");
    return D41F_OK;
}
