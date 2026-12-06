/* Same frozen DeepInfer128 C2 export, compiled with its native fast-math option.
 * The original TU keeps its flags. No pooling arithmetic is transcribed here.
 * Kernel source SHA256: 5fb43713500772d1cd1c8f837c8f4bf329ef6a99b4241f2a2759705e17b884e0.
 */
#include <cuda_runtime.h>
#include "d41f_compress_prefill_native_launch.h"

#define _compress_and_update_state_prefill_kernel ds41f_native_tl_prefill_r2_idx0
#define _compress_and_update_state_prefill_kernel_1 ds41f_native_tl_prefill_r2_idx0_1
#include "../../../vendor/TileLang/kernels/w4bcd/compress_and_update_state_prefill_tl/r2_idx0/kernel.cu"
#undef _compress_and_update_state_prefill_kernel
#undef _compress_and_update_state_prefill_kernel_1

extern "C" int32_t d41f_native_compress_prefill_launch(
    const d41f_native_compress_prefill_args *a) {
    if (a == nullptr) return static_cast<int32_t>(cudaErrorInvalidValue);
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(a->stream);
    ds41f_native_tl_prefill_r2_idx0<<<dim3(a->total_c, 1, 1), a->pool_threads, a->pool_smem, stream>>>(
        a->mapping, a->cu_c, a->cu_k, a->cu_q,
        reinterpret_cast<bfloat16_t *>(a->out), a->latent, a->score,
        a->state_idx, a->state, a->latent_stride, a->score_stride,
        a->cache_size, a->state_stride, a->total_c);
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) return static_cast<int32_t>(error);
    ds41f_native_tl_prefill_r2_idx0_1<<<dim3(a->num_seqs, a->state_grid_y, 1), a->state_threads, a->state_smem, stream>>>(
        a->cu_k, a->cu_q, a->latent, a->score, a->state_idx, a->state,
        a->latent_stride, a->num_seqs, a->score_stride,
        a->cache_size, a->state_stride, a->total_q);
    return static_cast<int32_t>(cudaGetLastError());
}
