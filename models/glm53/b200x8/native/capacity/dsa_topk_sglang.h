// The selection kernels of libdsa_exact.so: SGLang 1.0.0's topk_v2 in its deterministic mode.
#ifndef GLM53_CAPACITY_DSA_TOPK_SGLANG_H
#define GLM53_CAPACITY_DSA_TOPK_SGLANG_H
#include <cuda_runtime.h>
#include <cstdint>
// Resolves every kernel `glm53_dsa_topk_sglang` may launch on the current device.
__attribute__((visibility("hidden"))) cudaError_t glm53_dsa_topk_sglang_preload(void);
// Row r: the 2,048 best of scores[r * stride + starts[r]] over lengths[r] entries, the smaller index
// first among equal scores (-0 equals +0), as window positions in no particular order, -1 padded. `starts` is null
// when every window starts at column 0; `width` bounds every length. Scores are written in place: the
// up to three columns ahead of an unaligned window are masked.
__attribute__((visibility("hidden"))) cudaError_t glm53_dsa_topk_sglang(float* scores, int64_t stride,
    const int32_t* lengths, const int32_t* starts, const int32_t* zero_offsets, int32_t* indices,
    uint32_t rows, uint32_t width, cudaStream_t stream);
#endif
