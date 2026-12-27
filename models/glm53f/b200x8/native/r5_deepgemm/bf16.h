// SPDX-License-Identifier: Apache-2.0
// GLM-5.3-Flash deterministic BF16 GEMM and absorbed BMM host wrappers over DeepGEMM.
#ifndef GLM53F_BF16_H
#define GLM53F_BF16_H

#include <stdint.h>

#include "tvm_ffi_c_api.h"

#ifndef GLM53F_CAPACITY_ROWS
#define GLM53F_CAPACITY_ROWS 4096
#endif

#define GLM53F_BF16_K 4096
#define GLM53F_BF16_HEAD_N 154880
#define GLM53F_BF16_ROUTER_N 288
#define GLM53F_BF16_INDEX_WEIGHTS_N 32
#define GLM53F_BF16_MHC_MIX_N 24
#define GLM53F_BF16_MHC_MIX_K 16384
#define GLM53F_BF16_HEADS 64

/* GLM-5.3-Flash BF16-out shapes (n, k):
 * - KDA (34 layers): fused in_proj_qkvbfg_a (24896 x 4096), f_b/g_b (8192 x 128), o_proj (4096 x 8192)
 *   plus unfused fallback (8192 x 4096), (128 x 4096), (64 x 4096)
 * - Compressed Indexer (11+1 layers): wk (128 x 4096), wq_b (4096 x 1536), compress_gate (128 x 4096)
 * - MTP Layer 45: eh_proj (4096 x 8192)
 */
#define GLM53F_BF16_OUT_SHAPES                                                                     \
    {24896, 4096}, {24640, 4096}, {8192, 128}, {4096, 8192}, {8192, 4096}, {128, 4096},            \
        {64, 4096}, {4096, 1536}, {4096, 4096}, {1536, 4096}, {512, 4096}

#define GLM53F_BF16_FP32_OUT_SHAPES                                                                \
    {GLM53F_BF16_HEAD_N, GLM53F_BF16_K}, {GLM53F_BF16_ROUTER_N, GLM53F_BF16_K},                    \
        {GLM53F_BF16_INDEX_WEIGHTS_N, GLM53F_BF16_K},                                              \
        {GLM53F_BF16_MHC_MIX_N, GLM53F_BF16_MHC_MIX_K}

#ifdef __cplusplus
extern "C" {
#endif

int glm53f_bf16_capacity_rows(void);
int glm53f_bf16_gemm_nt(TVMFFISafeCallType gemm, int device, const void *a, const void *b, void *d,
                        int64_t m, int64_t n, int64_t k);
int glm53f_bf16_gemm_nt_bf16(TVMFFISafeCallType gemm, int device, const void *a, const void *b,
                             void *d, int64_t m, int64_t n, int64_t k);
int glm53f_bf16_absorb_einsum(TVMFFISafeCallType einsum, int device, int value_path,
                              const void *input, const void *bank, void *output, int64_t rows);
int glm53f_bf16_deterministic(TVMFFISafeCallType use, TVMFFISafeCallType get);
int glm53f_bf16_num_sms(TVMFFISafeCallType get_num_sms, int64_t *sms);
int glm53f_bf16_gemm_nt_on_stream(TVMFFISafeCallType gemm, TVMFFISafeCallType get_num_sms,
                                  void *stream, int device, const void *a, const void *b, void *d,
                                  int64_t m, int64_t n, int64_t k);
int glm53f_bf16_gemm_nt_bf16_on_stream(TVMFFISafeCallType gemm, TVMFFISafeCallType get_num_sms,
                                       void *stream, int device, const void *a, const void *b,
                                       void *d, int64_t m, int64_t n, int64_t k);
int glm53f_bf16_absorb_einsum_on_stream(TVMFFISafeCallType einsum, TVMFFISafeCallType get_num_sms,
                                        void *stream, int device, int value_path,
                                        const void *input, const void *bank, void *output,
                                        int64_t rows);
int glm53f_bf16_empty_cache(int device, int64_t *reserved_before, int64_t *reserved_after);
int glm53f_bf16_reserve_cache(int device, void *stream, int64_t large_bytes, int64_t small_bytes,
                              int64_t *reserved_before, int64_t *reserved_after);
int glm53f_bf16_cache_stats(int device, int64_t *reserved_current, int64_t *reserved_peak,
                            int64_t *allocated_current, int64_t *allocated_peak);
int glm53f_bf16_reset_cache_peaks(int device);

#ifdef __cplusplus
}
#endif

#endif
