/* SPDX-License-Identifier: Apache-2.0
 *
 * FlashInfer 0.7.4's LayerNorm, RMSNorm and gelu_and_mul kernels behind a C ABI, for Hy4f's vision
 * tower (P6). vit_norm_act.cu only instantiates and launches FlashInfer's own templates; it holds
 * no device code of its own. Paths below are relative to the flashinfer package of the pinned
 * environment (FlashInfer 0.7.4, commit 77039051b0be921788dc2784ec41423b558878ec).
 *
 *   hy4f_vit_layernorm     flashinfer::norm::LayerNorm<__nv_bfloat16, float>
 *                         (data/include/flashinfer/norm.cuh:1133-1176, TensorRT-LLM's
 *                         generalLayerNorm, norm.cuh:922-1075), called as FlashInfer's own
 *                         binding calls it (data/csrc/norm.cu:312-343): BF16 input and output,
 *                         F32 gamma and beta, biased variance in two passes, eps added inside the
 *                         rsqrt, one rounding of (x - mean) * rstd * gamma + beta.
 *   hy4f_vit_rmsnorm       flashinfer::norm::RMSNorm<__nv_bfloat16> (norm.cuh:143-176, kernel
 *                         norm.cuh:62-141), as data/csrc/norm.cu:24-52 calls it: one rounding of
 *                         x * rsqrt(mean(x^2) + eps) * weight (weight_bias 0, BF16 weight).
 *   hy4f_vit_gelu_and_mul  the module FlashInfer generates for gelu_and_mul (jit/activation.py:
 *                         activation_templ at 25-132 rendered with gelu_def_cu_str at 146-151):
 *                         out[r, i] = gelu(in[r, i]) * in[r, d + i] with the exact erf GELU,
 *                         input [rows, 2 d] and output [rows, d], both contiguous BF16.
 *
 * Every entry returns 0 on success, a negative HY4F_VIT_NA_* code for a rejected argument (nothing
 * launched), or the positive cudaError_t of the launch (read with cudaGetLastError afterwards).
 * `stream` is a cudaStream_t. Strides count elements.
 */
#ifndef HY4F_VIT_NORM_ACT_H
#define HY4F_VIT_NORM_ACT_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    HY4F_VIT_NA_EINVAL = -1, /* null pointer, zero size, eps not finite and positive */
    HY4F_VIT_NA_ESHAPE = -2, /* a stride below the row width, or a size beyond the kernel's range */
    HY4F_VIT_NA_EALIGN = -3, /* a pointer or stride that breaks the kernel's 16-byte vector loads */
};

int hy4f_vit_layernorm(const void *in, const float *gamma, const float *beta, void *out,
                      uint32_t rows, uint32_t hidden, int64_t stride_in, int64_t stride_out,
                      double eps, void *stream);

int hy4f_vit_rmsnorm(const void *in, const void *weight, void *out, uint32_t rows, uint32_t hidden,
                    uint32_t stride_in, uint32_t stride_out, double eps, int enable_pdl,
                    void *stream);

/* sm_count: the device's multiprocessor count (the generated module queries it per call; the
 * caller passes it once instead). */
int hy4f_vit_gelu_and_mul(void *out, const void *in, int64_t rows, int32_t d, int32_t sm_count,
                         int32_t enable_pdl, void *stream);

/* FlashInfer's version and commit and the sha256 of the generated gelu header, for run logs. */
const char *hy4f_vit_norm_act_identity(void);

#ifdef __cplusplus
}
#endif

#endif
