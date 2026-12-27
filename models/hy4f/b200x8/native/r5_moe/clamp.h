// SPDX-License-Identifier: Apache-2.0
// Hy4f's routed-expert SwiGLU clamp with FP8 quantization: host
// wrappers around SGLang's own JIT modules (kernels/jit/csrc/deepseek_v4/
// silu_and_mul_masked_post_quant.cuh, built by SGLang's loader: group 128, UE8M0 scales, natural
// gate/up halves, PDL, clamp on). They take the buffers the GLM-derived layers already use and
// present them in the shapes SGLang's kernels check; the scale memory is the same bytes.
#ifndef HY4F_MOE_CLAMP_H
#define HY4F_MOE_CLAMP_H

#include <stdint.h>

#include "tvm_ffi_c_api.h"

/* Routed experts only: the shared experts and the dense layer are not clamped. */
#define HY4F_MOE_SWIGLU_LIMIT 10.0
#define HY4F_MOE_TOPK 16

typedef int (*hy4f_clamp_set_stream)(int32_t, int32_t, void *, void **);

/* Decode (masked): input [E, T, 2N] BF16 (gate | up), values [E, T, N] FP8, scales the GLM view
 * [E, T, N / 512] int32 with strides {T * N / 512, 1, T} (packed UE8M0, M-major: the layout the
 * masked down GEMM reads), masked_m [E] int32. Calls SiluAndMulMaskedPostQuantKernel::run(input,
 * values, scales as (E, N / 512, T) contiguous, masked_m, topk, transposed, limit). */
int hy4f_moe_clamp_masked(TVMFFISafeCallType run, hy4f_clamp_set_stream set_stream, void *stream,
                         DLTensor *input, DLTensor *values, DLTensor *scales, DLTensor *masked_m);

/* Prefill (contiguous): the contract of the GLM layer's fused r10_silu_mul_quant. input
 * [rows, 2 * width] BF16, output [rows, width] FP8, scales int32 [width / 512][pitch] UE8M0 with
 * pitch = rows rounded up to 4; width a multiple of 512. Calls
 * SiluAndMulContigPostQuantKernel::run(input, output, scales as the (rows, width / 512) view with
 * strides {1, pitch}, transposed, limit). */
int hy4f_moe_clamp_contig(TVMFFISafeCallType run, hy4f_clamp_set_stream set_stream, void *stream, int device,
                         const void *input, void *output, void *scales, int64_t rows, int64_t width);

#endif
