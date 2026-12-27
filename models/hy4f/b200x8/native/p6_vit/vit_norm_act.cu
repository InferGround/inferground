// SPDX-License-Identifier: Apache-2.0
//
// Host-only glue: FlashInfer 0.7.4's own norm and activation kernels behind the C ABI of
// vit_norm_act.h (Hy4f's vision tower, P6). No device code is written here: the kernels are
// FlashInfer's templates (data/include/flashinfer/norm.cuh, activation.cuh), and the one device
// function the activation template takes, gelu, is FlashInfer's own text, extracted from
// jit/activation.py (gelu_def_cu_str, lines 146-151) by models/hy4f/b200x8/hy4f-serve/tools/build-vit.py
// into a generated header that this file includes through HY4F_VIT_GELU_DEF. Paths are relative to
// the flashinfer package (0.7.4, commit 77039051b0be921788dc2784ec41423b558878ec).
//
// The file is compiled twice, once per FlashInfer JIT module it stands for, so that each half
// sees exactly that module's flags (models/hy4f/b200x8/hy4f-serve/tools/build-vit.py):
//   HY4F_VIT_PART_NORM  the norm module (jit/norm.py:21-33: the JIT defaults plus -DENABLE_BF16
//                      -DENABLE_FP8) — hy4f_vit_layernorm, hy4f_vit_rmsnorm
//   HY4F_VIT_PART_ACT   the gelu_and_mul module (jit/activation.py:168-180: the JIT defaults) —
//                      hy4f_vit_gelu_and_mul, hy4f_vit_norm_act_identity
//
// English-only code (gate: scripts/check-code-english.sh).
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>

#include "vit_norm_act.h"

#if defined(HY4F_VIT_PART_NORM) == defined(HY4F_VIT_PART_ACT)
#error "define exactly one of HY4F_VIT_PART_NORM and HY4F_VIT_PART_ACT"
#endif

namespace {

bool aligned16(const void *p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }

}  // namespace

#ifdef HY4F_VIT_PART_NORM

#include <flashinfer/norm.cuh>

namespace {

// The launcher's own status first (RMSNorm returns its cudaFuncSetAttribute / launch error,
// norm.cuh:170-174; LayerNorm always returns cudaSuccess, norm.cuh:1175), then the launch's.
int launch_status(cudaError_t returned) {
  const cudaError_t last = cudaGetLastError();
  if (returned != cudaSuccess) return static_cast<int>(returned);
  return static_cast<int>(last);
}

}  // namespace

extern "C" int hy4f_vit_layernorm(const void *in, const float *gamma, const float *beta, void *out,
                                 uint32_t rows, uint32_t hidden, int64_t stride_in,
                                 int64_t stride_out, double eps, void *stream) {
  if (!in || !gamma || !beta || !out || rows == 0 || hidden == 0 || !std::isfinite(eps) ||
      eps <= 0.0) {
    return HY4F_VIT_NA_EINVAL;
  }
  // FlashInfer's binding (data/csrc/norm.cu:312-343) takes a contiguous last dimension and any
  // row stride; generalLayerNorm caches one row in dynamic shared memory when it fits
  // (norm.cuh:1144, 1078-1108) and counts elements in int (norm.cuh:958).
  if (stride_in < static_cast<int64_t>(hidden) || stride_out < static_cast<int64_t>(hidden) ||
      hidden > 1u << 20) {
    return HY4F_VIT_NA_ESHAPE;
  }
  // As data/csrc/norm.cu:335-338: BF16 input and output, F32 gamma and beta, eps as float.
  const cudaError_t status = flashinfer::norm::LayerNorm<__nv_bfloat16, float>(
      static_cast<__nv_bfloat16 *>(const_cast<void *>(in)), const_cast<float *>(gamma),
      const_cast<float *>(beta), static_cast<__nv_bfloat16 *>(out), rows, hidden, stride_in,
      stride_out, static_cast<float>(eps), static_cast<cudaStream_t>(stream));
  return launch_status(status);
}

extern "C" int hy4f_vit_rmsnorm(const void *in, const void *weight, void *out, uint32_t rows,
                               uint32_t hidden, uint32_t stride_in, uint32_t stride_out, double eps,
                               int enable_pdl, void *stream) {
  if (!in || !weight || !out || rows == 0 || hidden == 0 || !std::isfinite(eps) || eps <= 0.0 ||
      (enable_pdl != 0 && enable_pdl != 1)) {
    return HY4F_VIT_NA_EINVAL;
  }
  if (stride_in < hidden || stride_out < hidden) return HY4F_VIT_NA_ESHAPE;
  // RMSNorm picks vec_size = gcd(8, d) and loads vec_size elements at row offsets of
  // stride * row (norm.cuh:146, 86, 126-127, 134): the strides must keep those loads aligned.
  const uint32_t vec = std::gcd(16u / static_cast<uint32_t>(sizeof(__nv_bfloat16)), hidden);
  if (stride_in % vec || stride_out % vec || !aligned16(in) || !aligned16(weight) ||
      !aligned16(out)) {
    return HY4F_VIT_NA_EALIGN;
  }
  // As data/csrc/norm.cu:44-48 (2-D input): BF16 input, weight and output.
  const cudaError_t status = flashinfer::norm::RMSNorm<__nv_bfloat16>(
      static_cast<__nv_bfloat16 *>(const_cast<void *>(in)),
      static_cast<__nv_bfloat16 *>(const_cast<void *>(weight)), static_cast<__nv_bfloat16 *>(out),
      rows, hidden, stride_in, stride_out, static_cast<float>(eps), enable_pdl != 0,
      static_cast<cudaStream_t>(stream));
  return launch_status(status);
}

#endif  // HY4F_VIT_PART_NORM

#ifdef HY4F_VIT_PART_ACT

#include <flashinfer/activation.cuh>

#ifndef HY4F_VIT_GELU_DEF
#error "HY4F_VIT_GELU_DEF must name the header generated from flashinfer/jit/activation.py"
#endif
#ifndef HY4F_VIT_GELU_DEF_SHA256
#error "HY4F_VIT_GELU_DEF_SHA256 must give the generated header's sha256"
#endif
#ifndef HY4F_VIT_FLASHINFER_IDENTITY
#error "HY4F_VIT_FLASHINFER_IDENTITY must give FlashInfer's version and commit"
#endif

// The generated module's prologue (jit/activation.py:26-36): the namespace, then the activation's
// definition (FlashInfer's gelu_def_cu_str, verbatim).
using namespace flashinfer;

#include HY4F_VIT_GELU_DEF

namespace {

// The host function of FlashInfer's generated gelu_and_mul module (jit/activation.py:38-129, the
// template rendered with act_func_name = gelu), for BF16, with raw pointers in place of the
// TensorViews and the SM count passed in (the module reads it with cudaDeviceGetAttribute,
// jit/activation.py:43-49). The dispatch and the launch rules are FlashInfer's, line for line.
cudaError_t gelu_and_mul_bf16(__nv_bfloat16 *out, const __nv_bfloat16 *input, int64_t num_tokens,
                              int d, uint32_t num_sms, bool enable_pdl, cudaStream_t stream) {
  using c_type = __nv_bfloat16;
  cudaLaunchConfig_t config;
  config.gridDim = num_tokens;
  config.dynamicSmemBytes = 0;
  config.stream = stream;
  cudaLaunchAttribute attrs[1];
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = enable_pdl;
  config.numAttrs = 1;
  config.attrs = attrs;

  auto launch = [&](auto vec_size_tag) {
    constexpr uint32_t vec_size = decltype(vec_size_tag)::value;
    // jit/activation.py:74-91: the 256 block cap and the split / unroll rule for few rows.
    config.blockDim = std::min(d / vec_size, 256U);
    const uint32_t block_size = config.blockDim.x;
    const uint32_t num_vecs = d / vec_size;
    uint32_t split = 1;
    bool unroll = false;
    if (num_vecs > 0 && num_tokens > 0 && num_tokens < 2 * num_sms) {
      const uint32_t rows = static_cast<uint32_t>(num_tokens);
      const uint32_t spread = 2 * num_sms / rows;
      const uint32_t fit = std::min(ceil_div(num_vecs, 2 * block_size), 4 * num_sms / rows);
      split = std::min(std::max(spread, fit), ceil_div(num_vecs, block_size));
      unroll = ceil_div(num_vecs, block_size * split) >= 2;
    }
    // jit/activation.py:92-105.
    if (split == 1 && !unroll) {
      auto kernel = flashinfer::activation::act_and_mul_kernel<c_type, gelu, vec_size>;
      cudaLaunchKernelEx(&config, kernel, out, const_cast<c_type *>(input), d);
      return;
    }
    config.gridDim = static_cast<uint32_t>(num_tokens * split);
    auto kernel = unroll ? flashinfer::activation::act_and_mul_split_kernel<c_type, gelu, vec_size, 2>
                         : flashinfer::activation::act_and_mul_split_kernel<c_type, gelu, vec_size, 1>;
    cudaLaunchKernelEx(&config, kernel, out, const_cast<c_type *>(input), d, split);
  };

  // jit/activation.py:113-122: the widest vector that divides d.
  constexpr uint32_t max_vec_size = 16 / sizeof(c_type);
  if (d % max_vec_size == 0) {
    launch(std::integral_constant<uint32_t, max_vec_size>{});
  } else if (d % 4 == 0) {
    launch(std::integral_constant<uint32_t, 4>{});
  } else if (d % 2 == 0) {
    launch(std::integral_constant<uint32_t, 2>{});
  } else {
    launch(std::integral_constant<uint32_t, 1>{});
  }
  // jit/activation.py:124.
  return cudaGetLastError();
}

}  // namespace

extern "C" int hy4f_vit_gelu_and_mul(void *out, const void *in, int64_t rows, int32_t d,
                                    int32_t sm_count, int32_t enable_pdl, void *stream) {
  if (!out || !in || rows <= 0 || d <= 0 || sm_count <= 0 ||
      (enable_pdl != 0 && enable_pdl != 1)) {
    return HY4F_VIT_NA_EINVAL;
  }
  // The grid is rows (times the split, at most 4 * sm_count / rows per row when rows are few):
  // keep it within gridDim.x.
  if (rows > INT32_MAX / 4 || static_cast<int64_t>(d) * 2 > INT32_MAX) return HY4F_VIT_NA_ESHAPE;
  // The widest vector (8 BF16, 16 bytes) is loaded from row * 2 d and d + row * 2 d and stored at
  // row * d (activation.cuh:40-55): the bases must be 16-byte aligned for it.
  if (!aligned16(out) || !aligned16(in)) return HY4F_VIT_NA_EALIGN;
  return static_cast<int>(gelu_and_mul_bf16(
      static_cast<__nv_bfloat16 *>(out), static_cast<const __nv_bfloat16 *>(in), rows, d,
      static_cast<uint32_t>(sm_count), enable_pdl != 0, static_cast<cudaStream_t>(stream)));
}

extern "C" const char *hy4f_vit_norm_act_identity(void) {
  return HY4F_VIT_FLASHINFER_IDENTITY " gelu_def_sha256=" HY4F_VIT_GELU_DEF_SHA256;
}

#endif  // HY4F_VIT_PART_ACT
