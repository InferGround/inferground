// SPDX-License-Identifier: Apache-2.0
// C++ internals of vit_fmha_fi.cu for its CPU check (vit_fmha_test.cu); not part of the C ABI and
// not exported from the library (the version script keeps only hy4f_vit_*). Includes FlashInfer's
// parameter types from the flashinfer-python wheel the build compiles against, and not its runner:
// fmhaRunner.cuh pulls in lse.cuh, which defines a kernel (ComputeLSEFromMDKernel) that may be
// compiled into one translation unit only, vit_fmha_fi.cu.
#ifndef HY4F_VIT_FMHA_FI_H
#define HY4F_VIT_FMHA_FI_H

#include <string>

#include <flashinfer/math.cuh>
#include <flashinfer/trtllm/fmha/fmhaRunnerParams.h>
#include <flashinfer/trtllm/fmha/kernelParams.h>
#include "flashInferMetaInfo.h"

#include "vit_fmha.h"

namespace hy4f_vit_fmha_detail {

// The runner parameters of one problem: those of FlashInfer's own ragged launcher
// (csrc/trtllm_fmha_kernel_launcher.cu, trtllm_ragged_attention_launcher) with the packed QKV
// layout, the given scheduler and mask (the library runs TileScheduler::Static and
// TrtllmGenAttentionMaskType::Dense), no LSE, no sinks, no multi-CTA KV.
TllmGenFmhaRunnerParams runner_params(const hy4f_vit_fmha_problem& p, TileScheduler scheduler,
                                      TrtllmGenAttentionMaskType mask);

// The path hy4f_vit_fmha_run takes after its argument checks: FlashInfer's isSupportedWithInfo
// and run for `r`, exceptions caught, a refused cubin request reported as HY4F_VIT_FMHA_ECUBIN.
int launch(hy4f_vit_fmha* f, const TllmGenFmhaRunnerParams& r);

// FlashInfer's metadata row of HY4F_VIT_FMHA_KERNEL (nullptr when its table has none).
const tensorrt_llm::kernels::TllmGenFmhaKernelMetaInfo* meta_row();

// Cubin requests the supply has refused so far (any name or sha256 but HY4F_VIT_FMHA_KERNEL's), and
// the name of the last one.
unsigned cubin_refusals();
std::string last_refused_request();

// The cubin request name FlashInfer forms for HY4F_VIT_FMHA_KERNEL (fmhaKernels.cuh, loadKernel).
std::string cubin_request_name();

}  // namespace hy4f_vit_fmha_detail

#endif
