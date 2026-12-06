// SPDX-License-Identifier: Apache-2.0
// The original SGLang kernel, with the same SM100a PDL and precise-math flags
// as the row-dynamic HashTopK TVM JIT, including for M8192 eager prefill.
#include "native-megamoe-abi.h"
#include <deepseek_v4/hash_topk.cuh>
#include <tvm/ffi/extra/c_env_api.h>

#include <stdexcept>

namespace {
DLTensor borrow(const ds_mm_tensor& owner, DLDataType dtype, int32_t device) {
    return {owner.data, {kDLCUDA, device}, owner.ndim, dtype,
            const_cast<int64_t*>(owner.sizes), const_cast<int64_t*>(owner.strides), 0};
}
}  // namespace

void ds_mm_run_full_prefill_hash(const ds_mm_tensor& logits, const ds_mm_tensor& tokens,
                                const ds_mm_tensor& table, const ds_mm_tensor& weights,
                                const ds_mm_tensor& ids, float scale, int32_t device,
                                void* stream) {
    const auto logits_view = borrow(logits, {kDLFloat, 32, 1}, device);
    const auto token_view = borrow(tokens, {kDLInt, 64, 1}, device);
    const auto table_view = borrow(table, {kDLInt, 32, 1}, device);
    const auto weights_view = borrow(weights, {kDLFloat, 32, 1}, device);
    const auto ids_view = borrow(ids, {kDLInt, 32, 1}, device);
    TVMFFIStreamHandle prior = nullptr;
    if (TVMFFIEnvSetStream(kDLCUDA, device, stream, &prior))
        throw std::runtime_error("Set pinned SGLang HashTopK CUDA stream");
    try {
        sglang::HashTopKKernel<sglang::act_sqrt_softplus, true>::run(
            &logits_view, &token_view, &table_view, &weights_view, &ids_view, scale);
    } catch (...) {
        TVMFFIEnvSetStream(kDLCUDA, device, prior, nullptr);
        throw;
    }
    if (TVMFFIEnvSetStream(kDLCUDA, device, prior, nullptr))
        throw std::runtime_error("Restore pinned SGLang HashTopK CUDA stream");
}
