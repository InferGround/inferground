/* d41f_permute_qb_vendor.cu - the device body of d41f_permute_q_b_proj
 * (the q_b half of FlashMLA's load-time layout recipe).
 *
 * Contract: csrc/d41f_abi_permute.h. This file is compiled by build.rs's
 * FlashMLA branch (nvcc, the vendor include paths, DS41F_WITH_FLASHMLA=1), and
 * that branch also compiles the vendor kernel object
 * `permute_q_b_proj/kernel.cu`. Together they are the ONLY definition of
 * `d41f_permute_q_b_proj` and `d41f_permute_q_b_proj_dispatch_kind` in this
 * build; csrc/permute_qb_ops.cpp sees `-DD41F_PERMUTE_QB_DEVICE=1` and defines
 * neither.
 *
 * The arithmetic is the vendor kernel's, not a copy of it: this file only
 * validates the descriptors through the shared gate and fills the kernel's
 * `Params`, so the vendor's index expression
 * (`(d % 16) + h * 16 + (d/16) * (h_q*16)`, kernel.cu:25-27) and its row/word
 * copies are the bytes the entry produces. The host oracle in
 * csrc/permute_qb_ops.cpp is the baseline those bytes must equal.
 */

#include <cuda_runtime.h>

#include <cstdint>

#include "cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/permute_q_b_proj/kernel.h"
#include "d41f_abi.h"
#include "d41f_abi_permute.h"
#include "d41f_internal.h"

namespace pq = sm100::prefill::fused_norm_rope_attn_rope_cast_fwd::permute_q_b_proj;

extern "C" int32_t d41f_permute_q_b_proj(const d41f_tensor *weight, const d41f_tensor *scale,
                                         d41f_tensor *weight_out, d41f_tensor *scale_out,
                                         int32_t h_q, int32_t d_q, void *stream) {
    int64_t rows = 0;
    int64_t words = 0;
    const int32_t status = d41f_int_permute_q_b_proj_validate(
        weight, scale, weight_out, scale_out, h_q, d_q, &rows, &words);
    if (status != D41F_OK) {
        return status;
    }
    const int64_t q_lora = weight->shape[1];
    const int64_t gran = q_lora / (4 * words);

    pq::Params params = {
        static_cast<uint32_t>(h_q),
        static_cast<uint32_t>(d_q),
        static_cast<uint32_t>(q_lora),
        static_cast<uint32_t>(gran),
        static_cast<fp8_e4m3 *>(weight->data),
        static_cast<uint64_t>(weight->stride[0]),
        static_cast<int32_t *>(scale->data),
        static_cast<uint64_t>(scale->stride[1]),
        static_cast<fp8_e4m3 *>(weight_out->data),
        static_cast<uint64_t>(weight_out->stride[0]),
        static_cast<int32_t *>(scale_out->data),
        static_cast<uint64_t>(scale_out->stride[1]),
        static_cast<cudaStream_t>(stream),
    };
    pq::run_permute_q_b_proj_kernel(params);
    return D41F_OK;
}

extern "C" int32_t d41f_permute_q_b_proj_dispatch_kind(void) { return 1; }
