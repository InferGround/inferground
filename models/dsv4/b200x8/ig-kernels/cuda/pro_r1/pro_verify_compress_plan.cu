// SPDX-License-Identifier: Apache-2.0
// R2 D-4a: binds SGLang 297e54fd's compressor plan kernels to caller buffers.
// The kernels, plan structs and LaunchKernel come from SGLang's own headers;
// the host bodies below transcribe plan_compress_prefill's GPU-input path and
// plan_compress_decode with ffi::empty replaced by the caller's buffers.
#include <deepseek_v4/c_plan.cuh>

#include "pro_verify_compress_plan.h"

#include <exception>
#include <limits>
#include <string>

namespace {

thread_local std::string g_last_error;

int fail(const char* message) {
    g_last_error = message;
    return 1;
}

int32_t mtp_pad_of(int32_t compress_ratio, int32_t ring_size) {
    const bool is_overlap = compress_ratio == 4;
    const int32_t window_size = compress_ratio * (is_overlap ? 2 : 1);
    return ring_size > window_size ? ring_size - window_size + 2 : 0;
}

}  // namespace

extern "C" const char* ds_pro_cplan_last_error(void) { return g_last_error.c_str(); }

extern "C" int32_t ds_pro_cplan_mtp_pad(int32_t compress_ratio, int32_t ring_size) {
    return mtp_pad_of(compress_ratio, ring_size);
}

extern "C" int ds_pro_cplan_prefill(const ds_pro_cplan_prefill_args* a, void* stream) {
    using namespace sglang::host::compress;
    using sglang::host::LaunchKernel;
    using sglang::host::div_ceil;
    if (a == nullptr) return fail("null arguments");
    constexpr auto kMaxTokens = static_cast<uint32_t>(std::numeric_limits<uint16_t>::max()) + 1;
    if (a->compress_ratio != 4 && a->compress_ratio != 128) return fail("compress_ratio must be 4 or 128");
    if (a->use_req_ring && a->compress_ratio != 4) return fail("use_req_ring needs compress_ratio 4");
    if (!(a->batch_size < kMaxTokens && a->batch_size <= a->num_q_tokens && a->num_q_tokens <= kMaxTokens))
        return fail("batch_size / num_q_tokens out of range");
    if (a->ring_size <= 0 || a->swa_page_size % a->ring_size != 0 || a->ring_size % a->compress_ratio != 0)
        return fail("need swa_page_size % ring_size == 0 and ring_size % compress_ratio == 0");
    if (a->batch_size > kMaxPrefillBatchSize) return fail("GPU plan supports batch size up to 1024");
    try {
        const auto s = static_cast<cudaStream_t>(stream);
        const auto plan_c = static_cast<PlanC*>(a->compress_plan);
        const auto plan_w = static_cast<PlanW*>(a->write_plan);
        const auto params0 = Prefill0Params{
            .plan_c = plan_c,
            .plan_w = plan_w,
            .seq_lens_ptr = a->seq_lens,
            .extend_lens_ptr = a->extend_lens,
            .batch_size = a->batch_size,
            .num_q_tokens = a->num_q_tokens,
            .compress_ratio = a->compress_ratio,
            .swa_page_size = a->swa_page_size,
            .mtp_pad = mtp_pad_of(a->compress_ratio, a->ring_size),
            .use_req_ring = a->use_req_ring != 0,
        };
        LaunchKernel(1, kMaxPrefillBatchSize, s)(plan_compress_prefill_kernel0, params0);
        const auto params1 = Prefill1Params{
            .plan_c = plan_c,
            .plan_w = plan_w,
            .rid_ptr = a->req_pool_indices,
            .r2t_ptr = a->req_to_token,
            .f2s_ptr = a->full_to_state,
            .stride_r2t = a->req_to_token_stride,
            .num_c = a->num_q_tokens,
            .num_w = a->num_q_tokens,
            .num_c_padded = a->num_q_tokens,
            .num_w_padded = a->num_q_tokens,
            .num_work = a->num_q_tokens,
            .swa_page_size = a->swa_page_size,
            .ring_size = a->ring_size,
            .compress_ratio = a->compress_ratio,
            .use_req_ring = a->use_req_ring != 0,
        };
        LaunchKernel(div_ceil(params1.num_work, 256u), 256, s)(plan_compress_prefill_kernel_1, params1);
    } catch (const std::exception& e) {
        return fail(e.what());
    }
    return 0;
}

extern "C" int ds_pro_cplan_decode(const ds_pro_cplan_decode_args* a, void* stream) {
    using namespace sglang::host::compress;
    using sglang::host::LaunchKernel;
    using sglang::host::div_ceil;
    if (a == nullptr) return fail("null arguments");
    if (a->use_req_ring && a->compress_ratio != 4) return fail("use_req_ring needs compress_ratio 4");
    try {
        const auto params = DecodeParams{
            .plan_d = static_cast<PlanD*>(a->decode_plan),
            .rid_ptr = a->req_pool_indices,
            .r2t_ptr = a->req_to_token,
            .f2s_ptr = a->full_to_state,
            .seq_ptr = a->seq_lens,
            .stride_r2t = a->req_to_token_stride,
            .batch_size = a->batch_size,
            .swa_page_size = a->swa_page_size,
            .ring_size = a->ring_size,
            .compress_ratio = a->compress_ratio,
            .use_req_ring = a->use_req_ring != 0,
        };
        LaunchKernel(div_ceil(a->batch_size, 256u), 256, static_cast<cudaStream_t>(stream))(
            plan_compress_decode_kernel, params);
    } catch (const std::exception& e) {
        return fail(e.what());
    }
    return 0;
}
