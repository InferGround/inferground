// SPDX-License-Identifier: Apache-2.0
// R2 D-4a: SGLang 297e54fd's compressor plan kernels (csrc/deepseek_v4/c_plan.cuh,
// GPU-input path) launched on caller-owned plan buffers. SGLang's own host
// wrapper allocates fresh plan tensors on every call; the device code and launch
// shapes here are SGLang's, only the allocation moved to the caller so a captured
// graph replays into fixed addresses.
#ifndef DS_PRO_VERIFY_COMPRESS_PLAN_H
#define DS_PRO_VERIFY_COMPRESS_PLAN_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

// All pointers are device pointers. Dtypes follow c_plan.cuh: RID_T = int64,
// R2T_T = int32, F2S_T = int64, IDX_T = int64.
typedef struct {
    void* compress_plan;              // [num_q_tokens] x 16 B (CompressPlan)
    void* write_plan;                 // [num_q_tokens] x 8 B (WritePlan)
    const int64_t* req_pool_indices;  // [batch_size]
    const int32_t* req_to_token;      // [num_reqs, req_to_token_stride]
    int64_t req_to_token_stride;
    const int64_t* full_to_state;     // [num_full_slots]
    const int64_t* seq_lens;          // [batch_size]
    const int64_t* extend_lens;       // [batch_size]
    uint32_t batch_size;
    uint32_t num_q_tokens;            // padded token count (graph bucket)
    int32_t compress_ratio;           // 4 or 128
    int32_t swa_page_size;
    int32_t ring_size;
    int32_t use_req_ring;
} ds_pro_cplan_prefill_args;

typedef struct {
    void* decode_plan;                // [batch_size] x 16 B (DecodePlan)
    const int64_t* req_pool_indices;
    const int32_t* req_to_token;
    int64_t req_to_token_stride;
    const int64_t* full_to_state;
    const int64_t* seq_lens;
    uint32_t batch_size;
    int32_t compress_ratio;
    int32_t swa_page_size;
    int32_t ring_size;
    int32_t use_req_ring;
} ds_pro_cplan_decode_args;

const char* ds_pro_cplan_last_error(void);
// Enqueue-only and capturable: plan_compress_prefill_kernel0 <<<1, 1024>>> then
// plan_compress_prefill_kernel_1 <<<ceil(num_q_tokens / 256), 256>>>.
int ds_pro_cplan_prefill(const ds_pro_cplan_prefill_args*, void* stream);
// plan_compress_decode_kernel <<<ceil(batch_size / 256), 256>>>.
int ds_pro_cplan_decode(const ds_pro_cplan_decode_args*, void* stream);
// Trailing positions the write plan keeps resident (same formula as SGLang).
int32_t ds_pro_cplan_mtp_pad(int32_t compress_ratio, int32_t ring_size);
#ifdef __cplusplus
}
#endif
#endif
