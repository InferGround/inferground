// SPDX-License-Identifier: Apache-2.0
#ifndef DS_PRO_Q_LORA_RMSNORM_M8192_H
#define DS_PRO_Q_LORA_RMSNORM_M8192_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ig_pro_q_lora_rmsnorm_m8192_plan ig_pro_q_lora_rmsnorm_m8192_plan;

const char* ig_pro_q_lora_rmsnorm_m8192_last_error(void);

// The caller verifies all three ELF hashes before open. The owner is the
// current B200 primary CUDA context and its host thread.
int ig_pro_q_lora_rmsnorm_m8192_open(ig_pro_q_lora_rmsnorm_m8192_plan**, int device,
                                    const char* tvm_ffi, const char* cute_runtime,
                                    const char* kernel);

// Read Q columns [0,1536) of a [8192,2048] BF16 owner and a [1536] BF16
// weight. Write compact [8192,1536] BF16. This eager prefill leaf accepts
// an explicit owner stream or CU_STREAM_PER_THREAD and enqueues only.
// Keep allocations alive until the stream drains. A plan binds one stream.
int ig_pro_q_lora_rmsnorm_m8192_enqueue(ig_pro_q_lora_rmsnorm_m8192_plan*, const void* qkv,
                                       uint64_t qkv_bytes, const void* weight,
                                       uint64_t weight_bytes, void* output,
                                       uint64_t output_bytes, void* stream);

// Call on the owning thread after all stream work has drained.
void ig_pro_q_lora_rmsnorm_m8192_close(ig_pro_q_lora_rmsnorm_m8192_plan*);

#ifdef __cplusplus
}
#endif
#endif
