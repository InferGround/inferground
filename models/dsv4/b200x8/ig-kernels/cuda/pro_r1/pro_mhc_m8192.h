// SPDX-License-Identifier: Apache-2.0
#ifndef DS_PRO_MHC_M8192_H
#define DS_PRO_MHC_M8192_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct ig_pro_mhc_m8192_plan ig_pro_mhc_m8192_plan;
typedef struct { void* data; uint64_t bytes; } ig_pro_mhc_m8192_span;
typedef struct {
    ig_pro_mhc_m8192_span function_f32, scale_f32, base_f32, learned_norm_bf16;
} ig_pro_mhc_m8192_weights;
typedef struct {
    ig_pro_mhc_m8192_span partial_mix_f32, partial_squares_f32, next_post_f32,
        next_comb_f32, hidden_bf16;
} ig_pro_mhc_m8192_destinations;
typedef struct {
    ig_pro_mhc_m8192_span previous_comb_f32, previous_residual_bf16, previous_post_f32, branch_bf16;
} ig_pro_mhc_m8192_post_inputs;

const char* ds_pro_mhc_m8192_last_error(void);
// Verify the runtime, AOT modules, and exact DeepGEMM cubin before open.
int ds_pro_mhc_m8192_open(ig_pro_mhc_m8192_plan**, int device, const char* tvm_runtime,
                         const char* post_dso, const char* pre_dso,
                         const void* dg_cubin, uint64_t dg_bytes);
// The same plan for `rows` rows: 8192 (as ds_pro_mhc_m8192_open) or a varlen prefill
// bucket (256, 512, 1024, 2048, 4096) with its own split count and prenorm cubin.
int ds_pro_mhc_m8192_open_rows(ig_pro_mhc_m8192_plan**, uint32_t rows, int device,
                              const char* tvm_runtime, const char* post_dso, const char* pre_dso,
                              const void* dg_cubin, uint64_t dg_bytes);
// Enqueue-only. Keep spans resident until the stream drains. The plan binds one
// eager CUDA stream and also accepts the owner's CU_STREAM_PER_THREAD.
int ds_pro_mhc_m8192_pre(ig_pro_mhc_m8192_plan*, const ig_pro_mhc_m8192_weights*,
                         const ig_pro_mhc_m8192_span* residual,
                         const ig_pro_mhc_m8192_destinations*, void* stream);
int ds_pro_mhc_m8192_post_pre(ig_pro_mhc_m8192_plan*, const ig_pro_mhc_m8192_weights*,
                              const ig_pro_mhc_m8192_post_inputs*,
                              const ig_pro_mhc_m8192_span* updated_residual,
                              const ig_pro_mhc_m8192_destinations*, void* stream);
// Terminal post on the same stream, with no next-layer controls or workspace.
int ds_pro_mhc_m8192_post(ig_pro_mhc_m8192_plan*, const ig_pro_mhc_m8192_post_inputs*,
                          const ig_pro_mhc_m8192_span* updated_residual, void* stream);
// Drains the bound stream, including after a partial launch failure.
void ds_pro_mhc_m8192_close(ig_pro_mhc_m8192_plan*);
#ifdef __cplusplus
}
#endif
#endif
