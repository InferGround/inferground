// SPDX-License-Identifier: Apache-2.0
// R2 D-4a: SGLang's large-batch mHC boundary for the 64-row MTP verify graph
// (TileLang mhc_post + DeepGEMM tf32 hc prenorm with 112 splits + TileLang
// mhc_pre_big_fuse_with_norm), the path SGLang 297e54fd selects above 32
// tokens (kernels/ops/layernorm/mhc.py: mhc_fused_post_pre / mhc_pre).
// All device code is SGLang's own cached build; this file only binds it.
#ifndef DS_PRO_MHC_VERIFY64_H
#define DS_PRO_MHC_VERIFY64_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct ig_pro_mhc_v64_plan ig_pro_mhc_v64_plan;
typedef struct { void* data; uint64_t bytes; } ig_pro_mhc_v64_span;
typedef struct {
    ig_pro_mhc_v64_span function_f32, scale_f32, base_f32, learned_norm_bf16;
} ig_pro_mhc_v64_weights;
// partial_mix_f32: [112, 64, 24]; partial_squares_f32: [112, 64].
typedef struct {
    ig_pro_mhc_v64_span partial_mix_f32, partial_squares_f32, next_post_f32,
        next_comb_f32, hidden_bf16;
} ig_pro_mhc_v64_destinations;
typedef struct {
    ig_pro_mhc_v64_span previous_comb_f32, previous_residual_bf16, previous_post_f32, branch_bf16;
} ig_pro_mhc_v64_post_inputs;

const char* ds_pro_mhc_v64_last_error(void);
// Load the TVM runtime, both TileLang modules and the DeepGEMM cubin.
int ds_pro_mhc_v64_open(ig_pro_mhc_v64_plan**, int device, const char* tvm_runtime,
                        const char* post_dso, const char* pre_dso,
                        const void* dg_cubin, uint64_t dg_bytes);
// R3 9.38: the same boundary at `rows` 64 (112 splits) or 128 (74 splits, the four-lane verify
// graph); the pre module and the cubin are the ones SGLang built for that split count. Span
// extents and the partial shapes above scale with rows and splits.
int ig_pro_mhc_v64_open_rows(ig_pro_mhc_v64_plan**, uint32_t rows, int device, const char* tvm_runtime,
                             const char* post_dso, const char* pre_dso,
                             const void* dg_cubin, uint64_t dg_bytes);
// Enqueue-only and capturable. Keep spans resident while any captured graph
// that recorded them can replay.
int ds_pro_mhc_v64_pre(ig_pro_mhc_v64_plan*, const ig_pro_mhc_v64_weights*,
                       const ig_pro_mhc_v64_span* residual,
                       const ig_pro_mhc_v64_destinations*, void* stream);
int ds_pro_mhc_v64_post_pre(ig_pro_mhc_v64_plan*, const ig_pro_mhc_v64_weights*,
                            const ig_pro_mhc_v64_post_inputs*,
                            const ig_pro_mhc_v64_span* updated_residual,
                            const ig_pro_mhc_v64_destinations*, void* stream);
int ds_pro_mhc_v64_post(ig_pro_mhc_v64_plan*, const ig_pro_mhc_v64_post_inputs*,
                        const ig_pro_mhc_v64_span* updated_residual, void* stream);
void ds_pro_mhc_v64_close(ig_pro_mhc_v64_plan*);
#ifdef __cplusplus
}
#endif
#endif
