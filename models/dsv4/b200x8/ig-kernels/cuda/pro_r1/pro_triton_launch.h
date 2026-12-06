// SPDX-License-Identifier: Apache-2.0
// R2 D-4a: launches SGLang's Triton kernels from their pinned cubins through
// the CUDA driver API. The cubins are byte-identical to the SGLang 297e54fd
// baseline Triton cache (scripts/d4a/triton_aot.py receipts); this file only
// loads and launches them. Triton 3.8 appends two implicit pointer parameters
// (global_scratch, profile_scratch) after the runtime parameters; with zero
// scratch sizes they are passed as null, which this launcher does.
#ifndef DS_PRO_TRITON_LAUNCH_H
#define DS_PRO_TRITON_LAUNCH_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct ig_pro_triton_kernel ig_pro_triton_kernel;

const char* ds_pro_triton_last_error(void);
// Loads the cubin image on the current context of `device` and resolves the
// entry `name`. `shared_bytes` is the receipt's dynamic shared memory.
int ds_pro_triton_open(ig_pro_triton_kernel** out, int device, const void* cubin, uint64_t bytes,
                       const char* name, uint32_t shared_bytes);
// `params[i]` points at the value of runtime parameter i, in receipt order
// (pointers as 8-byte device addresses, ints at their ttir width). The two
// implicit scratch pointers are appended here. Enqueue-only and capturable.
int ds_pro_triton_launch(const ig_pro_triton_kernel*, const uint32_t grid[3], uint32_t block_x,
                         void* const* params, uint32_t count, void* stream);
void ds_pro_triton_close(ig_pro_triton_kernel*);
#ifdef __cplusplus
}
#endif
#endif
