// SPDX-License-Identifier: Apache-2.0
// Hy4f stage A kernel group: the host launch wrapper of four
// Triton cubins compiled ahead of time from upstream SGLang (by an internal build script):
//   ihc_pre_stage1  _hy4_ihc_pre_stage1        grid (rows, 24), 256 threads, 128 B shared
//   ihc_pre_stage2  _hy4_ihc_pre_stage2        grid (rows, 6),  128 threads
//   ihc_post        _hy4_ihc_post_kernel       grid (rows, 6),  128 threads
//   sigmoid_mul     _fused_sigmoid_mul_kernel  grid (rows, 16), 128 threads, PDL launch
// Host code only: driver API module loading and cuLaunchKernelEx with the launch layout of the
// export manifest (the runtime parameters in order, then Triton's global and profile scratch
// pointers, both NULL). The kernels were specialized for 16-byte aligned pointers.
#ifndef HY4F_STAGE_A_H
#define HY4F_STAGE_A_H

#include <stdint.h>

#define HY4F_STAGE_A_ABI 1
#define HY4F_STAGE_A_MAX_ROWS 4096
#define HY4F_STAGE_A_HC_MULT 4
#define HY4F_STAGE_A_HIDDEN 6144
#define HY4F_STAGE_A_NSPLIT 24
#define HY4F_STAGE_A_PART_STRIDE 9
#define HY4F_STAGE_A_GATE_WIDTH 16384

/* Every entry returns 0 on success, a negative refusal below (nothing loaded or launched), or the
 * positive CUresult of the driver call that failed. hy4f_stage_a_last_error() names the cause. */
enum hy4f_stage_a_status {
    HY4F_STAGE_A_OK = 0,
    HY4F_STAGE_A_E_ARGUMENT = -1, /* a null handle or output slot, or a relative or too long directory */
    HY4F_STAGE_A_E_ROWS = -2,     /* rows outside 1..HY4F_STAGE_A_MAX_ROWS */
    HY4F_STAGE_A_E_NULL = -3,     /* a null device pointer */
    HY4F_STAGE_A_E_ALIGN = -4,    /* a device pointer that is not 16-byte aligned */
    HY4F_STAGE_A_E_STREAM = -5,   /* a null stream (the legacy default stream is refused) */
    HY4F_STAGE_A_E_OVERLAP = -6,  /* an output overlapping another operand (beyond the allowed in-place forms) */
    HY4F_STAGE_A_E_FILE = -7,     /* a cubin missing, not a regular file, unreadable or of another size */
    HY4F_STAGE_A_E_IMAGE = -8,    /* a cubin whose bytes are not the pinned image (fnv1a64) */
    HY4F_STAGE_A_E_KERNEL = -9,   /* a loaded kernel that cannot run its pinned block size */
};

struct hy4f_stage_a;

int hy4f_stage_a_abi(void);
int hy4f_stage_a_max_rows(void);

/* Loads <directory>/{ihc_pre_stage1,ihc_pre_stage2,ihc_post,sigmoid_mul}.cubin into the current
 * context. Each file must be a regular file (no symbolic link) of the pinned size whose bytes have
 * the pinned fnv1a64; the bytes checked are the bytes loaded. */
int hy4f_stage_a_open(const char *directory, struct hy4f_stage_a **out);

/* Unloads the modules. The caller guarantees that no launch of them is pending or captured. */
void hy4f_stage_a_close(struct hy4f_stage_a *owner);

/* SGLang's fused_hy4_ihc_pre, per-token path (stage 1, then stage 2 on the same stream):
 * x [rows, 4, 6144] BF16, hc_fn [8, 24576] F32, hc_scale [2] F32, hc_base [8] F32, part the
 * [rows, 24, 9] F32 workspace, y [rows, 6144] BF16 and post [rows, 4] F32 written. The outputs
 * (part, y, post) overlap neither each other nor an input. */
int hy4f_stage_a_ihc_pre(const struct hy4f_stage_a *owner, void *stream, const void *x, const void *hc_fn,
                        const void *hc_scale, const void *hc_base, void *part, void *y, void *post, int rows);

/* SGLang's fused_hy4_ihc_post: output [rows, 6144] BF16 (the sublayer output), residual
 * [rows, 4, 6144] BF16, post [rows, 4] F32; y [rows, 4, 6144] BF16 written, y[t, m] =
 * post[t, m] * output[t] + residual[t, m]. y is residual itself (in place) or overlaps nothing. */
int hy4f_stage_a_ihc_post(const struct hy4f_stage_a *owner, void *stream, const void *output,
                         const void *residual, const void *post, void *y, int rows);

/* SGLang's fused_sigmoid_mul (no quantization, sigmoid not rounded): out [rows, 16384] BF16 =
 * attn * sigmoid(gate), attn and gate [rows, 16384] BF16, gate contiguous (row and head strides
 * 16384, the flat path). out is attn itself (in place) or overlaps nothing. Launched with
 * programmatic stream serialization (the kernel waits on griddepcontrol). */
int hy4f_stage_a_sigmoid_mul(const struct hy4f_stage_a *owner, void *stream, void *out, const void *attn,
                            const void *gate, int rows);

/* The calling thread's text for its last refusal or failure ("" after a success). */
const char *hy4f_stage_a_last_error(void);

#endif
