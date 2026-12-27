// SPDX-License-Identifier: Apache-2.0
// Hy4f iHC candidate 3: hpc-ops' CUDA iHC
// (src/iHC/iHC.cu, compiled unchanged from its pinned source by an internal build script)
// behind an extern "C" host shell (ihc_hpc.cc). The shell is host code only: it checks the
// arguments, calls hpc::iHC::fuse_ihc_{pre,post,post_pre,head}_async with hc_mult 4, hidden 3072
// and no fused RMSNorm, then reads cudaGetLastError. It also defines hpc::get_sm_count (which
// hpc-ops defines in its torch-linked src/utils/utils.cc), so no torch is linked.
//
// Shapes (row-major, contiguous; rows = T):
//   x, residual, y (iHC streams)  [rows, 4, 3072] BF16
//   output, xa, y (pre), z, out   [rows, 3072] BF16
//   post, post_in, post_out       [rows, 4] F32
//   hc_fn                         [8, 24576] F32 (head: [4, 24576])
//   hc_scale                      [2] F32 (head: [1])
//   hc_base                       [8] F32 (head: [4])
//   scratch (post_pre)            [rows, 3, 9] F32 (hy4f_ihc_hpc_post_pre_scratch_bytes)
//
// post_pre runs one fixed path for every T: the two-stage launch (stage 1 over grid (3, rows)
// writing the per-chunk partial sums to scratch, stage 2 over rows). hpc-ops' torch entry takes
// that path for T < 2 x SM count and the single kernel above it; here a row's summation order
// never changes with T.
//
// Alignment, as the kernels access memory: BF16 operands, hc_fn, post (post) and post_in
// (post_pre) are read or written as 16-byte vectors and must be 16-byte aligned; hc_scale,
// hc_base, scratch, post (pre) and post_out are read or written as single floats and must be
// 4-byte aligned.
#ifndef HY4F_IHC_HPC_H
#define HY4F_IHC_HPC_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define HY4F_IHC_HPC_API __attribute__((visibility("default")))

#define HY4F_IHC_HPC_ABI 1
#define HY4F_IHC_HPC_MAX_ROWS 4096
#define HY4F_IHC_HPC_HC_MULT 4
#define HY4F_IHC_HPC_HIDDEN 3072
/* post_pre's stage 1 chunks: 3072 / (256 threads x 8 elements); each holds 2 x 4 dot products
 * and one square sum. */
#define HY4F_IHC_HPC_POST_PRE_CHUNKS 3
#define HY4F_IHC_HPC_SCRATCH_ROW_FLOATS (HY4F_IHC_HPC_POST_PRE_CHUNKS * (2 * HY4F_IHC_HPC_HC_MULT + 1))

/* Every launching entry returns 0 on success, a negative refusal below (nothing launched), or the
 * positive cudaError_t that cudaGetLastError returned after the launch (post: also the
 * cudaGetDevice / cudaDeviceGetAttribute error of the SM count query before it).
 * hy4f_ihc_hpc_last_error() names the cause. */
enum hy4f_ihc_hpc_status {
    HY4F_IHC_HPC_OK = 0,
    HY4F_IHC_HPC_E_ARGUMENT = -1, /* use_pdl not 0 or 1, or a non-finite norm_eps, hc_eps or magnitude */
    HY4F_IHC_HPC_E_ROWS = -2,     /* rows outside 1..HY4F_IHC_HPC_MAX_ROWS */
    HY4F_IHC_HPC_E_NULL = -3,     /* a null device pointer */
    HY4F_IHC_HPC_E_ALIGN = -4,    /* a device pointer not aligned as its kernel accesses it */
    HY4F_IHC_HPC_E_STREAM = -5,   /* a null stream, cudaStreamLegacy or cudaStreamPerThread */
    HY4F_IHC_HPC_E_OVERLAP = -6,  /* an output overlapping another operand (beyond the in-place forms) */
    HY4F_IHC_HPC_E_PENDING = -7,  /* a CUDA error already pending on the calling thread (left in place) */
};

HY4F_IHC_HPC_API int hy4f_ihc_hpc_abi(void);
HY4F_IHC_HPC_API int hy4f_ihc_hpc_max_rows(void);

/* Bytes of post_pre's scratch for rows (rows x 27 floats), or 0 for rows outside 1..max. */
HY4F_IHC_HPC_API size_t hy4f_ihc_hpc_post_pre_scratch_bytes(int rows);

/* fuse_ihc_pre_async: y[t] = sum_m pre[t, m] * x[t, m] and post[t] (magnitude * sigmoid + hc_eps).
 * Outputs y, post; they overlap neither each other nor an input. */
HY4F_IHC_HPC_API int hy4f_ihc_hpc_pre(void *stream, const void *x, const void *hc_fn, const void *hc_scale,
                                    const void *hc_base, void *y, void *post, int rows, float norm_eps,
                                    float hc_eps, float magnitude, int use_pdl);

/* fuse_ihc_post_async: y[t, m] = post[t, m] * output[t] + residual[t, m]. y is residual itself
 * (the same span, in place: each element is read and written by one thread) or overlaps nothing. */
HY4F_IHC_HPC_API int hy4f_ihc_hpc_post(void *stream, const void *output, const void *residual, const void *post,
                                     void *y, int rows, int use_pdl);

/* fuse_ihc_post_pre_async, two-stage path: y = post of (xa, residual, post_in), then pre of y:
 * z [rows, 3072] and post_out. scratch is written by stage 1 and read by stage 2. y may be
 * residual itself and post_out may be post_in itself (the same span: stage 1 reads them before it
 * writes y element by element, stage 2 writes post_out after stage 1 completed); every other
 * output overlaps nothing. */
HY4F_IHC_HPC_API int hy4f_ihc_hpc_post_pre(void *stream, const void *xa, const void *residual,
                                         const void *post_in, const void *hc_fn, const void *hc_scale,
                                         const void *hc_base, void *scratch, void *y, void *z, void *post_out,
                                         int rows, float norm_eps, float hc_eps, float magnitude, int use_pdl);

/* fuse_ihc_head_async: out[t] = sum_m (sigmoid(...) + hc_eps) * x[t, m] with hc_fn [4, 24576],
 * hc_scale [1], hc_base [4]. out overlaps no input. */
HY4F_IHC_HPC_API int hy4f_ihc_hpc_head(void *stream, const void *x, const void *hc_fn, const void *hc_scale,
                                     const void *hc_base, void *out, int rows, float norm_eps, float hc_eps,
                                     int use_pdl);

/* The calling thread's text for its last refusal or failure ("" after a success). */
HY4F_IHC_HPC_API const char *hy4f_ihc_hpc_last_error(void);

#ifdef __cplusplus
}
#endif

#endif
