/* dense_gemv_cabi.h - C ABI for the batched dense GEMV fp4 tensor-core path.
 *
 * Cell-4 step D2a. Mirrors the DeepGEMM C ABI pattern: a standalone shared
 * library built by scripts/dsv4/dense-gemv-build.sh (cutlass headers, CUDA 13,
 * sm_100a), linked only when IG_DENSE_FP8=1. The default build carries zero
 * symbols from this file.
 *
 * Semantics: y[b] = A[b] * x[b] for b in [0, batch), where A[b] is the
 * (out_dim x in_dim) row-major fp4 (e2m1) WEIGHT matrix with per-128-row /
 * per-64-K block e4m3 scale factors, and x[b] is the (in_dim) fp4 activation
 * with its own block scales. All batch members share BOTH in_dim and out_dim.
 * This is the cutlass GemvBlockScaled form (examples/91_fp4_gemv) with a
 * plain-f32 epilogue: `out` receives f32 rows, never packed fp4.
 *
 * Buffer layouts (dense_gemv_quant.cu produces exactly these):
 *   out:      float [batch * out_dim] (row-major, batch-major)
 *   w:        packed fp4 weights, out_dim * in_dim / 2 bytes per member
 *   w_scale:  e4m3 scales in the kernel SFA layout, per member
 *             ceil(out_dim/128) * ceil(in_dim/64) * 512 bytes
 *   x:        packed fp4 activation, in_dim / 2 bytes per member
 *   x_scale:  e4m3 scales in the kernel SFB layout, per member
 *             ceil(in_dim/64) * 512 bytes
 */
#ifndef DSV4_DENSE_GEMV_CABI_H
#define DSV4_DENSE_GEMV_CABI_H

#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

/* out:       float [batch * out_dim] (row-major, batch-major)
 * w:         packed fp4 weights [batch * out_dim * in_dim / 2]
 * w_scale:   e4m3 block scales for w (kernel SFA layout, see above)
 * x:         packed fp4 activation [batch * in_dim / 2]
 * x_scale:   e4m3 block scales for x (kernel SFB layout, see above)
 * in_dim:    K extent
 * out_dim:   M extent (rows per projection; identical for all members)
 * batch:     number of same-(K, N) projections packed together (1..8)
 * Returns 0 on success, nonzero on argument/launch failure (fail-loud).
 */
int ig_dense_gemv_fp4_batched(float *out, const void *w, const void *w_scale,
                              const void *x, const void *x_scale,
                              uint32_t in_dim, uint32_t out_dim, uint32_t batch);

/* Returns 1 when this binary can serve the batched GEMV path (linked with the
 * cutlass library and running on sm100), 0 otherwise. The engine checks this
 * before arming IG_DENSE_FP8. */
int ig_dense_gemv_fp4_available(void);

#ifdef __cplusplus
}
#endif

#endif /* DSV4_DENSE_GEMV_CABI_H */
