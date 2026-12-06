/* d41f_abi_topk_dev.h - the device top-k, a separate symbol from d41f_topk_f32
 * (S5 decode chain, D4 prerequisite).
 *
 * Why a second entry
 * ------------------
 * `d41f_topk_f32` is a host-oracle entry (`csrc/d41f_shim.cpp`) whose callers
 * pass host buffers (the block selection and the token selection both build
 * their inputs on the CPU). A device body under the same name would read that
 * host memory on the device, which is a SIGSEGV rather than a status code. This
 * entry is the device-buffer variant: the same arithmetic, the same tie rule,
 * but its callers pass device tensors only.
 *
 * Semantics (the host oracle's, verbatim)
 * ---------------------------------------
 * k strictly-greater scans over the row, lower index on an exact tie, the used
 * set carried across scans. `values[t]`/`indices[t]` are scan t's winner, so the
 * output is ordered by value (descending) and is the same selection the oracle
 * makes, bit for bit.
 *
 * Descriptor contract: scores/values/indices are 1-D; `indices` is i32;
 * `k > 0` and `k <= n`; `values` and `indices` hold exactly k elements. All
 * three may be strided (`stride[0] >= 1`).
 *
 * Two bodies, one per build: the oracle here and the kernel in
 * csrc/cuda/topk_dev_cuda.cu.
 */
#ifndef D41F_ABI_TOPK_DEV_H
#define D41F_ABI_TOPK_DEV_H

#include "d41f_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

int32_t d41f_topk_f32_device(const d41f_tensor *scores, d41f_tensor *values,
                             d41f_tensor *indices, int32_t k, void *stream);

/* The shared gate both bodies run first. */
int32_t d41f_int_topk_f32_device_validate(const d41f_tensor *scores, const d41f_tensor *values,
                                          const d41f_tensor *indices, int32_t k);

/* 1 when the compiled device body is linked, 0 for the host oracle build. */
int32_t d41f_topk_f32_device_dispatch_kind(void);

#ifdef __cplusplus
}
#endif

#endif /* D41F_ABI_TOPK_DEV_H */
