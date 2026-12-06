/* d41f_abi_w4a_idx.h - index/metadata entries, group "idx".
 *
 * Upstream modules: swa_index.py, compute_seqlens_k_zos.py, kv_index_cat.py.
 * The host oracle (csrc/w4a_idx_ops.cpp) and the parity tests pin the
 * semantics, including the one negative case that must fail.
 *
 * Group rules (on top of the d41f_abi_w4.h contract):
 *   - every tensor here is int32 (dtype 5); any other dtype is
 *     D41F_ERR_UNSUPPORTED, because the TileLang kernels are instantiated for
 *     int32 and the arithmetic below is defined for int32 only;
 *   - 2-D tensors are row-major with a possible row pad: stride[1] == 1 and
 *     stride[0] >= shape[1]; 1-D tensors are contiguous: stride[0] == 1. Both
 *     are what the upstream shapes allow, and they keep the CUDA backing a
 *     plain element-wise loop;
 *   - the TileLang factory arguments (width, nextn, dtype) are runtime scalars
 *     or descriptor fields here, validated against the tensors;
 *   - the arithmetic is int32 modular (two's-complement wraparound), exactly
 *     like the device kernels: the upstream swa_index oracle feeds offsets that
 *     intentionally overflow int32, so wrapping is the contract, not an error.
 */
#pragma once

#include <stdint.h>

#include "d41f_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* 4.1 swa_index.py::expand_swa_index_tl(width)
 *
 * pivots[n,4]:i32 -> output[n,width]:i32. With (offset1,len1,offset2,len2) taken
 * from pivots[row]:
 *   output[row,col] = offset1 + col            when col < len1
 *                   = offset2 - len1 + col     when col < len1 + len2
 *                   = -1                       otherwise
 * `width` is the factory argument and must equal output->shape[1]; the grid is
 * ceildiv(n,4) x ceildiv(width, min(1024, next_pow2(width))) with 128 threads.
 * A row whose len1+len2 exceeds width keeps expanding the second segment: only
 * the `col < width` bound clips it.
 */
int32_t d41f_swa_index_expand(const d41f_tensor *pivots, d41f_tensor *output, int32_t width,
                              void *stream);

/* 4.2 kv_index_cat.py::kv_index_cat_tl(dtype, window_size, topk_tokens, out_stride)
 *
 * kv_index[total_q,window_size] and kv_ca_index[total_q,topk_tokens] (both i32)
 * are copied into their `_out` twins; the ca copy adds total_k + total_k_swa to
 * every element that is not -1, rebasing topk indices onto the concatenated KV
 * layout. -1 stays -1. The outputs carry their own strides, so the caller can
 * write two column blocks of one row-padded buffer:
 *   kv_index_out    shape [total_q,window_size], stride [out_stride,1]
 *   kv_ca_index_out shape [total_q,topk_tokens], stride [out_stride,1]
 * with out_stride >= max(window_size, topk_tokens) so rows never overlap. The
 * row pad is left untouched. dtype/window_size/topk_tokens/out_stride are the
 * TileLang factory arguments; here the dtype rides in the descriptors and the
 * sizes ride in the shapes/strides.
 */
int32_t d41f_kv_index_cat(const d41f_tensor *kv_index, const d41f_tensor *kv_ca_index,
                          d41f_tensor *kv_index_out, d41f_tensor *kv_ca_index_out,
                          int32_t total_k_swa, int32_t total_k, void *stream);

/* 4.3 compute_seqlens_k_zos.py::compute_seqlens_k_zos_tl(nextn)
 *
 * seqlens_k[n_seq] is read-modify-written in place:
 *   seqlens_k[i] += seqlens_q[i]
 *   if remap[i] != -1: seqlens_k[i] += prev_num_accepted_tokens[remap[i]] - nextn
 * remap holds -1 (fresh sequence) or an index into prev_num_accepted_tokens
 * [n_prev_seq]. `nextn` is the factory argument (>= 1). The host reference
 * rejects an out-of-range remap entry with D41F_ERR_INVALID before touching
 * seqlens_k, so a rejected call leaves the buffer unchanged; the device kernel
 * keeps the upstream unchecked load.
 */
int32_t d41f_seqlens_k_zos(d41f_tensor *seqlens_k, const d41f_tensor *seqlens_q,
                           const d41f_tensor *remap, const d41f_tensor *prev_num_accepted_tokens,
                           int32_t nextn, void *stream);

/* Host references (oracles) for the three entries above.
 *
 * Same signatures, same validation, same int32 modular arithmetic, but always
 * computed on the host: they are what the parity harness compares against and
 * what the oracle unit tests call. They exist in every build (mock and CUDA).
 *
 * Dispatch rule for the entries above (no runtime fallback):
 *   - DS41F_WITH_CUDA_OPS=1: the launcher TU csrc/cuda/w4a_idx_kv_cuda.cu
 *     defines d41f_<op> strongly and calls a compiled TileLang kernel when the
 *     requested variant is bound; otherwise the call returns
 *     D41F_ERR_UNSUPPORTED with a message naming the argument tuple and the
 *     bound variants. It never silently runs the host reference.
 *   - DS41F_WITH_CUDA_OPS unset/0: the weak definition in w4a_idx_ops.cpp is the
 *     only one, so d41f_<op> is the host reference (mock build, sandbox).
 * The CUDA dispatcher validates descriptor-level properties (rank, dtype,
 * packed layout, shape agreement, variant tuple) but cannot validate values
 * held in device buffers; value checks (e.g. remap range, negative offsets)
 * remain part of the host reference only, as documented for the device kernels.
 */
int32_t d41f_swa_index_expand_ref(const d41f_tensor *pivots, d41f_tensor *output, int32_t width,
                                  void *stream);
int32_t d41f_kv_index_cat_ref(const d41f_tensor *kv_index, const d41f_tensor *kv_ca_index,
                              d41f_tensor *kv_index_out, d41f_tensor *kv_ca_index_out,
                              int32_t total_k_swa, int32_t total_k, void *stream);
int32_t d41f_seqlens_k_zos_ref(d41f_tensor *seqlens_k, const d41f_tensor *seqlens_q,
                               const d41f_tensor *remap,
                               const d41f_tensor *prev_num_accepted_tokens, int32_t nextn,
                               void *stream);

#ifdef __cplusplus
}
#endif
