/* d41f_abi_vision_attn_fa4.h - the vision tower's attention through DeepInfer's FA4 kernels.
 *
 * Why this entry exists
 * ---------------------
 * DeepInfer runs the vision tower's attention (vit.py:107-122, the same call as
 * d41f_abi_vision_attn.h describes) through flash-attn-4's CuTe DSL kernels. Our
 * own entry, d41f_vision_attn_varlen, is a from-source implementation of the same
 * operation; it is correct (fp64-reference verified) but 142-458x slower per call
 * (one 8,549-patch image on a B200: 174.1 ms against 0.381 ms). The first release
 * therefore runs the vision tower's attention on FA4.
 *
 * The FA4 kernels are generated with the CuTe DSL (NVIDIA SLA): they come either as a
 * prebuilt package (when licensed) or are generated on the user's machine at build
 * time (ds41f-shim/fa4/build-fa4.sh). Either way they arrive as one shared library,
 * libd41f_fa4.so, linked against the user's own CuTe DSL runtime and TVM-FFI. This
 * tree never contains the generated code: the library is opened at run time
 * (dlopen, DS41F_FA4_LIB) and, when it is absent, the tower keeps the built-in entry.
 *
 * Two halves share this header:
 *   - the library side (ds41f-shim/fa4/fa4_entry.cc, compiled with the generated
 *     objects): d41f_fa4_abi_version, d41f_fa4_variant, d41f_fa4_varlen_fwd;
 *   - the shim side (csrc/vision_attn_fa4.cpp): the loader and
 *     d41f_vision_attn_varlen_fa4, which validates exactly like the built-in entry
 *     (d41f_int_vision_attn_validate, production gate) before calling the library.
 */
#ifndef D41F_ABI_VISION_ATTN_FA4_H
#define D41F_ABI_VISION_ATTN_FA4_H

#include <stddef.h>
#include <stdint.h>

#include "d41f_abi_vision_attn.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Bumped whenever d41f_fa4_args or a function signature changes; the loader refuses a
 * library that reports another value. */
#define D41F_FA4_ABI_VERSION 1

/* One call: q, k, v, out are [total, num_heads, head_dim] bf16 device tensors with a
 * dense head slice (stride[2] == 1, stride[1] == head_dim) and their own row stride
 * (elements); cu_seqlens is [batch + 1] int32 on the device. max_seqlen is the host's
 * copy of the longest sequence (the FA4 call's max_seqlen_q; it also selects the kernel
 * variant). device is the CUDA ordinal of the tensors; stream the CUDA stream to run on. */
typedef struct d41f_fa4_args {
    void *q;
    void *k;
    void *v;
    void *out;
    void *cu_seqlens;
    int64_t total;
    int64_t batch;
    int64_t q_row_stride;
    int64_t k_row_stride;
    int64_t v_row_stride;
    int64_t out_row_stride;
    int32_t num_heads;
    int32_t head_dim;
    int32_t max_seqlen;
    int32_t device;
    float softmax_scale;
    int32_t reserved;
    void *stream;
} d41f_fa4_args;

/* Library side. */
typedef int32_t (*d41f_fa4_abi_version_fn)(void);
/* The compiled variant FA4 itself would pick for this max_seqlen (0, 1, 2), -1 if out of range. */
typedef int32_t (*d41f_fa4_variant_fn)(int32_t max_seqlen);
/* 0 on success; otherwise non-zero with a NUL-terminated reason in err (err_len bytes). */
typedef int32_t (*d41f_fa4_varlen_fwd_fn)(const d41f_fa4_args *args, char *err, size_t err_len);

/* Shim side. */

/* 1: the library is loaded and usable; 0: not configured (DS41F_FA4_LIB unset, or
 * DS41F_FA4=0); -1: configured but unusable. The reason or the path goes to buf. */
int32_t d41f_vision_attn_fa4_status(char *buf, int32_t buf_len);

/* The built-in entry's arguments plus the host's max_seqlen and device ordinal. Returns
 * D41F_OK, or the built-in entry's error codes (validation) / D41F_ERR_BACKEND (the
 * library refused or failed; reason in the shim's error slot), D41F_ERR_UNSUPPORTED when
 * the library is not loaded. */
int32_t d41f_vision_attn_varlen_fa4(const d41f_vision_attn_varlen_args *args, int32_t max_seqlen,
                                    int32_t device, void *stream);

#ifdef __cplusplus
}
#endif

#endif /* D41F_ABI_VISION_ATTN_FA4_H */
