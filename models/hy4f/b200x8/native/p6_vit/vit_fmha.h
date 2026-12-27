/*
 * Hy4f vision tower (P6): the trtllm-gen dense (non-causal) context attention with packed QKV, run
 * through FlashInfer 0.7.4's own host code.
 *
 * vit_fmha_fi.cu sets FlashInfer's runner parameters for this attention and calls
 * TllmGenFmhaRunner::run (include/flashinfer/trtllm/fmha/fmhaRunner.cuh, paths relative to the
 * flashinfer package): FlashInfer selects the kernel, fills its parameter block and launches it.
 * Nothing of the parameter block or of the kernels' metadata is written out in this tree; the
 * FlashInfer headers are compiled from the flashinfer-python 0.7.4 wheel on the machine that
 * builds the library (the vit native build). The only cubin this module supplies to FlashInfer is
 * HY4F_VIT_FMHA_KERNEL, checked by sha256; a request for any other cubin is refused, so the
 * selection cannot silently change kernels.
 *
 * Layout of the tensors (row-major, BF16):
 *   qkv  [sum_seq_len, (heads_q + 2 * heads_kv) * 128]: per token the Q heads, then the K heads,
 *        then the V heads, each 128 wide
 *   o    [sum_seq_len, heads_q * 128]
 *   cu_seqlens_q / cu_seqlens_kv: int32 [batch + 1] (equal for self-attention); seq_lens_kv:
 *        int32 [batch]. All three on the device.
 *
 * Return codes: 0 success; a negative HY4F_VIT_FMHA_E* code; otherwise the CUresult of a failing
 * driver call of this module's own. FlashInfer prints and continues on a failing driver call
 * inside its runner (cuErrCheck, include/flashinfer/trtllm/common.h); hy4f_vit_fmha_open therefore
 * loads the cubin and checks the device's shared memory itself first.
 */
#ifndef HY4F_VIT_FMHA_H
#define HY4F_VIT_FMHA_H

#include <cuda.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The kernel this module runs, and the sha256 of its cubin (the flashinfer-cubin 0.7.4 file). */
#define HY4F_VIT_FMHA_KERNEL "fmhaSm100aKernel_QkvBfloat16OBfloat16H128PackedQkvDenseVarSeqQ256Kv128StaticContext"
#define HY4F_VIT_FMHA_CUBIN_SHA256 "0db0dd9b17b542984aa0c2ba86dcf544aa58d51cdfa13d7677a6af408722cf8a"
/* The head width of the packed layout (the kernel is H128). */
#define HY4F_VIT_FMHA_HEAD_DIM 128

enum {
    HY4F_VIT_FMHA_EINVAL = -1,      /* null pointer, bad count, bad scale */
    HY4F_VIT_FMHA_EALIGN = -2,      /* a tensor base address is not 16-byte aligned */
    HY4F_VIT_FMHA_ESHAPE = -3,      /* a size out of range */
    HY4F_VIT_FMHA_EDEVICE = -4,     /* the current device is not the one given, or not SM 10.0 */
    HY4F_VIT_FMHA_ESMEM = -5,       /* the device's opt-in shared memory is too small */
    HY4F_VIT_FMHA_ENOMEM = -6,      /* host allocation failed */
    HY4F_VIT_FMHA_EFLASHINFER = -7, /* FlashInfer's runner threw (the message is printed to stderr) */
    HY4F_VIT_FMHA_ECUBIN = -8,      /* the cubin is not HY4F_VIT_FMHA_KERNEL's, or FlashInfer asked for another */
};

struct hy4f_vit_fmha_problem {
    const void *qkv;
    void *o;
    const int32_t *cu_seqlens_q;
    const int32_t *cu_seqlens_kv;
    const int32_t *seq_lens_kv;
    int32_t batch;
    int32_t max_seq_len;
    int32_t sum_seq_len;
    int32_t heads_q;
    int32_t heads_kv;
    /* Multiplies q.k before the softmax (Hy4f's ViT: 72^-0.5, the unpadded head dimension). */
    double softmax_scale;
    /* The device's multiprocessor count (the runner's mMultiProcessorCount). */
    int32_t sm_count;
    int32_t enable_pdl;
    /* Optional (may be NULL): the runner's multi-CTA KV scratch. This kernel runs with multi-CTA
     * KV disabled and does not use it. */
    void *scratch;
};

/* What the run log records about the kernel, read from FlashInfer's kernel metadata table when
 * the library is built (shared memory, threads, the Q step) and from its parameter block type
 * (params_bytes). */
struct hy4f_vit_fmha_info {
    const char *kernel;
    const char *cubin_sha256;
    unsigned shared_bytes;
    unsigned threads;
    unsigned step_q;
    unsigned params_bytes;
};
void hy4f_vit_fmha_describe(struct hy4f_vit_fmha_info *out);

/* sizeof the parameter block FlashInfer's runner passes (its KernelParams). */
size_t hy4f_vit_fmha_params_bytes(void);

typedef struct hy4f_vit_fmha hy4f_vit_fmha;

/* A context must be current on the calling thread, on `device`. Checks the cubin image's sha256,
 * that the device is SM 10.0 with enough opt-in shared memory for the kernel, loads the image once
 * (cuModuleLoadData, cuModuleGetFunction, the dynamic shared memory opt-in) to catch a failure
 * here rather than inside FlashInfer's runner, and builds the runner. The image is copied; the
 * caller may free it. One handle per process (the cubin supply FlashInfer calls is global). */
int hy4f_vit_fmha_open(const void *cubin, size_t bytes, int device, hy4f_vit_fmha **out);

/* One attention: FlashInfer's runner on `stream` (a CUstream or cudaStream_t). */
int hy4f_vit_fmha_run(hy4f_vit_fmha *f, const struct hy4f_vit_fmha_problem *p, CUstream stream);

/* The kernel's function attributes (cuFuncGetAttribute on this module's own load), for a run log. */
struct hy4f_vit_fmha_func_attrs {
    int num_regs;
    int max_threads_per_block;
    int static_shared_bytes;
    int max_dynamic_shared_bytes;
    int ptx_version;
    int binary_version;
    int param_bytes; /* the parameter block size the launch passes */
};
int hy4f_vit_fmha_query(const hy4f_vit_fmha *f, struct hy4f_vit_fmha_func_attrs *out);

void hy4f_vit_fmha_close(hy4f_vit_fmha *f);

#ifdef __cplusplus
}
#endif

#endif
