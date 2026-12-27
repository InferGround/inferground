#ifndef GLM53F_CAPACITY_INPUT_TOKENS
#define GLM53F_CAPACITY_INPUT_TOKENS 128
#endif
#include <cuda.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "tvm_ffi_c_api.h"
#include "../r5_deepep/transport.h"

enum { hidden = 4096, intermediate = 2048, topk = 8, max_tokens = GLM53F_CAPACITY_INPUT_TOKENS };

typedef int (*SetStream)(int32_t, int32_t, void *, void **);
typedef int (*Dispatch)(struct r5_ep_session *, void *, uint64_t,
                        const struct r5_ep_matrix *, const struct r5_ep_matrix *,
                        const struct r5_ep_matrix *, const struct r5_ep_matrix *,
                        struct r5_ep_prefill_result *);
typedef int (*Combine)(struct r5_ep_session *, void *, uint64_t,
                       const struct r5_ep_matrix *, struct r5_ep_matrix *);
/* r10_ep_combine_async (the combine on the communication stream with `sms` SMs). */
typedef int (*CombineAsync)(struct r5_ep_session *, void *, uint64_t,
                            const struct r5_ep_matrix *, struct r5_ep_matrix *, int);

struct r5_moe_prefill_ops {
    Dispatch dispatch;
    Combine combine;
    SetStream set_stream;
    TVMFFISafeCallType quant;
    TVMFFISafeCallType grouped;
    TVMFFISafeCallType silu;
    CUfunction init[2];
    CUfunction scatter[9];
    CUfunction gather[3];
    /* Appended for the asynchronous combine; only the asynchronous entry reads it. */
    CombineAsync combine_async;
};

int r5_deepgemm_contiguous(TVMFFISafeCallType entry, void *const pointers[6],
                          int device, int64_t m, int64_t n, int64_t k);
CUresult r5_moe_prefill_scatter(const CUfunction init[2], const CUfunction kernels[9], CUstream stream,
                               const struct r5_ep_prefill_result *received, int64_t total,
                               void *grouped, void *scales, void *starts, void *groups, void *restore);
CUresult r5_moe_prefill_gather(const CUfunction kernels[3], CUstream stream,
                              const struct r5_ep_prefill_result *received, void *down,
                              void *restore, void *out);

/* Fused SiLU-quantize (silu_quant.cu): SiLU(gate) * up and the 128-group FP8 quantization in one
 * kernel, bitwise equal to the activation kernel followed by the flat quantizer. */
int r10_silu_mul_quant(void *stream, const void *input, void *output, void *scales,
                       unsigned rows, unsigned width);
/* The same for a gate/up result whose gate and up columns are interleaved in runs of 8. */
int r10_silu_mul_quant_interleaved(void *stream, const void *input, void *output, void *scales,
                                   unsigned rows, unsigned width);

static TVMFFIAny tensor(DLTensor *value) {
    return (TVMFFIAny){.type_index = kTVMFFIDLTensorPtr, .v_ptr = value};
}

static int quantize(TVMFFISafeCallType entry, int rank, int64_t rows, int64_t columns,
                    void *source, void *fp8, void *scales) {
    const DLDevice device = {kDLCUDA, rank};
    const DLDataType bf16 = {kDLBfloat, 16, 1}, f8 = {kDLFloat8_e4m3fn, 8, 1};
    const DLDataType i32 = {kDLInt, 32, 1};
    int64_t shape[] = {rows, columns}, stride[] = {columns, 1};
    int64_t sf_shape[] = {rows, columns / 512}, sf_stride[] = {1, (rows + 3) & ~INT64_C(3)};
    DLTensor input = {source, device, 2, bf16, shape, stride, 0};
    DLTensor output = {fp8, device, 2, f8, shape, stride, 0};
    DLTensor scale = {scales, device, 2, i32, sf_shape, sf_stride, 0};
    const TVMFFIAny args[] = {tensor(&input), tensor(&output), tensor(&scale)};
    TVMFFIAny result = {.type_index = kTVMFFINone};
    return entry(NULL, args, 3, &result);
}

struct r5_moe_prefill_error { int stage; int status; };

static int fail(struct r5_moe_prefill_error *error, int stage, int status) {
    if (error) *error = (struct r5_moe_prefill_error){stage, status};
    return 1;
}

int r5_prefill_group_capacity(void);

/* The expert-aligned rows the caller's workspace holds. A round routes more rows
 * here only when the routing is far from balanced (4,096 rows per rank need about 51,000 of
 * the 69,632 at most on the benchmark corpus); such a round runs in a workspace allocated
 * for it. GLM53F_DEBUG_PREFILL_GROUPED_ROWS lowers the bound so that a test takes that path. */
static int64_t workspace_rows(void) {
    static int64_t rows = 0;
    if (!rows) {
        int64_t value = r5_prefill_group_capacity();
        const char *text = getenv("GLM53F_DEBUG_PREFILL_GROUPED_ROWS");
        if (text && *text) {
            char *end = NULL;
            const long debug = strtol(text, &end, 10);
            if (end && !*end && debug >= 128 && debug % 128 == 0 && debug < value) value = debug;
        }
        rows = value;
    }
    return rows;
}

/* The buffers of `total` expert-aligned rows: the grouped FP8 input and its scales, the
 * gate/up result, the activation and its scales, the down result, and the expert of each row. */
struct grouped_rows { void *input, *scales, *gate, *act, *act_scales, *down, *groups; };

static CUresult allocate_rows(int64_t total, CUdeviceptr *block, struct grouped_rows *rows) {
    const uint64_t n = (uint64_t)total;
    const uint64_t bytes[7] = {
        n * hidden, n * (hidden / 512) * 4, n * 2 * intermediate * 2, n * intermediate,
        n * (intermediate / 512) * 4, n * hidden * 2, n * 4,
    };
    uint64_t offset[7], size = 0;
    for (int i = 0; i < 7; ++i) {
        offset[i] = size;
        size += (bytes[i] + 255) & ~UINT64_C(255);
    }
    const CUresult status = cuMemAlloc(block, size);
    if (status != CUDA_SUCCESS) return status;
    void **slot[7] = {&rows->input, &rows->scales, &rows->gate, &rows->act, &rows->act_scales,
                      &rows->down, &rows->groups};
    for (int i = 0; i < 7; ++i) *slot[i] = (void *)(uintptr_t)(*block + offset[i]);
    return CUDA_SUCCESS;
}

/* One grouped GEMM over `total` rows. Rows above `segment` go in pieces of at most `segment`
 * rows (a multiple of the expert alignment, so every piece keeps whole aligned runs of each
 * expert); a piece's scales, stored column-major with the pitch of all rows, are first copied
 * into `compact` with the piece's own pitch, the layout of a single call. */
static int grouped_gemm(const struct r5_moe_prefill_ops *ops, int rank, void *stream,
                        int64_t total, int64_t segment, int64_t n, int64_t k, void *a, void *scales,
                        void *compact, void *weight, void *weight_scales, void *d, void *groups) {
    if (total <= segment) {
        void *pointers[] = {a, scales, weight, weight_scales, d, groups};
        return r5_deepgemm_contiguous(ops->grouped, pointers, rank, total, n, k);
    }
    const int64_t words = k / 512;
    for (int64_t first = 0; first < total; first += segment) {
        const int64_t rows = total - first < segment ? total - first : segment;
        for (int64_t word = 0; word < words; ++word) {
            const CUresult status = cuMemcpyDtoDAsync(
                (CUdeviceptr)(uintptr_t)compact + (uint64_t)(word * rows) * 4,
                (CUdeviceptr)(uintptr_t)scales + (uint64_t)(word * total + first) * 4,
                (size_t)rows * 4, (CUstream)stream);
            if (status != CUDA_SUCCESS) return (int)status;
        }
        void *pointers[] = {(char *)a + first * k, compact, weight, weight_scales,
                            (char *)d + first * n * 2, (char *)groups + first * 4};
        const int rc = r5_deepgemm_contiguous(ops->grouped, pointers, rank, rows, n, k);
        if (rc) return rc;
    }
    return 0;
}

/* Scatter, the two grouped GEMMs around the activation, and gather, over `total` rows.
 * `interleaved`: the bank's gate/up weight rows, and so the gate/up result's columns, are
 * interleaved in runs of 8 (the layout of DeepGEMM's Mega MoE kernel). */
static int grouped_layer(const struct r5_moe_prefill_ops *ops, int rank, void *stream,
                         const struct r5_ep_prefill_result *received, int64_t total, int64_t segment,
                         const struct grouped_rows *rows, void *const bank[4], int interleaved,
                         void *const scratch[15], struct r5_moe_prefill_error *error) {
    int rc = r5_moe_prefill_scatter(ops->init, ops->scatter, (CUstream)stream, received, total,
                                    rows->input, rows->scales, scratch[12], rows->groups, scratch[13]);
    if (rc) return fail(error, 4, rc);
    if (total) {
        rc = grouped_gemm(ops, rank, stream, total, segment, 2 * intermediate, hidden, rows->input,
                          rows->scales, scratch[3], bank[0], bank[1], rows->gate, rows->groups);
        if (rc) return fail(error, 5, rc);
        rc = (interleaved ? r10_silu_mul_quant_interleaved : r10_silu_mul_quant)(
            stream, rows->gate, rows->act, rows->act_scales, (unsigned)total, intermediate);
        if (rc) return fail(error, 6, rc);
        rc = grouped_gemm(ops, rank, stream, total, segment, hidden, intermediate, rows->act,
                          rows->act_scales, scratch[8], bank[2], bank[3], rows->down, rows->groups);
        if (rc) return fail(error, 7, rc);
    }
    rc = r5_moe_prefill_gather(ops->gather, (CUstream)stream, received, rows->down, scratch[13],
                               scratch[10]);
    if (rc) return fail(error, 8, rc);
    return 0;
}

static int launch_layer(const struct r5_moe_prefill_ops *ops, struct r5_ep_session *session,
                        int rank, void *stream, uint64_t ticket, int64_t rows, int quantized,
                        int combine_sms, void *source,
                        const struct r5_ep_matrix *ids, const struct r5_ep_matrix *weights,
                        void *const bank[4], int interleaved, void *const scratch[15],
                        struct r5_ep_matrix *out, struct r5_moe_prefill_error *error) {
    const int64_t pitch = (rows + 3) & ~INT64_C(3);
    const struct r5_ep_matrix fp8 = {scratch[0], (uint64_t)(rows * hidden), rows, hidden, hidden, 1};
    const struct r5_ep_matrix scales = {
        scratch[1], (uint64_t)((rows + (hidden / 512 - 1) * pitch) * 4),
        rows, hidden / 512, 1, pitch,
    };
    /* A quantized caller already wrote the input rows into the transport frame
     * (scratch[0], scratch[1]) with this same quantizer. */
    int rc = quantized ? 0 : quantize(ops->quant, rank, rows, hidden, source, scratch[0], scratch[1]);
    if (rc) return fail(error, 2, rc);
    struct r5_ep_prefill_result received = {0};
    rc = ops->dispatch(session, stream, ticket, &fp8, &scales, ids, weights, &received);
    if (rc) return fail(error, 3, rc);
    const int64_t total = received.contiguous_rows;
    const int64_t count = received.tensors.activations.rows;
    const int64_t capacity = workspace_rows();
    struct grouped_rows grouped = {scratch[2], scratch[3], scratch[6], scratch[7], scratch[8],
                                   scratch[9], scratch[11]};
    if (total <= capacity) {
        if (grouped_layer(ops, rank, stream, &received, total, capacity, &grouped, bank,
                          interleaved, scratch, error))
            return 1;
    } else {
        /* More expert-aligned rows than the workspace holds. The round runs in
         * buffers allocated for it; they are released once the stream has finished the gather,
         * which wrote the result into the regular gathered buffer. */
        static unsigned logged = 0;
        if (logged < 4) {
            ++logged;
            fprintf(stderr, "GLM53F_PREFILL_GROUPED_OVERFLOW rank=%d rows=%lld workspace=%lld\n", rank,
                    (long long)total, (long long)capacity);
        }
        CUdeviceptr block = 0;
        CUresult status = allocate_rows(total, &block, &grouped);
        if (status != CUDA_SUCCESS) return fail(error, 10, (int)status);
        const int failed = grouped_layer(ops, rank, stream, &received, total, capacity, &grouped,
                                         bank, interleaved, scratch, error);
        status = cuStreamSynchronize((CUstream)stream);
        const CUresult released = cuMemFree(block);
        if (failed) return 1;
        if (status != CUDA_SUCCESS) return fail(error, 10, (int)status);
        if (released != CUDA_SUCCESS) return fail(error, 10, (int)released);
    }
    const struct r5_ep_matrix gathered = {
        scratch[10], (uint64_t)(count * hidden * 2), count, hidden, hidden, 1,
    };
    /* With combine_sms > 0 the combine runs asynchronously on the communication
     * stream and the caller waits for it before reading `out`. */
    rc = combine_sms > 0 ? ops->combine_async(session, stream, ticket, &gathered, out, combine_sms)
                         : ops->combine(session, stream, ticket, &gathered, out);
    if (rc) return fail(error, 9, rc);
    return 0;
}

static int prefill(const struct r5_moe_prefill_ops *ops, struct r5_ep_session *session,
                   int rank, void *stream, uint64_t ticket, int64_t rows, int quantized,
                   int combine_sms, void *source,
                   const struct r5_ep_matrix *ids, const struct r5_ep_matrix *weights,
                   void *const bank[4], int interleaved, void *const scratch[15],
                   struct r5_ep_matrix *out, struct r5_moe_prefill_error *error) {
    if (!ops || !ops->dispatch || !ops->combine || !ops->set_stream || !ops->quant
        || !ops->grouped || !ops->silu || !session || rank < 0 || rank >= 8
        || !stream || !ticket || rows <= 0 || rows > max_tokens || (!quantized && !source)
        || combine_sms < 0 || (combine_sms > 0 && !ops->combine_async)
        || !ids || ids->rows != rows || ids->columns != topk
        || !weights || weights->rows != rows || weights->columns != topk
        || !bank || !scratch || !out) return fail(error, 1, -1);
    for (int i = 0; i < 4; ++i) if (!bank[i]) return fail(error, 1, -1);
    for (int i = 0; i < 15; ++i) if (!scratch[i]) return fail(error, 1, -1);
    *out = (struct r5_ep_matrix){0};
    void *previous = NULL;
    if (ops->set_stream(kDLCUDA, rank, stream, &previous)) return fail(error, 1, -1002);
    int status = launch_layer(ops, session, rank, stream, ticket, rows, quantized, combine_sms, source,
                              ids, weights, bank, interleaved, scratch, out, error);
    if (ops->set_stream(kDLCUDA, rank, previous, NULL)) return fail(error, 9, -1003);
    return status;
}

int r5_moe_prefill_eager(const struct r5_moe_prefill_ops *ops, struct r5_ep_session *session,
                         int rank, void *stream, uint64_t ticket, int64_t rows, void *source,
                         const struct r5_ep_matrix *ids, const struct r5_ep_matrix *weights,
                         void *const bank[4], void *const scratch[15],
                         struct r5_ep_matrix *out, struct r5_moe_prefill_error *error) {
    return prefill(ops, session, rank, stream, ticket, rows, 0, 0, source, ids, weights, bank, 0,
                   scratch, out, error);
}

/* The input rows are already quantized into scratch[0] and scratch[1]. */
int r10_moe_prefill_quantized(const struct r5_moe_prefill_ops *ops, struct r5_ep_session *session,
                              int rank, void *stream, uint64_t ticket, int64_t rows,
                              const struct r5_ep_matrix *ids, const struct r5_ep_matrix *weights,
                              void *const bank[4], void *const scratch[15],
                              struct r5_ep_matrix *out, struct r5_moe_prefill_error *error) {
    return prefill(ops, session, rank, stream, ticket, rows, 1, 0, NULL, ids, weights, bank, 0,
                   scratch, out, error);
}

/* As r10_moe_prefill_quantized, with the combine left running asynchronously on
 * the communication stream (`combine_sms` SMs); the caller must wait for it
 * (r10_ep_combine_wait) before reading `out`. */
int r10_moe_prefill_quantized_async(const struct r5_moe_prefill_ops *ops,
                                    struct r5_ep_session *session, int rank, void *stream,
                                    uint64_t ticket, int64_t rows, const struct r5_ep_matrix *ids,
                                    const struct r5_ep_matrix *weights, void *const bank[4],
                                    void *const scratch[15], struct r5_ep_matrix *out,
                                    struct r5_moe_prefill_error *error, int combine_sms) {
    if (combine_sms <= 0) return fail(error, 1, -1);
    return prefill(ops, session, rank, stream, ticket, rows, 1, combine_sms, NULL, ids, weights,
                   bank, 0, scratch, out, error);
}

/* The three entries above for a bank whose gate/up weight rows are interleaved in runs of 8
 * (the layout of DeepGEMM's Mega MoE kernel): with `source` the BF16 rows as
 * r5_moe_prefill_eager, without it the rows already quantized into scratch[0] and scratch[1]
 * as r10_moe_prefill_quantized, and with `combine_sms` > 0 (quantized rows only) the combine
 * left running as r10_moe_prefill_quantized_async. */
int r10_moe_prefill_interleaved(const struct r5_moe_prefill_ops *ops, struct r5_ep_session *session,
                                int rank, void *stream, uint64_t ticket, int64_t rows, void *source,
                                const struct r5_ep_matrix *ids, const struct r5_ep_matrix *weights,
                                void *const bank[4], void *const scratch[15],
                                struct r5_ep_matrix *out, struct r5_moe_prefill_error *error,
                                int combine_sms) {
    if (combine_sms < 0 || (combine_sms > 0 && source)) return fail(error, 1, -1);
    return prefill(ops, session, rank, stream, ticket, rows, source == NULL, combine_sms, source,
                   ids, weights, bank, 1, scratch, out, error);
}

/* The flat FP8 quantization of `rows` x `columns` BF16 rows into `fp8` / `scales`
 * (UE8M0, rows padded to 4), on `stream`, with the same quantizer as the MoE input. */
int r10_quantize_rows_on_stream(TVMFFISafeCallType quant, SetStream set_stream, int rank,
                                void *stream, int64_t rows, int64_t columns, void *source,
                                void *fp8, void *scales) {
    if (!quant || !set_stream || !stream || rank < 0 || rank >= 8 || rows <= 0 ||
        rows > max_tokens || columns <= 0 || columns % 512 || !source || !fp8 || !scales) {
        return -1001;
    }
    void *previous = NULL;
    if (set_stream(kDLCUDA, rank, stream, &previous)) return -1002;
    const int status = quantize(quant, rank, rows, columns, source, fp8, scales);
    if (set_stream(kDLCUDA, rank, previous, NULL)) return -1003;
    return status;
}

/* DeepGEMM's persistent kernels use `sms` SMs from now on when positive, or all of
 * the device's but -`sms` (0: all), so they leave room for the communication kernels running
 * beside them. */
int r10_deepgemm_set_num_sms(TVMFFISafeCallType set_num_sms, int rank, int sms) {
    if (!set_num_sms || rank < 0 || rank >= 8) return -1001;
    int count = 0;
    CUdevice device = 0;
    if (cuDeviceGet(&device, rank) != CUDA_SUCCESS ||
        cuDeviceGetAttribute(&count, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device) != CUDA_SUCCESS)
        return -1002;
    if (sms > count || sms <= -count) return -1001;
    const TVMFFIAny args[] = {{.type_index = kTVMFFIInt, .v_int64 = sms > 0 ? sms : count + sms}};
    TVMFFIAny result = {.type_index = kTVMFFINone};
    return set_num_sms(NULL, args, 1, &result);
}

/* DeepGEMM launches its kernels with programmatic dependent launch (PDL) from now
 * on: each kernel's prologue (barrier init, TMEM allocation) overlaps the previous kernel's
 * end, and it waits (cudaGridDependencySynchronize) before reading its inputs. */
int r10_deepgemm_set_pdl(TVMFFISafeCallType set_pdl, int enable) {
    if (!set_pdl || (enable != 0 && enable != 1)) return -1001;
    const TVMFFIAny args[] = {{.type_index = kTVMFFIBool, .v_int64 = enable}};
    TVMFFIAny result = {.type_index = kTVMFFINone};
    return set_pdl(NULL, args, 1, &result);
}

int r5_prefill_token_capacity(void) { return max_tokens; }
