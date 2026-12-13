#include <cstdint>
#include "../r5_deepgemm/current_stream.h"
#include "tvm_ffi_c_api.h"
#include "../r5_deepep/transport.h"

struct r5_moe_prefill_ops;
struct r5_moe_prefill_error;

extern "C" int r5_moe_prefill_eager(
    const r5_moe_prefill_ops *ops, r5_ep_session *session, int rank, void *stream,
    uint64_t ticket, int64_t rows, void *source, const r5_ep_matrix *ids,
    const r5_ep_matrix *weights, void *const bank[4], void *const scratch[15],
    r5_ep_matrix *out, r5_moe_prefill_error *error);

extern "C" int r5_moe_prefill_eager_on_stream(
    const r5_moe_prefill_ops *ops, r5_ep_session *session, int rank, cudaStream_t stream,
    uint64_t ticket, int64_t rows, void *source, const r5_ep_matrix *ids,
    const r5_ep_matrix *weights, void *const bank[4], void *const scratch[15],
    r5_ep_matrix *out, r5_moe_prefill_error *error) {
    return r5_with_c10_stream(rank, stream, [&] {
        return r5_moe_prefill_eager(ops, session, rank, stream, ticket, rows, source, ids,
                                   weights, bank, scratch, out, error);
    });
}

extern "C" int r10_moe_prefill_quantized(
    const r5_moe_prefill_ops *ops, r5_ep_session *session, int rank, void *stream,
    uint64_t ticket, int64_t rows, const r5_ep_matrix *ids, const r5_ep_matrix *weights,
    void *const bank[4], void *const scratch[15], r5_ep_matrix *out, r5_moe_prefill_error *error);

extern "C" int r10_moe_prefill_quantized_on_stream(
    const r5_moe_prefill_ops *ops, r5_ep_session *session, int rank, cudaStream_t stream,
    uint64_t ticket, int64_t rows, const r5_ep_matrix *ids, const r5_ep_matrix *weights,
    void *const bank[4], void *const scratch[15], r5_ep_matrix *out, r5_moe_prefill_error *error) {
    return r5_with_c10_stream(rank, stream, [&] {
        return r10_moe_prefill_quantized(ops, session, rank, stream, ticket, rows, ids, weights,
                                         bank, scratch, out, error);
    });
}

extern "C" int r10_moe_prefill_quantized_async(
    const r5_moe_prefill_ops *ops, r5_ep_session *session, int rank, void *stream,
    uint64_t ticket, int64_t rows, const r5_ep_matrix *ids, const r5_ep_matrix *weights,
    void *const bank[4], void *const scratch[15], r5_ep_matrix *out, r5_moe_prefill_error *error,
    int combine_sms);

extern "C" int r10_moe_prefill_quantized_async_on_stream(
    const r5_moe_prefill_ops *ops, r5_ep_session *session, int rank, cudaStream_t stream,
    uint64_t ticket, int64_t rows, const r5_ep_matrix *ids, const r5_ep_matrix *weights,
    void *const bank[4], void *const scratch[15], r5_ep_matrix *out, r5_moe_prefill_error *error,
    int combine_sms) {
    return r5_with_c10_stream(rank, stream, [&] {
        return r10_moe_prefill_quantized_async(ops, session, rank, stream, ticket, rows, ids,
                                               weights, bank, scratch, out, error, combine_sms);
    });
}

extern "C" int r10_moe_prefill_interleaved(
    const r5_moe_prefill_ops *ops, r5_ep_session *session, int rank, void *stream,
    uint64_t ticket, int64_t rows, void *source, const r5_ep_matrix *ids,
    const r5_ep_matrix *weights, void *const bank[4], void *const scratch[15], r5_ep_matrix *out,
    r5_moe_prefill_error *error, int combine_sms);

extern "C" int r10_moe_prefill_interleaved_on_stream(
    const r5_moe_prefill_ops *ops, r5_ep_session *session, int rank, cudaStream_t stream,
    uint64_t ticket, int64_t rows, void *source, const r5_ep_matrix *ids,
    const r5_ep_matrix *weights, void *const bank[4], void *const scratch[15], r5_ep_matrix *out,
    r5_moe_prefill_error *error, int combine_sms) {
    return r5_with_c10_stream(rank, stream, [&] {
        return r10_moe_prefill_interleaved(ops, session, rank, stream, ticket, rows, source, ids,
                                           weights, bank, scratch, out, error, combine_sms);
    });
}

// One dense DeepGEMM FP8 projection (libdense's r5_deepgemm_dense, operands
// {fp8, scales, weight, weight scales, output}) on `stream`, set as both the C10 and the TVM
// stream as r5_deepgemm_quant_dense_on_stream does.
using DenseGemm = int (*)(void *, void *const[5], int, int64_t, int64_t, int64_t);
using SetStreamFn = int (*)(int32_t, int32_t, void *, void **);

extern "C" int r10_dense_gemm_on_stream(DenseGemm gemm, void *entry, SetStreamFn set_stream,
                                        void *const pointers[5], int rank, int64_t m, int64_t n,
                                        int64_t k, cudaStream_t stream) {
    if (!gemm || !entry || !set_stream || !pointers || !stream) return -1001;
    return r5_with_c10_stream(rank, stream, [&] {
        void *previous = nullptr;
        if (set_stream(kDLCUDA, rank, stream, &previous)) return -1002;
        const int status = gemm(entry, pointers, rank, m, n, k);
        if (set_stream(kDLCUDA, rank, previous, nullptr)) return -1003;
        return status;
    });
}
