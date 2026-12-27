#include "decode_layer.h"

#ifndef GLM53F_CAPACITY_INPUT_TOKENS
#define GLM53F_CAPACITY_INPUT_TOKENS 128
#endif
/* Expanded DeepEP rows of one session: the worst case of every rank sending its full
 * input capacity to top-8 experts, each of the 36 local expert segments aligned to 128
 * rows. Same formula as expanded_capacity in r5_deepep/transport.cc. */
#define R5_MOE_EXPANDED_ROWS \
    (((8 * GLM53F_CAPACITY_INPUT_TOKENS * 8 + 127 * 36 + 127) / 128) * 128)
enum { hidden = 4096, intermediate = 2048, experts = 36, max_m = 1024,
       expanded = R5_MOE_EXPANDED_ROWS };

/* The expanded row count this library was built for; the owner checks it against the
 * transport session before routing decode steps through it. */
int r5_moe_decode_group_capacity(void) { return expanded; }

static CUdeviceptr device_pointer(void *pointer) {
    return (CUdeviceptr)(uintptr_t)pointer;
}

static int fail(struct r5_moe_layer_error *error, enum r5_moe_layer_stage stage, int status) {
    if (error) *error = (struct r5_moe_layer_error){stage, status};
    return 1;
}

static DLTensor view(void *data, int rank, DLDataType dtype, int ndim,
                     int64_t *shape, int64_t *strides) {
    return (DLTensor){.data = data, .device = {kDLCUDA, rank}, .ndim = ndim,
                      .dtype = dtype, .shape = shape, .strides = strides};
}

static int decode_impl(int route_status, int quantized, const struct r5_moe_layer_ops *ops, struct r5_ep_session *session,
                       int rank, void *stream, uint64_t sequence, int64_t rows,
                       void *hidden_bf16, const struct r5_ep_matrix *ids,
                       const struct r5_ep_matrix *routing, const struct r5_moe_layer_weights *weights,
                       const struct r5_moe_layer_workspace *scratch, struct r5_ep_matrix *out,
                       struct r5_moe_layer_error *error) {
    if (!ops || !session || rank < 0 || rank >= 8 || !stream || !sequence || rows < 0 || rows > 128 ||
        (rows && !hidden_bf16) || !ids || !routing || !weights || !scratch || !out) {
        return fail(error, R5_MOE_INPUT, -1);
    }
    *out = (struct r5_ep_matrix){0};
    if (!ops->dispatch || !ops->combine || !ops->quantize || !ops->expand || !ops->compact ||
        !ops->gemm || !ops->input_quant || !ops->activation_quant || !ops->masked_gemm ||
        !ops->set_stream || !ops->expand_kernel || !ops->compact_kernel ||
        (rows && (!scratch->input_fp8 || !scratch->input_scales)) ||
        !scratch->slab_fp8 || !scratch->slab_scales || !scratch->expert_counts ||
        !scratch->overflow || !scratch->gate_up || !scratch->activation ||
        !scratch->activation_scales || !scratch->down || !scratch->weighted_rows ||
        !weights->gate_up || !weights->gate_up_scales || !weights->down || !weights->down_scales) {
        return fail(error, R5_MOE_INPUT, -1);
    }
    const DLDataType bf16 = {kDLBfloat, 16, 1}, fp8 = {kDLFloat8_e4m3fn, 8, 1};
    const DLDataType i32 = {kDLInt, 32, 1};
    const int64_t padded = (rows + 3) & ~INT64_C(3);
    int64_t input_shape[] = {rows, hidden}, input_strides[] = {hidden, 1};
    int64_t scale_shape[] = {rows, hidden / 512}, scale_strides[] = {1, padded};
    struct r5_ep_matrix dispatch_in = {
        scratch->input_fp8, (uint64_t)(rows * hidden), rows, hidden, hidden, 1,
    };
    struct r5_ep_matrix dispatch_scale = {
        scratch->input_scales, rows ? (uint64_t)((rows + (hidden / 512 - 1) * padded) * 4) : 0,
        rows, hidden / 512, 1, padded,
    };
    int status;
    /* Pre-quantized: a quantized caller already wrote the rows into the transport frame. */
    if (rows && !quantized) {
        DLTensor src = view(hidden_bf16, rank, bf16, 2, input_shape, input_strides);
        DLTensor xq = view(scratch->input_fp8, rank, fp8, 2, input_shape, input_strides);
        DLTensor xs = view(scratch->input_scales, rank, i32, 2, scale_shape, scale_strides);
        status = ops->quantize(ops->input_quant, ops->set_stream, stream, &src, &xq, &xs, 0, -1);
        if (status) return fail(error, R5_MOE_INPUT_QUANT, status);
    }
    struct r5_ep_dispatch_result received = {0};
    status = ops->dispatch(session, stream, sequence, &dispatch_in, &dispatch_scale, ids, routing, &received);
    if (status) return fail(error, R5_MOE_DISPATCH, status);
    if (received.activations.rows != expanded || received.scales.column_stride != expanded ||
        received.expert_prefix.rows != experts || received.weights.rows != expanded) {
        return fail(error, R5_MOE_DISPATCH, -1);
    }
    status = ops->expand(ops->expand_kernel, (CUstream)stream, device_pointer(received.expert_prefix.data),
                         device_pointer(received.activations.data), device_pointer(received.scales.data),
                         device_pointer(scratch->slab_fp8), device_pointer(scratch->slab_scales),
                         device_pointer(scratch->expert_counts), device_pointer(scratch->overflow),
                         route_status && rows > 0 ? 0 : 1);
    if (status) return fail(error, R5_MOE_EXPAND, status);
    void *gate_args[] = {scratch->slab_fp8, scratch->slab_scales, weights->gate_up,
                         weights->gate_up_scales, scratch->gate_up, scratch->expert_counts};
    status = ops->gemm(ops->masked_gemm, gate_args, rank, max_m, intermediate * 2, hidden, 1, stream);
    if (status) return fail(error, R5_MOE_GATE_UP, status);

    int64_t gate_shape[] = {experts, max_m, intermediate * 2};
    int64_t gate_strides[] = {max_m * intermediate * 2, intermediate * 2, 1};
    int64_t act_shape[] = {experts, max_m, intermediate};
    int64_t act_strides[] = {max_m * intermediate, intermediate, 1};
    int64_t act_scale_shape[] = {experts, max_m, intermediate / 512};
    int64_t act_scale_strides[] = {max_m * (intermediate / 512), 1, max_m};
    int64_t mask_shape[] = {experts}, mask_strides[] = {1};
    DLTensor gate = view(scratch->gate_up, rank, bf16, 3, gate_shape, gate_strides);
    DLTensor act = view(scratch->activation, rank, fp8, 3, act_shape, act_strides);
    DLTensor act_sf = view(scratch->activation_scales, rank, i32, 3, act_scale_shape, act_scale_strides);
    DLTensor mask = view(scratch->expert_counts, rank, i32, 1, mask_shape, mask_strides);
    status = ops->quantize(ops->activation_quant, ops->set_stream, stream, &gate, &act, &act_sf, &mask, -1);
    if (status) return fail(error, R5_MOE_ACTIVATION, status);

    void *down_args[] = {scratch->activation, scratch->activation_scales, weights->down,
                         weights->down_scales, scratch->down, scratch->expert_counts};
    status = ops->gemm(ops->masked_gemm, down_args, rank, max_m, hidden, intermediate, 1, stream);
    if (status) return fail(error, R5_MOE_DOWN, status);
    status = ops->compact(ops->compact_kernel, (CUstream)stream, device_pointer(received.expert_prefix.data),
                          device_pointer(scratch->down), device_pointer(scratch->weighted_rows),
                          device_pointer(received.weights.data));
    if (status) return fail(error, R5_MOE_COMPACT, status);
    struct r5_ep_matrix weighted = {
        scratch->weighted_rows, (uint64_t)(expanded * hidden * 2), expanded, hidden, hidden, 1,
    };
    status = ops->combine(session, stream, sequence, &weighted, out);
    if (status) return fail(error, R5_MOE_COMBINE, status);
    return 0;
}

int r5_moe_decode_eager(const struct r5_moe_layer_ops *ops, struct r5_ep_session *session,
    int rank, void *stream, uint64_t sequence, int64_t rows, void *hidden_bf16,
    const struct r5_ep_matrix *ids, const struct r5_ep_matrix *routing,
    const struct r5_moe_layer_weights *weights, const struct r5_moe_layer_workspace *scratch,
    struct r5_ep_matrix *out, struct r5_moe_layer_error *error) {
    return decode_impl(0, 0, ops, session, rank, stream, sequence, rows, hidden_bf16,
                       ids, routing, weights, scratch, out, error);
}

/* Pre-quantized: the input rows are already quantized into scratch->input_fp8 and input_scales. */
int r10_moe_decode_quantized(const struct r5_moe_layer_ops *ops, struct r5_ep_session *session,
    int rank, void *stream, uint64_t sequence, int64_t rows, void *hidden_bf16,
    const struct r5_ep_matrix *ids, const struct r5_ep_matrix *routing,
    const struct r5_moe_layer_weights *weights, const struct r5_moe_layer_workspace *scratch,
    struct r5_ep_matrix *out, struct r5_moe_layer_error *error) {
    return decode_impl(0, 1, ops, session, rank, stream, sequence, rows, hidden_bf16,
                       ids, routing, weights, scratch, out, error);
}

/* Low-latency slab rows per expert: 8 ranks x R10_EP_LL_MAX_TOKENS (128), the masked GEMM's
 * max_m. */
int r10_moe_decode_ll_slab_rows(void) { return max_m; }

static int matrix_is(const struct r5_ep_matrix *matrix, int64_t rows, int64_t columns,
                     uint64_t element) {
    return matrix->rows == rows && matrix->columns == columns && matrix->row_stride == columns &&
           matrix->column_stride == 1 && (rows == 0 || matrix->data) &&
           matrix->bytes >= (uint64_t)(rows * columns) * element;
}

int r10_moe_decode_ll(const struct r5_moe_layer_ops *ops, const struct r10_moe_ll_ops *ll_ops,
                      struct r10_ep_ll *session, int rank, void *stream, int64_t rows,
                      void *hidden_bf16, const struct r5_ep_matrix *ids,
                      const struct r5_ep_matrix *routing, const struct r5_moe_layer_weights *weights,
                      const struct r5_moe_layer_workspace *scratch, struct r5_ep_matrix *out,
                      struct r5_moe_layer_error *error) {
    if (!ops || !ll_ops || !session || rank < 0 || rank >= 8 || !stream || rows < 0 ||
        rows > max_m / 8 || (rows && !hidden_bf16) || !ids || !routing || !weights || !scratch ||
        !out) {
        return fail(error, R5_MOE_INPUT, -1);
    }
    *out = (struct r5_ep_matrix){0};
    if (!ll_ops->dispatch || !ll_ops->combine || !ops->quantize || !ops->gemm ||
        !ops->activation_quant || !ops->masked_gemm || !ops->set_stream ||
        !scratch->slab_fp8 || !scratch->slab_scales || !scratch->expert_counts ||
        !scratch->gate_up || !scratch->activation || !scratch->activation_scales ||
        !scratch->down || !weights->gate_up || !weights->gate_up_scales || !weights->down ||
        !weights->down_scales || !matrix_is(ids, rows, 8, 8) || !matrix_is(routing, rows, 8, 4)) {
        return fail(error, R5_MOE_INPUT, -1);
    }
    int status = ll_ops->dispatch(session, stream, rows, hidden_bf16, ids->data, scratch->slab_fp8,
                                  scratch->slab_scales, scratch->expert_counts);
    if (status) return fail(error, R5_MOE_DISPATCH, status);
    void *gate_args[] = {scratch->slab_fp8, scratch->slab_scales, weights->gate_up,
                         weights->gate_up_scales, scratch->gate_up, scratch->expert_counts};
    status = ops->gemm(ops->masked_gemm, gate_args, rank, max_m, intermediate * 2, hidden, 1, stream);
    if (status) return fail(error, R5_MOE_GATE_UP, status);

    const DLDataType bf16 = {kDLBfloat, 16, 1}, fp8 = {kDLFloat8_e4m3fn, 8, 1};
    const DLDataType i32 = {kDLInt, 32, 1};
    int64_t gate_shape[] = {experts, max_m, intermediate * 2};
    int64_t gate_strides[] = {max_m * intermediate * 2, intermediate * 2, 1};
    int64_t act_shape[] = {experts, max_m, intermediate};
    int64_t act_strides[] = {max_m * intermediate, intermediate, 1};
    int64_t act_scale_shape[] = {experts, max_m, intermediate / 512};
    int64_t act_scale_strides[] = {max_m * (intermediate / 512), 1, max_m};
    int64_t mask_shape[] = {experts}, mask_strides[] = {1};
    DLTensor gate = view(scratch->gate_up, rank, bf16, 3, gate_shape, gate_strides);
    DLTensor act = view(scratch->activation, rank, fp8, 3, act_shape, act_strides);
    DLTensor act_sf = view(scratch->activation_scales, rank, i32, 3, act_scale_shape, act_scale_strides);
    DLTensor mask = view(scratch->expert_counts, rank, i32, 1, mask_shape, mask_strides);
    status = ops->quantize(ops->activation_quant, ops->set_stream, stream, &gate, &act, &act_sf, &mask, -1);
    if (status) return fail(error, R5_MOE_ACTIVATION, status);

    void *down_args[] = {scratch->activation, scratch->activation_scales, weights->down,
                         weights->down_scales, scratch->down, scratch->expert_counts};
    status = ops->gemm(ops->masked_gemm, down_args, rank, max_m, hidden, intermediate, 1, stream);
    if (status) return fail(error, R5_MOE_DOWN, status);
    status = ll_ops->combine(session, stream, rows, scratch->down, ids->data, routing->data, out);
    if (status) return fail(error, R5_MOE_COMBINE, status);
    return 0;
}

int r7_moe_decode_route_status(const struct r5_moe_layer_ops *ops, struct r5_ep_session *session,
    int rank, void *stream, uint64_t sequence, int64_t rows, void *hidden_bf16,
    const struct r5_ep_matrix *ids, const struct r5_ep_matrix *routing,
    const struct r5_moe_layer_weights *weights, const struct r5_moe_layer_workspace *scratch,
    struct r5_ep_matrix *out, struct r5_moe_layer_error *error) {
    return decode_impl(1, 0, ops, session, rank, stream, sequence, rows, hidden_bf16,
                       ids, routing, weights, scratch, out, error);
}
