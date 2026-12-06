/* deep_ep_nccl_ag_rs.cpp -- line-1 adoption lane (section B-16.1): a thin
 * wrapper over the system NCCL all-gather / reduce-scatter-sum surface used by
 * vLLM's AgRs all2all, plus the local routing adaptation (gather all tokens,
 * select the rows owned by this rank's contiguous expert slab).
 *
 * Mechanism, transcribed from vLLM 0.29.0 (see the header for file:line):
 *   dispatch  all_gatherv : uniform -> ncclAllGather
 *                           variable -> ncclGroupStart + ncclBroadcast(root=r)
 *                                       + ncclGroupEnd, nested in one outer group
 *                                       when several tensors are gathered
 *   combine   reduce_scatter_sum : uniform -> ncclReduceScatter(op=Sum)
 *                           variable -> ncclGroupStart + ncclReduce(root=r)
 *                                       + ncclGroupEnd
 * There is no rendezvous barrier, no per-channel count protocol and no per-slot
 * weight broadcast: the reductions are plain NCCL sums, so per-slot weights must
 * be applied by the caller BEFORE the combine (the route helper returns them).
 *
 * Default OFF: every NCCL-touching entry point returns
 * DEEP_EP_AGRS_ERR_DISABLED unless IG_EP_NCCL_AG_RS=1; with the switch unset not
 * a single NCCL symbol is called (the CPU gate asserts the call counter is 0).
 *
 * English-only code.
 */
#include "deep_ep_nccl_ag_rs.h"

#if !defined(DEEP_EP_AGRS_NCCL_SHIM)
#include <cuda_runtime.h>
#endif
#include <nccl.h>

#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <vector>

namespace {

thread_local std::string g_last_error = "ok";

deep_ep_agrs_status fail(deep_ep_agrs_status st, const char* fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    g_last_error = buf;
    return st;
}

deep_ep_agrs_status ok() {
    g_last_error = "ok";
    return DEEP_EP_AGRS_OK;
}

int elem_size(int32_t dtype) {
    switch (dtype) {
        case DEEP_EP_AGRS_DTYPE_BF16:  return 2;
        case DEEP_EP_AGRS_DTYPE_FP32:  return 4;
        case DEEP_EP_AGRS_DTYPE_INT32: return 4;
        case DEEP_EP_AGRS_DTYPE_INT64: return 8;
        default:                       return 0;
    }
}

ncclDataType_t to_nccl_dtype(int32_t dtype) {
    switch (dtype) {
        case DEEP_EP_AGRS_DTYPE_BF16:  return ncclBfloat16;
        case DEEP_EP_AGRS_DTYPE_FP32:  return ncclFloat32;
        case DEEP_EP_AGRS_DTYPE_INT32: return ncclInt32;
        case DEEP_EP_AGRS_DTYPE_INT64: return ncclInt64;
        default:                       return ncclNumTypes; /* invalid marker */
    }
}

bool world_supported(int32_t world) {
    return world == 2 || world == 4 || world == 8;
}

deep_ep_agrs_status check_nccl(ncclResult_t rc, const char* what) {
    if (rc == ncclSuccess) return DEEP_EP_AGRS_OK;
    const char* s = ncclGetErrorString(rc);
    return fail(DEEP_EP_AGRS_ERR_NCCL, "%s: nccl error %d (%s)", what, (int)rc,
                s != nullptr ? s : "?");
}

struct CommHandle {
    ncclComm_t comm = nullptr;
    int32_t world = 0;
    int32_t rank = 0;
};

CommHandle* as_handle(deep_ep_agrs_comm comm) { return static_cast<CommHandle*>(comm); }

}  // namespace

/* --- switch / diagnostics --- */

int deep_ep_agrs_enabled(void) {
    const char* v = std::getenv("IG_EP_NCCL_AG_RS");
    return (v != nullptr && std::strcmp(v, "1") == 0) ? 1 : 0;
}

const char* deep_ep_agrs_last_error(void) { return g_last_error.c_str(); }

const char* deep_ep_agrs_abi_version(void) {
    return "dcp-route-c0/1 (vLLM 0.29.0 all2all.py:101-149 + pynccl.py:199-320; NCCL 2.31.2)";
}

const char* deep_ep_agrs_status_str(deep_ep_agrs_status st) {
    switch (st) {
        case DEEP_EP_AGRS_OK:                    return "OK";
        case DEEP_EP_AGRS_ERR_DISABLED:          return "DISABLED";
        case DEEP_EP_AGRS_ERR_INVALID_ARG:       return "INVALID_ARG";
        case DEEP_EP_AGRS_ERR_UNSUPPORTED_WORLD: return "UNSUPPORTED_WORLD";
        case DEEP_EP_AGRS_ERR_UNSUPPORTED_DTYPE: return "UNSUPPORTED_DTYPE";
        case DEEP_EP_AGRS_ERR_LAYOUT:            return "LAYOUT";
        case DEEP_EP_AGRS_ERR_CAPACITY:          return "CAPACITY";
        case DEEP_EP_AGRS_ERR_NCCL:              return "NCCL";
        case DEEP_EP_AGRS_ERR_INTERNAL:          return "INTERNAL";
        default:                                 return "UNKNOWN";
    }
}

/* --- pure validation / scale self-check --- */

deep_ep_agrs_status deep_ep_agrs_validate_ag(int32_t world, const int32_t* sizes,
                                             int32_t cols, int32_t dtype,
                                             int64_t capacity_tokens, int32_t row_rank,
                                             deep_ep_agrs_ag_stats* out) {
    if (sizes == nullptr || out == nullptr) {
        return fail(DEEP_EP_AGRS_ERR_INVALID_ARG, "validate_ag: sizes/out is NULL");
    }
    if (!world_supported(world)) {
        return fail(DEEP_EP_AGRS_ERR_UNSUPPORTED_WORLD,
                    "validate_ag: world=%d not in {2,4,8}", world);
    }
    if (row_rank < 0 || row_rank >= world) {
        return fail(DEEP_EP_AGRS_ERR_INVALID_ARG, "validate_ag: rank=%d out of [0,%d)",
                    row_rank, world);
    }
    if (cols <= 0) {
        return fail(DEEP_EP_AGRS_ERR_INVALID_ARG, "validate_ag: cols=%d must be > 0", cols);
    }
    const int es = elem_size(dtype);
    if (es == 0) {
        return fail(DEEP_EP_AGRS_ERR_UNSUPPORTED_DTYPE, "validate_ag: dtype=%d unknown", dtype);
    }
    int32_t mn = sizes[0];
    int32_t mx = sizes[0];
    int64_t total = 0;
    for (int32_t r = 0; r < world; ++r) {
        if (sizes[r] < 0) {
            return fail(DEEP_EP_AGRS_ERR_INVALID_ARG,
                        "validate_ag: sizes[%d]=%d must be >= 0", r, sizes[r]);
        }
        if (sizes[r] < mn) mn = sizes[r];
        if (sizes[r] > mx) mx = sizes[r];
        total += sizes[r];
    }
    if (total <= 0) {
        return fail(DEEP_EP_AGRS_ERR_INVALID_ARG, "validate_ag: sum(sizes)=0, no tokens");
    }
    if (capacity_tokens > 0 && total > capacity_tokens) {
        return fail(DEEP_EP_AGRS_ERR_CAPACITY,
                    "validate_ag: sum(sizes)=%lld over capacity=%lld (AG staging)",
                    (long long)total, (long long)capacity_tokens);
    }
    out->world = world;
    out->cols = cols;
    out->dtype = dtype;
    out->min_tokens_per_rank = mn;
    out->max_tokens_per_rank = mx;
    out->total_tokens = total;
    out->ag_bytes_send = (int64_t)sizes[row_rank] * cols * es;
    out->ag_bytes_per_rank = total * cols * es;
    return ok();
}

deep_ep_agrs_status deep_ep_agrs_validate_rs(int32_t world, int32_t tokens_per_rank,
                                             int32_t cols, int32_t dtype,
                                             int64_t capacity_tokens,
                                             deep_ep_agrs_rs_stats* out) {
    if (out == nullptr) {
        return fail(DEEP_EP_AGRS_ERR_INVALID_ARG, "validate_rs: out is NULL");
    }
    if (!world_supported(world)) {
        return fail(DEEP_EP_AGRS_ERR_UNSUPPORTED_WORLD,
                    "validate_rs: world=%d not in {2,4,8}", world);
    }
    if (dtype != DEEP_EP_AGRS_DTYPE_BF16) {
        return fail(DEEP_EP_AGRS_ERR_UNSUPPORTED_DTYPE,
                    "validate_rs: dtype=%d; the traced combine is ReduceScatter_Sum_bf16",
                    dtype);
    }
    if (cols <= 0 || tokens_per_rank <= 0) {
        return fail(DEEP_EP_AGRS_ERR_INVALID_ARG,
                    "validate_rs: cols=%d tokens_per_rank=%d must be > 0", cols,
                    tokens_per_rank);
    }
    const int64_t total = (int64_t)world * tokens_per_rank;
    if (capacity_tokens > 0 && total > capacity_tokens) {
        return fail(DEEP_EP_AGRS_ERR_CAPACITY,
                    "validate_rs: world*tokens=%lld over capacity=%lld", (long long)total,
                    (long long)capacity_tokens);
    }
    out->world = world;
    out->cols = cols;
    out->dtype = dtype;
    out->tokens_per_rank = tokens_per_rank;
    out->total_rows = total;
    out->rs_bytes_in = total * cols * 2;
    out->rs_bytes_out = (int64_t)tokens_per_rank * cols * 2;
    return ok();
}

/* --- NCCL collective surface --- */

deep_ep_agrs_status deep_ep_agrs_comm_get_unique_id(void* out_unique_id) {
    if (!deep_ep_agrs_enabled()) {
        return fail(DEEP_EP_AGRS_ERR_DISABLED,
                    "comm_get_unique_id: IG_EP_NCCL_AG_RS != 1 (lane default OFF)");
    }
    if (out_unique_id == nullptr) {
        return fail(DEEP_EP_AGRS_ERR_INVALID_ARG, "comm_get_unique_id: out is NULL");
    }
    ncclUniqueId id;
    std::memset(&id, 0, sizeof(id));
    deep_ep_agrs_status st = check_nccl(ncclGetUniqueId(&id), "ncclGetUniqueId");
    if (st != DEEP_EP_AGRS_OK) return st;
    std::memcpy(out_unique_id, &id, sizeof(id));
    return ok();
}

deep_ep_agrs_status deep_ep_agrs_comm_create(const void* unique_id, int32_t world,
                                             int32_t rank, deep_ep_agrs_comm* out_comm) {
    if (!deep_ep_agrs_enabled()) {
        return fail(DEEP_EP_AGRS_ERR_DISABLED,
                    "comm_create: IG_EP_NCCL_AG_RS != 1 (lane default OFF)");
    }
    if (out_comm == nullptr) {
        return fail(DEEP_EP_AGRS_ERR_INVALID_ARG, "comm_create: out_comm is NULL");
    }
    *out_comm = nullptr;
    if (unique_id == nullptr) {
        return fail(DEEP_EP_AGRS_ERR_INVALID_ARG, "comm_create: unique_id is NULL");
    }
    if (!world_supported(world)) {
        return fail(DEEP_EP_AGRS_ERR_UNSUPPORTED_WORLD,
                    "comm_create: world=%d not in {2,4,8}", world);
    }
    if (rank < 0 || rank >= world) {
        return fail(DEEP_EP_AGRS_ERR_INVALID_ARG, "comm_create: rank=%d out of [0,%d)", rank,
                    world);
    }
    ncclUniqueId id;
    std::memcpy(&id, unique_id, sizeof(id));
    CommHandle* h = new (std::nothrow) CommHandle();
    if (h == nullptr) {
        return fail(DEEP_EP_AGRS_ERR_INTERNAL, "comm_create: out of memory");
    }
    deep_ep_agrs_status st = check_nccl(
        ncclCommInitRank(&h->comm, world, id, rank), "ncclCommInitRank");
    if (st != DEEP_EP_AGRS_OK) {
        delete h;
        return st;
    }
    h->world = world;
    h->rank = rank;
    *out_comm = h;
    return ok();
}

deep_ep_agrs_status deep_ep_agrs_comm_destroy(deep_ep_agrs_comm comm) {
    if (!deep_ep_agrs_enabled()) {
        return fail(DEEP_EP_AGRS_ERR_DISABLED,
                    "comm_destroy: IG_EP_NCCL_AG_RS != 1 (lane default OFF)");
    }
    CommHandle* h = as_handle(comm);
    if (h == nullptr) {
        return fail(DEEP_EP_AGRS_ERR_INVALID_ARG, "comm_destroy: comm is NULL");
    }
    /* vLLM pynccl.py:148-164 aborts instead of destroying: ncclCommDestroy can
     * block until captured graphs on this comm are released. */
    deep_ep_agrs_status st = check_nccl(ncclCommAbort(h->comm), "ncclCommAbort");
    delete h;
    return st;
}

deep_ep_agrs_status deep_ep_agrs_nccl_version(int32_t* out_version) {
    if (!deep_ep_agrs_enabled()) {
        return fail(DEEP_EP_AGRS_ERR_DISABLED,
                    "nccl_version: IG_EP_NCCL_AG_RS != 1 (lane default OFF)");
    }
    if (out_version == nullptr) {
        return fail(DEEP_EP_AGRS_ERR_INVALID_ARG, "nccl_version: out is NULL");
    }
    int v = 0;
    deep_ep_agrs_status st = check_nccl(ncclGetVersion(&v), "ncclGetVersion");
    if (st != DEEP_EP_AGRS_OK) return st;
    *out_version = v;
    return ok();
}

deep_ep_agrs_status deep_ep_agrs_all_gatherv(deep_ep_agrs_comm comm, void* stream,
                                             const int32_t* sizes, int32_t world,
                                             const deep_ep_agrs_tensor* tensors,
                                             int32_t num_tensors) {
    if (!deep_ep_agrs_enabled()) {
        return fail(DEEP_EP_AGRS_ERR_DISABLED,
                    "all_gatherv: IG_EP_NCCL_AG_RS != 1 (lane default OFF)");
    }
    CommHandle* h = as_handle(comm);
    if (h == nullptr || sizes == nullptr || tensors == nullptr || num_tensors <= 0) {
        return fail(DEEP_EP_AGRS_ERR_INVALID_ARG,
                    "all_gatherv: comm/sizes/tensors invalid (num_tensors=%d)", num_tensors);
    }
    if (world != h->world || !world_supported(world)) {
        return fail(DEEP_EP_AGRS_ERR_LAYOUT, "all_gatherv: world=%d != comm world=%d", world,
                    h->world);
    }
    int64_t total = 0;
    bool uniform = true;
    for (int32_t r = 0; r < world; ++r) {
        if (sizes[r] < 0) {
            return fail(DEEP_EP_AGRS_ERR_INVALID_ARG, "all_gatherv: sizes[%d]=%d < 0", r,
                        sizes[r]);
        }
        if (sizes[r] != sizes[0]) uniform = false;
        total += sizes[r];
    }
    if (total <= 0) {
        return fail(DEEP_EP_AGRS_ERR_INVALID_ARG, "all_gatherv: sum(sizes)=0");
    }
    for (int32_t t = 0; t < num_tensors; ++t) {
        if (tensors[t].send == nullptr || tensors[t].recv == nullptr) {
            return fail(DEEP_EP_AGRS_ERR_INVALID_ARG, "all_gatherv: tensor[%d] ptr NULL", t);
        }
        if (tensors[t].cols <= 0 || elem_size(tensors[t].dtype) == 0) {
            return fail(DEEP_EP_AGRS_ERR_INVALID_ARG,
                        "all_gatherv: tensor[%d] cols=%d dtype=%d invalid", t,
                        tensors[t].cols, tensors[t].dtype);
        }
    }

    cudaStream_t cs = reinterpret_cast<cudaStream_t>(stream);
    deep_ep_agrs_status st;
    /* vLLM cuda_communicator.py:665-669 wraps a multi-tensor gather in one
     * outer group; each variable-size tensor keeps its own inner group.
     * Every early return closes any group it opened: an unbalanced NCCL group
     * would poison the following collectives (fail-loud must not leak state). */
    const bool outer = num_tensors > 1;
    if (outer) {
        st = check_nccl(ncclGroupStart(), "all_gatherv: outer ncclGroupStart");
        if (st != DEEP_EP_AGRS_OK) return st;
    }
    for (int32_t t = 0; t < num_tensors; ++t) {
        const deep_ep_agrs_tensor& tn = tensors[t];
        const ncclDataType_t nd = to_nccl_dtype(tn.dtype);
        if (uniform) {
            /* vLLM pynccl.py:199-220 all_gather -> ncclAllGather */
            st = check_nccl(ncclAllGather(tn.send, tn.recv, (size_t)sizes[0] * tn.cols, nd,
                                          h->comm, cs),
                            "ncclAllGather");
            if (st != DEEP_EP_AGRS_OK) {
                if (outer) ncclGroupEnd();
                return st;
            }
        } else {
            /* vLLM pynccl.py:222-255 all_gatherv -> per-root ncclBroadcast */
            st = check_nccl(ncclGroupStart(), "all_gatherv: ncclGroupStart");
            if (st != DEEP_EP_AGRS_OK) {
                if (outer) ncclGroupEnd();
                return st;
            }
            int64_t off = 0;
            for (int32_t r = 0; r < world; ++r) {
                char* dst = static_cast<char*>(tn.recv) +
                            off * (int64_t)tn.cols * elem_size(tn.dtype);
                st = check_nccl(ncclBroadcast(tn.send, dst, (size_t)sizes[r] * tn.cols, nd, r,
                                              h->comm, cs),
                                "ncclBroadcast");
                if (st != DEEP_EP_AGRS_OK) {
                    ncclGroupEnd(); /* close the inner group, keep the error */
                    if (outer) ncclGroupEnd();
                    return st;
                }
                off += sizes[r];
            }
            st = check_nccl(ncclGroupEnd(), "all_gatherv: ncclGroupEnd");
            if (st != DEEP_EP_AGRS_OK) {
                if (outer) ncclGroupEnd();
                return st;
            }
        }
    }
    if (outer) {
        st = check_nccl(ncclGroupEnd(), "all_gatherv: outer ncclGroupEnd");
        if (st != DEEP_EP_AGRS_OK) return st;
    }
    return ok();
}

deep_ep_agrs_status deep_ep_agrs_reduce_scatter_sum(deep_ep_agrs_comm comm, void* stream,
                                                    const int32_t* sizes, int32_t world,
                                                    int32_t cols, const void* send,
                                                    void* recv, int32_t dtype) {
    if (!deep_ep_agrs_enabled()) {
        return fail(DEEP_EP_AGRS_ERR_DISABLED,
                    "reduce_scatter_sum: IG_EP_NCCL_AG_RS != 1 (lane default OFF)");
    }
    CommHandle* h = as_handle(comm);
    if (h == nullptr || sizes == nullptr || send == nullptr || recv == nullptr) {
        return fail(DEEP_EP_AGRS_ERR_INVALID_ARG, "reduce_scatter_sum: NULL argument");
    }
    if (world != h->world || !world_supported(world)) {
        return fail(DEEP_EP_AGRS_ERR_LAYOUT,
                    "reduce_scatter_sum: world=%d != comm world=%d", world, h->world);
    }
    if (dtype != DEEP_EP_AGRS_DTYPE_BF16) {
        return fail(DEEP_EP_AGRS_ERR_UNSUPPORTED_DTYPE,
                    "reduce_scatter_sum: dtype=%d; the traced combine is bf16 Sum", dtype);
    }
    if (cols <= 0) {
        return fail(DEEP_EP_AGRS_ERR_INVALID_ARG, "reduce_scatter_sum: cols=%d", cols);
    }
    bool uniform = true;
    for (int32_t r = 0; r < world; ++r) {
        if (sizes[r] < 0) {
            return fail(DEEP_EP_AGRS_ERR_INVALID_ARG, "reduce_scatter_sum: sizes[%d]=%d", r,
                        sizes[r]);
        }
        if (sizes[r] != sizes[0]) uniform = false;
    }
    const int es = elem_size(dtype);
    const ncclDataType_t nd = to_nccl_dtype(dtype);
    cudaStream_t cs = reinterpret_cast<cudaStream_t>(stream);
    deep_ep_agrs_status st;
    if (uniform) {
        /* vLLM pynccl.py:257-283 reduce_scatter -> ncclReduceScatter */
        st = check_nccl(ncclReduceScatter(send, recv, (size_t)sizes[h->rank] * cols, nd,
                                          ncclSum, h->comm, cs),
                        "ncclReduceScatter");
        if (st != DEEP_EP_AGRS_OK) return st;
    } else {
        /* vLLM pynccl.py:285-320 reduce_scatterv -> per-root ncclReduce */
        st = check_nccl(ncclGroupStart(), "reduce_scatter_sum: ncclGroupStart");
        if (st != DEEP_EP_AGRS_OK) return st;
        int64_t off = 0;
        for (int32_t r = 0; r < world; ++r) {
            const char* chunk = static_cast<const char*>(send) + off * (int64_t)cols * es;
            st = check_nccl(ncclReduce(chunk, recv, (size_t)sizes[r] * cols, nd, ncclSum, r,
                                       h->comm, cs),
                            "ncclReduce");
            if (st != DEEP_EP_AGRS_OK) {
                ncclGroupEnd(); /* close the group, keep the error */
                return st;
            }
            off += sizes[r];
        }
        st = check_nccl(ncclGroupEnd(), "reduce_scatter_sum: ncclGroupEnd");
        if (st != DEEP_EP_AGRS_OK) return st;
    }
    return ok();
}

/* --- local routing adaptation --- */

deep_ep_agrs_status deep_ep_agrs_route_local(const deep_ep_agrs_route_args* args,
                                             int32_t* out_expert_offsets,
                                             int32_t* out_row_token,
                                             int32_t* out_row_slot,
                                             float* out_row_weight,
                                             deep_ep_agrs_route_stats* out_stats) {
    if (args == nullptr || out_expert_offsets == nullptr || out_row_token == nullptr ||
        out_row_slot == nullptr || out_stats == nullptr) {
        return fail(DEEP_EP_AGRS_ERR_INVALID_ARG, "route_local: NULL argument");
    }
    if (!world_supported(args->world)) {
        return fail(DEEP_EP_AGRS_ERR_UNSUPPORTED_WORLD,
                    "route_local: world=%d not in {2,4,8}", args->world);
    }
    if (args->rank < 0 || args->rank >= args->world) {
        return fail(DEEP_EP_AGRS_ERR_INVALID_ARG, "route_local: rank=%d out of [0,%d)",
                    args->rank, args->world);
    }
    if (args->num_experts <= 0 || args->num_experts % args->world != 0) {
        return fail(DEEP_EP_AGRS_ERR_INVALID_ARG,
                    "route_local: num_experts=%d must be positive and divisible by world=%d",
                    args->num_experts, args->world);
    }
    if (args->num_topk < 1 || args->num_topk > 64) {
        return fail(DEEP_EP_AGRS_ERR_INVALID_ARG, "route_local: num_topk=%d out of [1,64]",
                    args->num_topk);
    }
    /* The gathered token count is NOT required to be a multiple of world: a
     * variable-size dispatch (sizes[] differing per rank, the grouped
     * ncclBroadcast arm) yields any total. Only the expert split must divide
     * world (checked above). Measured on a B200 host 2026-10-11: the variable arm's
     * total of 60 died here at 8 ranks before this fix. */
    if (args->num_tokens_total < 0) {
        return fail(DEEP_EP_AGRS_ERR_INVALID_ARG,
                    "route_local: num_tokens_total=%d must be >= 0", args->num_tokens_total);
    }
    if (args->topk_ids == nullptr) {
        return fail(DEEP_EP_AGRS_ERR_INVALID_ARG, "route_local: topk_ids is NULL");
    }
    if (args->capacity_rows_per_rank < 0) {
        return fail(DEEP_EP_AGRS_ERR_INVALID_ARG,
                    "route_local: capacity_rows_per_rank=%d must be >= 0",
                    args->capacity_rows_per_rank);
    }
    if (args->drop_over_capacity != 0 && args->drop_over_capacity != 1) {
        return fail(DEEP_EP_AGRS_ERR_INVALID_ARG,
                    "route_local: drop_over_capacity=%d must be 0 or 1",
                    args->drop_over_capacity);
    }

    const int32_t local_experts = args->num_experts / args->world;
    const int32_t base = args->rank * local_experts;
    const int64_t rows = (int64_t)args->num_tokens_total * args->num_topk;
    std::vector<int32_t> counts((size_t)local_experts, 0);

    int64_t selected = 0;
    for (int64_t row = 0; row < rows; ++row) {
        const int32_t gid = args->topk_ids[row];
        if (gid < 0) continue; /* -1 sentinel = padded / empty slot */
        if (gid >= args->num_experts) {
            return fail(DEEP_EP_AGRS_ERR_INVALID_ARG,
                        "route_local: topk_ids[%lld]=%d out of [0,%d)", (long long)row, gid,
                        args->num_experts);
        }
        const int32_t owner = gid / local_experts;
        if (owner == args->rank) {
            counts[(size_t)(gid - base)] += 1;
            selected += 1;
        }
    }

    const int64_t cap = args->capacity_rows_per_rank > 0
                            ? (int64_t)args->capacity_rows_per_rank
                            : selected;
    if (selected > cap && args->drop_over_capacity == 0) {
        return fail(DEEP_EP_AGRS_ERR_CAPACITY,
                    "route_local: selected=%lld over capacity=%lld (rank %d)",
                    (long long)selected, (long long)cap, args->rank);
    }

    int64_t kept = 0;
    out_expert_offsets[0] = 0;
    for (int32_t e = 0; e < local_experts; ++e) {
        int64_t c = counts[(size_t)e];
        if (kept + c > cap) c = cap - kept;
        if (c < 0) c = 0;
        kept += c;
        out_expert_offsets[e + 1] = (int32_t)kept;
    }

    std::vector<int32_t> cursor((size_t)local_experts, 0);
    for (int32_t e = 0; e < local_experts; ++e) cursor[(size_t)e] = out_expert_offsets[e];

    int64_t dropped = 0;
    for (int64_t row = 0; row < rows; ++row) {
        const int32_t gid = args->topk_ids[row];
        if (gid < 0) continue;
        const int32_t owner = gid / local_experts;
        if (owner != args->rank) continue;
        const int32_t e = gid - base;
        const int32_t pos = cursor[(size_t)e];
        if (pos < out_expert_offsets[e + 1]) {
            out_row_token[pos] = (int32_t)(row / args->num_topk);
            out_row_slot[pos] = (int32_t)(row % args->num_topk);
            if (out_row_weight != nullptr) {
                out_row_weight[pos] = args->topk_weights != nullptr ? args->topk_weights[row]
                                                                    : 1.0f;
            }
            cursor[(size_t)e] = pos + 1;
        } else {
            dropped += 1;
        }
    }

    int32_t mx = 0;
    for (int32_t e = 0; e < local_experts; ++e) {
        const int32_t n = out_expert_offsets[e + 1] - out_expert_offsets[e];
        if (n > mx) mx = n;
    }
    out_stats->num_local_experts = local_experts;
    out_stats->num_rows_selected = (int32_t)selected;
    out_stats->num_rows_kept = (int32_t)kept;
    out_stats->num_rows_dropped = (int32_t)dropped;
    out_stats->max_rows_per_expert = mx;
    return ok();
}
