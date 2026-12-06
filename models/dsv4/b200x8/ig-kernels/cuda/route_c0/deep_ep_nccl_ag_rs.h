#ifndef DEEP_EP_NCCL_AG_RS_H
#define DEEP_EP_NCCL_AG_RS_H
/* deep_ep_nccl_ag_rs.h -- InferGround C ABI for the line-1 adoption lane
 * (section B-16.1): all-gather (dispatch) + reduce-scatter-sum (combine) on the
 * system NCCL, replacing the self-built DeepEP normal/AgRs/LL collectives.
 *
 * This header is OUR adapter surface. It is CUDA-header free (opaque stream and
 * comm handles) so the CPU-only build host can compile and exercise it.
 *
 * Call surface provenance (do not invent): the NCCL usage is transcribed from
 * vLLM 0.29.0, the reference the survey adopted:
 *   - vllm/distributed/device_communicators/all2all.py:101-149
 *     (dispatch = all_gatherv, combine = reduce_scatterv, 1xAG + 1xRS per layer)
 *   - vllm/distributed/device_communicators/pynccl.py:199-320
 *     (all_gather = ncclAllGather; all_gatherv = ncclGroupStart + per-root
 *      ncclBroadcast + ncclGroupEnd; reduce_scatter = ncclReduceScatter;
 *      reduce_scatterv = ncclGroupStart + per-root ncclReduce + ncclGroupEnd)
 *   - vllm/distributed/device_communicators/pynccl_wrapper.py:180-336
 *     (bound symbol set and prototypes: ncclGetUniqueId, ncclCommInitRank,
 *      ncclCommDestroy, ncclGroupStart/End, ncclAllGather, ncclBroadcast,
 *      ncclReduceScatter, ncclReduce, ncclGetErrorString, ncclGetVersion)
 * NCCL 2.31.2 has no public ncclAllGatherv / ncclReduceScatterv symbol in that
 * bound set; the variable-size forms are the grouped point-to-point emulations
 * above, which is exactly what this wrapper issues.
 *
 * Default OFF: every NCCL-touching entry point refuses with
 * DEEP_EP_AGRS_ERR_DISABLED unless the environment switch IG_EP_NCCL_AG_RS=1 is
 * set. The pure validation / routing helpers are side-effect free and never
 * touch NCCL, so the 0-lease CPU gate can exercise them with the switch off.
 *
 * Upstream is untouched: this TU is not referenced by any existing build.rs
 * file list; it is compiled only by scripts/dsv4/route-c0-build.sh.
 *
 * English-only code.
 */
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* --- status --- */
typedef enum deep_ep_agrs_status {
    DEEP_EP_AGRS_OK                   = 0,
    DEEP_EP_AGRS_ERR_DISABLED         = 1,  /* IG_EP_NCCL_AG_RS != 1 */
    DEEP_EP_AGRS_ERR_INVALID_ARG      = 2,  /* NULL / negative / not divisible */
    DEEP_EP_AGRS_ERR_UNSUPPORTED_WORLD = 3, /* world not in {2,4,8} */
    DEEP_EP_AGRS_ERR_UNSUPPORTED_DTYPE = 4, /* RS sum is bf16-only */
    DEEP_EP_AGRS_ERR_LAYOUT           = 5,  /* shape/size bookkeeping mismatch */
    DEEP_EP_AGRS_ERR_CAPACITY         = 6,  /* rows/tokens over the staging bound */
    DEEP_EP_AGRS_ERR_NCCL             = 7,  /* ncclResult_t != ncclSuccess */
    DEEP_EP_AGRS_ERR_INTERNAL         = 8
} deep_ep_agrs_status;

/* dtype codes are OURS; the .cpp maps them onto ncclDataType_t. */
typedef enum deep_ep_agrs_dtype {
    DEEP_EP_AGRS_DTYPE_BF16  = 0,
    DEEP_EP_AGRS_DTYPE_FP32  = 1,
    DEEP_EP_AGRS_DTYPE_INT32 = 2,
    DEEP_EP_AGRS_DTYPE_INT64 = 3   /* the DeepEP adapter carries topk_idx as int64 */
} deep_ep_agrs_dtype;

#define DEEP_EP_AGRS_UNIQUE_ID_BYTES 128

/* --- switch / diagnostics --- */
/* 1 only when IG_EP_NCCL_AG_RS=1. Read per call so a CPU gate can flip it. */
int deep_ep_agrs_enabled(void);
/* Human-readable detail of the last failure (thread-local, never NULL). */
const char* deep_ep_agrs_last_error(void);
/* ABI/version pin string (upstream reference pin, not an NCCL version). */
const char* deep_ep_agrs_abi_version(void);
/* Human-readable status name. */
const char* deep_ep_agrs_status_str(deep_ep_agrs_status st);

/* --- pure validation and scale self-check (no NCCL, always callable) --- */
typedef struct deep_ep_agrs_ag_stats {
    int32_t world;
    int32_t cols;               /* elements per token row (e.g. hidden=7168) */
    int32_t dtype;
    int32_t min_tokens_per_rank;
    int32_t max_tokens_per_rank;
    int64_t total_tokens;       /* sum(sizes) */
    int64_t ag_bytes_send;      /* sizes[rank] * cols * elem_size */
    int64_t ag_bytes_per_rank;  /* total_tokens * cols * elem_size (recv side) */
} deep_ep_agrs_ag_stats;

typedef struct deep_ep_agrs_rs_stats {
    int32_t world;
    int32_t cols;
    int32_t dtype;
    int32_t tokens_per_rank;
    int64_t total_rows;         /* world * tokens_per_rank */
    int64_t rs_bytes_in;        /* total_rows * cols * elem_size */
    int64_t rs_bytes_out;       /* tokens_per_rank * cols * elem_size */
} deep_ep_agrs_rs_stats;

/* Validate an all-gather plan. capacity_tokens = max total tokens the staging
 * buffer holds (0 = unbounded). row_rank = caller rank, used for ag_bytes_send. */
deep_ep_agrs_status deep_ep_agrs_validate_ag(int32_t world, const int32_t* sizes,
                                             int32_t cols, int32_t dtype,
                                             int64_t capacity_tokens, int32_t row_rank,
                                             deep_ep_agrs_ag_stats* out);
/* Validate a reduce-scatter-sum plan. dtype must be BF16 (the traced kernel). */
deep_ep_agrs_status deep_ep_agrs_validate_rs(int32_t world, int32_t tokens_per_rank,
                                             int32_t cols, int32_t dtype,
                                             int64_t capacity_tokens,
                                             deep_ep_agrs_rs_stats* out);

/* --- NCCL collective surface (gated by IG_EP_NCCL_AG_RS) --- */
typedef void* deep_ep_agrs_comm;   /* opaque; one comm per rank, whole world */

/* Fills out_unique_id (>= DEEP_EP_AGRS_UNIQUE_ID_BYTES). Rank 0 only. */
deep_ep_agrs_status deep_ep_agrs_comm_get_unique_id(void* out_unique_id);
/* ncclCommInitRank on rank's own device; caller spreads the unique id. */
deep_ep_agrs_status deep_ep_agrs_comm_create(const void* unique_id, int32_t world,
                                             int32_t rank, deep_ep_agrs_comm* out_comm);
/* ncclCommAbort (vLLM destroy path, graph-safe) then free the handle. */
deep_ep_agrs_status deep_ep_agrs_comm_destroy(deep_ep_agrs_comm comm);
/* NCCL runtime version reported by ncclGetVersion. */
deep_ep_agrs_status deep_ep_agrs_nccl_version(int32_t* out_version);

typedef struct deep_ep_agrs_tensor {
    const void* send;   /* [sizes[rank], cols] */
    void* recv;         /* [sum(sizes), cols] */
    int32_t cols;
    int32_t dtype;
} deep_ep_agrs_tensor;

/* vLLM all_gatherv / all_gather. Uniform sizes -> one ncclAllGather per tensor
 * (multi-tensor calls are wrapped in one group); variable sizes -> a group of
 * world ncclBroadcast calls per tensor, nested in the outer group when
 * num_tensors > 1. Sizes are row counts, one per rank. */
deep_ep_agrs_status deep_ep_agrs_all_gatherv(deep_ep_agrs_comm comm, void* stream,
                                             const int32_t* sizes, int32_t world,
                                             const deep_ep_agrs_tensor* tensors,
                                             int32_t num_tensors);

/* vLLM reduce_scatter / reduce_scatterv with op = Sum. Uniform -> one
 * ncclReduceScatter; variable -> a group of world ncclReduce calls. The send
 * buffer is row-major [sum(sizes), cols]; recv is [sizes[rank], cols]. */
deep_ep_agrs_status deep_ep_agrs_reduce_scatter_sum(deep_ep_agrs_comm comm, void* stream,
                                                    const int32_t* sizes, int32_t world,
                                                    int32_t cols, const void* send,
                                                    void* recv, int32_t dtype);

/* --- local routing adaptation (all-gather -> local topk -> expert CSR) ---
 * After the dispatch all-gather every rank holds all tokens' topk ids, so each
 * rank must select the (token, slot) rows whose global expert is local (the
 * contiguous placement expert / (num_experts / world), as the engine uses).
 * Deterministic: expert-major, then token ascending, then slot ascending.
 *
 * capacity_rows_per_rank bounds the kept rows (0 = unbounded). When the bound
 * is exceeded, drop_over_capacity = 1 drops the tail (expert-major order) and
 * counts it; 0 returns DEEP_EP_AGRS_ERR_CAPACITY. */
typedef struct deep_ep_agrs_route_args {
    int32_t num_tokens_total;        /* gathered rows; need NOT be world-divisible */
    int32_t num_topk;
    int32_t num_experts;
    int32_t world;
    int32_t rank;
    int32_t capacity_rows_per_rank;  /* 0 = unbounded */
    int32_t drop_over_capacity;      /* 1 = count drops, 0 = hard error */
    const int32_t* topk_ids;         /* [num_tokens_total, num_topk] global ids */
    const float* topk_weights;       /* optional [num_tokens_total, num_topk] */
} deep_ep_agrs_route_args;

typedef struct deep_ep_agrs_route_stats {
    int32_t num_local_experts;
    int32_t num_rows_selected;   /* local-expert rows before the capacity cut */
    int32_t num_rows_kept;
    int32_t num_rows_dropped;
    int32_t max_rows_per_expert;
} deep_ep_agrs_route_stats;

/* Caller owns every output buffer:
 *   out_expert_offsets     [num_local_experts + 1]
 *   out_row_token/slot     [capacity or num_tokens_total * num_topk]
 *   out_row_weight         same length, or NULL when topk_weights is NULL
 */
deep_ep_agrs_status deep_ep_agrs_route_local(const deep_ep_agrs_route_args* args,
                                             int32_t* out_expert_offsets,
                                             int32_t* out_row_token,
                                             int32_t* out_row_slot,
                                             float* out_row_weight,
                                             deep_ep_agrs_route_stats* out_stats);

/* Reference cell of section B-16(c): R=8 short grid, 8 tokens/rank, hidden
 * 7168, bf16, 43 layers. The CPU gate asserts the helper reproduces these. */
#define DEEP_EP_AGRS_REF_WORLD 8
#define DEEP_EP_AGRS_REF_TOKENS_PER_RANK 8
#define DEEP_EP_AGRS_REF_HIDDEN 7168
#define DEEP_EP_AGRS_REF_LAYERS 43
#define DEEP_EP_AGRS_REF_AG_BYTES_PER_RANK_LAYER 917504LL   /* 0.92 MB decimal */
#define DEEP_EP_AGRS_REF_AG_BYTES_PER_RANK_STEP 39452672LL  /* 39.6 MB decimal */

#ifdef __cplusplus
}
#endif

#endif /* DEEP_EP_NCCL_AG_RS_H */
