#ifndef DEEP_EP_MOE_ALIGN_H
#define DEEP_EP_MOE_ALIGN_H
/* deep_ep_moe_align.h -- CPU-only A2 pre-wiring: expert-grouped CSR reorder,
 * per-slot routing-weight attribution and the pure-sum combine contract.
 *
 * This header is OUR adapter surface (not upstream code). It bridges the
 * DeepEP v1.2.1 dispatch/combine data shapes to our grouped expert compute:
 *
 *   1. moe_align: dispatch emits recv_x rows in channel/rank order together
 *      with recv_topk_idx (LOCAL expert ids, -1 = remote/unselected) and
 *      num_recv_tokens_per_expert. The grouped expert kernels want the rows
 *      regrouped by local expert into an aligned CSR. deep_ep_moe_align_build
 *      derives that plan with a deterministic, stable counting sort; it does
 *      not depend on the ordering of an atomic scatter (vLLM's device kernel
 *      uses atomicAdd, so its intra-expert order is not reproducible, which
 *      would break our LOCKSTEP/bitwise requirement).
 *
 *   2. Weight attribution (corrected against the vendored source): upstream
 *      intranode::combine (intranode.cu:801-832) is a PURE ADDITION of the
 *      per-rank expert outputs; it reduces topk_weights alongside the x
 *      values but never multiplies x by them. Therefore the routing weight
 *      must be applied to the per-slot expert output BEFORE the combine, not
 *      inside it. Dispatch already remaps the topk ids to local ids and zeroes
 *      the weight of remote experts (intranode.cu:307-318), so the weight of
 *      a slot is simply recv_topk_weights[row][k]. The pipeline is:
 *        align -> unweighted grouped expert output -> apply slot weights
 *              -> unpermute rows -> combine (pure sum) -> token output.
 *      deep_ep_moe_weighted_local reproduces the OLD run_routed_moe form
 *      (per-token weighted reduction) for the equivalence test.
 *
 *   3. expert -> rank: the vendored intranode kernels assume a contiguous
 *      split e / (num_experts / num_ranks). deep_ep_expert_rank_map_build
 *      derives that map; deep_ep_expert_rank_lookup passes -1 (masked / no
 *      selection) through unchanged.
 *
 * Everything here is host-only and free of CUDA work, so the CPU stub test
 * exercises it on a GPU-free build host. Default OFF: nothing links this
 * unless the EP lane build enables it.
 *
 * Upstream pin: DeepEP tag v1.2.1, commit
 * 9af0e0d0e74f3577af1979c9b9e1ac2cad0104ee (MIT).
 */
#include <stddef.h>
#include <stdint.h>

#include "deep_ep_cabi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------ */
/* expert -> rank contiguous map (A9)                                  */
/* ------------------------------------------------------------------ */

/* Build out_map[e] = min(e / (num_experts / num_ranks), num_ranks - 1).
 * num_experts must be >= num_ranks and divisible by num_ranks. */
deep_ep_status deep_ep_expert_rank_map_build(int32_t num_experts, int32_t num_ranks,
                                             int32_t* out_map);

/* Validate a map of length num_experts: every entry in [0, num_ranks) and
 * every rank owns at least one expert (contiguous split completeness). */
deep_ep_status deep_ep_expert_rank_map_validate(const int32_t* map, int32_t num_experts,
                                               int32_t num_ranks);

/* -1 mask passthrough: expert < 0 returns -1 unchanged (no selection / masked
 * remote expert). A valid expert returns its owner rank; an out-of-range id
 * returns -1 and reports the condition through deep_ep_moe_align_last_error().
 * map may be NULL: then the id is assumed unsharded and the id itself is
 * returned for expert >= 0. */
int32_t deep_ep_expert_rank_lookup(const int32_t* map, int32_t num_experts, int32_t expert);

/* ------------------------------------------------------------------ */
/* moe_align: dispatch rows -> expert-grouped aligned CSR              */
/* ------------------------------------------------------------------ */

typedef struct deep_ep_moe_align_out {
    int32_t num_slots;   /* valid (row, k) pairs, i.e. idx >= 0 */
    int32_t num_dst;     /* padded CSR length = sum of aligned expert counts */
    int32_t num_experts; /* local expert count == plan expert count */
} deep_ep_moe_align_out;

/* Upper bound for num_dst and for every dst-indexed array below. */
int32_t deep_ep_moe_align_capacity(int32_t num_recv_tokens, int32_t num_topk, int32_t num_experts,
                                   int32_t alignment);

/* Build the expert-grouped CSR plan from recv_topk_idx [num_recv_tokens,
 * num_topk] (host int32, LOCAL expert ids, -1 = remote/unselected).
 *
 * Arrays the caller must provide (sizes shown):
 *   expert_offsets   [num_experts + 1]  aligned CSR prefix offsets
 *   expert_counts    [num_experts]      raw (unaligned) slot counts
 *   src_row_of_dst   [cap_dst]          recv row of CSR position, -1 = pad
 *   src_k_of_dst     [cap_dst]          top-k index of CSR position, -1 = pad
 *   dst_of_slot      [num_slots_cap]    CSR position of the s-th valid slot
 *   src_of_slot      [num_slots_cap]    packed row * num_topk + k of that slot
 * with num_slots_cap = num_recv_tokens * num_topk and cap_dst =
 * deep_ep_moe_align_capacity(...). Only the first out->num_dst / out->num_slots
 * entries are written; the caller sizes buffers by the capacity helpers.
 *
 * The CSR is deterministic: experts ordered 0..num_experts-1, and inside an
 * expert the slots keep increasing packed (row, k) order. */
deep_ep_status deep_ep_moe_align_build(const int32_t* recv_topk_idx, int32_t num_recv_tokens,
                                       int32_t num_topk, int32_t num_experts, int32_t alignment,
                                       int32_t* expert_offsets, int32_t* expert_counts,
                                       int32_t* src_row_of_dst, int32_t* src_k_of_dst,
                                       int32_t* dst_of_slot, int32_t* src_of_slot,
                                       deep_ep_moe_align_out* out);

/* Byte-wise row gather: dst_rows[d] = src_rows[src_row_of_dst[d]] for
 * d < num_dst; padding positions (src_row < 0) are zero-filled. row_bytes is
 * the full byte stride of one row (hidden * sizeof(dtype)). */
deep_ep_status deep_ep_moe_align_apply_rows(const void* src_rows, const int32_t* src_row_of_dst,
                                            int32_t num_dst, size_t row_bytes, void* dst_rows);

/* Per-slot routing-weight application (the corrected attribution point):
 * slot_out[d] = recv_topk_weights[src_row_of_dst[d]][src_k_of_dst[d]] *
 *               slot_in[d], padding writes 0. num_topk is the weight row
 * stride. Both slot buffers are [num_dst, hidden] f32. */
deep_ep_status deep_ep_moe_apply_slot_weights(const float* slot_in,
                                              const float* recv_topk_weights, int32_t num_topk,
                                              const int32_t* src_row_of_dst,
                                              const int32_t* src_k_of_dst, int32_t num_dst,
                                              int32_t hidden, float* slot_out);

/* Unpermute back to recv rows: row_out[r] += slot[d] for every CSR position d
 * whose source row is r. row_out is zeroed first. */
deep_ep_status deep_ep_moe_unpermute_rows(const float* slot_out, const int32_t* src_row_of_dst,
                                          int32_t num_dst, int32_t hidden, int32_t num_rows,
                                          float* row_out);

/* Combine (pure sum, no weights) of rows into source tokens:
 * out[recv_src_idx[r]] += rows[r]. out is zeroed first; it must hold
 * num_tokens * hidden f32. */
deep_ep_status deep_ep_moe_combine_to_tokens(const float* rows, const int32_t* recv_src_idx,
                                             int32_t num_rows, int32_t num_tokens, int32_t hidden,
                                             float* out_tokens);

/* OLD run_routed_moe form, kept only as the equivalence reference:
 * out[t] = sum_k weights[t][k] * slot_out[t][k], summed k ascending. */
deep_ep_status deep_ep_moe_weighted_local(const float* slot_out, const float* weights,
                                          int32_t num_tokens, int32_t num_topk, int32_t hidden,
                                          float* out_tokens);

const char* deep_ep_moe_align_version(void);
const char* deep_ep_moe_align_last_error(void);

#ifdef __cplusplus
}
#endif
#endif /* DEEP_EP_MOE_ALIGN_H */
