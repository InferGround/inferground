/* deep_ep_moe_align.cpp -- CPU-only A2 pre-wiring implementation.
 *
 * See deep_ep_moe_align.h for the contract and the source-level rationale of
 * the corrected weight attribution (upstream intranode::combine is a pure
 * addition; weights are applied per slot before it). Everything in this file
 * is plain host code: no CUDA calls, no __global__, safe on a CPU-only host.
 */
#include "deep_ep_moe_align.h"

#include <stdlib.h>
#include <string.h>

namespace {

thread_local const char* g_last_error = "ok";

deep_ep_status fail(const char* message) {
    g_last_error = message;
    return DEEP_EP_ERR_INVALID_ARG;
}

} // namespace

extern "C" {

const char* deep_ep_moe_align_version(void) {
    return "dsv4-deepep-moe-align-a2";
}

const char* deep_ep_moe_align_last_error(void) {
    return g_last_error;
}

deep_ep_status deep_ep_expert_rank_map_build(int32_t num_experts, int32_t num_ranks,
                                             int32_t* out_map) {
    if (out_map == nullptr) return fail("expert_rank_map_build: null out_map");
    if (num_experts <= 0 || num_ranks <= 0 || num_ranks > num_experts) {
        return fail("expert_rank_map_build: need 0 < num_ranks <= num_experts");
    }
    if (num_experts % num_ranks != 0) {
        return fail("expert_rank_map_build: num_experts not divisible by num_ranks");
    }
    const int32_t per_rank = num_experts / num_ranks;
    for (int32_t e = 0; e < num_experts; ++e) {
        const int32_t rank = e / per_rank;
        out_map[e] = rank < num_ranks ? rank : num_ranks - 1;
    }
    g_last_error = "ok";
    return DEEP_EP_OK;
}

deep_ep_status deep_ep_expert_rank_map_validate(const int32_t* map, int32_t num_experts,
                                               int32_t num_ranks) {
    if (map == nullptr) return fail("expert_rank_map_validate: null map");
    if (num_experts <= 0 || num_ranks <= 0) {
        return fail("expert_rank_map_validate: non-positive shape");
    }
    int64_t* owned = static_cast<int64_t*>(calloc(static_cast<size_t>(num_ranks), sizeof(int64_t)));
    if (owned == nullptr) return fail("expert_rank_map_validate: allocation failed");
    deep_ep_status status = DEEP_EP_OK;
    for (int32_t e = 0; e < num_experts && status == DEEP_EP_OK; ++e) {
        const int32_t rank = map[e];
        if (rank < 0 || rank >= num_ranks) {
            status = fail("expert_rank_map_validate: entry out of range");
        } else {
            ++owned[rank];
        }
    }
    for (int32_t r = 0; r < num_ranks && status == DEEP_EP_OK; ++r) {
        if (owned[r] == 0) status = fail("expert_rank_map_validate: rank owns no expert");
    }
    free(owned);
    if (status == DEEP_EP_OK) g_last_error = "ok";
    return status;
}

int32_t deep_ep_expert_rank_lookup(const int32_t* map, int32_t num_experts, int32_t expert) {
    if (expert < 0) return -1; /* -1 mask passthrough: no selection / remote slot */
    if (num_experts <= 0 || expert >= num_experts) {
        g_last_error = "expert_rank_lookup: expert out of range";
        return -1;
    }
    if (map == nullptr) {
        g_last_error = "ok";
        return expert; /* unsharded: every expert is local to this process */
    }
    g_last_error = "ok";
    return map[expert];
}

int32_t deep_ep_moe_align_capacity(int32_t num_recv_tokens, int32_t num_topk, int32_t num_experts,
                                   int32_t alignment) {
    if (num_recv_tokens < 0 || num_topk < 0 || num_experts < 0 || alignment < 1) return -1;
    const int64_t numel = static_cast<int64_t>(num_recv_tokens) * num_topk;
    const int64_t pad = static_cast<int64_t>(num_experts) * (alignment - 1);
    const int64_t cap = numel + pad;
    if (cap > 0x7fffffffLL) return -1;
    return static_cast<int32_t>(cap);
}

deep_ep_status deep_ep_moe_align_build(const int32_t* recv_topk_idx, int32_t num_recv_tokens,
                                       int32_t num_topk, int32_t num_experts, int32_t alignment,
                                       int32_t* expert_offsets, int32_t* expert_counts,
                                       int32_t* src_row_of_dst, int32_t* src_k_of_dst,
                                       int32_t* dst_of_slot, int32_t* src_of_slot,
                                       deep_ep_moe_align_out* out) {
    if (recv_topk_idx == nullptr || expert_offsets == nullptr || expert_counts == nullptr ||
        src_row_of_dst == nullptr || src_k_of_dst == nullptr || dst_of_slot == nullptr ||
        src_of_slot == nullptr || out == nullptr) {
        return fail("moe_align_build: null argument");
    }
    if (num_recv_tokens < 0 || num_topk < 0 || num_experts < 0 || alignment < 1) {
        return fail("moe_align_build: bad shape");
    }
    const int64_t numel = static_cast<int64_t>(num_recv_tokens) * num_topk;
    if (numel > 0x7fffffffLL) return fail("moe_align_build: numel overflows int32");

    for (int32_t e = 0; e < num_experts; ++e) expert_counts[e] = 0;
    for (int64_t i = 0; i < numel; ++i) {
        const int32_t e = recv_topk_idx[i];
        if (e >= num_experts) return fail("moe_align_build: expert id out of range");
        if (e >= 0) ++expert_counts[e];
    }

    /* Aligned CSR offsets (the same cumsum the upstream notify_dispatch uses:
     * each local expert's receive block is padded up to expert_alignment). */
    int64_t total = 0;
    int32_t num_slots = 0;
    for (int32_t e = 0; e < num_experts; ++e) {
        expert_offsets[e] = static_cast<int32_t>(total);
        const int64_t raw = expert_counts[e];
        num_slots += static_cast<int32_t>(raw);
        const int64_t aligned = ((raw + alignment - 1) / alignment) * alignment;
        total += aligned;
    }
    expert_offsets[num_experts] = static_cast<int32_t>(total);
    if (total > 0x7fffffffLL) return fail("moe_align_build: padded size overflows int32");

    /* Padding is explicit so the byte reorder can zero it. */
    for (int64_t d = 0; d < total; ++d) {
        src_row_of_dst[d] = -1;
        src_k_of_dst[d] = -1;
    }

    /* Stable counting sort in increasing packed (row, k) order: the s-th valid
     * slot is the s-th idx >= 0 encountered, and inside expert e it lands at
     * the next free position after that expert's aligned offset. */
    int32_t* cursor = static_cast<int32_t*>(malloc(sizeof(int32_t) * static_cast<size_t>(num_experts)));
    if (cursor == nullptr) return fail("moe_align_build: allocation failed");
    for (int32_t e = 0; e < num_experts; ++e) cursor[e] = expert_offsets[e];
    int32_t slot = 0;
    for (int64_t i = 0; i < numel; ++i) {
        const int32_t e = recv_topk_idx[i];
        if (e < 0) continue; /* masked entries never occupy a slot */
        const int32_t dst = cursor[e]++;
        dst_of_slot[slot] = dst;
        src_of_slot[slot] = static_cast<int32_t>(i);
        src_row_of_dst[dst] = static_cast<int32_t>(i / num_topk);
        src_k_of_dst[dst] = static_cast<int32_t>(i % num_topk);
        ++slot;
    }
    free(cursor);

    if (slot != num_slots) return fail("moe_align_build: internal slot count mismatch");
    out->num_slots = num_slots;
    out->num_dst = static_cast<int32_t>(total);
    out->num_experts = num_experts;
    g_last_error = "ok";
    return DEEP_EP_OK;
}

deep_ep_status deep_ep_moe_align_apply_rows(const void* src_rows, const int32_t* src_row_of_dst,
                                            int32_t num_dst, size_t row_bytes, void* dst_rows) {
    if (num_dst < 0) return fail("moe_align_apply_rows: negative num_dst");
    if (num_dst == 0 || row_bytes == 0) {
        g_last_error = "ok";
        return DEEP_EP_OK;
    }
    if (src_rows == nullptr || src_row_of_dst == nullptr || dst_rows == nullptr) {
        return fail("moe_align_apply_rows: null argument");
    }
    const unsigned char* src = static_cast<const unsigned char*>(src_rows);
    unsigned char* dst = static_cast<unsigned char*>(dst_rows);
    for (int32_t d = 0; d < num_dst; ++d) {
        const int32_t r = src_row_of_dst[d];
        if (r < 0) {
            memset(dst + static_cast<size_t>(d) * row_bytes, 0, row_bytes);
        } else {
            memcpy(dst + static_cast<size_t>(d) * row_bytes,
                   src + static_cast<size_t>(r) * row_bytes, row_bytes);
        }
    }
    g_last_error = "ok";
    return DEEP_EP_OK;
}

deep_ep_status deep_ep_moe_apply_slot_weights(const float* slot_in,
                                              const float* recv_topk_weights, int32_t num_topk,
                                              const int32_t* src_row_of_dst,
                                              const int32_t* src_k_of_dst, int32_t num_dst,
                                              int32_t hidden, float* slot_out) {
    if (num_dst < 0 || hidden < 0 || num_topk < 0) {
        return fail("moe_apply_slot_weights: negative shape");
    }
    if (num_dst == 0 || hidden == 0) {
        g_last_error = "ok";
        return DEEP_EP_OK;
    }
    if (slot_in == nullptr || recv_topk_weights == nullptr || src_row_of_dst == nullptr ||
        src_k_of_dst == nullptr || slot_out == nullptr) {
        return fail("moe_apply_slot_weights: null argument");
    }
    for (int32_t d = 0; d < num_dst; ++d) {
        const int32_t r = src_row_of_dst[d];
        const int32_t k = src_k_of_dst[d];
        const float* in_row = slot_in + static_cast<size_t>(d) * hidden;
        float* out_row = slot_out + static_cast<size_t>(d) * hidden;
        if (r < 0 || k < 0 || k >= num_topk) {
            for (int32_t j = 0; j < hidden; ++j) out_row[j] = 0.0f;
            continue;
        }
        const float w = recv_topk_weights[static_cast<size_t>(r) * num_topk + k];
        for (int32_t j = 0; j < hidden; ++j) out_row[j] = w * in_row[j];
    }
    g_last_error = "ok";
    return DEEP_EP_OK;
}

deep_ep_status deep_ep_moe_unpermute_rows(const float* slot_out, const int32_t* src_row_of_dst,
                                          int32_t num_dst, int32_t hidden, int32_t num_rows,
                                          float* row_out) {
    if (num_dst < 0 || hidden < 0 || num_rows < 0) {
        return fail("moe_unpermute_rows: negative shape");
    }
    if (num_rows == 0 || hidden == 0) {
        g_last_error = "ok";
        return DEEP_EP_OK;
    }
    if (slot_out == nullptr || src_row_of_dst == nullptr || row_out == nullptr) {
        return fail("moe_unpermute_rows: null argument");
    }
    memset(row_out, 0, sizeof(float) * static_cast<size_t>(num_rows) * hidden);
    for (int32_t d = 0; d < num_dst; ++d) {
        const int32_t r = src_row_of_dst[d];
        if (r < 0) continue;
        if (r >= num_rows) return fail("moe_unpermute_rows: source row out of range");
        const float* in_row = slot_out + static_cast<size_t>(d) * hidden;
        float* out_row = row_out + static_cast<size_t>(r) * hidden;
        for (int32_t j = 0; j < hidden; ++j) out_row[j] += in_row[j];
    }
    g_last_error = "ok";
    return DEEP_EP_OK;
}

deep_ep_status deep_ep_moe_combine_to_tokens(const float* rows, const int32_t* recv_src_idx,
                                             int32_t num_rows, int32_t num_tokens, int32_t hidden,
                                             float* out_tokens) {
    if (num_rows < 0 || num_tokens < 0 || hidden < 0) {
        return fail("moe_combine_to_tokens: negative shape");
    }
    if (num_tokens == 0 || hidden == 0) {
        g_last_error = "ok";
        return DEEP_EP_OK;
    }
    if (rows == nullptr || recv_src_idx == nullptr || out_tokens == nullptr) {
        return fail("moe_combine_to_tokens: null argument");
    }
    memset(out_tokens, 0, sizeof(float) * static_cast<size_t>(num_tokens) * hidden);
    for (int32_t r = 0; r < num_rows; ++r) {
        const int32_t t = recv_src_idx[r];
        if (t < 0) continue; /* masked / no selection */
        if (t >= num_tokens) return fail("moe_combine_to_tokens: token index out of range");
        const float* in_row = rows + static_cast<size_t>(r) * hidden;
        float* out_row = out_tokens + static_cast<size_t>(t) * hidden;
        for (int32_t j = 0; j < hidden; ++j) out_row[j] += in_row[j];
    }
    g_last_error = "ok";
    return DEEP_EP_OK;
}

deep_ep_status deep_ep_moe_weighted_local(const float* slot_out, const float* weights,
                                          int32_t num_tokens, int32_t num_topk, int32_t hidden,
                                          float* out_tokens) {
    if (num_tokens < 0 || num_topk < 0 || hidden < 0) {
        return fail("moe_weighted_local: negative shape");
    }
    if (num_tokens == 0 || hidden == 0) {
        g_last_error = "ok";
        return DEEP_EP_OK;
    }
    if (slot_out == nullptr || weights == nullptr || out_tokens == nullptr) {
        return fail("moe_weighted_local: null argument");
    }
    for (int32_t t = 0; t < num_tokens; ++t) {
        float* out_row = out_tokens + static_cast<size_t>(t) * hidden;
        for (int32_t j = 0; j < hidden; ++j) out_row[j] = 0.0f;
        for (int32_t k = 0; k < num_topk; ++k) {
            const float w = weights[static_cast<size_t>(t) * num_topk + k];
            const float* in_row =
                slot_out + (static_cast<size_t>(t) * num_topk + k) * hidden;
            for (int32_t j = 0; j < hidden; ++j) out_row[j] += w * in_row[j];
        }
    }
    g_last_error = "ok";
    return DEEP_EP_OK;
}

} // extern "C"
