/* deep_ep_cabi.cpp -- InferGround C ABI implementation over DeepEP v1.2.1.
 *
 * Thin adapter: validates C arguments, drives the self-written host container
 * (deep_ep_host_container.cpp) and calls the upstream intranode kernels
 * exported by the vendored runtime/layout/intranode objects. No upstream
 * source is modified.
 *
 * The standalone deep_ep_get_dispatch_layout() is exposed for callers that
 * want the layout for their own use; deep_ep_dispatch() also computes it
 * internally on its own stream, so the common path needs one call.
 */
#include "deep_ep_cabi.h"

#include <algorithm>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <new>
#include <string>
#include <vector>

#include "api.cuh"
#include "config.hpp"
#include "configs.cuh"
#include "deep_ep_agrs.h"
#include "deep_ep_cft_counted.h"
#include "deep_ep_deterministic.h"
#include "deep_ep_host_container.h"
#include "deep_ep_intranode_combine_trace.h"

namespace {

thread_local std::string g_last_error = "ok";

deep_ep_status fail(deep_ep_status status, const char* fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    g_last_error = buf;
    return status;
}

deep_ep_status ok() {
    g_last_error = "ok";
    return DEEP_EP_OK;
}

bool valid_num_ranks(int32_t num_ranks) {
    return num_ranks == 2 || num_ranks == 4 || num_ranks == 8;
}

bool valid_hidden(int32_t hidden) {
    return hidden > 0 && (hidden * 2) % static_cast<int>(sizeof(int4)) == 0;
}

int32_t default_num_sms(int32_t num_sms) {
    return num_sms == 0 ? 20 : num_sms;
}

int32_t default_send_tokens(int32_t value) {
    return value == 0 ? 6 : value;
}

int32_t default_recv_tokens(int32_t value) {
    return value == 0 ? 256 : value;
}

/* Reuse a device allocation when it is large enough, otherwise reallocate. */
bool ensure_device(void** ptr, size_t* capacity, size_t bytes) {
    if (*ptr != nullptr && *capacity >= bytes) return true;
    if (*ptr != nullptr) {
        cudaFree(*ptr);
        *ptr = nullptr;
        *capacity = 0;
    }
    void* fresh = nullptr;
    if (cudaMalloc(&fresh, bytes) != cudaSuccess) return false;
    *ptr = fresh;
    *capacity = bytes;
    return true;
}

} // namespace

struct deep_ep_handle {
    int32_t num_tokens = 0;        /* original token count at dispatch */
    int32_t num_recv_tokens = 0;   /* dispatch slot count */
    int32_t hidden = 0;
    int32_t num_topk = 0;
    int32_t num_ranks = 0;
    int32_t num_experts = 0;
    int32_t num_channels = 0;
    int32_t num_worst_tokens = 0; /* 0 => host poll, >0 => fixed recv count */

    /* persisted dispatch metadata, read by combine */
    int32_t* rank_prefix_matrix = nullptr;
    int32_t* channel_prefix_matrix = nullptr;
    /* combine indexes the recv rows with the RECEIVE channel prefix (upstream
     * buffer.py unpacks handle index 2), not the dispatch send matrix. */
    int32_t* recv_channel_prefix_matrix = nullptr;
    int32_t* send_head = nullptr;
    int32_t* recv_src_idx = nullptr;
    float* recv_topk_weights = nullptr;

    /* scratch for layout + dispatch, reused across calls */
    int32_t* num_tokens_per_rank = nullptr;
    int32_t* num_tokens_per_expert = nullptr;
    uint8_t* is_token_in_rank = nullptr;

    size_t rank_prefix_capacity = 0;
    size_t channel_prefix_capacity = 0;
    size_t recv_channel_prefix_capacity = 0;
    size_t send_head_capacity = 0;
    size_t recv_src_idx_capacity = 0;
    size_t recv_topk_weights_capacity = 0;
    size_t num_tokens_per_rank_capacity = 0;
    size_t num_tokens_per_expert_capacity = 0;
    size_t is_token_in_rank_capacity = 0;

    /* N4-b deterministic carrier scratch (armed only; null and zero-sized when
     * the buffer is unarmed, so the default path allocates nothing extra):
     * prefix-summed key histogram [num_tokens + 1], inverse permutation
     * [recv_capacity], gather scratch [recv_capacity, hidden] bf16 plus topk /
     * weights / src copies, and the flag recording that THIS dispatch left the
     * caller's receive buffers in canonical order (combine must un-permute x).
     * See deep_ep_deterministic.h for the port record. */
    int32_t* det_hist = nullptr;
    int32_t* det_perm = nullptr;
    uint16_t* det_x_rows = nullptr;
    int64_t* det_topk = nullptr;
    float* det_weights = nullptr;
    int32_t* det_src = nullptr;
    size_t det_hist_capacity = 0;
    size_t det_perm_capacity = 0;
    size_t det_x_rows_capacity = 0;
    size_t det_topk_capacity = 0;
    size_t det_weights_capacity = 0;
    size_t det_src_capacity = 0;
    int det_sorted = 0;
};

struct deep_ep_buffer {
    deep_ep_init_args args = {};
    std::vector<int32_t> expert_to_rank;
    std::string rendezvous_dir;
    deep_ep_a1::HostContainer container;
    int32_t num_channels = 0;
    int32_t num_local_experts = 0;
    bool synced = false;
    /* Stage-1.4 S4-lite-EP3 AgRs carrier (default off): the staging block sits
     * at the tail of this rank's NVL region, so peers reach it through the
     * already published buffer_ptrs; layout and offset are fixed at create. */
    bool agrs = false;
    /* Stage-2 round-6 V6b (default off): IG_AGRS_WAIT_TRACE=1 allocates one
     * device AgrsTraceRing at create and makes the AgRs combine launch the
     * traced reduce-scatter instantiation. The ring is a separate cudaMalloc
     * (NOT part of the VMM staging region), so the default region size, the
     * handshake word and every peer mapping are byte-identical when the switch
     * is off. The dump copies it to the host once, at process exit. */
    bool agrs_wait_trace = false;
    deep_ep_a1::AgrsTraceRing* agrs_trace_ring = nullptr;
    uint32_t agrs_trace_lines = deep_ep_a1::kAgrsTraceDefaultLines;
    bool agrs_trace_dumped = false;
    /* Stage-2 round-6 transport split (same switch, engine side): the engine
     * measures the launch gap (expert chain end -> just before the RS kernel
     * launch) with one CUDA event pair per layer and hands the run-wide median
     * to the dump through deep_ep_agrs_trace_note_launch_gap before the dump
     * runs. Zero samples print `na` in AGRS_TRACE_ARRIVAL, never 0.00. This is
     * host-only bookkeeping: no CUDA call, no device memory, no effect on any
     * shipped path. */
    bool agrs_launch_gap_noted = false;
    double agrs_launch_gap_us_median = 0.0;
    uint32_t agrs_launch_gap_samples = 0;
    /* Stage-2 round-6 (default off): IG_INTRANODE_COMBINE_TRACE=1 arms the
     * device-side trace of the VENDORED intranode::combine that the short lane
     * runs (deep_ep_combine -> intranode::combine). The ring is a separate
     * cudaMalloc, NOT part of the VMM staging region, so the default region size,
     * the flag word and every peer mapping are byte-identical when the switch is
     * off; the dump copies it to the host once, at process exit. */
    bool combine_trace = false;
    deep_ep_a1::IntranodeCombineTraceRing* combine_trace_ring = nullptr;
    bool combine_trace_dumped = false;
    /* Records the ring holds (kIntranodeCombineTraceRingSlots) and the number of
     * invocations that covers at this block count; both are fixed at create. */
    uint32_t combine_trace_slots = 0;
    uint32_t combine_trace_calls_capacity = 0;
    /* Stage-2 round-6 V6b cross-rank clock comparability probe (same switch).
     * A separate HOST-MAPPED (zero-copy) allocation, not part of the VMM
     * region: the device writes {seq, globaltimer, clock64} samples into it at
     * startup (right after a device-wide barrier, so every rank samples at the
     * same instant) and the host reads them with no D2H copy. agrs_clock_probe
     * is the host-side copy the dump prints; the per-rank file written at
     * buffer_sync lets every rank read its peers' samples and state the verdict
     * in its own log. */
    deep_ep_a1::AgrsClockProbe* agrs_clock_probe_host = nullptr;
    void* agrs_clock_probe_dev = nullptr;
    deep_ep_a1::AgrsClockProbe agrs_clock_probe = {};
    bool agrs_clock_probe_ready = false;
    /* N4-b deterministic carrier (default off, IG_DETERMINISTIC=1): canonical
     * sort of the dispatch outputs; see deep_ep_deterministic.h. */
    bool deterministic = false;
    int32_t flags = 0;
    deep_ep_a1::AgrsLayout agrs_layout = {};
    int64_t agrs_off = 0;
    /* Q1 sub-item (iv) P-B counted-completion carrier (default off): its own
     * block at the NVL region tail (R-1). When armed it replaces the AgRs
     * staging block (same tail slot, one carrier per call width). */
    bool cft_counted = false;
    deep_ep_a1::CftCountedLayout cft_layout = {};
    int64_t cft_off = 0;
    /* S2-3 dual run: per-carrier launch census (deep_ep_cft_counted.h). Host-side
     * bookkeeping only -- it never enters the device region, the flag word or the
     * peer handshake, so an unarmed run stays bit-identical. Criterion 4 reads
     * this census instead of the switch, so a carrier that was armed but never
     * launched the counted kernels can never be reported as "the new path ran". */
    uint32_t launch_census[deep_ep_a1::CFT_LAUNCH_KIND_COUNT] = {};
    /* Upstream combine always writes the reduced topk weights; if the caller
     * leaves combined_topk_weights null, reduce into this scratch instead. */
    float* combine_weights_scratch = nullptr;
    size_t combine_weights_scratch_capacity = 0;
#if defined(DEEP_EP_NCCL_AG_RS)
    /* C2.0 adoption lane (default off, IG_EP_NCCL_AG_RS=1): opaque state owned by
     * deep_ep_nccl_ag_rs_lane.inc. Null in every default build. */
    void* nccl_lane = nullptr;
#endif
};

#if defined(DEEP_EP_NCCL_AG_RS)
#include "deep_ep_nccl_ag_rs_lane.inc"
#endif

namespace {

int32_t handle_num_local_experts(const deep_ep_buffer* buf) {
    return buf->args.num_experts / buf->args.num_ranks;
}

/* Release every device allocation owned by a handle. */
void handle_free(deep_ep_handle* handle) {
    if (handle == nullptr) return;
    cudaFree(handle->rank_prefix_matrix);
    cudaFree(handle->channel_prefix_matrix);
    cudaFree(handle->recv_channel_prefix_matrix);
    cudaFree(handle->send_head);
    cudaFree(handle->recv_src_idx);
    cudaFree(handle->recv_topk_weights);
    cudaFree(handle->num_tokens_per_rank);
    cudaFree(handle->num_tokens_per_expert);
    cudaFree(handle->is_token_in_rank);
    cudaFree(handle->det_hist);
    cudaFree(handle->det_perm);
    cudaFree(handle->det_x_rows);
    cudaFree(handle->det_topk);
    cudaFree(handle->det_weights);
    cudaFree(handle->det_src);
    delete handle;
}

deep_ep_status handle_alloc_shapes(deep_ep_handle* handle, const deep_ep_buffer* buf,
                                   int32_t num_tokens, int64_t recv_capacity) {
    const int32_t num_ranks = buf->args.num_ranks;
    const int32_t num_channels = buf->num_channels;
    const int32_t num_topk = buf->args.num_topk;

    if (!ensure_device(reinterpret_cast<void**>(&handle->rank_prefix_matrix),
                       &handle->rank_prefix_capacity,
                       sizeof(int32_t) * static_cast<size_t>(num_ranks) * num_ranks)) {
        return fail(DEEP_EP_ERR_CUDA, "dispatch: alloc rank_prefix_matrix failed");
    }
    if (!ensure_device(reinterpret_cast<void**>(&handle->channel_prefix_matrix),
                       &handle->channel_prefix_capacity,
                       sizeof(int32_t) * static_cast<size_t>(num_ranks) * num_channels)) {
        return fail(DEEP_EP_ERR_CUDA, "dispatch: alloc channel_prefix_matrix failed");
    }
    if (!ensure_device(reinterpret_cast<void**>(&handle->recv_channel_prefix_matrix),
                       &handle->recv_channel_prefix_capacity,
                       sizeof(int32_t) * static_cast<size_t>(num_ranks) * num_channels)) {
        return fail(DEEP_EP_ERR_CUDA, "dispatch: alloc recv_channel_prefix_matrix failed");
    }
    if (!ensure_device(reinterpret_cast<void**>(&handle->send_head), &handle->send_head_capacity,
                       sizeof(int32_t) * static_cast<size_t>(num_tokens) * num_ranks)) {
        return fail(DEEP_EP_ERR_CUDA, "dispatch: alloc send_head failed");
    }
    if (!ensure_device(reinterpret_cast<void**>(&handle->num_tokens_per_rank),
                       &handle->num_tokens_per_rank_capacity,
                       sizeof(int32_t) * static_cast<size_t>(num_ranks))) {
        return fail(DEEP_EP_ERR_CUDA, "dispatch: alloc num_tokens_per_rank failed");
    }
    if (!ensure_device(reinterpret_cast<void**>(&handle->num_tokens_per_expert),
                       &handle->num_tokens_per_expert_capacity,
                       sizeof(int32_t) * static_cast<size_t>(buf->args.num_experts))) {
        return fail(DEEP_EP_ERR_CUDA, "dispatch: alloc num_tokens_per_expert failed");
    }
    if (!ensure_device(reinterpret_cast<void**>(&handle->is_token_in_rank),
                       &handle->is_token_in_rank_capacity,
                       static_cast<size_t>(num_tokens) * num_ranks)) {
        return fail(DEEP_EP_ERR_CUDA, "dispatch: alloc is_token_in_rank failed");
    }
    if (!ensure_device(reinterpret_cast<void**>(&handle->recv_src_idx),
                       &handle->recv_src_idx_capacity,
                       sizeof(int32_t) * static_cast<size_t>(recv_capacity))) {
        return fail(DEEP_EP_ERR_CUDA, "dispatch: alloc recv_src_idx failed");
    }
    if (num_topk > 0) {
        if (!ensure_device(reinterpret_cast<void**>(&handle->recv_topk_weights),
                           &handle->recv_topk_weights_capacity,
                           sizeof(float) * static_cast<size_t>(recv_capacity) * num_topk)) {
            return fail(DEEP_EP_ERR_CUDA, "dispatch: alloc recv_topk_weights failed");
        }
    }
    /* N4-b: the deterministic carrier scratch exists only when the buffer is
     * armed; an unarmed buffer allocates none of it (default path unchanged).
     * Sized by the same shapes as the rest of the handle, so the A2.10 prewarm
     * covers the decode capture region the same way it covers these. */
    if (buf->deterministic) {
        if (!ensure_device(reinterpret_cast<void**>(&handle->det_hist),
                           &handle->det_hist_capacity,
                           sizeof(int32_t) * (static_cast<size_t>(num_tokens) + 1))) {
            return fail(DEEP_EP_ERR_CUDA, "dispatch: alloc det_hist failed");
        }
        if (!ensure_device(reinterpret_cast<void**>(&handle->det_perm),
                           &handle->det_perm_capacity,
                           sizeof(int32_t) * static_cast<size_t>(recv_capacity))) {
            return fail(DEEP_EP_ERR_CUDA, "dispatch: alloc det_perm failed");
        }
        if (!ensure_device(reinterpret_cast<void**>(&handle->det_x_rows),
                           &handle->det_x_rows_capacity,
                           sizeof(uint16_t) * static_cast<size_t>(recv_capacity)
                               * static_cast<size_t>(buf->args.hidden))) {
            return fail(DEEP_EP_ERR_CUDA, "dispatch: alloc det_x_rows failed");
        }
        if (!ensure_device(reinterpret_cast<void**>(&handle->det_topk),
                           &handle->det_topk_capacity,
                           sizeof(int64_t) * static_cast<size_t>(recv_capacity) * num_topk)) {
            return fail(DEEP_EP_ERR_CUDA, "dispatch: alloc det_topk failed");
        }
        if (!ensure_device(reinterpret_cast<void**>(&handle->det_weights),
                           &handle->det_weights_capacity,
                           sizeof(float) * static_cast<size_t>(recv_capacity) * num_topk)) {
            return fail(DEEP_EP_ERR_CUDA, "dispatch: alloc det_weights failed");
        }
        if (!ensure_device(reinterpret_cast<void**>(&handle->det_src),
                           &handle->det_src_capacity,
                           sizeof(int32_t) * static_cast<size_t>(recv_capacity))) {
            return fail(DEEP_EP_ERR_CUDA, "dispatch: alloc det_src failed");
        }
    }
    return ok();
}

/* Poll the device-mapped counters until notify_dispatch has published sizes. */
deep_ep_status poll_recv_counters(deep_ep_buffer* buf, deep_ep_handle* handle,
                                  int32_t* out_num_recv_tokens) {
    const int32_t num_local_experts = handle_num_local_experts(buf);
    const auto start = std::chrono::steady_clock::now();
    int* counter = buf->container.moe_recv_counter_host();
    int* expert_counter = buf->container.moe_recv_expert_counter_host();
    while (true) {
        const int total = *counter;
        bool ready = total >= 0;
        for (int32_t i = 0; i < num_local_experts && ready; ++i) {
            ready = expert_counter[i] >= 0;
        }
        if (ready) {
            *out_num_recv_tokens = total;
            return ok();
        }
        const auto elapsed =
            std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now() - start)
                .count();
        if (elapsed > NUM_CPU_TIMEOUT_SECS) {
            return fail(DEEP_EP_ERR_TIMEOUT, "dispatch: cpu recv timeout after %ds", NUM_CPU_TIMEOUT_SECS);
        }
    }
}

/* --- Stage-1.4 S4-lite-EP3 AgRs carrier (default off) ---------------------
 * The AgRs lane replaces the DeepEP normal transport on the DP+EP R=1 decode
 * path with a self-owned push/pull over the same VMM symmetric heap:
 *   issue: epoch tick + all-gather push (local token -> every peer's row)
 *   wait : all-gather fetch (peer rows -> the engine's receive buffers)
 *   combine: reduce-scatter pull (ascending source rank, single fp32
 *            accumulator, non-owner ranks skipped -- upstream combine order)
 * The engine's expert chain between wait and combine is untouched, so its
 * partials keep the plain single-accumulator / top-k-ascending / one-warp-tree
 * order (W1 B1) and only the transport differs. No host call, allocation or
 * synchronisation happens here, so every entry is capture-safe (W1 C5). */

deep_ep_status agrs_dispatch_issue(deep_ep_buffer* buf, const void* x, const int64_t* topk_idx,
                                   const float* topk_weights, int32_t num_tokens,
                                   int32_t num_worst_tokens, deep_ep_handle** handle,
                                   deep_ep_dispatch_out* out, cudaStream_t stream) {
    if (num_tokens != 1) {
        return fail(DEEP_EP_ERR_INVALID_ARG,
                    "agrs dispatch: num_tokens=%d but AgRs is decode-only (R=1); the prefill "
                    "width is refused, never clamped (W1 C3)",
                    num_tokens);
    }
    if (num_worst_tokens != 0
        && num_worst_tokens != buf->args.num_ranks * num_tokens) {
        return fail(DEEP_EP_ERR_INVALID_ARG,
                    "agrs dispatch: num_worst_tokens=%d != world %d * num_tokens %d; AgRs keeps "
                    "the static receive bound",
                    num_worst_tokens, buf->args.num_ranks, num_tokens);
    }
    if (x == nullptr || topk_idx == nullptr || topk_weights == nullptr) {
        return fail(DEEP_EP_ERR_INVALID_ARG, "agrs dispatch: null x/topk_idx/topk_weights");
    }
    if (*handle == nullptr) {
        *handle = new (std::nothrow) deep_ep_handle();
        if (*handle == nullptr) {
            return fail(DEEP_EP_ERR_INTERNAL, "agrs dispatch: out of memory");
        }
    }
    deep_ep_handle* h = *handle;
    h->num_ranks = buf->args.num_ranks;
    h->num_experts = buf->args.num_experts;
    h->num_channels = buf->num_channels;
    h->hidden = buf->args.hidden;
    h->num_topk = buf->args.num_topk;
    h->num_tokens = num_tokens;
    h->num_worst_tokens = num_worst_tokens;
    h->num_recv_tokens = buf->args.num_ranks * num_tokens;

    const uint32_t world = static_cast<uint32_t>(buf->args.num_ranks);
    const uint32_t rank = static_cast<uint32_t>(buf->args.rank);
    void* stage = static_cast<uint8_t*>(buf->container.buffer_ptr(buf->args.rank))
                  + static_cast<size_t>(buf->agrs_off);
    if (!deep_ep_agrs_launch_tick(stage, buf->agrs_layout.epoch_off, stream)) {
        return fail(DEEP_EP_ERR_CUDA, "agrs dispatch: epoch tick launch failed");
    }
    if (!deep_ep_agrs_launch_push(buf->container.buffer_ptrs_gpu(),
                                  static_cast<uint64_t>(buf->agrs_off), rank, world,
                                  static_cast<uint32_t>(buf->args.hidden),
                                  static_cast<uint32_t>(buf->args.num_topk),
                                  static_cast<uint32_t>(buf->args.num_experts), x, topk_idx,
                                  topk_weights, buf->agrs_layout, stream)) {
        return fail(DEEP_EP_ERR_CUDA, "agrs dispatch: all-gather push launch failed");
    }
    out->num_recv_tokens = h->num_recv_tokens;
    out->num_local_experts = buf->num_local_experts;
    out->num_channels = buf->num_channels;
    return ok();
}

deep_ep_status agrs_dispatch_wait(deep_ep_buffer* buf, deep_ep_handle* h,
                                  deep_ep_dispatch_out* out, cudaStream_t stream) {
    const uint32_t world = static_cast<uint32_t>(buf->args.num_ranks);
    const uint32_t rank = static_cast<uint32_t>(buf->args.rank);
    if (!deep_ep_agrs_launch_fetch(buf->container.buffer_ptrs_gpu(),
                                   static_cast<uint64_t>(buf->agrs_off), rank, world,
                                   static_cast<uint32_t>(buf->args.hidden),
                                   static_cast<uint32_t>(buf->args.num_topk), out->recv_x,
                                   out->recv_topk_idx, out->recv_topk_weights, out->recv_src_idx,
                                   buf->agrs_layout, stream)) {
        return fail(DEEP_EP_ERR_CUDA, "agrs dispatch_wait: all-gather fetch launch failed");
    }
    h->num_recv_tokens = buf->args.num_ranks * h->num_tokens;
    out->num_recv_tokens = h->num_recv_tokens;
    return ok();
}

deep_ep_status agrs_combine(deep_ep_buffer* buf, const void* x, const deep_ep_handle* handle,
                            deep_ep_combine_out* out, cudaStream_t stream) {
    const uint32_t world = static_cast<uint32_t>(buf->args.num_ranks);
    const uint32_t rank = static_cast<uint32_t>(buf->args.rank);
    if (!deep_ep_agrs_launch_reduce_scatter(buf->container.buffer_ptrs_gpu(),
                                            static_cast<uint64_t>(buf->agrs_off), rank, world,
                                            static_cast<uint32_t>(handle->hidden), x,
                                            out->combined_x, buf->agrs_layout,
                                            buf->agrs_trace_ring, stream)) {
        return fail(DEEP_EP_ERR_CUDA, "agrs combine: reduce-scatter launch failed");
    }
    return ok();
}

/* Q1 sub-item (iv) P-B counted-completion carrier (default off). The three
 * entry points mirror the AgRs ones exactly (same validation, same handle
 * bookkeeping, same capture-safe "no host call" property) and differ only in
 * the launch surface and the layout they read. The branch sites refuse the call
 * when the carrier is armed but unusable: a silent fall back to AgRs or to the
 * vendored DeepEP path is exactly what criterion 4 (cft_no_fallback) forbids. */
bool cft_carrier_ready(const deep_ep_buffer* buf) {
    return buf->cft_layout.total_bytes > 0 && buf->container.buffer_ptrs_gpu() != nullptr;
}

deep_ep_status cft_dispatch_issue(deep_ep_buffer* buf, const void* x, const int64_t* topk_idx,
                                  const float* topk_weights, int32_t num_tokens,
                                  int32_t num_worst_tokens, deep_ep_handle** handle,
                                  deep_ep_dispatch_out* out, cudaStream_t stream) {
    if (num_tokens != 1) {
        return fail(DEEP_EP_ERR_INVALID_ARG,
                    "cft dispatch: num_tokens=%d but the counted carrier is decode-only (R=1); "
                    "the prefill width is refused, never clamped",
                    num_tokens);
    }
    if (num_worst_tokens != 0 && num_worst_tokens != buf->args.num_ranks * num_tokens) {
        return fail(DEEP_EP_ERR_INVALID_ARG,
                    "cft dispatch: num_worst_tokens=%d != world %d * num_tokens %d; the counted "
                    "carrier keeps the static receive bound",
                    num_worst_tokens, buf->args.num_ranks, num_tokens);
    }
    if (x == nullptr || topk_idx == nullptr || topk_weights == nullptr) {
        return fail(DEEP_EP_ERR_INVALID_ARG, "cft dispatch: null x/topk_idx/topk_weights");
    }
    if (*handle == nullptr) {
        *handle = new (std::nothrow) deep_ep_handle();
        if (*handle == nullptr) {
            return fail(DEEP_EP_ERR_INTERNAL, "cft dispatch: out of memory");
        }
    }
    deep_ep_handle* h = *handle;
    h->num_ranks = buf->args.num_ranks;
    h->num_experts = buf->args.num_experts;
    h->num_channels = buf->num_channels;
    h->hidden = buf->args.hidden;
    h->num_topk = buf->args.num_topk;
    h->num_tokens = num_tokens;
    h->num_worst_tokens = num_worst_tokens;
    h->num_recv_tokens = buf->args.num_ranks * num_tokens;

    const uint32_t world = static_cast<uint32_t>(buf->args.num_ranks);
    const uint32_t rank = static_cast<uint32_t>(buf->args.rank);
    void* stage = static_cast<uint8_t*>(buf->container.buffer_ptr(buf->args.rank))
                  + static_cast<size_t>(buf->cft_off);
    if (!deep_ep_cft_launch_tick(stage, buf->cft_layout.epoch_off, stream)) {
        return fail(DEEP_EP_ERR_CUDA, "cft dispatch: epoch tick launch failed");
    }
    buf->launch_census[deep_ep_a1::CFT_LAUNCH_CFT_TICK]++;
    if (!deep_ep_cft_launch_push(buf->container.buffer_ptrs_gpu(),
                                 static_cast<uint64_t>(buf->cft_off), rank, world,
                                 static_cast<uint32_t>(buf->args.hidden),
                                 static_cast<uint32_t>(buf->args.num_topk),
                                 static_cast<uint32_t>(buf->args.num_experts), x, topk_idx,
                                 topk_weights, buf->cft_layout, stream)) {
        return fail(DEEP_EP_ERR_CUDA, "cft dispatch: all-gather push launch failed");
    }
    buf->launch_census[deep_ep_a1::CFT_LAUNCH_CFT_PUSH]++;
    out->num_recv_tokens = h->num_recv_tokens;
    out->num_local_experts = buf->num_local_experts;
    out->num_channels = buf->num_channels;
    return ok();
}

deep_ep_status cft_dispatch_wait(deep_ep_buffer* buf, deep_ep_handle* h,
                                 deep_ep_dispatch_out* out, cudaStream_t stream) {
    const uint32_t world = static_cast<uint32_t>(buf->args.num_ranks);
    const uint32_t rank = static_cast<uint32_t>(buf->args.rank);
    if (!deep_ep_cft_launch_fetch(buf->container.buffer_ptrs_gpu(),
                                  static_cast<uint64_t>(buf->cft_off), rank, world,
                                  static_cast<uint32_t>(buf->args.hidden),
                                  static_cast<uint32_t>(buf->args.num_topk), out->recv_x,
                                  out->recv_topk_idx, out->recv_topk_weights, out->recv_src_idx,
                                  buf->cft_layout, stream)) {
        return fail(DEEP_EP_ERR_CUDA, "cft dispatch_wait: all-gather fetch launch failed");
    }
    buf->launch_census[deep_ep_a1::CFT_LAUNCH_CFT_FETCH]++;
    h->num_recv_tokens = buf->args.num_ranks * h->num_tokens;
    out->num_recv_tokens = h->num_recv_tokens;
    return ok();
}

deep_ep_status cft_combine(deep_ep_buffer* buf, const void* x, const deep_ep_handle* handle,
                           deep_ep_combine_out* out, cudaStream_t stream) {
    const uint32_t world = static_cast<uint32_t>(buf->args.num_ranks);
    const uint32_t rank = static_cast<uint32_t>(buf->args.rank);
    if (!deep_ep_cft_launch_combine(buf->container.buffer_ptrs_gpu(),
                                    static_cast<uint64_t>(buf->cft_off), rank, world,
                                    static_cast<uint32_t>(handle->hidden), x, out->combined_x,
                                    buf->cft_layout, stream)) {
        return fail(DEEP_EP_ERR_CUDA, "cft combine: counted reduce-scatter launch failed");
    }
    buf->launch_census[deep_ep_a1::CFT_LAUNCH_CFT_COMBINE]++;
    return ok();
}

/* N4-b deterministic carrier: canonical sort of the dispatch outputs once the
 * receive rows are final. Contrasting port of upstream DeepEP's
 * deterministic_sort (099d5f2, elastic.py non-expand branch); the port record,
 * the deviations and the pass-through contract live in
 * deep_ep_deterministic.h. Runs only on the vendored DeepEP path when the
 * buffer is armed, so the default path launches nothing here. Capture-safe:
 * stream-ordered kernels and D2D copies only, no host call, no allocation
 * (the scratch is prewarmed like the rest of the handle, A2.10). */
deep_ep_status det_sort_recv(deep_ep_handle* h, deep_ep_dispatch_out* out,
                             int32_t num_recv_tokens, cudaStream_t stream) {
    const int32_t num_tokens = h->num_tokens;
    const int32_t num_topk = h->num_topk;
    const int32_t hidden = h->hidden;
    /* Defence in depth on top of the dispatch_wait guard: a rank that received
     * no rows for this chunk skips the sort exactly like the default path (the
     * launchers also no-op on zero, so no <<<0, ...>>> launch is ever issued). */
    if (num_recv_tokens <= 0) {
        h->det_sorted = 0;
        return ok();
    }
    if (cudaMemsetAsync(h->det_hist, 0, sizeof(int32_t) * (static_cast<size_t>(num_tokens) + 1),
                        stream) != cudaSuccess) {
        return fail(DEEP_EP_ERR_CUDA, "dispatch_wait: deterministic hist memset failed");
    }
    if (!deep_ep_a1::det::hist_launch(out->recv_src_idx, num_recv_tokens, num_tokens, h->det_hist,
                                      stream)
        || !deep_ep_a1::det::scan_launch(h->det_hist, num_tokens, stream)
        || !deep_ep_a1::det::mask_launch(out->recv_src_idx, num_recv_tokens, num_tokens,
                                         h->det_perm, stream)
        || !deep_ep_a1::det::scan_launch(h->det_perm, num_recv_tokens, stream)
        || !deep_ep_a1::det::finalize_launch(out->recv_src_idx, num_recv_tokens, num_tokens,
                                             h->det_hist, h->det_perm, stream)
        || !deep_ep_a1::det::gather_launch(static_cast<const uint16_t*>(out->recv_x),
                                           out->recv_topk_idx, out->recv_topk_weights,
                                           out->recv_src_idx, num_recv_tokens, hidden, num_topk,
                                           h->det_perm, h->det_x_rows, h->det_topk, h->det_weights,
                                           h->det_src, stream)) {
        return fail(DEEP_EP_ERR_CUDA, "dispatch_wait: deterministic sort launch failed");
    }
    if (cudaMemcpyAsync(out->recv_x, h->det_x_rows,
                        sizeof(uint16_t) * static_cast<size_t>(num_recv_tokens) * hidden,
                        cudaMemcpyDeviceToDevice, stream) != cudaSuccess
        || cudaMemcpyAsync(out->recv_topk_idx, h->det_topk,
                           sizeof(int64_t) * static_cast<size_t>(num_recv_tokens) * num_topk,
                           cudaMemcpyDeviceToDevice, stream) != cudaSuccess
        || cudaMemcpyAsync(out->recv_topk_weights, h->det_weights,
                           sizeof(float) * static_cast<size_t>(num_recv_tokens) * num_topk,
                           cudaMemcpyDeviceToDevice, stream) != cudaSuccess
        || cudaMemcpyAsync(out->recv_src_idx, h->det_src,
                           sizeof(int32_t) * static_cast<size_t>(num_recv_tokens),
                           cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
        return fail(DEEP_EP_ERR_CUDA, "dispatch_wait: deterministic gather copy failed");
    }
    h->det_sorted = 1;
    return ok();
}

/* --- IG_AGRS_WAIT_TRACE cross-rank clock probe (host side) ----------------- */

/* Path of one rank's clock probe file inside the rendezvous directory. The file
 * carries the same AGRS_TRACE_XRANK_CLOCK lines the dump prints, one per probe
 * round, so the cross-rank comparison and a manual post-mortem read the
 * identical format. */
std::string agrs_clock_probe_path(const std::string& rendezvous_dir, int32_t rank) {
    return rendezvous_dir + "/agrs_clock_rank" + std::to_string(rank) + ".txt";
}

/* Read peer `peer`'s sample for round `seq` from its file. False when the file
 * or the line is absent or unparsable: the dump then reports a missing rank
 * instead of guessing a value. */
bool agrs_clock_probe_read_peer(const std::string& rendezvous_dir, uint32_t peer, uint32_t seq,
                                deep_ep_a1::AgrsClockProbeSample* out) {
    if (out == nullptr) return false;
    std::ifstream in(agrs_clock_probe_path(rendezvous_dir, static_cast<int32_t>(peer)));
    if (!in.is_open()) return false;
    std::string line;
    while (std::getline(in, line)) {
        int32_t rank = -1;
        deep_ep_a1::AgrsClockProbeSample sample = {};
        if (deep_ep_a1::agrs_trace_parse_xrank_clock(line.c_str(), &rank, &sample) != 0
            && rank == static_cast<int32_t>(peer) && sample.seq == seq) {
            *out = sample;
            return true;
        }
    }
    return false;
}

/* Write this rank's probe samples for the cross-rank comparison. Best effort:
 * the probe is measurement only, so a failure leaves the local samples printed
 * by the dump and turns the peers' verdict into "insufficient" -- it never
 * fails the run. */
void agrs_clock_probe_write(const std::string& rendezvous_dir, int32_t rank,
                            const deep_ep_a1::AgrsClockProbe& probe) {
    if (rendezvous_dir.empty()) return;
    std::ofstream out(agrs_clock_probe_path(rendezvous_dir, rank), std::ios::trunc);
    if (!out.is_open()) return;
    char line[512];
    for (uint32_t s = 0; s < deep_ep_a1::kAgrsClockProbeRounds; ++s) {
        if (probe.samples[s].seq == 0) continue;
        if (deep_ep_a1::agrs_trace_format_xrank_clock(line, sizeof(line), rank,
                                                      probe.samples[s]) >= 0) {
            out << line << "\n";
        }
    }
}

} // namespace

extern "C" {

deep_ep_status deep_ep_nvl_size_hint(int32_t num_ranks, int32_t hidden, int32_t num_sms,
                                     int32_t num_max_nvl_chunked_send_tokens,
                                     int32_t num_max_nvl_chunked_recv_tokens,
                                     int64_t* out_num_nvl_bytes) {
    if (out_num_nvl_bytes == nullptr) {
        return fail(DEEP_EP_ERR_INVALID_ARG, "nvl_size_hint: null out");
    }
    if (!valid_num_ranks(num_ranks)) {
        return fail(DEEP_EP_ERR_UNSUPPORTED_RANKS, "nvl_size_hint: num_ranks=%d not in {2,4,8}",
                    num_ranks);
    }
    if (!valid_hidden(hidden)) {
        return fail(DEEP_EP_ERR_UNSUPPORTED_HIDDEN, "nvl_size_hint: hidden=%d not multiple of 8", hidden);
    }
    const int32_t sms = default_num_sms(num_sms);
    const int32_t send_tokens = default_send_tokens(num_max_nvl_chunked_send_tokens);
    const int32_t recv_tokens = default_recv_tokens(num_max_nvl_chunked_recv_tokens);
    if (sms <= 0 || sms % 2 != 0) {
        return fail(DEEP_EP_ERR_INVALID_ARG, "nvl_size_hint: num_sms=%d must be even and > 0", sms);
    }
    if (send_tokens <= 0 || recv_tokens <= 0 || send_tokens >= recv_tokens) {
        return fail(DEEP_EP_ERR_INVALID_ARG, "nvl_size_hint: bad chunked token counts %d/%d",
                    send_tokens, recv_tokens);
    }
    try {
        const deep_ep::Config config(sms, send_tokens, recv_tokens, 1, 2);
        const size_t bytes = config.get_nvl_buffer_size_hint(
            static_cast<size_t>(hidden) * sizeof(nv_bfloat16), num_ranks);
        *out_num_nvl_bytes = static_cast<int64_t>(bytes);
    } catch (const std::exception& e) {
        return fail(DEEP_EP_ERR_INVALID_ARG, "nvl_size_hint: %s", e.what());
    }
    return ok();
}

deep_ep_status deep_ep_buffer_create(const deep_ep_init_args* args, const char* rendezvous_dir,
                                     deep_ep_buffer** out) {
    if (out == nullptr) {
        return fail(DEEP_EP_ERR_INVALID_ARG, "buffer_create: null out");
    }
    *out = nullptr;
    if (args == nullptr) {
        return fail(DEEP_EP_ERR_INVALID_ARG, "buffer_create: null args");
    }
    if (rendezvous_dir == nullptr || rendezvous_dir[0] == '\0') {
        return fail(DEEP_EP_ERR_INVALID_ARG, "buffer_create: null or empty rendezvous dir");
    }
    if (!valid_num_ranks(args->num_ranks)) {
        return fail(DEEP_EP_ERR_UNSUPPORTED_RANKS, "buffer_create: num_ranks=%d not in {2,4,8}",
                    args->num_ranks);
    }
    if (args->rank < 0 || args->rank >= args->num_ranks) {
        return fail(DEEP_EP_ERR_INVALID_ARG, "buffer_create: rank=%d out of range", args->rank);
    }
    if (args->device_id < 0) {
        return fail(DEEP_EP_ERR_INVALID_ARG, "buffer_create: device_id=%d", args->device_id);
    }
    if (!valid_hidden(args->hidden)) {
        return fail(DEEP_EP_ERR_UNSUPPORTED_HIDDEN, "buffer_create: hidden=%d not multiple of 8",
                    args->hidden);
    }
    if (args->num_topk <= 0 || args->num_topk > 32) {
        return fail(DEEP_EP_ERR_INVALID_ARG, "buffer_create: num_topk=%d not in [1,32]",
                    args->num_topk);
    }
    if (args->num_experts <= 0 || args->num_experts % args->num_ranks != 0) {
        return fail(DEEP_EP_ERR_INVALID_ARG, "buffer_create: num_experts=%d not divisible by %d",
                    args->num_experts, args->num_ranks);
    }
    const int32_t sms = default_num_sms(args->num_sms);
    if (sms <= 0 || sms % 2 != 0) {
        return fail(DEEP_EP_ERR_INVALID_ARG, "buffer_create: num_sms=%d must be even and > 0", sms);
    }
    const int32_t send_tokens = default_send_tokens(args->num_max_nvl_chunked_send_tokens);
    const int32_t recv_tokens = default_recv_tokens(args->num_max_nvl_chunked_recv_tokens);
    if (send_tokens <= 0 || recv_tokens <= 0 || send_tokens >= recv_tokens) {
        return fail(DEEP_EP_ERR_INVALID_ARG, "buffer_create: bad chunked token counts %d/%d",
                    send_tokens, recv_tokens);
    }

    /* Stage-1.4 S4-lite-EP3: IG_EP_AGRS is read once, on the eager create path
     * (never inside a recorded region -- W1 C5), and its value joins the peer
     * handshake so a split switch matrix fails loud at sync() (W1 C9). */
    int32_t flags = 0;
    const char* agrs_env = std::getenv("IG_EP_AGRS");
    if (agrs_env != nullptr && agrs_env[0] != '\0') {
        if (std::strcmp(agrs_env, "1") == 0) {
            flags |= DEEP_EP_FLAG_AGRS;
        } else if (std::strcmp(agrs_env, "0") != 0) {
            return fail(DEEP_EP_ERR_INVALID_ARG, "buffer_create: IG_EP_AGRS=%s not in {0,1}",
                        agrs_env);
        }
    }
    /* Q1 sub-item (iv) P-B: IG_EP_CFT_COUNTED is read once, on the eager create
     * path, and joins the same handshake word (I-13 / F-7). Default unset keeps
     * the flag word and the region size bit-identical to the pre-change build. */
    const char* counted_env = std::getenv("IG_EP_CFT_COUNTED");
    if (counted_env != nullptr && counted_env[0] != '\0') {
        if (std::strcmp(counted_env, "1") == 0) {
            flags |= DEEP_EP_FLAG_CFT_COUNTED;
        } else if (std::strcmp(counted_env, "0") != 0) {
            return fail(DEEP_EP_ERR_INVALID_ARG,
                        "buffer_create: IG_EP_CFT_COUNTED=%s not in {0,1}", counted_env);
        }
    }
    /* N4-b: the deterministic flag is routed by the engine from its validated
     * IG_DETERMINISTIC startup check (strict 0/1 there); the cabi validates it
     * again here, never clamps it, and adds it to the same handshake word so a
     * per-rank disagreement fails loud at sync() instead of deadlocking. */
    if (args->deterministic != 0 && args->deterministic != 1) {
        return fail(DEEP_EP_ERR_INVALID_ARG,
                    "buffer_create: deterministic=%d not in {0,1} (refused, never clamped)",
                    args->deterministic);
    }
    if (args->deterministic == 1) {
        flags |= DEEP_EP_FLAG_DETERMINISTIC;
    }
    const bool cft_counted = (flags & DEEP_EP_FLAG_CFT_COUNTED) != 0;
    const bool agrs = (flags & DEEP_EP_FLAG_AGRS) != 0;
    if (cft_counted && !agrs) {
        /* The counted carrier extends the AgRs phase table (code 2 after 1); the
         * pair is kept explicit so a half-armed buffer can never be selected. */
        return fail(DEEP_EP_ERR_INVALID_ARG,
                    "buffer_create: IG_EP_CFT_COUNTED=1 needs IG_EP_AGRS=1");
    }
    /* Stage-2 round-6 V6b (default 0 = shipped): IG_AGRS_WAIT_TRACE arms the
     * device-side trace of the AgRs combine wait. Read once here, on the eager
     * create path, validated strictly (unset/empty = 0, only "0"/"1"), refused
     * by name and never clamped. It is a local measurement switch: it does not
     * join the peer handshake and the ring is a separate cudaMalloc, so the
     * default region size and flag word stay byte-identical. The line cap
     * (IG_AGRS_WAIT_TRACE_LINES) is validated only when armed, so an unarmed
     * run reads one variable and nothing else. */
    const char* wait_trace_env = std::getenv("IG_AGRS_WAIT_TRACE");
    const int32_t wait_trace = deep_ep_a1::agrs_wait_trace_parse(wait_trace_env);
    if (wait_trace < 0) {
        return fail(DEEP_EP_ERR_INVALID_ARG,
                    "buffer_create: IG_AGRS_WAIT_TRACE=%s not in {0,1} "
                    "(refused, never clamped)",
                    wait_trace_env);
    }
    uint32_t trace_lines = deep_ep_a1::kAgrsTraceDefaultLines;
    if (wait_trace != 0) {
        const char* trace_lines_env = std::getenv("IG_AGRS_WAIT_TRACE_LINES");
        const int32_t parsed_lines = deep_ep_a1::agrs_wait_trace_lines_parse(trace_lines_env);
        if (parsed_lines < 0) {
            return fail(DEEP_EP_ERR_INVALID_ARG,
                        "buffer_create: IG_AGRS_WAIT_TRACE_LINES=%s not a canonical decimal "
                        "in [0,%u] (refused, never clamped)",
                        trace_lines_env,
                        static_cast<unsigned>(deep_ep_a1::kAgrsTraceMaxLines));
        }
        trace_lines = static_cast<uint32_t>(parsed_lines);
    }
    /* Stage-2 round-6 (default 0 = shipped): IG_INTRANODE_COMBINE_TRACE arms the
     * device-side trace of the vendored intranode::combine the short lane runs.
     * Read once here, on the eager create path (never inside a capture region),
     * validated strictly (unset/empty = 0, only "0"/"1"), refused by name and
     * never clamped. It is a local measurement switch: it does not join the peer
     * handshake, and the ring is a separate cudaMalloc, so the default region
     * size, flag word and peer mappings stay byte-identical. The support must be
     * compiled in (the build applies
     * scripts/dsv4/patches/intranode-combine-trace.patch); asking for it on a
     * build that lacks it fails loud instead of running untraced. */
    const char* combine_trace_env = std::getenv("IG_INTRANODE_COMBINE_TRACE");
    const int32_t combine_trace = deep_ep_a1::intranode_combine_trace_parse(combine_trace_env);
    if (combine_trace < 0) {
        return fail(DEEP_EP_ERR_INVALID_ARG,
                    "buffer_create: IG_INTRANODE_COMBINE_TRACE=%s not in {0,1} "
                    "(refused, never clamped)",
                    combine_trace_env);
    }
#if !defined(DEEP_EP_INTRANODE_COMBINE_TRACE)
    if (combine_trace != 0) {
        return fail(DEEP_EP_ERR_INVALID_ARG,
                    "buffer_create: IG_INTRANODE_COMBINE_TRACE=%s but this build has no "
                    "intranode-combine trace support (rebuild with "
                    "scripts/dsv4/deepep-a1-build.sh --combine-trace)",
                    combine_trace_env);
    }
#endif
    const int32_t combine_trace_calls =
        deep_ep_a1::intranode_combine_calls_capacity(sms);
    if (combine_trace != 0 && combine_trace_calls <= 0) {
        return fail(DEEP_EP_ERR_INVALID_ARG,
                    "buffer_create: IG_INTRANODE_COMBINE_TRACE=1 needs num_sms <= %u "
                    "(got %d), otherwise the trace ring holds no full call",
                    static_cast<unsigned>(deep_ep_a1::kIntranodeCombineTraceMaxBlocks), sms);
    }
    const int32_t experts_per_rank = args->num_experts / args->num_ranks;
    if ((agrs || cft_counted) && experts_per_rank <= 0) {
        return fail(DEEP_EP_ERR_INVALID_ARG, "buffer_create: AgRs needs num_experts/num_ranks > 0");
    }

    int64_t num_nvl_bytes = args->num_nvl_bytes;
    if (num_nvl_bytes == 0) {
        deep_ep_status st = deep_ep_nvl_size_hint(args->num_ranks, args->hidden, sms, send_tokens,
                                                  recv_tokens, &num_nvl_bytes);
        if (st != DEEP_EP_OK) return st;
    }
    if (num_nvl_bytes <= 0 || num_nvl_bytes % NUM_BUFFER_ALIGNMENT_BYTES != 0) {
        return fail(DEEP_EP_ERR_INVALID_ARG, "buffer_create: num_nvl_bytes=%lld not aligned to %d",
                    static_cast<long long>(num_nvl_bytes), NUM_BUFFER_ALIGNMENT_BYTES);
    }

    deep_ep_buffer* buf = new (std::nothrow) deep_ep_buffer();
    if (buf == nullptr) {
        return fail(DEEP_EP_ERR_INTERNAL, "buffer_create: out of memory");
    }
    buf->args = *args;
    buf->args.num_sms = sms;
    buf->args.num_max_nvl_chunked_send_tokens = send_tokens;
    buf->args.num_max_nvl_chunked_recv_tokens = recv_tokens;
    buf->args.num_nvl_bytes = num_nvl_bytes;
    buf->rendezvous_dir = rendezvous_dir;
    buf->num_channels = sms / 2;
    buf->num_local_experts = handle_num_local_experts(buf);
    buf->agrs_wait_trace = (wait_trace != 0);
    buf->agrs_trace_lines = trace_lines;
    buf->combine_trace = (combine_trace != 0);
    buf->combine_trace_slots =
        static_cast<uint32_t>(deep_ep_a1::kIntranodeCombineTraceRingSlots);
    buf->combine_trace_calls_capacity = static_cast<uint32_t>(combine_trace_calls);
    if (args->expert_to_rank != nullptr) {
        buf->expert_to_rank.assign(args->expert_to_rank, args->expert_to_rank + args->num_experts);
        for (int32_t e = 0; e < args->num_experts; ++e) {
            const int32_t owner = buf->expert_to_rank[e];
            if (owner < 0 || owner >= args->num_ranks) {
                delete buf;
                return fail(DEEP_EP_ERR_INVALID_ARG,
                            "buffer_create: expert_to_rank[%d]=%d out of range", e, owner);
            }
            /* AgRs decides which ranks contribute to a token from the same
             * contiguous ownership the DeepEP dispatch mask uses; a custom
             * placement would silently change the reduce set, so refuse it. */
            if (agrs && owner != e / experts_per_rank) {
                delete buf;
                return fail(DEEP_EP_ERR_INVALID_ARG,
                            "buffer_create: AgRs needs the contiguous expert split, but "
                            "expert_to_rank[%d]=%d (expected %d)",
                            e, owner, e / experts_per_rank);
            }
        }
        buf->args.expert_to_rank = buf->expert_to_rank.data();
    } else {
        buf->args.expert_to_rank = nullptr;
    }

    buf->agrs = agrs;
    buf->deterministic = (flags & DEEP_EP_FLAG_DETERMINISTIC) != 0;
    buf->flags = flags;
    buf->agrs_off = num_nvl_bytes;
    if (agrs) {
        buf->agrs_layout = deep_ep_a1::agrs_layout(static_cast<uint32_t>(args->num_ranks),
                                                   static_cast<uint32_t>(args->hidden),
                                                   static_cast<uint32_t>(args->num_topk));
    }
    buf->cft_counted = cft_counted;
    buf->cft_off = num_nvl_bytes;
    uint64_t tail_bytes = 0;
    if (cft_counted) {
        buf->cft_layout = deep_ep_a1::cft_layout(static_cast<uint32_t>(args->num_ranks),
                                                 static_cast<uint32_t>(args->hidden),
                                                 static_cast<uint32_t>(args->num_topk));
        tail_bytes = buf->cft_layout.total_bytes;
    } else if (agrs) {
        tail_bytes = buf->agrs_layout.total_bytes;
    }
    /* The DeepEP kernels only ever index the region they sized themselves; the
     * staging block is appended at the tail, so the metadata moves up and
     * peer pointers stay valid (they point at the region base). */
    const size_t total_nvl_bytes = static_cast<size_t>(num_nvl_bytes) + tail_bytes;
    if (!buf->container.init(args->rank, args->num_ranks, args->device_id, total_nvl_bytes, flags)) {
        const std::string detail = buf->container.error();
        delete buf;
        return fail(DEEP_EP_ERR_CUDA, "buffer_create: host container init failed: %s",
                    detail.c_str());
    }
    if (agrs || cft_counted) {
        /* Eager, once, before any capture region exists (W1 C5): zero the tail
         * block. For the counted carrier the zeroed tag array is the virgin
         * state of the four-state reader, and the zeroed counters/baselines are
         * the cumulative origin (I-1). Every later access is a kernel. */
        const uint64_t bytes =
            cft_counted ? buf->cft_layout.total_bytes : buf->agrs_layout.total_bytes;
        void* stage = static_cast<uint8_t*>(buf->container.buffer_ptr(args->rank))
                      + static_cast<size_t>(buf->agrs_off);
        if (cudaMemset(stage, 0, static_cast<size_t>(bytes)) != cudaSuccess) {
            const std::string detail = cudaGetErrorString(cudaGetLastError());
            buf->container.destroy();
            delete buf;
            return fail(DEEP_EP_ERR_CUDA, "buffer_create: staging memset failed: %s",
                        detail.c_str());
        }
    }
    if (buf->agrs_wait_trace) {
        /* Separate device allocation, not part of the VMM staging region: the
         * ring is private to this process and is never exchanged with peers, so
         * the peer mapping and the staging layout cannot change with the
         * switch. Zeroed eagerly, before any capture region exists (W1 C5), so
         * the slot counter starts at 0. The container init above selected
         * args->device_id, so this cudaMalloc lands on the right device. */
        void* ring = nullptr;
        if (cudaMalloc(&ring, sizeof(deep_ep_a1::AgrsTraceRing)) != cudaSuccess) {
            const std::string detail = cudaGetErrorString(cudaGetLastError());
            buf->container.destroy();
            delete buf;
            return fail(DEEP_EP_ERR_CUDA, "buffer_create: trace ring cudaMalloc failed: %s",
                        detail.c_str());
        }
        if (cudaMemset(ring, 0, sizeof(deep_ep_a1::AgrsTraceRing)) != cudaSuccess) {
            const std::string detail = cudaGetErrorString(cudaGetLastError());
            cudaFree(ring);
            buf->container.destroy();
            delete buf;
            return fail(DEEP_EP_ERR_CUDA, "buffer_create: trace ring memset failed: %s",
                        detail.c_str());
        }
        buf->agrs_trace_ring = static_cast<deep_ep_a1::AgrsTraceRing*>(ring);
        std::fprintf(stderr, "AGRS_TRACE_RING_ARMED rank=%d slots=%u lines=%u\n", buf->args.rank,
                     static_cast<unsigned>(deep_ep_a1::kAgrsTraceRingSlots),
                     static_cast<unsigned>(buf->agrs_trace_lines));
        /* Cross-rank clock probe: one HOST-MAPPED (zero-copy) destination. A
         * separate allocation under the same rules as the ring -- nothing joins
         * the VMM region, the peer mapping or the handshake word. The device
         * alias is obtained once here, on the device the container just
         * selected. */
        deep_ep_a1::AgrsClockProbe* probe = nullptr;
        if (cudaMallocHost(reinterpret_cast<void**>(&probe), sizeof(deep_ep_a1::AgrsClockProbe),
                           cudaHostAllocMapped) != cudaSuccess) {
            const std::string detail = cudaGetErrorString(cudaGetLastError());
            cudaFree(ring);
            buf->agrs_trace_ring = nullptr;
            buf->container.destroy();
            delete buf;
            return fail(DEEP_EP_ERR_CUDA, "buffer_create: clock probe cudaMallocHost failed: %s",
                        detail.c_str());
        }
        std::memset(probe, 0, sizeof(deep_ep_a1::AgrsClockProbe));
        void* probe_dev = nullptr;
        if (cudaHostGetDevicePointer(&probe_dev, probe, 0) != cudaSuccess) {
            const std::string detail = cudaGetErrorString(cudaGetLastError());
            cudaFreeHost(probe);
            cudaFree(ring);
            buf->agrs_trace_ring = nullptr;
            buf->container.destroy();
            delete buf;
            return fail(DEEP_EP_ERR_CUDA,
                        "buffer_create: clock probe cudaHostGetDevicePointer failed: %s",
                        detail.c_str());
        }
        buf->agrs_clock_probe_host = probe;
        buf->agrs_clock_probe_dev = probe_dev;
        std::fprintf(stderr, "AGRS_TRACE_XRANK_PROBE_ARMED rank=%d rounds=%u\n", buf->args.rank,
                     static_cast<unsigned>(deep_ep_a1::kAgrsClockProbeRounds));
    }
    /* Stage-2 round-6: the vendored-combine trace ring (IG_INTRANODE_COMBINE_TRACE).
     * Same rules as the AgRs ring: one separate cudaMalloc on the eager create path,
     * zeroed here so slot 0 is the first combine of the process, and nothing joins
     * the VMM region, the peer mapping or the handshake word. One ring is shared by
     * every combine call of the process and is cumulative; the device counter keeps
     * counting past the capacity and the dump prints INTRANODE_COMBINE_TRACE_OVERFLOW
     * instead of wrapping. */
    if (buf->combine_trace) {
        char line[256];
        if (deep_ep_a1::intranode_combine_trace_format_armed(
                line, sizeof(line), buf->args.rank, buf->combine_trace_slots,
                buf->combine_trace_calls_capacity, static_cast<uint32_t>(sms)) >= 0) {
            std::fprintf(stderr, "%s\n", line);
        }
#if defined(DEEP_EP_INTRANODE_COMBINE_TRACE)
        void* ring = nullptr;
        if (cudaMalloc(&ring, sizeof(deep_ep_a1::IntranodeCombineTraceRing)) != cudaSuccess) {
            const std::string detail = cudaGetErrorString(cudaGetLastError());
            buf->container.destroy();
            delete buf;
            return fail(DEEP_EP_ERR_CUDA,
                        "buffer_create: intranode combine trace ring cudaMalloc failed: %s",
                        detail.c_str());
        }
        if (cudaMemset(ring, 0, sizeof(deep_ep_a1::IntranodeCombineTraceRing)) != cudaSuccess) {
            const std::string detail = cudaGetErrorString(cudaGetLastError());
            cudaFree(ring);
            buf->container.destroy();
            delete buf;
            return fail(DEEP_EP_ERR_CUDA,
                        "buffer_create: intranode combine trace ring memset failed: %s",
                        detail.c_str());
        }
        /* The zeroed memset also zeroed the slot budget the kernel bound-checks
         * against, so write the header explicitly: count = 0 (slot 0 is the first
         * combine of the process), capacity = the ring size, and the two round-6
         * guard words (`dropped` = records the device refused, `reject` = the last
         * refusal code). Without this every record would be dropped and the dump
         * would report calls=0; with a zeroed capacity the kernel would now refuse
         * the record instead of writing past the array. */
        const uint32_t ring_header[4] = {0u, buf->combine_trace_slots, 0u, 0u};
        if (cudaMemcpy(ring, ring_header, sizeof(ring_header), cudaMemcpyHostToDevice)
            != cudaSuccess) {
            const std::string detail = cudaGetErrorString(cudaGetLastError());
            cudaFree(ring);
            buf->container.destroy();
            delete buf;
            return fail(DEEP_EP_ERR_CUDA,
                        "buffer_create: intranode combine trace ring header write failed: %s",
                        detail.c_str());
        }
        buf->combine_trace_ring = static_cast<deep_ep_a1::IntranodeCombineTraceRing*>(ring);
#endif
    } else if (combine_trace_env != nullptr && combine_trace_env[0] != '\0') {
        /* The switch was set to 0 explicitly: say so, so a log can tell "the probe
         * was deliberately off" from "the probe was forgotten". The default (unset)
         * path prints nothing and keeps the historical stderr byte for byte. */
        char line[256];
        if (deep_ep_a1::intranode_combine_trace_format_off(
                line, sizeof(line), buf->args.rank, "IG_INTRANODE_COMBINE_TRACE=0") >= 0) {
            std::fprintf(stderr, "%s\n", line);
        }
    }
    *out = buf;
    return ok();
}

deep_ep_status deep_ep_buffer_sync(deep_ep_buffer* buf) {
    if (buf == nullptr) {
        return fail(DEEP_EP_ERR_INVALID_ARG, "buffer_sync: null buffer");
    }
    if (buf->synced) {
        return ok();
    }
    if (!buf->container.sync(buf->rendezvous_dir.c_str())) {
        return fail(DEEP_EP_ERR_NOT_READY, "buffer_sync: %s", buf->container.error());
    }
    buf->synced = true;
    /* IG_AGRS_WAIT_TRACE: cross-rank clock comparability probe (startup only,
     * never inside a capture region). Every rank launches the same 1-thread
     * kernel on its own stream immediately after the same device-wide intranode
     * barrier, so one barrier+probe pair is one "simultaneous launch" round; the
     * 1-thread kernel reads %globaltimer and clock64() a few instructions after
     * the barrier released all ranks. The samples land in host-mapped memory;
     * they are copied to the host after one stream synchronisation and written
     * to a per-rank file so every rank's dump can state the cross-rank spread.
     * This needs the switch on every rank (the barrier is collective), which is
     * how the lease exports it. */
    if (buf->agrs_wait_trace && buf->agrs_clock_probe_dev != nullptr) {
        for (uint32_t seq = 1; seq <= deep_ep_a1::kAgrsClockProbeRounds; ++seq) {
            if (!buf->container.barrier(buf->container.stream())) {
                return fail(DEEP_EP_ERR_CUDA, "buffer_sync: clock probe barrier failed: %s",
                            buf->container.error());
            }
            if (!deep_ep_agrs_launch_clock_probe(buf->agrs_clock_probe_dev, seq,
                                                 buf->container.stream())) {
                return fail(DEEP_EP_ERR_CUDA, "buffer_sync: clock probe launch failed");
            }
        }
        if (cudaStreamSynchronize(buf->container.stream()) != cudaSuccess) {
            return fail(DEEP_EP_ERR_CUDA, "buffer_sync: clock probe sync failed: %s",
                        cudaGetErrorString(cudaGetLastError()));
        }
        buf->agrs_clock_probe = *buf->agrs_clock_probe_host;
        buf->agrs_clock_probe_ready = true;
        agrs_clock_probe_write(buf->rendezvous_dir, buf->args.rank, buf->agrs_clock_probe);
    }
#if defined(DEEP_EP_NCCL_AG_RS)
    /* Attach the adoption lane only after the buffer is synced (the rendezvous
     * directory is final). Unset IG_EP_NCCL_AG_RS leaves buf->nccl_lane null and
     * the default path byte-for-byte identical. */
    {
        const deep_ep_status lane_st = nccl_agrs_lane_attach(buf);
        if (lane_st != DEEP_EP_OK) return lane_st;
    }
#endif
    return ok();
}

deep_ep_status deep_ep_buffer_barrier(deep_ep_buffer* buf, cudaStream_t stream) {
    if (buf == nullptr) {
        return fail(DEEP_EP_ERR_INVALID_ARG, "buffer_barrier: null buffer");
    }
    if (!buf->synced) {
        return fail(DEEP_EP_ERR_NOT_READY, "buffer_barrier: sync() not completed");
    }
    if (!buf->container.barrier(stream)) {
        return fail(DEEP_EP_ERR_CUDA, "buffer_barrier: %s", buf->container.error());
    }
    return ok();
}

deep_ep_status deep_ep_buffer_destroy(deep_ep_buffer* buf) {
    if (buf == nullptr) {
        return fail(DEEP_EP_ERR_INVALID_ARG, "buffer_destroy: null buffer");
    }
    if (buf->combine_weights_scratch != nullptr) {
        cudaFree(buf->combine_weights_scratch);
        buf->combine_weights_scratch = nullptr;
    }
    if (buf->agrs_trace_ring != nullptr) {
        cudaFree(buf->agrs_trace_ring);
        buf->agrs_trace_ring = nullptr;
    }
    if (buf->agrs_clock_probe_host != nullptr) {
        cudaFreeHost(buf->agrs_clock_probe_host);
        buf->agrs_clock_probe_host = nullptr;
        buf->agrs_clock_probe_dev = nullptr;
    }
    if (buf->combine_trace_ring != nullptr) {
        cudaFree(buf->combine_trace_ring);
        buf->combine_trace_ring = nullptr;
    }
#if defined(DEEP_EP_NCCL_AG_RS)
    nccl_agrs_lane_detach(buf);
#endif
    buf->container.destroy();
    delete buf;
    return ok();
}

deep_ep_status deep_ep_get_dispatch_layout(deep_ep_buffer* buf, const int64_t* topk_idx,
                                           int32_t num_tokens, int32_t* num_tokens_per_rank,
                                           int32_t* num_tokens_per_expert,
                                           uint8_t* is_token_in_rank, cudaStream_t stream) {
    if (buf == nullptr) {
        return fail(DEEP_EP_ERR_INVALID_ARG, "layout: null buffer");
    }
    if (!buf->synced) {
        return fail(DEEP_EP_ERR_NOT_READY, "layout: sync() not completed");
    }
    if (topk_idx == nullptr || num_tokens_per_rank == nullptr || num_tokens_per_expert == nullptr
        || is_token_in_rank == nullptr) {
        return fail(DEEP_EP_ERR_INVALID_ARG, "layout: null argument");
    }
    if (num_tokens <= 0) {
        return fail(DEEP_EP_ERR_INVALID_ARG, "layout: num_tokens=%d", num_tokens);
    }
    deep_ep::layout::get_dispatch_layout(topk_idx, num_tokens_per_rank, nullptr, num_tokens_per_expert,
                                reinterpret_cast<bool*>(is_token_in_rank), num_tokens,
                                buf->args.num_topk, buf->args.num_ranks, buf->args.num_experts, stream);
    return ok();
}

/* A2.7 B2: split dispatch into an ISSUE half (everything up to and including the
 * dispatch kernel launch) and a WAIT half (host counter poll + combine-side
 * metadata). The engine can then run the layer shared expert between the two,
 * hiding the host poll (and the dispatch kernel, which is already queued).
 * deep_ep_dispatch() keeps the original monolithic behaviour by calling both. */
deep_ep_status deep_ep_dispatch_issue(deep_ep_buffer* buf, const void* x, const int64_t* topk_idx,
                                      const float* topk_weights, int32_t num_tokens,
                                      int32_t expert_alignment, int32_t num_worst_tokens,
                                      deep_ep_handle** handle, deep_ep_dispatch_out* out,
                                      cudaStream_t stream) {
    if (buf == nullptr) {
        return fail(DEEP_EP_ERR_INVALID_ARG, "dispatch: null buffer");
    }
    if (!buf->synced) {
        return fail(DEEP_EP_ERR_NOT_READY, "dispatch: sync() not completed");
    }
    if (x == nullptr || handle == nullptr || out == nullptr || out->recv_x == nullptr
        || out->recv_src_idx == nullptr || out->recv_channel_prefix_matrix == nullptr) {
        return fail(DEEP_EP_ERR_INVALID_ARG, "dispatch: null required buffer");
    }
    if (topk_idx == nullptr || topk_weights == nullptr) {
        return fail(DEEP_EP_ERR_INVALID_ARG, "dispatch: topk_idx and topk_weights are required");
    }
    if (out->recv_topk_idx == nullptr || out->recv_topk_weights == nullptr) {
        return fail(DEEP_EP_ERR_INVALID_ARG,
                    "dispatch: recv_topk_idx/recv_topk_weights are required");
    }
    if (num_tokens <= 0) {
        return fail(DEEP_EP_ERR_INVALID_ARG, "dispatch: num_tokens=%d", num_tokens);
    }
    if (expert_alignment < 1) {
        return fail(DEEP_EP_ERR_INVALID_ARG, "dispatch: expert_alignment=%d", expert_alignment);
    }
    if (num_worst_tokens < 0) {
        return fail(DEEP_EP_ERR_INVALID_ARG, "dispatch: num_worst_tokens=%d", num_worst_tokens);
    }
    if (num_worst_tokens > 0 && topk_idx == nullptr) {
        return fail(DEEP_EP_ERR_INVALID_ARG, "dispatch: num_worst_tokens requires topk");
    }
    /* Stage-1.4 S4-lite-EP3 W2b: the carrier is selected PER PHASE. IG_EP_AGRS=1
     * serves the R=1 decode call; a prefill chunk of any width keeps the
     * vendored DeepEP normal path below, explicitly (never a silent fallback,
     * and never a clamp). See deep_ep_agrs.h agrs_phase_is_decode(). */
    /* Q1 sub-item (iv) P-B, count first: when IG_EP_CFT_COUNTED is armed the
     * decode call MUST run on the counted carrier. An armed-but-unusable carrier
     * is refused here (never a silent fall back to AgRs or DeepEP). */
    if (deep_ep_a1::cft_counted_phase_is_decode(buf->cft_counted, num_tokens)) {
        if (!cft_carrier_ready(buf)) {
            return fail(DEEP_EP_ERR_LAYOUT,
                        "dispatch: IG_EP_CFT_COUNTED armed but the counted carrier is unusable "
                        "(empty layout or unmapped peer pointers); refusing to fall back");
        }
        return cft_dispatch_issue(buf, x, topk_idx, topk_weights, num_tokens, num_worst_tokens,
                                  handle, out, stream);
    }
#if defined(DEEP_EP_NCCL_AG_RS)
    /* C2.0 adoption lane: armed AND this call is decode-width (explicit phase,
     * never a silent fallback). Wider calls keep the DeepEP path below. */
    if (nccl_agrs_lane_phase(buf, num_tokens)) {
        return nccl_agrs_lane_dispatch(buf, x, topk_idx, topk_weights, num_tokens, num_worst_tokens,
                                       handle, out, stream);
    }
#endif
    if (deep_ep_a1::agrs_phase_is_decode(buf->agrs, num_tokens)) {
        return agrs_dispatch_issue(buf, x, topk_idx, topk_weights, num_tokens, num_worst_tokens,
                                   handle, out, stream);
    }

    const int32_t num_ranks = buf->args.num_ranks;
    const int32_t num_experts = buf->args.num_experts;
    const int32_t num_local_experts = buf->num_local_experts;
    const int32_t num_topk = buf->args.num_topk;
    const int32_t num_channels = buf->num_channels;
    const int32_t hidden = buf->args.hidden;

    if (*handle == nullptr) {
        *handle = new (std::nothrow) deep_ep_handle();
        if (*handle == nullptr) {
            return fail(DEEP_EP_ERR_INTERNAL, "dispatch: out of memory");
        }
    }
    deep_ep_handle* h = *handle;
    h->num_ranks = num_ranks;
    h->num_experts = num_experts;
    h->num_channels = num_channels;
    h->hidden = hidden;
    h->num_topk = num_topk;
    h->num_tokens = num_tokens;
    /* N4-b: a new dispatch starts unsorted; dispatch_wait flips this to 1 when
     * the deterministic carrier canonical-sorts the receive buffers. */
    h->det_sorted = 0;

    /* When the caller pins the worst case we use it directly; otherwise the
     * safe upper bound over all ranks is num_ranks * num_tokens, and the
     * caller must size the recv_* outputs the same way. */
    const int64_t recv_capacity = num_worst_tokens > 0
                                      ? static_cast<int64_t>(num_worst_tokens)
                                      : static_cast<int64_t>(num_ranks) * num_tokens;
    deep_ep_status st = handle_alloc_shapes(h, buf, num_tokens, recv_capacity);
    if (st != DEEP_EP_OK) return st;

    /* Layout on the same stream; dispatch consumes its outputs immediately. */
    deep_ep::layout::get_dispatch_layout(topk_idx, h->num_tokens_per_rank, nullptr, h->num_tokens_per_expert,
                                reinterpret_cast<bool*>(h->is_token_in_rank), num_tokens, num_topk,
                                num_ranks, num_experts, stream);

    /* Reset the host-mapped counters before notify_dispatch publishes sizes. */
    *buf->container.moe_recv_counter_host() = -1;
    for (int32_t i = 0; i < num_local_experts; ++i) {
        buf->container.moe_recv_expert_counter_host()[i] = -1;
    }

    h->num_worst_tokens = num_worst_tokens;
    const int num_memset_int = num_channels * num_ranks * 4;
    deep_ep::intranode::notify_dispatch(h->num_tokens_per_rank, buf->container.moe_recv_counter_mapped(),
                               num_ranks, h->num_tokens_per_expert,
                               buf->container.moe_recv_expert_counter_mapped(), num_experts,
                               num_tokens, reinterpret_cast<const bool*>(h->is_token_in_rank),
                               h->channel_prefix_matrix, h->rank_prefix_matrix, num_memset_int,
                               expert_alignment, buf->container.buffer_ptrs_gpu(),
                               buf->container.barrier_signal_ptrs_gpu(), buf->args.rank, stream,
                               num_channels);

    const int32_t hidden_int4 = hidden * static_cast<int32_t>(sizeof(nv_bfloat16))
                              / static_cast<int32_t>(sizeof(int4));
    buf->launch_census[deep_ep_a1::CFT_LAUNCH_UPSTREAM_DISPATCH]++;
    deep_ep::intranode::dispatch(out->recv_x, nullptr, out->recv_src_idx, out->recv_topk_idx,
                        out->recv_topk_weights, out->recv_channel_prefix_matrix, h->send_head, x,
                        nullptr, topk_idx, topk_weights,
                        reinterpret_cast<const bool*>(h->is_token_in_rank), h->channel_prefix_matrix,
                        num_tokens, num_worst_tokens, hidden_int4, num_topk, num_experts, 0, 0, 0,
                        buf->container.buffer_ptrs_gpu(), buf->args.rank, num_ranks, stream,
                        buf->args.num_sms, buf->args.num_max_nvl_chunked_send_tokens,
                        buf->args.num_max_nvl_chunked_recv_tokens);

    out->rank_prefix_matrix = h->rank_prefix_matrix;
    out->channel_prefix_matrix = h->channel_prefix_matrix;
    out->send_head = h->send_head;
    out->num_local_experts = num_local_experts;
    out->num_channels = num_channels;
    return ok();
}

deep_ep_status deep_ep_handle_prewarm(deep_ep_buffer* buf, deep_ep_handle** handle,
                                      int32_t num_tokens, int64_t recv_capacity) {
    if (buf == nullptr || handle == nullptr) {
        return fail(DEEP_EP_ERR_INVALID_ARG, "prewarm: null buffer/handle");
    }
    if (*handle == nullptr) {
        *handle = new (std::nothrow) deep_ep_handle();
        if (*handle == nullptr) {
            return fail(DEEP_EP_ERR_INTERNAL, "prewarm: out of memory");
        }
    }
    deep_ep_handle* h = *handle;
    h->num_ranks = buf->args.num_ranks;
    h->num_experts = buf->args.num_experts;
    h->num_channels = buf->num_channels;
    h->hidden = buf->args.hidden;
    h->num_topk = buf->args.num_topk;
    h->num_tokens = num_tokens;
    return handle_alloc_shapes(h, buf, num_tokens, recv_capacity);
}

deep_ep_status deep_ep_dispatch_wait(deep_ep_buffer* buf, deep_ep_handle* h,
                                     deep_ep_dispatch_out* out, cudaStream_t stream) {
    if (buf == nullptr) {
        return fail(DEEP_EP_ERR_INVALID_ARG, "dispatch_wait: null buffer");
    }
    if (!buf->synced) {
        return fail(DEEP_EP_ERR_NOT_READY, "dispatch_wait: sync() not completed");
    }
    if (h == nullptr || out == nullptr) {
        return fail(DEEP_EP_ERR_INVALID_ARG, "dispatch_wait: null handle/out");
    }
    if (deep_ep_a1::cft_counted_phase_is_decode(buf->cft_counted, h->num_tokens)) {
        if (!cft_carrier_ready(buf)) {
            return fail(DEEP_EP_ERR_LAYOUT,
                        "dispatch_wait: IG_EP_CFT_COUNTED armed but the counted carrier is "
                        "unusable; refusing to fall back");
        }
        return cft_dispatch_wait(buf, h, out, stream);
    }
#if defined(DEEP_EP_NCCL_AG_RS)
    if (nccl_agrs_lane_phase(buf, h->num_tokens)) {
        /* The lane's issue half already wrote every recv buffer on the stream;
         * the wait half has nothing left to rendezvous. */
        return ok();
    }
#endif
    if (deep_ep_a1::agrs_phase_is_decode(buf->agrs, h->num_tokens)) {
        return agrs_dispatch_wait(buf, h, out, stream);
    }
    const int32_t num_local_experts = buf->num_local_experts;
    const int32_t num_topk = h->num_topk;
    const int32_t num_ranks = h->num_ranks;
    const int32_t num_channels = h->num_channels;
    int num_recv_tokens = h->num_worst_tokens;
    if (h->num_worst_tokens == 0) {
        deep_ep_status st = poll_recv_counters(buf, h, &num_recv_tokens);
        if (st != DEEP_EP_OK) return st;
        if (out->num_recv_tokens_per_expert != nullptr) {
            const size_t bytes = sizeof(int32_t) * static_cast<size_t>(num_local_experts);
            cudaMemcpyAsync(out->num_recv_tokens_per_expert,
                            buf->container.moe_recv_expert_counter_host(), bytes,
                            cudaMemcpyHostToDevice, stream);
        }
    }
    h->num_recv_tokens = num_recv_tokens;
    /* Keep the combine-side inputs alive for deep_ep_combine(); ordered on the
     * same stream so an async dispatch is fully visible to the copy. */
    cudaMemcpyAsync(h->recv_src_idx, out->recv_src_idx,
                    sizeof(int32_t) * static_cast<size_t>(num_recv_tokens),
                    cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(h->recv_topk_weights, out->recv_topk_weights,
                    sizeof(float) * static_cast<size_t>(num_recv_tokens) * num_topk,
                    cudaMemcpyDeviceToDevice, stream);
    /* The combine senders index x (the dispatch recv rows) with the receive
     * channel prefix, so persist that matrix, not the send one. */
    cudaMemcpyAsync(h->recv_channel_prefix_matrix, out->recv_channel_prefix_matrix,
                    sizeof(int32_t) * static_cast<size_t>(num_ranks) * num_channels,
                    cudaMemcpyDeviceToDevice, stream);
    /* N4-b: canonical sort of the receive rows AFTER the copies above, so the
     * handle keeps the original order for deep_ep_combine() while the caller's
     * buffers become canonical (upstream deterministic_sort semantics). The
     * decode carriers (AgRs / counted) are canonical by construction and never
     * enter this branch. */
    if (buf->deterministic && num_recv_tokens > 0) {
        deep_ep_status st = det_sort_recv(h, out, num_recv_tokens, stream);
        if (st != DEEP_EP_OK) return st;
    }
    out->num_recv_tokens = num_recv_tokens;
    return ok();
}

deep_ep_status deep_ep_dispatch(deep_ep_buffer* buf, const void* x, const int64_t* topk_idx,
                                const float* topk_weights, int32_t num_tokens,
                                int32_t expert_alignment, int32_t num_worst_tokens,
                                deep_ep_handle** handle, deep_ep_dispatch_out* out,
                                cudaStream_t stream) {
    deep_ep_status st = deep_ep_dispatch_issue(buf, x, topk_idx, topk_weights, num_tokens,
                                               expert_alignment, num_worst_tokens, handle, out,
                                               stream);
    if (st != DEEP_EP_OK) return st;
    return deep_ep_dispatch_wait(buf, *handle, out, stream);
}

/* Stage-1.4 T1 desync: one implementation body for the monolithic entry point
 * and for the prepare/go split. do_notify=1 keeps deep_ep_combine() bit for bit. */
static deep_ep_status combine_impl(deep_ep_buffer* buf, const void* x,
                                   const deep_ep_handle* handle, const void* bias_0,
                                   const void* bias_1, deep_ep_combine_out* out, int do_notify,
                                   cudaStream_t stream) {
    if (buf == nullptr) {
        return fail(DEEP_EP_ERR_INVALID_ARG, "combine: null buffer");
    }
    if (!buf->synced) {
        return fail(DEEP_EP_ERR_NOT_READY, "combine: sync() not completed");
    }
    if (handle == nullptr) {
        return fail(DEEP_EP_ERR_INVALID_ARG, "combine: null handle");
    }
    if (x == nullptr || out == nullptr || out->combined_x == nullptr) {
        return fail(DEEP_EP_ERR_INVALID_ARG, "combine: null required buffer");
    }
    /* A rank that received no rows must still call combine: cached_notify_combine
     * is collective and the rank can still be a destination. num_recv_tokens == 0
     * is valid (e.g. one token whose experts all live on another rank). */
    if (deep_ep_a1::cft_counted_phase_is_decode(buf->cft_counted, handle->num_tokens)) {
        if (!cft_carrier_ready(buf)) {
            return fail(DEEP_EP_ERR_LAYOUT,
                        "combine_go: IG_EP_CFT_COUNTED armed but the counted carrier is "
                        "unusable; refusing to fall back");
        }
        if (do_notify == 0) {
            return fail(DEEP_EP_ERR_INVALID_ARG,
                        "combine_go: skip_notify is not supported on the decode carrier");
        }
        return cft_combine(buf, x, handle, out, stream);
    }
#if defined(DEEP_EP_NCCL_AG_RS)
    if (nccl_agrs_lane_phase(buf, handle->num_tokens)) {
        if (do_notify == 0) {
            return fail(DEEP_EP_ERR_INVALID_ARG,
                        "combine_go: skip_notify is not supported on the adoption lane");
        }
        return nccl_agrs_lane_combine(buf, x, handle, out, stream);
    }
#endif
    if (deep_ep_a1::agrs_phase_is_decode(buf->agrs, handle->num_tokens)) {
        /* The decode carrier has no cached_notify_combine to split out; a
         * caller that asked to skip it would silently lose the rendezvous. */
        if (do_notify == 0) {
            return fail(DEEP_EP_ERR_INVALID_ARG,
                        "combine_go: skip_notify is not supported on the decode carrier");
        }
        return agrs_combine(buf, x, handle, out, stream);
    }

    const int32_t num_ranks = handle->num_ranks;
    const int32_t num_channels = handle->num_channels;
    const int32_t hidden = handle->hidden;
    const int32_t num_topk = handle->num_topk;
    const int32_t num_slots = handle->num_recv_tokens; /* rows of x */
    const int32_t num_original = handle->num_tokens;   /* rows of combined_x */
    const float* weights = num_topk > 0 ? handle->recv_topk_weights : nullptr;

    /* intranode::combine unconditionally writes recv_topk_weights[token, k];
     * a null destination is a wild write near address 0 (compute-sanitizer
     * 2026-10-01). Fall back to an owned scratch so null stays safe. */
    float* weights_out = out->combined_topk_weights;
    if (weights_out == nullptr && num_topk > 0 && num_original > 0) {
        const size_t bytes = sizeof(float) * static_cast<size_t>(num_original)
                             * static_cast<size_t>(num_topk);
        if (!ensure_device(reinterpret_cast<void**>(&buf->combine_weights_scratch),
                           &buf->combine_weights_scratch_capacity, bytes)) {
            return fail(DEEP_EP_ERR_CUDA, "combine: alloc topk-weight scratch failed");
        }
        weights_out = buf->combine_weights_scratch;
    }

    if (do_notify != 0) {
        deep_ep::intranode::cached_notify_combine(buf->container.buffer_ptrs_gpu(), handle->send_head,
                                     num_channels, num_original, num_channels * num_ranks * 2,
                                     buf->container.barrier_signal_ptrs_gpu(), buf->args.rank,
                                     num_ranks, stream);
    }

    /* N4-b: the matching dispatch left the caller's receive buffers (and
     * therefore x, the expert outputs in dispatch slot order) in canonical
     * order; restore the original positional order into the handle scratch so
     * the untouched upstream combine kernel reads exactly what the default
     * path feeds it (see deep_ep_deterministic.h, deviation 2). */
    const void* combine_x = x;
    if (buf->deterministic && handle->det_sorted && num_slots > 0) {
        if (!deep_ep_a1::det::unsort_launch(static_cast<const uint16_t*>(x), num_slots, hidden,
                                            handle->det_perm, handle->det_x_rows, stream)) {
            return fail(DEEP_EP_ERR_CUDA, "combine: deterministic un-permute launch failed");
        }
        combine_x = handle->det_x_rows;
    }

    buf->launch_census[deep_ep_a1::CFT_LAUNCH_UPSTREAM_COMBINE]++;
    /* Stage-2 round-6: the SHORT lane's combine is this vendored kernel
     * (deep_ep_combine -> intranode::combine). With IG_INTRANODE_COMBINE_TRACE=1
     * the buffer carries a ring and the traced twin is launched; with the switch
     * off (or the support not compiled in) this is the pre-change launch, byte for
     * byte. The choice is a host-side test on a per-buffer constant, so a captured
     * graph records the same kernel its eager launch used, and the ring pointer is
     * the only difference in the argument list. */
#if defined(DEEP_EP_INTRANODE_COMBINE_TRACE)
    /* Round-6 fix (a measured run): the traced launch reports its own
     * cudaError_t. Without that, a fault inside combine_traced surfaced only at a
     * downstream cudaDeviceSynchronize / stream sync (719 / 715), which is exactly
     * how that lease lost the attribution. A non-zero status here is returned as a
     * NAMED C ABI failure, so the engine's error line carries the token. */
    int trace_launch_status = 0;
    deep_ep::intranode::combine_traced(CUDA_R_16BF, out->combined_x, weights_out, combine_x,
                       weights, bias_0, bias_1, handle->recv_src_idx, handle->rank_prefix_matrix,
                       handle->recv_channel_prefix_matrix, handle->send_head, num_slots,
                       num_original, hidden, num_topk, buf->container.buffer_ptrs_gpu(),
                       buf->args.rank, num_ranks, stream, buf->args.num_sms,
                       buf->args.num_max_nvl_chunked_send_tokens,
                       buf->args.num_max_nvl_chunked_recv_tokens,
                       buf->combine_trace_ring, &trace_launch_status);
    if (trace_launch_status != 0) {
        return fail(DEEP_EP_ERR_CUDA,
                    "combine: INTRANODE_COMBINE_TRACE_LAUNCH_FAILED intranode_trace.cu "
                    "cudaError %d: %s",
                    trace_launch_status,
                    cudaGetErrorString(static_cast<cudaError_t>(trace_launch_status)));
    }
#else
    deep_ep::intranode::combine(CUDA_R_16BF, out->combined_x, weights_out, combine_x, weights,
                       bias_0, bias_1, handle->recv_src_idx, handle->rank_prefix_matrix,
                       handle->recv_channel_prefix_matrix, handle->send_head, num_slots, num_original,
                       hidden, num_topk, buf->container.buffer_ptrs_gpu(), buf->args.rank,
                       num_ranks, stream, buf->args.num_sms,
                       buf->args.num_max_nvl_chunked_send_tokens,
                       buf->args.num_max_nvl_chunked_recv_tokens);
#endif
    return ok();
}

deep_ep_status deep_ep_combine(deep_ep_buffer* buf, const void* x, const deep_ep_handle* handle,
                               const void* bias_0, const void* bias_1, deep_ep_combine_out* out,
                               cudaStream_t stream) {
    return combine_impl(buf, x, handle, bias_0, bias_1, out, /*do_notify=*/1, stream);
}

/* Stage-1.4 T1: the collective combine-side notify alone. Safe to call as soon
 * as this rank's dispatch kernel has completed on the same stream: the barrier
 * inside makes every peer's dispatch senders quiescent before the clean, and
 * the fenced barrier after it publishes the clean before any peer's combine
 * senders write the same metadata. The decode carrier has nothing to split. */
deep_ep_status deep_ep_combine_prepare(deep_ep_buffer* buf, const deep_ep_handle* handle,
                                       cudaStream_t stream) {
    if (buf == nullptr) {
        return fail(DEEP_EP_ERR_INVALID_ARG, "combine_prepare: null buffer");
    }
    if (!buf->synced) {
        return fail(DEEP_EP_ERR_NOT_READY, "combine_prepare: sync() not completed");
    }
    if (handle == nullptr) {
        return fail(DEEP_EP_ERR_INVALID_ARG, "combine_prepare: null handle");
    }
#if defined(DEEP_EP_NCCL_AG_RS)
    if (nccl_agrs_lane_phase(buf, handle->num_tokens)) {
        /* The adoption lane has no split notify; combine_go refuses the
         * matching skip_notify, so this cannot become a silent downgrade. */
        return ok();
    }
#endif
    if (deep_ep_a1::cft_counted_phase_is_decode(buf->cft_counted, handle->num_tokens)
        || deep_ep_a1::agrs_phase_is_decode(buf->agrs, handle->num_tokens)) {
        /* Nothing to pre-issue on the decode carrier; combine_go() refuses the
         * matching skip_notify, so this cannot become a silent downgrade. */
        return ok();
    }
    deep_ep::intranode::cached_notify_combine(buf->container.buffer_ptrs_gpu(), handle->send_head,
                                     handle->num_channels, handle->num_tokens,
                                     handle->num_channels * handle->num_ranks * 2,
                                     buf->container.barrier_signal_ptrs_gpu(), buf->args.rank,
                                     handle->num_ranks, stream);
    return ok();
}

deep_ep_status deep_ep_combine_go(deep_ep_buffer* buf, const void* x,
                                  const deep_ep_handle* handle, const void* bias_0,
                                  const void* bias_1, deep_ep_combine_out* out, int skip_notify,
                                  cudaStream_t stream) {
    return combine_impl(buf, x, handle, bias_0, bias_1, out, skip_notify ? 0 : 1, stream);
}

deep_ep_status deep_ep_handle_get_shapes(const deep_ep_handle* handle, int32_t* num_tokens,
                                         int32_t* num_recv_tokens, int32_t* hidden,
                                         int32_t* num_topk, int32_t* num_channels) {
    if (handle == nullptr) {
        return fail(DEEP_EP_ERR_INVALID_ARG, "handle_get_shapes: null handle");
    }
    if (num_tokens != nullptr) *num_tokens = handle->num_tokens;
    if (num_recv_tokens != nullptr) *num_recv_tokens = handle->num_recv_tokens;
    if (hidden != nullptr) *hidden = handle->hidden;
    if (num_topk != nullptr) *num_topk = handle->num_topk;
    if (num_channels != nullptr) *num_channels = handle->num_channels;
    return ok();
}

void deep_ep_handle_destroy(deep_ep_handle* handle) {
    handle_free(handle);
}

const char* deep_ep_last_error(void) {
    return g_last_error.c_str();
}

int deep_ep_buffer_agrs_active(const deep_ep_buffer* buf) {
    return buf != nullptr && buf->agrs ? 1 : 0;
}

/* Stage-2 round-6 transport split (engine side, same switch): the engine
 * measures the launch gap between the local expert chain's last op and the RS
 * kernel launch with one CUDA event pair per layer, reads the pair once per
 * decode step, and hands the run-wide median + sample count here before the
 * dump. Host-only bookkeeping: no CUDA call, no allocation, no device access.
 * samples == 0 is legal (nothing measured) and leaves the field unset so the
 * dump prints `na` instead of a misleading 0.00. A buffer whose trace was not
 * armed refuses the call by name, exactly like the dump. */
deep_ep_status deep_ep_agrs_trace_note_launch_gap(deep_ep_buffer* buf, double median_us,
                                                  uint32_t samples) {
    if (buf == nullptr) {
        return fail(DEEP_EP_ERR_INVALID_ARG, "trace_note_launch_gap: null buffer");
    }
    if (!buf->agrs_wait_trace || buf->agrs_trace_ring == nullptr) {
        return fail(DEEP_EP_ERR_INVALID_ARG,
                    "trace_note_launch_gap: IG_AGRS_WAIT_TRACE is not armed for this buffer");
    }
    if (samples == 0) return ok();
    /* A negative or NaN median can only come from a broken caller; refuse it
     * instead of printing a negative duration. */
    if (!(median_us >= 0.0)) {
        return fail(DEEP_EP_ERR_INVALID_ARG,
                    "trace_note_launch_gap: median_us=%f is not a finite non-negative duration",
                    median_us);
    }
    buf->agrs_launch_gap_us_median = median_us;
    buf->agrs_launch_gap_samples = samples;
    buf->agrs_launch_gap_noted = true;
    return ok();
}

/* Stage-2 round-6 V6b: print the IG_AGRS_WAIT_TRACE ring and the cross-rank
 * clock comparability result. Host-side, called once at process exit (outside
 * every graph): one cudaMemcpyDeviceToHost of the whole ring after a single
 * device drain. The per-invocation lines are capped by IG_AGRS_WAIT_TRACE_LINES
 * (validated at create); the summary, the arrival aggregates and the clock
 * verdict are always printed. Returns an error when the switch was not armed or
 * a CUDA call fails, so an armed run can never silently report nothing. */
deep_ep_status deep_ep_agrs_trace_dump(deep_ep_buffer* buf) {
    if (buf == nullptr) {
        return fail(DEEP_EP_ERR_INVALID_ARG, "trace_dump: null buffer");
    }
    if (buf->agrs_trace_ring == nullptr) {
        return fail(DEEP_EP_ERR_INVALID_ARG,
                    "trace_dump: IG_AGRS_WAIT_TRACE is not armed for this buffer");
    }
    if (buf->agrs_trace_dumped) return ok(); /* one report per buffer */
    if (cudaSetDevice(buf->args.device_id) != cudaSuccess) {
        return fail(DEEP_EP_ERR_CUDA, "trace_dump: cudaSetDevice(%d): %s", buf->args.device_id,
                    cudaGetErrorString(cudaGetLastError()));
    }
    /* The ring is device memory written by the traced combine kernels; drain
     * the device once before the single D2H copy so a still-queued graph replay
     * cannot race the read. This is the only synchronisation the trace adds and
     * it is at process exit, not in the data path. The host-mapped clock probe
     * needs the same drain (its samples are zero-copy device writes). */
    if (cudaDeviceSynchronize() != cudaSuccess) {
        return fail(DEEP_EP_ERR_CUDA, "trace_dump: cudaDeviceSynchronize: %s",
                    cudaGetErrorString(cudaGetLastError()));
    }
    std::vector<deep_ep_a1::AgrsTraceRing> ring(1);
    if (cudaMemcpy(&ring[0], buf->agrs_trace_ring, sizeof(deep_ep_a1::AgrsTraceRing),
                   cudaMemcpyDeviceToHost) != cudaSuccess) {
        return fail(DEEP_EP_ERR_CUDA, "trace_dump: ring cudaMemcpy: %s",
                    cudaGetErrorString(cudaGetLastError()));
    }
    const uint32_t calls = ring[0].count;
    const uint32_t recorded =
        calls < deep_ep_a1::kAgrsTraceRingSlots ? calls : deep_ep_a1::kAgrsTraceRingSlots;
    const uint32_t world = static_cast<uint32_t>(buf->args.num_ranks);
    const uint32_t traced_peers = world < deep_ep_a1::kAgrsTraceMaxPeers
                                      ? world
                                      : deep_ep_a1::kAgrsTraceMaxPeers;
    std::vector<double> wait_us(recorded);
    std::vector<double> work_us(recorded);
    std::vector<double> publish_us(recorded);
    std::vector<double> already(recorded);
    /* Round-6 transport split: our own publish path (prep + flag) and the whole
     * traced kernel, all on this rank's %globaltimer, so no cross-rank clock is
     * needed for any of them. */
    std::vector<double> prep_us(recorded);
    std::vector<double> flag_us(recorded);
    std::vector<double> kernel_total_us(recorded);
    std::vector<double> peer_lag[deep_ep_a1::kAgrsTraceMaxPeers];
    for (uint32_t i = 0; i < recorded; ++i) {
        const deep_ep_a1::AgrsTraceRecord& rec = ring[0].slots[i];
        /* The device recorded %globaltimer nanoseconds, so the whole
         * conversion is /1000: no device clock rate is consulted. */
        wait_us[i] = deep_ep_a1::agrs_trace_ns_to_us(rec.wait_ns);
        work_us[i] = deep_ep_a1::agrs_trace_ns_to_us(rec.work_ns);
        /* The wait measured from the moment our own partial became visible; it
         * differs from wait_us by the store + fence + block barrier between
         * t_publish_ns and t_enter_ns. */
        publish_us[i] = rec.t_ready_ns >= rec.t_publish_ns
                            ? deep_ep_a1::agrs_trace_ns_to_us(rec.t_ready_ns - rec.t_publish_ns)
                            : 0.0;
        prep_us[i] = deep_ep_a1::agrs_trace_us_between(rec.t_copy_done_ns, rec.t_kernel_start_ns);
        flag_us[i] = deep_ep_a1::agrs_trace_us_between(rec.t_publish_ns, rec.t_copy_done_ns);
        kernel_total_us[i] =
            deep_ep_a1::agrs_trace_us_between(rec.t_ready_ns, rec.t_kernel_start_ns);
        uint32_t already_count = 0;
        for (uint32_t p = 0; p < traced_peers; ++p) {
            const bool was_already = ((rec.already_ready_mask >> p) & 1ull) != 0ull;
            if (was_already) {
                ++already_count;
            } else if (rec.peer_first_ns[p] > rec.t_publish_ns) {
                peer_lag[p].push_back(
                    deep_ep_a1::agrs_trace_ns_to_us(rec.peer_first_ns[p] - rec.t_publish_ns));
            }
        }
        already[i] = static_cast<double>(already_count);
    }
    std::sort(wait_us.begin(), wait_us.end());
    std::sort(work_us.begin(), work_us.end());
    std::sort(publish_us.begin(), publish_us.end());
    std::sort(already.begin(), already.end());
    std::sort(prep_us.begin(), prep_us.end());
    std::sort(flag_us.begin(), flag_us.end());
    std::sort(kernel_total_us.begin(), kernel_total_us.end());
    deep_ep_a1::AgrsTraceStats stats = {};
    stats.calls = calls;
    stats.recorded = recorded;
    stats.wait_us_median = deep_ep_a1::agrs_trace_median_sorted(wait_us.data(), recorded);
    stats.wait_us_p90 = deep_ep_a1::agrs_trace_p90_sorted(wait_us.data(), recorded);
    stats.wait_us_min = recorded == 0 ? 0.0 : wait_us.front();
    stats.wait_us_max = recorded == 0 ? 0.0 : wait_us.back();
    stats.work_us_median = deep_ep_a1::agrs_trace_median_sorted(work_us.data(), recorded);
    stats.publish_to_ready_us_median =
        deep_ep_a1::agrs_trace_median_sorted(publish_us.data(), recorded);
    stats.publish_to_ready_us_p90 =
        deep_ep_a1::agrs_trace_p90_sorted(publish_us.data(), recorded);
    stats.publish_to_ready_us_min = recorded == 0 ? 0.0 : publish_us.front();
    stats.publish_to_ready_us_max = recorded == 0 ? 0.0 : publish_us.back();
    stats.peers_already_median = deep_ep_a1::agrs_trace_median_sorted(already.data(), recorded);
    stats.prep_us_median = deep_ep_a1::agrs_trace_median_sorted(prep_us.data(), recorded);
    stats.flag_us_median = deep_ep_a1::agrs_trace_median_sorted(flag_us.data(), recorded);
    stats.kernel_total_us_median =
        deep_ep_a1::agrs_trace_median_sorted(kernel_total_us.data(), recorded);
    /* Engine-side launch gap: host-only, handed over before this dump. 0 samples
     * means no engine measurement (a pure C-ABI driver, or no decode step) and
     * the formatter prints `na` instead of a misleading 0.00. */
    stats.launch_gap_us_median = buf->agrs_launch_gap_us_median;
    stats.launch_gap_samples = buf->agrs_launch_gap_samples;

    char line[512];
    const uint32_t printed = recorded < buf->agrs_trace_lines ? recorded : buf->agrs_trace_lines;
    for (uint32_t i = 0; i < printed; ++i) {
        if (deep_ep_a1::agrs_trace_format_record(line, sizeof(line), buf->args.rank, i,
                                                 ring[0].slots[i]) >= 0) {
            std::fprintf(stderr, "%s\n", line);
        }
    }
    if (printed < recorded
        && deep_ep_a1::agrs_trace_format_elided(line, sizeof(line), buf->args.rank, printed,
                                                recorded) >= 0) {
        std::fprintf(stderr, "%s\n", line);
    }
    if (calls > deep_ep_a1::kAgrsTraceRingSlots
        && deep_ep_a1::agrs_trace_format_overflow(line, sizeof(line), buf->args.rank, calls) >= 0) {
        std::fprintf(stderr, "%s\n", line);
    }
    if (deep_ep_a1::agrs_trace_format_summary(line, sizeof(line), buf->args.rank, stats) >= 0) {
        std::fprintf(stderr, "%s\n", line);
    }
    if (deep_ep_a1::agrs_trace_format_arrival(line, sizeof(line), buf->args.rank, stats) >= 0) {
        std::fprintf(stderr, "%s\n", line);
    }
    double lag_us[deep_ep_a1::kAgrsTraceMaxPeers];
    for (uint32_t p = 0; p < deep_ep_a1::kAgrsTraceMaxPeers; ++p) {
        /* -1 marks "no observable lag" (the peer was always already ready); the
         * formatter prints `na` instead of a misleading 0.00. */
        lag_us[p] = -1.0;
        if (p < traced_peers && !peer_lag[p].empty()) {
            std::sort(peer_lag[p].begin(), peer_lag[p].end());
            lag_us[p] = deep_ep_a1::agrs_trace_median_sorted(
                peer_lag[p].data(), static_cast<uint32_t>(peer_lag[p].size()));
        }
    }
    if (deep_ep_a1::agrs_trace_format_peerlag(line, sizeof(line), buf->args.rank, lag_us,
                                              traced_peers) >= 0) {
        std::fprintf(stderr, "%s\n", line);
    }
    /* State the timebase in the log: the device records %globaltimer
     * nanoseconds directly (per-GPU), and CUDA 13 removed the
     * cudaDeviceProp clock-rate field, so no device clock rate is read or
     * needed. Whether the absolute values are comparable ACROSS ranks is what
     * the AGRS_TRACE_XRANK_CLOCK/..._VERDICT lines below measure. */
    std::fprintf(stderr, "AGRS_TRACE_CLOCK rank=%d source=globaltimer ns=1\n", buf->args.rank);
    /* Cross-rank clock comparability: this rank's samples come from the
     * host-mapped probe (visible after the device drain above); every peer's
     * samples are the identically formatted lines it wrote at buffer_sync. The
     * verdict is what makes (or forbids) reading absolute t_publish_ns values
     * from different rank logs as arrival skew. */
    if (buf->agrs_wait_trace) {
        if (!buf->agrs_clock_probe_ready) {
            const int32_t cls = deep_ep_a1::agrs_clock_classify(0, 0);
            if (deep_ep_a1::agrs_trace_format_xrank_verdict(
                    line, sizeof(line), buf->args.rank, 0, 0, world, 0, 0, cls) >= 0) {
                std::fprintf(stderr, "%s\n", line);
            }
        } else {
            for (uint32_t s = 0; s < deep_ep_a1::kAgrsClockProbeRounds; ++s) {
                const deep_ep_a1::AgrsClockProbeSample& sample = buf->agrs_clock_probe.samples[s];
                if (sample.seq == 0) continue;
                if (deep_ep_a1::agrs_trace_format_xrank_clock(line, sizeof(line), buf->args.rank,
                                                              sample) >= 0) {
                    std::fprintf(stderr, "%s\n", line);
                }
            }
            for (uint32_t seq = 1; seq <= deep_ep_a1::kAgrsClockProbeRounds; ++seq) {
                uint32_t ranks_seen = 0;
                uint64_t min_gt = 0;
                uint64_t max_gt = 0;
                uint64_t min_clk = 0;
                uint64_t max_clk = 0;
                for (uint32_t p = 0; p < traced_peers; ++p) {
                    deep_ep_a1::AgrsClockProbeSample sample = {};
                    bool have = false;
                    if (static_cast<int32_t>(p) == buf->args.rank) {
                        const deep_ep_a1::AgrsClockProbeSample& own =
                            buf->agrs_clock_probe.samples[seq - 1];
                        if (own.seq == seq) {
                            sample = own;
                            have = true;
                        }
                    } else {
                        have = agrs_clock_probe_read_peer(buf->rendezvous_dir, p, seq, &sample);
                    }
                    if (!have) continue;
                    if (ranks_seen == 0) {
                        min_gt = max_gt = sample.globaltimer_ns;
                        min_clk = max_clk = sample.clock64_value;
                    } else {
                        if (sample.globaltimer_ns < min_gt) min_gt = sample.globaltimer_ns;
                        if (sample.globaltimer_ns > max_gt) max_gt = sample.globaltimer_ns;
                        if (sample.clock64_value < min_clk) min_clk = sample.clock64_value;
                        if (sample.clock64_value > max_clk) max_clk = sample.clock64_value;
                    }
                    ++ranks_seen;
                }
                const uint64_t spread_ns = ranks_seen >= 2 ? max_gt - min_gt : 0;
                const uint64_t clock64_spread = ranks_seen >= 2 ? max_clk - min_clk : 0;
                const int32_t cls = deep_ep_a1::agrs_clock_classify(ranks_seen, spread_ns);
                if (deep_ep_a1::agrs_trace_format_xrank_verdict(
                        line, sizeof(line), buf->args.rank, seq, ranks_seen, world, spread_ns,
                        clock64_spread, cls) >= 0) {
                    std::fprintf(stderr, "%s\n", line);
                }
            }
        }
    }
    buf->agrs_trace_dumped = true;
    return ok();
}

/* Stage-2 round-6: print the IG_INTRANODE_COMBINE_TRACE ring of the VENDORED
 * intranode::combine the short lane runs. Host-side, called once at process exit
 * (outside every graph): one cudaMemcpyDeviceToHost of the whole ring after a
 * single device drain, then the pure-arithmetic reduction of
 * deep_ep_intranode_combine_trace.h groups the records of each launch into one
 * logical call and renders the lines.
 *
 * Lines, one set per rank:
 *   INTRANODE_COMBINE_TRACE_OVERFLOW ...   the counter passed the ring capacity
 *   INTRANODE_COMBINE_TRACE_BADGROUP ...   a group that is not one clean launch
 *   INTRANODE_COMBINE_PEERLAG ...          median lag after our publish, per peer
 *   INTRANODE_COMBINE_SUMMARY ...          always, the required line
 * The summary is also copied into `out` (when the caller provides a buffer), so
 * the engine can append the very same line to the profiler sink: the collector
 * drops *.log, so a stderr-only line is not guaranteed to survive.
 *
 * Returns 1 when a summary was produced, 0 when the switch is not armed for this
 * buffer (nothing printed), and -1 on a CUDA error (last_error is set). A second
 * call on the same buffer is a no-op returning 1 if it already reported. */
int deep_ep_intranode_combine_trace_dump(deep_ep_buffer* buf, char* out, size_t cap) {
    if (out != nullptr && cap > 0) out[0] = '\0';
    if (buf == nullptr) {
        fail(DEEP_EP_ERR_INVALID_ARG, "intranode_combine_trace_dump: null buffer");
        return -1;
    }
    if (!buf->combine_trace) return 0; /* switch off: nothing printed, nothing read */
    if (buf->combine_trace_ring == nullptr) {
        fail(DEEP_EP_ERR_INVALID_ARG,
             "intranode_combine_trace_dump: IG_INTRANODE_COMBINE_TRACE is armed but the ring "
             "was never allocated (trace support not compiled in?)");
        return -1;
    }
    if (buf->combine_trace_dumped) return 1;
    if (cudaSetDevice(buf->args.device_id) != cudaSuccess) {
        fail(DEEP_EP_ERR_CUDA, "intranode_combine_trace_dump: cudaSetDevice(%d): %s",
             buf->args.device_id, cudaGetErrorString(cudaGetLastError()));
        return -1;
    }
    /* Drain once: the ring is written by kernels that may still be queued behind a
     * graph replay. This is the only synchronisation the trace adds, and it is at
     * process exit, never in the data path. */
    if (cudaDeviceSynchronize() != cudaSuccess) {
        fail(DEEP_EP_ERR_CUDA, "intranode_combine_trace_dump: cudaDeviceSynchronize: %s",
             cudaGetErrorString(cudaGetLastError()));
        return -1;
    }
    std::vector<deep_ep_a1::IntranodeCombineTraceRing> ring(1);
    if (cudaMemcpy(&ring[0], buf->combine_trace_ring, sizeof(deep_ep_a1::IntranodeCombineTraceRing),
                   cudaMemcpyDeviceToHost) != cudaSuccess) {
        fail(DEEP_EP_ERR_CUDA, "intranode_combine_trace_dump: ring cudaMemcpy: %s",
             cudaGetErrorString(cudaGetLastError()));
        return -1;
    }
    const uint32_t blocks = static_cast<uint32_t>(buf->args.num_sms);
    /* Round-6 fix: the ring header is DEVICE memory, i.e. the one word the device
     * itself validates against. Re-validate it here instead of trusting it: a
     * capacity that is 0 or larger than the array means the device guards refused
     * records (or, before the fix, could have written past the array), and the
     * dump must say so rather than silently clamp and report a "complete" run. */
    const uint32_t capacity = deep_ep_a1::intranode_combine_trace_capacity_ok(ring[0].capacity)
                                  ? ring[0].capacity
                                  : 0u;
    const uint32_t records = ring[0].count;
    const uint32_t stored = deep_ep_a1::intranode_combine_trace_stored_records(records, capacity);
    const uint32_t dropped = ring[0].dropped;
    const uint32_t world = static_cast<uint32_t>(buf->args.num_ranks);
    const uint32_t calls_total = blocks == 0 ? 0 : records / blocks;
    const uint32_t calls = blocks == 0 ? 0 : stored / blocks;
    const uint32_t traced_peers = world < deep_ep_a1::kIntranodeCombineTraceMaxPeers
                                      ? world
                                      : deep_ep_a1::kIntranodeCombineTraceMaxPeers;
    char line[512];
    if (!deep_ep_a1::intranode_combine_trace_capacity_ok(ring[0].capacity)) {
        if (deep_ep_a1::intranode_combine_trace_format_badgroup(
                line, sizeof(line), buf->args.rank, 0, records,
                "ring header capacity is not in 1..kIntranodeCombineTraceRingSlots") >= 0) {
            std::fprintf(stderr, "%s\n", line);
        }
    }
    if (dropped != 0
        && deep_ep_a1::intranode_combine_trace_format_reject(line, sizeof(line), buf->args.rank,
                                                             dropped, ring[0].reject) >= 0) {
        std::fprintf(stderr, "%s\n", line);
    }
    if (records > capacity
        && deep_ep_a1::intranode_combine_trace_format_overflow(line, sizeof(line), buf->args.rank,
                                                               records, capacity,
                                                               calls_total) >= 0) {
        std::fprintf(stderr, "%s\n", line);
    }
    if (blocks == 0) {
        fail(DEEP_EP_ERR_INTERNAL, "intranode_combine_trace_dump: num_sms=0");
        return -1;
    }
    /* The grouping stride must be a launchable block count: the device refuses a
     * grid outside that range, so a host that would group by another number is a
     * contract violation, named rather than divided by. */
    if (blocks > deep_ep_a1::kIntranodeCombineTraceMaxBlocks || blocks < 2
        || blocks % 2 != 0) {
        fail(DEEP_EP_ERR_INTERNAL,
             "intranode_combine_trace_dump: num_sms=%u is not a launchable block count "
             "(2..%u, even); refusing to group the ring",
             blocks, static_cast<unsigned>(deep_ep_a1::kIntranodeCombineTraceMaxBlocks));
        return -1;
    }
    std::vector<deep_ep_a1::IntranodeCombineCall> per_call(calls);
    std::vector<double> pushed(calls), ready(calls), total(calls), already(calls);
    std::vector<double> peer_lag[deep_ep_a1::kIntranodeCombineTraceMaxPeers];
    uint32_t reduced = 0;
    uint32_t bad = 0;
    for (uint32_t g = 0; g < stored / blocks; ++g) {
        deep_ep_a1::IntranodeCombineCall call = {};
        const deep_ep_a1::IntranodeCombineTraceRecord* group = &ring[0].slots[g * blocks];
        if (!deep_ep_a1::intranode_combine_reduce_call(group, blocks, world, blocks, &call)) {
            ++bad;
            if (deep_ep_a1::intranode_combine_trace_format_badgroup(
                    line, sizeof(line), buf->args.rank, g, blocks,
                    "records do not describe exactly one launch") >= 0) {
                std::fprintf(stderr, "%s\n", line);
            }
            continue;
        }
        if (call.t_pushed_ns != 0 && call.t_ready_ns != 0) {
            for (uint32_t p = 0; p < traced_peers; ++p) {
                /* Round-6 fix: a peer index is only used when the shared predicate
                 * (inside the launched world AND inside the record's peer array)
                 * accepts it. `traced_peers` already clamps to both, so this is the
                 * belt to that suspenders and the CPU test pins the predicate. */
                if (!deep_ep_a1::intranode_combine_trace_peer_ok(p, world)) continue;
                const bool was_already = ((call.already_ready_mask >> p) & 1ull) != 0ull;
                if (was_already) continue;
                if (call.peer_first_ns[p] > call.t_pushed_ns) {
                    peer_lag[p].push_back(deep_ep_a1::agrs_trace_ns_to_us(
                        call.peer_first_ns[p] - call.t_pushed_ns));
                }
            }
        }
        per_call[reduced++] = call;
    }
    if (records % blocks != 0 && records <= capacity
        && deep_ep_a1::intranode_combine_trace_format_badgroup(
               line, sizeof(line), buf->args.rank, records / blocks, records % blocks,
               "partial trailing group") >= 0) {
        std::fprintf(stderr, "%s\n", line);
    }
    deep_ep_a1::IntranodeCombineTraceStats stats = {};
    deep_ep_a1::intranode_combine_trace_stats(per_call.data(), reduced, &stats, pushed.data(),
                                              ready.data(), total.data(), already.data());
    stats.calls = calls_total;
    stats.blocks = blocks;
    if (reduced != 0) {
        double lag_us[deep_ep_a1::kIntranodeCombineTraceMaxPeers];
        for (uint32_t p = 0; p < deep_ep_a1::kIntranodeCombineTraceMaxPeers; ++p) {
            std::vector<double>& samples = peer_lag[p];
            lag_us[p] = -1.0;
            if (samples.empty()) continue;
            std::sort(samples.begin(), samples.end());
            lag_us[p] = deep_ep_a1::agrs_trace_median_sorted(
                samples.data(), static_cast<uint32_t>(samples.size()));
        }
        if (deep_ep_a1::intranode_combine_trace_format_peerlag(line, sizeof(line), buf->args.rank,
                                                               lag_us, traced_peers) >= 0) {
            std::fprintf(stderr, "%s\n", line);
        }
    }
    const int n = deep_ep_a1::intranode_combine_trace_format_summary(line, sizeof(line),
                                                                     buf->args.rank, stats);
    if (n < 0) {
        fail(DEEP_EP_ERR_INTERNAL, "intranode_combine_trace_dump: summary line does not fit");
        return -1;
    }
    std::fprintf(stderr, "%s\n", line);
    if (out != nullptr && cap > static_cast<size_t>(n)) {
        std::memcpy(out, line, static_cast<size_t>(n) + 1u);
    }
    buf->combine_trace_dumped = true;
    return 1;
}

int deep_ep_buffer_deterministic_active(const deep_ep_buffer* buf) {
    return buf != nullptr && buf->deterministic ? 1 : 0;
}

int deep_ep_buffer_cft_counted_active(const deep_ep_buffer* buf) {
    return buf != nullptr && buf->cft_counted ? 1 : 0;
}

/* S2-2: read this rank's counted observables back to the host and render the
 * frozen KV block. Every copy is checked; any failure returns -1 so the caller
 * can mark the reading NA instead of publishing a half block. */
int32_t deep_ep_buffer_cft_format_kv(deep_ep_buffer* buf, char* out, int32_t capacity) {
    if (buf == nullptr || out == nullptr || capacity <= 0) return -1;
    if (!buf->cft_counted || buf->cft_layout.total_bytes == 0) return -1;
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(buf->container.stream(), &capture) == cudaSuccess
        && capture != cudaStreamCaptureStatusNone) {
        return -1; /* never issue a D2H inside a capture region */
    }
    const deep_ep_a1::CftCountedLayout& lay = buf->cft_layout;
    const uint32_t world = static_cast<uint32_t>(buf->args.num_ranks);
    const uint8_t* region = static_cast<const uint8_t*>(buf->container.buffer_ptr(buf->args.rank))
                            + static_cast<size_t>(buf->cft_off);
    deep_ep_a1::CftSnapshot snap = {};
    snap.world = world;
    if (cudaMemcpy(snap.stats, region + lay.stats_off, sizeof(snap.stats),
                   cudaMemcpyDeviceToHost) != cudaSuccess) {
        return -1;
    }
    uint32_t epoch = 0;
    if (cudaMemcpy(&epoch, region + lay.epoch_off, sizeof(epoch), cudaMemcpyDeviceToHost)
        != cudaSuccess) {
        return -1;
    }
    snap.epoch = epoch;
    snap.bank = epoch & 1u;
    const uint32_t bank = static_cast<uint32_t>(snap.bank);
    const uint64_t n_ag = deep_ep_a1::cft_ag_bytes_per_peer(
        static_cast<uint32_t>(buf->args.hidden), static_cast<uint32_t>(buf->args.num_topk));
    const uint64_t n_rs = deep_ep_a1::cft_rs_bytes_per_peer(
        static_cast<uint32_t>(buf->args.hidden));
    for (uint32_t src = 0; src < world && src < deep_ep_a1::kCftMaxWorld; ++src) {
        if (cudaMemcpy(&snap.ctr_ag[src],
                       region + deep_ep_a1::cft_ctr_off(lay, deep_ep_a1::CFT_PLANE_AG, bank, src),
                       sizeof(uint64_t), cudaMemcpyDeviceToHost) != cudaSuccess
            || cudaMemcpy(&snap.tag_ag[src],
                          region + deep_ep_a1::cft_tag_off(lay, deep_ep_a1::CFT_PLANE_AG, bank, src),
                          sizeof(uint64_t), cudaMemcpyDeviceToHost) != cudaSuccess
            || cudaMemcpy(&snap.ctr_rs[src],
                          region + deep_ep_a1::cft_ctr_off(lay, deep_ep_a1::CFT_PLANE_RS, bank, src),
                          sizeof(uint64_t), cudaMemcpyDeviceToHost) != cudaSuccess
            || cudaMemcpy(&snap.tag_rs[src],
                          region + deep_ep_a1::cft_tag_off(lay, deep_ep_a1::CFT_PLANE_RS, bank, src),
                          sizeof(uint64_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
            return -1;
        }
        /* S2-3 caliber: the target of the rendered state is the cumulative value
         * for the epochs already executed. The baseline is already advanced past
         * this state, so cft_target(baseline, N) would be the NEXT epoch's target
         * and would mark every slot short (see cft_epochs_target). */
        snap.expect_ag[src] = deep_ep_a1::cft_epochs_target(epoch, n_ag);
        snap.expect_rs[src] = deep_ep_a1::cft_epochs_target(epoch, n_rs);
    }
    return deep_ep_a1::cft_format_kv(snap, out, static_cast<size_t>(capacity));
}

int32_t deep_ep_buffer_cft_phase(const deep_ep_buffer* buf, int32_t num_tokens) {
    return deep_ep_a1::cft_counted_phase_code(buf != nullptr && buf->cft_counted, num_tokens);
}

int32_t deep_ep_buffer_flags(const deep_ep_buffer* buf) {
    return buf != nullptr ? buf->flags : 0;
}

/* S2-3: render the launch census of this buffer as the arm's kernel-name set
 * ("name:count,..."; empty when nothing launched; -1 on a null/too-small output).
 * Host-only: no CUDA call, so it is legal while a graph is capturing. */
int32_t deep_ep_buffer_launch_census_names(const deep_ep_buffer* buf, char* out, int32_t capacity) {
    if (buf == nullptr || out == nullptr || capacity <= 0) return -1;
    return deep_ep_a1::cft_kernel_names(buf->launch_census,
                                        static_cast<size_t>(deep_ep_a1::CFT_LAUNCH_KIND_COUNT), out,
                                        static_cast<size_t>(capacity));
}

/* Stage-1.4 S4-lite-EP3 W2b: report which transport THIS call width selects.
 * 1 = AgRs carrier (decode R=1), 0 = vendored DeepEP normal (prefill / unset).
 * Host-only, no CUDA call, no allocation: the engine reads the same predicate
 * the dispatch/combine entry points branch on, so the printed phase marker can
 * never disagree with the path actually taken. */
int deep_ep_buffer_agrs_phase(const deep_ep_buffer* buf, int32_t num_tokens) {
    return deep_ep_a1::agrs_phase_code(buf != nullptr && buf->agrs, num_tokens);
}


/* C2.0 adoption lane diagnostics. Defined in every build: the default build
 * (no IG_EP_NCCL_AG_RS) reports "not active" without touching any state, so an
 * engine marker can print the same line in both builds. */
int deep_ep_buffer_nccl_agrs_active(const deep_ep_buffer* buf) {
#if defined(DEEP_EP_NCCL_AG_RS)
    return buf != nullptr && buf->nccl_lane != nullptr &&
                   static_cast<NcclAgrsLane*>(buf->nccl_lane)->armed
               ? 1
               : 0;
#else
    (void)buf;
    return 0;
#endif
}

int deep_ep_buffer_nccl_agrs_phase(const deep_ep_buffer* buf, int32_t num_tokens) {
#if defined(DEEP_EP_NCCL_AG_RS)
    return nccl_agrs_lane_phase(buf, num_tokens);
#else
    (void)buf;
    (void)num_tokens;
    return 0;
#endif
}
const char* deep_ep_version(void) {
    return "DeepEP v1.2.1 @9af0e0d0e74f3577af1979c9b9e1ac2cad0104ee + dsv4-cabi-a1 + agrs-w2b "
           "+ cft-counted-s1 + det-sort-n4b";
}

} // extern "C"
