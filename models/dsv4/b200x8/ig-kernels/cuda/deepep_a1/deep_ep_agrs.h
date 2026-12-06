#ifndef DEEP_EP_AGRS_H
#define DEEP_EP_AGRS_H
/* deep_ep_agrs.h -- Stage-1.4 S4-lite-EP3 W2: AgRs (all-gather + reduce-scatter)
 * staging layout and carrier declarations.
 *
 * The AgRs lane replaces the DeepEP normal transport on the DP+EP R=1 decode
 * path with a self-owned push/pull over the same VMM symmetric heap the host
 * container already maps (deep_ep_host_container.{h,cpp}). Every rank reserves
 * one staging block inside its own region; peers write/read it through the
 * published peer base pointers.
 *
 * Layout of one rank's staging block (offsets relative to the block base, all
 * sub-blocks 16-byte aligned). Sizes are exactly the W1 byte account:
 *   AG rows    world * hidden * 2 B   (8 * 4096 * 2 = 64 KiB)
 *   sideband   world * topk * 12 B    (8 * 6 * 12     = 576 B)
 *   RS rows    world * hidden * 2 B   (8 * 4096 * 2 = 64 KiB)
 *   flags      (2 * world + 2) * 4 B  (72 B)
 *
 * Reduction order (bit-exactness, W1 B1-B6): each rank publishes bf16 partials
 * in the plain lane order (single fp32 accumulator, top-k ascending, one warp
 * tree -- ig_kernels.cu moe_down_kernel) and the pull sums them with a single
 * fp32 accumulator in ASCENDING source rank order, skipping ranks that own no
 * expert of the token -- the same order and the same skip set as upstream
 * intranode.cu combine (topk_ranks ascending).
 *
 * Pure arithmetic only: this header must stay includable by the CPU-only test.
 */
#include <cstddef>
#include <cstdint>
#include <cstring>

/* Stage-2 round-6 V6 trace (IG_AGRS_WAIT_TRACE, default off): the ring, the
 * strict parsers and the host-side dump formatting helpers. The layout types
 * are device-safe; the parsers and formatters are plain host inline functions
 * (the C ABI and the CPU tests call them, the kernels never do). */
#include "deep_ep_agrs_trace.h"

namespace deep_ep_a1 {

/* Stage-2 round-6 V6 trace (2026-10-23): IG_AGRS_WAIT_TRACE, the device-side
 * trace of the AgRs combine wait. Strict 0/1, default 0 = today's behaviour
 * byte-identical (no ring allocated, the shipped kernel is launched, no extra
 * parameter reaches it and no trace instruction is generated). "1" allocates
 * one AgrsTraceRing in deep_ep_buffer_create and launches the traced
 * reduce-scatter entry point, which records one entry per combine
 * (deep_ep_agrs_trace.h states the exact hypothesis-discrimination purpose and
 * the output format): the instant our own partial was published, the first
 * ready-poll instant of every peer (with the already-ready mask), the last-peer
 * ready instant and the reduce time. The timestamps come from %globaltimer
 * (nanoseconds per GPU), so no SM clock rate is used.
 *
 * The same switch also arms a cross-rank clock comparability probe: every rank
 * launches one 1-thread probe kernel (host-mapped destination) immediately
 * after the same device-wide barrier at buffer_sync, and one probe round is one
 * "simultaneous launch". The dump prints the samples and states whether the
 * per-GPU %globaltimer is a common timebase, which is the precondition for
 * comparing absolute t_publish_ns values across rank logs.
 *
 * The switch is read once on the eager create path, never inside a capture
 * region; the value is local to one rank (the ring and the probe are
 * per-process), so it deliberately does NOT join the peer handshake flag word
 * and the off state keeps that word and the staging layout byte-identical.
 * The probe rounds use the container's device barrier, so the switch must be
 * uniform across the ranks of one job (the lease-level env is); an armed rank
 * cannot barrier with unarmed peers.
 * IG_AGRS_WAIT_TRACE_LINES caps the printed per-invocation lines (default
 * 200, summary always printed). */
constexpr int32_t kAgrsWaitTraceDefault = 0;

/* Bytes of one rank's AgRs staging block. */
struct AgrsLayout {
    uint32_t world;
    uint32_t hidden;
    uint32_t topk;
    uint64_t epoch_off;      /* u32: local monotonic epoch (one per AgRs call) */
    uint64_t ag_ready_off;   /* u32[world]: ag_ready[s] set by source rank s */
    uint64_t contrib_off;    /* u32[world]: per-source contribution count of MY token */
    uint64_t rs_ready_off;   /* u32: own partials published for the epoch */
    uint64_t ag_x_off;       /* bf16[world][hidden]: row s = source rank s token */
    uint64_t ag_ids_off;     /* int64[world][topk]: local ids w.r.t. the reader */
    uint64_t ag_w_off;       /* f32[world][topk]: weights (0 on remote slots) */
    uint64_t rs_off;         /* bf16[world][hidden]: my partial of token row t */
    uint64_t flags_bytes;
    uint64_t total_bytes;
};

/* Align a value up to 16 bytes. Kept free-standing so the CPU test can lock the
 * arithmetic the same way it locks host_layout(). */
inline uint64_t agrs_align16(uint64_t value) {
    return (value + 15ull) / 16ull * 16ull;
}

/* Pure layout computation; performs no allocation and touches no device. */
inline AgrsLayout agrs_layout(uint32_t world, uint32_t hidden, uint32_t topk) {
    AgrsLayout l = {};
    l.world = world;
    l.hidden = hidden;
    l.topk = topk;
    l.epoch_off = 0;
    l.ag_ready_off = 4;
    l.contrib_off = 4ull + 4ull * world;
    l.rs_ready_off = 4ull + 8ull * world;
    l.flags_bytes = agrs_align16(8ull + 8ull * world);
    l.ag_x_off = l.flags_bytes;
    l.ag_ids_off = l.ag_x_off + 2ull * world * hidden;
    l.ag_w_off = l.ag_ids_off + 8ull * world * topk;
    l.rs_off = agrs_align16(l.ag_w_off + 4ull * world * topk);
    l.total_bytes = l.rs_off + 2ull * world * hidden;
    return l;
}

/* Contiguous expert -> rank map, identical to ep_shard::contiguous_owner and to
 * the DeepEP dispatch mask the DP lane builds. AgRs needs the same ownership
 * test to decide which ranks contribute to a token; a non-contiguous placement
 * is refused by the C ABI (fail loud, no silent remap). */
inline uint32_t agrs_owner_rank(uint32_t expert, uint32_t n_expert, uint32_t world) {
    if (world < 2 || expert >= n_expert) return 0;
    const uint32_t per = (n_expert / world) > 0 ? (n_expert / world) : 1;
    const uint32_t rank = expert / per;
    return rank < world - 1 ? rank : world - 1;
}

/* The reduction order of one token: the ascending source ranks that own at
 * least one expert of it. This is the executable form of W1 B4 and is checked
 * against the DeepEP combine order (topk_ranks ascending) by the CPU test. */
inline uint32_t agrs_reduce_order(const uint32_t* contrib, uint32_t world,
                                  uint32_t* order_out) {
    uint32_t n = 0;
    for (uint32_t s = 0; s < world; ++s) {
        if (contrib[s] > 0) order_out[n++] = s;
    }
    return n;
}

/* Stage-1.4 S4-lite-EP3 W2b: PHASE selection of the carrier.
 *
 * IG_EP_AGRS=1 arms the AgRs transport for the R=1 decode call only. Every
 * wider call -- a prefill chunk of any width -- keeps the vendored DeepEP
 * normal transport, explicitly and never as a silent fallback: the switch that
 * used to be resolved once at buffer create is now resolved per call from the
 * call's own token width. Pure arithmetic on purpose, so the CPU test locks the
 * phase table the C ABI and the engine marker both read (one source of truth).
 *
 * Returns true when this call must run on the AgRs carrier. */
inline bool agrs_phase_is_decode(bool agrs_armed, int32_t num_tokens) {
    return agrs_armed && num_tokens == 1;
}

/* Integer form of the same predicate for the C ABI surface: 1 = AgRs call,
 * 0 = vendored DeepEP call. */
inline int32_t agrs_phase_code(bool agrs_armed, int32_t num_tokens) {
    return agrs_phase_is_decode(agrs_armed, num_tokens) ? 1 : 0;
}

} // namespace deep_ep_a1

/* Launch surface used by the C ABI (deep_ep_cabi.cpp). Each entry enqueues
 * exactly one kernel on the caller's stream and performs no host synchronisation
 * so it stays legal inside a CUDA graph capture region. */
extern "C" {
/* Tick the local epoch once per AgRs layer (1-thread kernel). */
int deep_ep_agrs_launch_tick(void* stage, uint64_t epoch_off, void* stream);
/* Push the local token into every peer's staging row (rank) and publish the
 * ready flag + the contribution counts of this rank's own token. */
int deep_ep_agrs_launch_push(void* const* peer_ptrs, uint64_t stage_off, uint32_t rank,
                             uint32_t world, uint32_t hidden, uint32_t topk, uint32_t n_expert,
                             const void* x_bf16, const int64_t* topk_idx, const float* topk_weights,
                             deep_ep_a1::AgrsLayout layout, void* stream);
/* Wait for every peer's AG row and copy row p into the engine's receive
 * buffers (bf16 hidden, int64 local ids, f32 weights, i32 source index). */
int deep_ep_agrs_launch_fetch(void* const* peer_ptrs, uint64_t stage_off, uint32_t rank,
                              uint32_t world, uint32_t hidden, uint32_t topk,
                              void* recv_x_bf16, int64_t* recv_idx, float* recv_w,
                              int32_t* recv_src, deep_ep_a1::AgrsLayout layout, void* stream);
/* Publish this rank's partial rows, wait for every peer, then reduce the own
 * token row in ascending source rank order (skipping non-owners) into bf16.
 *
 * trace_ring is the IG_AGRS_WAIT_TRACE ring resolved once at buffer create:
 * nullptr (the default) launches the shipped kernel, so the default path has
 * no extra parameter, branch or work; a non-null pointer launches the traced
 * instantiation, which records one ring entry per invocation from thread 0
 * (deep_ep_agrs_trace.h). The choice is host-side and is baked into a captured
 * graph, so a graph replay stays traced. */
int deep_ep_agrs_launch_reduce_scatter(void* const* peer_ptrs, uint64_t stage_off, uint32_t rank,
                                       uint32_t world, uint32_t hidden,
                                       const void* partial_bf16, void* out_bf16,
                                       deep_ep_a1::AgrsLayout layout, void* trace_ring,
                                       void* stream);
/* Launch one round of the IG_AGRS_WAIT_TRACE cross-rank clock probe (1 thread,
 * host-mapped destination; probe_dev is the device alias of that allocation).
 * seq is the round number (1..kAgrsClockProbeRounds) and the kernel stores the
 * sample at samples[seq - 1]. Used only at buffer_sync, never inside a capture
 * region and never on the default path. */
int deep_ep_agrs_launch_clock_probe(void* probe_dev, uint32_t seq, void* stream);
}

#endif /* DEEP_EP_AGRS_H */
