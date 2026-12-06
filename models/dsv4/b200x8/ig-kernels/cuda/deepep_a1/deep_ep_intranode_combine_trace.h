#ifndef DEEP_EP_INTRANODE_COMBINE_TRACE_H
#define DEEP_EP_INTRANODE_COMBINE_TRACE_H
/* deep_ep_intranode_combine_trace.h -- Stage-2 round-6: device-side trace of the
 * VENDORED DeepEP intranode::combine (IG_INTRANODE_COMBINE_TRACE, default off).
 *
 * WHY: the short cell (38.48 ms/step, ep segment 19.86 ms, `comb` 5.94 ms/step =
 * ~138 us/layer over 43 layers) runs its combine through the pinned vendored
 * DeepEP tree at .deepep-a1-src/DeepEP-1.2.1 (deep_ep_cabi.cpp deep_ep_combine
 * -> intranode::combine). The long lane's AgRs combine is already traced (prep
 * 5.8 us + flag 2.2 us of our own work, ~12 us scan, 88.5 us waiting for the
 * last peer = 88% of the kernel), but that trace says nothing about the
 * vendored kernel: it is a completely different transport (sender blocks push
 * data + tail into the peers' buffers, receiver blocks poll THIS rank's own
 * tail with ld_acquire_sys_global, num_sms/2 channels run in parallel). This
 * header is the record + host-side arithmetic of the same four-way split for
 * that kernel:
 *
 *   pushed_us            t_pushed_ns - t_kernel_start_ns
 *                        our own publish path: every sender block has copied
 *                        this rank's send rows into the peers' buffers AND
 *                        release-stored its own tail, i.e. the instant peers can
 *                        start consuming what we owed them
 *   ready_after_push_us  t_ready_ns - t_pushed_ns
 *                        the peer wait: from our publish to the last receiver
 *                        observing the last expected peer tail. SIGNED on
 *                        purpose: a negative value means every peer tail was
 *                        already visible before our own publish completed, i.e.
 *                        the call is publish-bound and not wait-bound (clamping
 *                        at 0 would hide exactly the case the split is for)
 *   kernel_total_us      t_end_ns - t_kernel_start_ns
 *                        the whole traced kernel, block start to block retire
 *   peers_already_at_first_poll
 *                        how many peers' tails were already past their final
 *                        expected value at the receiver's FIRST poll, i.e. how
 *                        much of the wait is our own late start rather than a
 *                        late peer (the AgRs trace's already_ready_mask
 *                        question, asked of this kernel)
 *
 * THE KERNEL'S SHAPE (why one record per BLOCK, not one per call): combine
 * launches num_sms blocks, even blocks are senders and odd blocks are receivers
 * (exactly `is_sender = sm_id % 2 == 0`, `responsible_channel = sm_id / 2`). One
 * sender block publishes to all kNumRanks peers (one warp set per peer) and one
 * receiver block owns one channel's token range. Neither role can see the whole
 * invocation: a sender never polls a tail, a receiver never publishes. The
 * device therefore appends ONE record per block, every block takes its slot from
 * the same atomicAdd counter, and the HOST groups the records into one logical
 * call (the blocks of call k are contiguous because kernel launches on one
 * stream never overlap) and reduces them:
 *   t_kernel_start = min over blocks, t_pushed = max over sender blocks,
 *   t_ready = max over receiver blocks, t_end = max over blocks,
 *   peer_first_ns[8] per call = max over receiver blocks (the instant the peer
 *   was fully visible on every channel), already_ready_mask per call = AND over
 *   receiver blocks (bit p set only when EVERY channel already saw peer p at its
 *   first poll), peers_already = popcount of that mask.
 * The reduction is pure arithmetic in this header, so the CPU-only test pins it
 * without a GPU.
 *
 * One ring, allocated at buffer create (outside every capture region), shared by
 * every call of the process and cumulative; the counter keeps counting past the
 * capacity and the dump prints INTRANODE_COMBINE_TRACE_OVERFLOW instead of
 * wrapping, so a truncated run can never look complete. Nothing on the device
 * path is a host call, an allocation or a synchronisation, so the traced kernel
 * stays CUDA-graph safe: each replay appends its records.
 *
 * Timebase: %globaltimer, a free-running per-GPU NANOSECOND counter, exactly as
 * the AgRs trace: no clock rate is consulted anywhere (CUDA 13 removed the
 * cudaDeviceProp clock-rate field) and the printed us values are /1000. The
 * counter is per-GPU, so DURATIONS are comparable across ranks while absolute
 * values are not; every statistic printed here is a duration or a count.
 *
 * The statistics helpers (median / p90 / ns -> us) are the AgRs trace's, reused
 * verbatim so both traces share one definition of median and p90.
 *
 * Pure arithmetic + stdio formatting only (no CUDA API), so this header is
 * includable by the CPU-only tests and by the g++-built pure host unit test.
 */
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>

#include "deep_ep_agrs_trace.h"

/* Round-6 fix (a measured run): the device-side guards below are
 * called from the traced kernel AND pinned by the pure-host test, so there is
 * exactly one definition of "is this slot / peer / group safe" and the CPU test
 * proves the same predicate the GPU executes. `__host__ __device__` only exists
 * under nvcc; the g++-built test sees plain `inline`. */
#if defined(__CUDACC__)
#define DS_INTRANODE_COMBINE_TRACE_HD __host__ __device__
#else
#define DS_INTRANODE_COMBINE_TRACE_HD
#endif

namespace deep_ep_a1 {

/* Peers one record tracks: the DeepEP intranode limit (NUM_MAX_NVL_PEERS) and
 * the same cap the AgRs trace uses. A world > 8 is refused by the C ABI before
 * this code runs (valid_num_ranks accepts {2,4,8}). */
constexpr uint32_t kIntranodeCombineTraceMaxPeers = 8;
/* Ring capacity in RECORDS. One combine invocation appends one record per
 * launched block (~num_sms, 20 by default), so the number of covered calls is
 * kIntranodeCombineTraceRingSlots / num_sms (13107 calls at the default 20
 * blocks = ~304 full 43-layer decode steps). The slot budget is fixed rather
 * than per-call so the allocation does not depend on num_sms at compile time;
 * 262144 * 120 B = 30 MiB, a separate cudaMalloc (never part of the VMM staging
 * region, so the peer mapping and the handshake word cannot move with the
 * switch). To cover a longer run, raise this constant: the allocation and the
 * dump both follow it, no other change. */
constexpr uint32_t kIntranodeCombineTraceRingSlots = 262144;
/* Sanity bound on a block id / block count read back from the ring: a group
 * larger than this is reported as malformed instead of being trusted. */
constexpr uint32_t kIntranodeCombineTraceMaxBlocks = 256;
/* Role codes stored in the record, so the host never has to re-derive the
 * parity convention of the kernel it is reading. */
constexpr uint32_t kIntranodeCombineRoleSender = 0;
constexpr uint32_t kIntranodeCombineRoleReceiver = 1;

/* Why the device dropped a record (stored in the ring header, printed by the
 * dump as INTRANODE_COMBINE_TRACE_REJECT). A dropped record is NEVER written:
 * every one of these states used to be an out-of-bounds write candidate, and
 * the point of the codes is that a future run names the guard it hit instead of
 * poisoning the ring. Values are stable because they reach the log. */
constexpr uint32_t kIntranodeCombineTraceRejectNone = 0;         /* accepted */
constexpr uint32_t kIntranodeCombineTraceRejectCapacity = 1;     /* capacity 0 or > kSlots */
constexpr uint32_t kIntranodeCombineTraceRejectSlot = 2;         /* slot >= capacity */
constexpr uint32_t kIntranodeCombineTraceRejectBlockId = 3;      /* blockIdx >= gridDim */
constexpr uint32_t kIntranodeCombineTraceRejectPeers = 4;        /* kNumRanks > MaxPeers */
constexpr uint32_t kIntranodeCombineTraceRejectRole = 5;         /* unknown role code */

/* Ring capacity predicates. The device must not trust `capacity`: it is written
 * by the host at create, but a zeroed header (a create path that raced, a ring
 * reused without its header, a truncated memset) would make `slot` unbounded and
 * turn the 120 B record store into an out-of-bounds write. `slots()` is
 * kIntranodeCombineTraceRingSlots, the real array bound, so `slot_ok` is true
 * only when the write provably lands inside the object. */
DS_INTRANODE_COMBINE_TRACE_HD inline bool intranode_combine_trace_capacity_ok(
        uint32_t capacity) {
    return capacity > 0u && capacity <= kIntranodeCombineTraceRingSlots;
}

DS_INTRANODE_COMBINE_TRACE_HD inline bool intranode_combine_trace_slot_ok(
        uint32_t slot, uint32_t capacity) {
    return intranode_combine_trace_capacity_ok(capacity) && slot < capacity
           && slot < kIntranodeCombineTraceRingSlots;
}

/* Number of records the dump may read out of a live ring: the counter can run
 * past the budget on purpose (so overflow is visible), the array cannot. */
DS_INTRANODE_COMBINE_TRACE_HD inline uint32_t intranode_combine_trace_stored_records(
        uint32_t count, uint32_t capacity) {
    const uint32_t cap = intranode_combine_trace_capacity_ok(capacity)
                             ? capacity
                             : 0u;
    return count < cap ? count : cap;
}

/* A peer index is usable only inside the launched world AND inside the record's
 * fixed peer array. The kernel derives it from lane_id (bounded by kNumRanks)
 * and the host from already_ready_mask bits, so one predicate covers both. */
DS_INTRANODE_COMBINE_TRACE_HD inline bool intranode_combine_trace_peer_ok(
        uint32_t peer, uint32_t world) {
    return peer < world && peer < kIntranodeCombineTraceMaxPeers;
}

DS_INTRANODE_COMBINE_TRACE_HD inline const char* intranode_combine_trace_reject_name(
        uint32_t code) {
    switch (code) {
        case kIntranodeCombineTraceRejectNone: return "none";
        case kIntranodeCombineTraceRejectCapacity: return "capacity-not-in-1..slots";
        case kIntranodeCombineTraceRejectSlot: return "slot-past-capacity";
        case kIntranodeCombineTraceRejectBlockId: return "block-id-past-grid";
        case kIntranodeCombineTraceRejectPeers: return "world-past-peer-array";
        case kIntranodeCombineTraceRejectRole: return "unknown-role";
        default: return "unknown";
    }
}

/* One block's view of one combine invocation. All instants are nanoseconds on
 * this GPU's %globaltimer; a zero field means "this block has no such sample"
 * (a sender block never fills t_ready_ns, a receiver block never fills
 * t_pushed_ns, and a block whose token range was empty leaves both 0). */
struct IntranodeCombineTraceRecord {
    uint64_t t_kernel_start_ns; /* first statement of the kernel body, thread 0 */
    uint64_t t_pushed_ns;       /* sender: released tail store of the LAST peer chunk */
    uint64_t t_ready_ns;        /* receiver: last expected peer tail observed */
    uint64_t t_end_ns;          /* block retire (after the reduce / the last TMA store) */
    uint64_t peer_first_ns[kIntranodeCombineTraceMaxPeers]; /* receiver: first poll that saw
                                                               peer p's tail past its final
                                                               expected value; 0 = already */
    uint64_t already_ready_mask; /* receiver: bit p set when peer p was already past its
                                    final expected value at the FIRST poll */
    uint32_t block_id;           /* blockIdx.x */
    uint32_t num_blocks;         /* gridDim.x, so the host can group records into calls */
    uint32_t role;               /* kIntranodeCombineRole{Sender,Receiver} */
    uint32_t reserved;           /* keeps the record 8-byte aligned and the size stable */
};

/* The device ring. `count` is incremented by every recorded block (one atomicAdd
 * per block, at the end of the block's body), so `count / num_blocks` is the
 * number of complete invocations. `capacity` is the slot budget the host
 * allocated (`kIntranodeCombineTraceRingSlots`), carried in the object so the
 * kernel can bound-check without another launch parameter. `dropped` counts the
 * records the device refused, and `reject` holds the last refusal code, so a run
 * that hits a guard says so instead of silently losing calls (round-6 fix, lease
 * a measured run: the first traced run produced no summary at all and the
 * only evidence was a downstream sync error).
 *
 * The header is 16 B (two uint32 counter/mask pairs) and the host writes it with
 * one cudaMemcpy at create; a record store is only ever reached when
 * intranode_combine_trace_slot_ok(slot, capacity) holds, i.e. inside `slots`.
 * The host reads the whole object with one cudaMemcpy at process exit. */
struct IntranodeCombineTraceRing {
    uint32_t count;
    uint32_t capacity;
    uint32_t dropped;
    uint32_t reject;
    IntranodeCombineTraceRecord slots[kIntranodeCombineTraceRingSlots];
};

/* One logical combine invocation, reduced from the num_blocks records the same
 * launch appended. `has_pushed` / `has_ready` are false when no block of that
 * role reported a sample (an empty token range everywhere), so the dump prints
 * `na` instead of a misleading 0.00. */
struct IntranodeCombineCall {
    uint64_t t_kernel_start_ns;
    uint64_t t_pushed_ns;
    uint64_t t_ready_ns;
    uint64_t t_end_ns;
    uint64_t peer_first_ns[kIntranodeCombineTraceMaxPeers];
    uint64_t already_ready_mask;
    uint32_t blocks;
    bool has_pushed;
    bool has_ready;
};

/* Host-side statistics of one dump. `calls` is the counter-inferred number of
 * invocations (count / blocks, possibly past the ring capacity); `recorded` is
 * the number of complete calls the statistics were computed over
 * (min(calls, capacity / blocks)). The ready_after_push figures are SIGNED: see
 * the header note. */
struct IntranodeCombineTraceStats {
    uint32_t calls;
    uint32_t recorded;
    uint32_t blocks;
    uint32_t pushed_samples;
    uint32_t ready_samples;
    double pushed_us_median;
    double pushed_us_p90;
    double ready_after_push_us_median;
    double ready_after_push_us_p90;
    double ready_after_push_us_min;
    double ready_after_push_us_max;
    double kernel_total_us_median;
    double peers_already_median;
};

/* Strict parse of IG_INTRANODE_COMBINE_TRACE: unset / empty keeps the shipped
 * default (off), only "0" and "1" are accepted, any other spelling is returned
 * as -1 (the caller refuses it by name, never clamps). Same convention as
 * IG_AGRS_WAIT_TRACE / IG_EP_AGRS. */
inline int32_t intranode_combine_trace_parse(const char* value) {
    if (value == nullptr || value[0] == '\0') return 0;
    if (value[0] == '0' && value[1] == '\0') return 0;
    if (value[0] == '1' && value[1] == '\0') return 1;
    return -1;
}

/* Number of calls the ring can hold for a given block count. num_sms is a
 * validated even number in [2, kIntranodeCombineTraceMaxBlocks]; anything else
 * collapses to 0 so the caller refuses the allocation instead of dividing by
 * zero. */
inline uint32_t intranode_combine_calls_capacity(int32_t num_blocks) {
    if (num_blocks <= 0 || num_blocks > static_cast<int32_t>(kIntranodeCombineTraceMaxBlocks)) {
        return 0;
    }
    return kIntranodeCombineTraceRingSlots / static_cast<uint32_t>(num_blocks);
}

/* Signed microseconds between two %globaltimer instants of ONE GPU. Unlike the
 * AgRs ns_to_us path this keeps the sign: ready_after_push is negative when the
 * peers were all visible before our own publish completed (see the header
 * note), and that is a fact the split must be able to report. */
inline double intranode_combine_us_delta(uint64_t later, uint64_t earlier) {
    if (later >= earlier) return agrs_trace_ns_to_us(later - earlier);
    return -agrs_trace_ns_to_us(earlier - later);
}

/* One record as read back from the ring: does it describe a block that could
 * have been launched by `expected_blocks` blocks of this world? The dump applies
 * this to every record BEFORE it touches a single field, so a torn, foreign or
 * truncated record can never steer a read: `block_id` must be a valid id of the
 * expected grid, `num_blocks` must be the grid the host launched (not just the
 * group size), and the role must be one of the two codes the kernel writes.
 * Round-6 fix: the previous reducer only checked `num_blocks == n`, so a group
 * of n records from a DIFFERENT launch (num_blocks == n as well) was accepted. */
DS_INTRANODE_COMBINE_TRACE_HD inline bool intranode_combine_trace_record_ok(
        const IntranodeCombineTraceRecord& rec, uint32_t expected_blocks,
        uint32_t world) {
    if (expected_blocks == 0u || expected_blocks > kIntranodeCombineTraceMaxBlocks) {
        return false;
    }
    if (rec.num_blocks != expected_blocks) return false;
    if (rec.block_id >= expected_blocks) return false;
    if (rec.role != kIntranodeCombineRoleSender && rec.role != kIntranodeCombineRoleReceiver) {
        return false;
    }
    /* A peer instant outside the launched world is impossible for a record this
     * kernel wrote; it can only come from a stale/foreign record, and the
     * reduction would fold it into peer_first_ns anyway. Peer indices are the
     * record's fixed array, so `world <= MaxPeers` is also enforced here. */
    if (world > kIntranodeCombineTraceMaxPeers) return false;
    return true;
}

/* Reduce num_blocks consecutive records (one launch) into one call. Returns false
 * when the group is malformed: `n` records must describe exactly `n` blocks
 * (every block_id in [0, n) appears once, every num_blocks == n) and the group
 * size must be the block count the host actually launched (`expected_blocks`) --
 * a torn, partially dropped or foreign group must never be reported as a
 * measurement. */
inline bool intranode_combine_reduce_call(const IntranodeCombineTraceRecord* records,
                                          uint32_t n, uint32_t world,
                                          uint32_t expected_blocks,
                                          IntranodeCombineCall* out) {
    if (records == nullptr || out == nullptr) return false;
    if (n == 0 || n > kIntranodeCombineTraceMaxBlocks) return false;
    /* The group the dump slices out of the ring must be one launch of the
     * expected grid: `blocks` from the host and the launch's gridDim agree. */
    if (n != expected_blocks) return false;
    uint64_t seen = 0;
    IntranodeCombineCall call = {};
    call.blocks = n;
    call.t_kernel_start_ns = records[0].t_kernel_start_ns;
    uint64_t mask_and = ~0ull;
    bool have_receiver = false;
    for (uint32_t i = 0; i < n; ++i) {
        const IntranodeCombineTraceRecord& rec = records[i];
        if (!intranode_combine_trace_record_ok(rec, expected_blocks, world)) return false;
        const uint64_t bit = 1ull << rec.block_id;
        if ((seen & bit) != 0ull) return false;
        seen |= bit;
        /* The earliest block start is the call's start proxy: every block reads
         * its own %globaltimer on entry and they differ only by the scheduling
         * spread of one launch. */
        if (rec.t_kernel_start_ns != 0 && (call.t_kernel_start_ns == 0
                                          || rec.t_kernel_start_ns < call.t_kernel_start_ns)) {
            call.t_kernel_start_ns = rec.t_kernel_start_ns;
        }
        if (rec.t_end_ns > call.t_end_ns) call.t_end_ns = rec.t_end_ns;
        if (rec.role == kIntranodeCombineRoleSender) {
            if (rec.t_pushed_ns != 0) {
                call.has_pushed = true;
                if (rec.t_pushed_ns > call.t_pushed_ns) call.t_pushed_ns = rec.t_pushed_ns;
            }
        } else {
            have_receiver = true;
            if (rec.t_ready_ns != 0) {
                call.has_ready = true;
                if (rec.t_ready_ns > call.t_ready_ns) call.t_ready_ns = rec.t_ready_ns;
            }
            mask_and &= rec.already_ready_mask;
            for (uint32_t p = 0; p < kIntranodeCombineTraceMaxPeers; ++p) {
                if (rec.peer_first_ns[p] > call.peer_first_ns[p]) {
                    call.peer_first_ns[p] = rec.peer_first_ns[p];
                }
            }
        }
    }
    /* Every block id in [0, n) appeared exactly once: the distinct-id check above
     * already implies completeness, and this loop proves it without a shift whose
     * width would depend on n. */
    for (uint32_t b = 0; b < n; ++b) {
        if (((seen >> b) & 1ull) == 0ull) return false;
    }
    if (!have_receiver) return false;
    call.already_ready_mask = mask_and;
    if (world < kIntranodeCombineTraceMaxPeers) {
        /* Peers outside this world never exist: clear the bits instead of
         * letting ~0ull (the AND identity) inflate the popcount. */
        call.already_ready_mask &= ((1ull << world) - 1ull);
    }
    *out = call;
    return true;
}

/* Compute the dump statistics from the reduced calls. Pure arithmetic; the CPU
 * test pins the medians, the p90 nearest-rank rule and the degenerate cases
 * (no call at all, no publish sample, no ready sample). The four scratch arrays
 * must each hold n doubles; they are sorted in place and then handed to the
 * AgRs trace's median / p90 helpers, so both traces share one definition.
 * `stats.calls` and `stats.blocks` are the caller's fields: this function only
 * fills `recorded` (the calls it was given) and the derived figures, because the
 * raw invocation counter lives in the ring header, not in the reduced calls. */
inline void intranode_combine_trace_stats(const IntranodeCombineCall* calls, uint32_t n,
                                          IntranodeCombineTraceStats* out,
                                          double* pushed_scratch, double* ready_scratch,
                                          double* total_scratch, double* already_scratch) {
    if (out == nullptr) return;
    IntranodeCombineTraceStats stats = {};
    stats.recorded = n;
    if (calls == nullptr || n == 0) {
        *out = stats;
        return;
    }
    uint32_t pushed_n = 0, ready_n = 0;
    for (uint32_t i = 0; i < n; ++i) {
        const IntranodeCombineCall& call = calls[i];
        if (call.has_pushed) {
            pushed_scratch[pushed_n++] =
                agrs_trace_us_between(call.t_pushed_ns, call.t_kernel_start_ns);
        }
        if (call.has_pushed && call.has_ready) {
            ready_scratch[ready_n++] =
                intranode_combine_us_delta(call.t_ready_ns, call.t_pushed_ns);
        }
        total_scratch[i] = agrs_trace_us_between(call.t_end_ns, call.t_kernel_start_ns);
        uint32_t already = 0;
        for (uint32_t p = 0; p < kIntranodeCombineTraceMaxPeers; ++p) {
            if (((call.already_ready_mask >> p) & 1ull) != 0ull) ++already;
        }
        already_scratch[i] = static_cast<double>(already);
    }
    std::sort(pushed_scratch, pushed_scratch + pushed_n);
    std::sort(ready_scratch, ready_scratch + ready_n);
    std::sort(total_scratch, total_scratch + n);
    std::sort(already_scratch, already_scratch + n);
    stats.pushed_samples = pushed_n;
    stats.ready_samples = ready_n;
    stats.pushed_us_median = agrs_trace_median_sorted(pushed_scratch, pushed_n);
    stats.pushed_us_p90 = agrs_trace_p90_sorted(pushed_scratch, pushed_n);
    stats.ready_after_push_us_median = agrs_trace_median_sorted(ready_scratch, ready_n);
    stats.ready_after_push_us_p90 = agrs_trace_p90_sorted(ready_scratch, ready_n);
    stats.ready_after_push_us_min = ready_n == 0 ? 0.0 : ready_scratch[0];
    stats.ready_after_push_us_max = ready_n == 0 ? 0.0 : ready_scratch[ready_n - 1];
    stats.kernel_total_us_median = agrs_trace_median_sorted(total_scratch, n);
    stats.peers_already_median = agrs_trace_median_sorted(already_scratch, n);
    *out = stats;
}

/* Render the arming line, exactly:
 *   INTRANODE_COMBINE_TRACE_ARMED rank=N slots=<n> calls_capacity=<n> blocks=<n>
 * slots is the record budget of the ring, calls_capacity the number of combine
 * invocations it covers at this block count, blocks the launched block count
 * (num_sms) the grouping uses. Returns the byte count (excluding the NUL) or -1
 * when the output does not fit. */
inline int intranode_combine_trace_format_armed(char* out, size_t cap, int32_t rank,
                                                uint32_t slots, uint32_t calls_capacity,
                                                uint32_t blocks) {
    if (out == nullptr || cap == 0) return -1;
    const int n = std::snprintf(
        out, cap, "INTRANODE_COMBINE_TRACE_ARMED rank=%d slots=%u calls_capacity=%u blocks=%u",
        static_cast<int>(rank), static_cast<unsigned>(slots),
        static_cast<unsigned>(calls_capacity), static_cast<unsigned>(blocks));
    if (n < 0 || static_cast<size_t>(n) >= cap) return -1;
    return n;
}

/* Render the explicit-off line, exactly:
 *   INTRANODE_COMBINE_TRACE_OFF rank=N reason="<why>"
 * Printed only when the switch was set to something (the default is unset and
 * stays silent, so an ordinary run gains no line), so a log can tell "the probe
 * was deliberately off" from "the probe was forgotten". */
inline int intranode_combine_trace_format_off(char* out, size_t cap, int32_t rank,
                                              const char* reason) {
    if (out == nullptr || cap == 0) return -1;
    const int n = std::snprintf(out, cap, "INTRANODE_COMBINE_TRACE_OFF rank=%d reason=\"%s\"",
                                static_cast<int>(rank), reason == nullptr ? "" : reason);
    if (n < 0 || static_cast<size_t>(n) >= cap) return -1;
    return n;
}

/* Render a value that has no sample as `na` instead of a misleading 0.00. */
inline void intranode_combine_fmt_opt(char* buf, size_t cap, double value, uint32_t samples) {
    if (samples == 0) {
        std::snprintf(buf, cap, "na");
    } else {
        std::snprintf(buf, cap, "%.2f", value);
    }
}

/* Render the summary line, exactly:
 *   INTRANODE_COMBINE_SUMMARY rank=N calls=<n> pushed_us_median=<x> p90=<x>
 *       ready_after_push_us_median=<x> p90=<x> min=<x> max=<x>
 *       kernel_total_us_median=<x> peers_already_at_first_poll_median=<x>
 * calls is the counter-inferred invocation count (all calls, possibly past the
 * ring capacity); every other figure is computed over the recorded calls. A
 * figure with no sample is printed as `na`, never as 0.00:
 *   pushed_*            no call had a sender sample
 *   ready_after_push_*  no call had both a publish and a ready sample
 * calls == 0 makes every figure `na` (the kernel never ran on this rank).
 * Returns the byte count (excluding the NUL) or -1 when the output does not fit. */
inline int intranode_combine_trace_format_summary(char* out, size_t cap, int32_t rank,
                                                 const IntranodeCombineTraceStats& stats) {
    if (out == nullptr || cap == 0) return -1;
    char pushed_med[32], pushed_p90[32], ready_med[32], ready_p90[32];
    char ready_min[32], ready_max[32], total_med[32], already[32];
    intranode_combine_fmt_opt(pushed_med, sizeof(pushed_med), stats.pushed_us_median,
                              stats.pushed_samples);
    intranode_combine_fmt_opt(pushed_p90, sizeof(pushed_p90), stats.pushed_us_p90,
                              stats.pushed_samples);
    intranode_combine_fmt_opt(ready_med, sizeof(ready_med), stats.ready_after_push_us_median,
                              stats.ready_samples);
    intranode_combine_fmt_opt(ready_p90, sizeof(ready_p90), stats.ready_after_push_us_p90,
                              stats.ready_samples);
    intranode_combine_fmt_opt(ready_min, sizeof(ready_min), stats.ready_after_push_us_min,
                              stats.ready_samples);
    intranode_combine_fmt_opt(ready_max, sizeof(ready_max), stats.ready_after_push_us_max,
                              stats.ready_samples);
    intranode_combine_fmt_opt(total_med, sizeof(total_med), stats.kernel_total_us_median,
                              stats.recorded);
    intranode_combine_fmt_opt(already, sizeof(already), stats.peers_already_median,
                              stats.recorded);
    const int n = std::snprintf(
        out, cap,
        "INTRANODE_COMBINE_SUMMARY rank=%d calls=%u pushed_us_median=%s p90=%s "
        "ready_after_push_us_median=%s p90=%s min=%s max=%s kernel_total_us_median=%s "
        "peers_already_at_first_poll_median=%s",
        static_cast<int>(rank), static_cast<unsigned>(stats.calls), pushed_med, pushed_p90,
        ready_med, ready_p90, ready_min, ready_max, total_med, already);
    if (n < 0 || static_cast<size_t>(n) >= cap) return -1;
    return n;
}

/* Render the per-peer lag line, exactly:
 *   INTRANODE_COMBINE_PEERLAG rank=N p0=<x> p1=<x> ... p7=<x>
 * lag_us[p] is the median of (peer_first_ns[p] - t_pushed_ns) over the calls in
 * which peer p was NOT already ready at the first poll; a negative value (or
 * p >= n_peers) means "no sample" and is printed as `na`. This is the same
 * question the AgRs PEERLAG line answers: is the wait one specific late peer or
 * is it spread over all of them. */
inline int intranode_combine_trace_format_peerlag(char* out, size_t cap, int32_t rank,
                                                  const double* lag_us, uint32_t n_peers) {
    if (out == nullptr || cap == 0 || lag_us == nullptr) return -1;
    const int n0 = std::snprintf(out, cap, "INTRANODE_COMBINE_PEERLAG rank=%d",
                                 static_cast<int>(rank));
    if (n0 < 0 || static_cast<size_t>(n0) >= cap) return -1;
    size_t used = static_cast<size_t>(n0);
    for (uint32_t p = 0; p < kIntranodeCombineTraceMaxPeers; ++p) {
        int m;
        if (p < n_peers && lag_us[p] >= 0.0) {
            m = std::snprintf(out + used, cap - used, " p%u=%.2f", p, lag_us[p]);
        } else {
            m = std::snprintf(out + used, cap - used, " p%u=na", p);
        }
        if (m < 0 || static_cast<size_t>(m) >= cap - used) return -1;
        used += static_cast<size_t>(m);
    }
    return static_cast<int>(used);
}

/* Render the overflow line, exactly:
 *   INTRANODE_COMBINE_TRACE_OVERFLOW rank=N records=<n> capacity=<n> calls=<n>
 * records is the raw counter (all appended block records, possibly past the
 * capacity), capacity the slot budget, calls the invocation count it implies.
 * Printed only when the counter passed the capacity, so a truncated run is named
 * rather than silently wrapped. */
inline int intranode_combine_trace_format_overflow(char* out, size_t cap, int32_t rank,
                                                   uint32_t records, uint32_t capacity,
                                                   uint32_t calls) {
    if (out == nullptr || cap == 0) return -1;
    const int n = std::snprintf(
        out, cap, "INTRANODE_COMBINE_TRACE_OVERFLOW rank=%d records=%u capacity=%u calls=%u",
        static_cast<int>(rank), static_cast<unsigned>(records),
        static_cast<unsigned>(capacity), static_cast<unsigned>(calls));
    if (n < 0 || static_cast<size_t>(n) >= cap) return -1;
    return n;
}

/* Render the malformed-group line, exactly:
 *   INTRANODE_COMBINE_TRACE_BADGROUP rank=N call=<k> records=<n> reason="<why>"
 * A group whose records do not describe exactly one launch of `blocks` blocks is
 * excluded from the statistics and named here: a torn group must never be
 * silently averaged in. */
inline int intranode_combine_trace_format_badgroup(char* out, size_t cap, int32_t rank,
                                                   uint32_t call, uint32_t records,
                                                   const char* reason) {
    if (out == nullptr || cap == 0) return -1;
    const int n = std::snprintf(
        out, cap, "INTRANODE_COMBINE_TRACE_BADGROUP rank=%d call=%u records=%u reason=\"%s\"",
        static_cast<int>(rank), static_cast<unsigned>(call), static_cast<unsigned>(records),
        reason == nullptr ? "" : reason);
    if (n < 0 || static_cast<size_t>(n) >= cap) return -1;
    return n;
}

/* Render the device-guard line, exactly:
 *   INTRANODE_COMBINE_TRACE_REJECT rank=N dropped=<n> reason="<why>"
 * `dropped` is the number of block records the traced kernel refused, `reason`
 * the last refusal code it hit (see kIntranodeCombineTraceReject*). Printed only
 * when the counter is non-zero, so a run that never trips a guard keeps the
 * historical stderr byte for byte, and a run that does trip one says which
 * bound was about to be exceeded instead of losing records silently. */
inline int intranode_combine_trace_format_reject(char* out, size_t cap, int32_t rank,
                                                 uint32_t dropped, uint32_t reject_code) {
    if (out == nullptr || cap == 0) return -1;
    const int n = std::snprintf(
        out, cap, "INTRANODE_COMBINE_TRACE_REJECT rank=%d dropped=%u reason=\"%s\"",
        static_cast<int>(rank), static_cast<unsigned>(dropped),
        intranode_combine_trace_reject_name(reject_code));
    if (n < 0 || static_cast<size_t>(n) >= cap) return -1;
    return n;
}

/* Render the launch-attribution line, exactly:
 *   INTRANODE_COMBINE_TRACE_LAUNCH_FAILED <file>:<line>: <cuda string>
 * Written by the traced host entry immediately after cudaLaunchKernelEx returns
 * (see intranode_trace.cu), so a fault inside combine_traced is attributed to
 * this kernel and never to a downstream synchronisation. `what` is the
 * "<file>:<line>" the launch site passes. */
inline int intranode_combine_trace_format_launch_failed(char* out, size_t cap, const char* what,
                                                        const char* cuda_string) {
    if (out == nullptr || cap == 0) return -1;
    const int n = std::snprintf(out, cap, "INTRANODE_COMBINE_TRACE_LAUNCH_FAILED %s: %s",
                                what == nullptr ? "?" : what,
                                cuda_string == nullptr ? "?" : cuda_string);
    if (n < 0 || static_cast<size_t>(n) >= cap) return -1;
    return n;
}

/* Render the pre-launch sticky-error line, exactly:
 *   INTRANODE_COMBINE_TRACE_PRELAUNCH_STICKY <file>:<line>: <cuda string>
 * The traced host entry clears and re-reads the sticky error before every launch.
 * A non-success value here means the device already held a fault from an EARLIER
 * kernel, so whatever the downstream sync reports afterwards is not this
 * combine's (a measured run could not tell the two apart). */
inline int intranode_combine_trace_format_prelaunch(char* out, size_t cap, const char* what,
                                                    const char* cuda_string) {
    if (out == nullptr || cap == 0) return -1;
    const int n = std::snprintf(out, cap, "INTRANODE_COMBINE_TRACE_PRELAUNCH_STICKY %s: %s",
                                what == nullptr ? "?" : what,
                                cuda_string == nullptr ? "?" : cuda_string);
    if (n < 0 || static_cast<size_t>(n) >= cap) return -1;
    return n;
}

} // namespace deep_ep_a1

#undef DS_INTRANODE_COMBINE_TRACE_HD

#endif /* DEEP_EP_INTRANODE_COMBINE_TRACE_H */
