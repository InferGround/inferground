#ifndef DEEP_EP_AGRS_TRACE_H
#define DEEP_EP_AGRS_TRACE_H
/* deep_ep_agrs_trace.h -- Stage-2 round-6 V6: device-side trace of the AgRs
 * combine wait (IG_AGRS_WAIT_TRACE, default off).
 *
 * WHY (round-6 V6b): the long cell's AgRs combine wait is a median ~106 us per
 * call (min ~12, p90 ~210, max ~525 over 43,989 calls x 8 ranks; lease
 * a measured run) and the wait starts only AFTER this rank published its
 * own partial. Three causes are still indistinguishable from the duration
 * alone:
 *
 *   (a) arrival skew -- peers really do publish at different times (their
 *       expert chains finish late), so the last publish is genuinely later;
 *   (b) observation/visibility delay -- a peer published long before we saw its
 *       flag (the release store or the acquire load is delayed);
 *   (c) launch/ordering delay of the reduce-scatter kernel itself -- our own
 *       poll loop starts late relative to the peers' publishes.
 *
 * The record therefore stores the ABSOLUTE instants (same GPU %globaltimer):
 *   t_kernel_start_ns  %globaltimer on thread 0 at the first statement of the
 *                      kernel body, i.e. the instant the RS kernel starts
 *   t_copy_done_ns     %globaltimer on thread 0 immediately AFTER the partial
 *                      copy + memory_fence() + the pre-flag __syncthreads(),
 *                      i.e. the instant the 64 KiB publish copy is complete and
 *                      fenced
 *   t_publish_ns       immediately AFTER thread 0's released rs_ready store,
 *                      i.e. the instant our own partial became visible
 *   wait_ns            t_ready_ns - t_enter_ns, where t_enter_ns is the
 *                      %globaltimer immediately before the peer wait starts
 *                      (as in the first version of this trace)
 *   t_ready_ns         %globaltimer at the block's all-peers-ready point, i.e.
 *                      thread 0's read immediately after the post-wait
 *                      __syncthreads() (the same instant the first version used
 *                      for wait_ns, so wait_us stays comparable with it; it is
 *                      a few hundred ns after thread 0's own last observation)
 *   peer_first_ns[p]   %globaltimer of the FIRST poll that saw peer p ready;
 *                      0 when peer p was already ready at our first poll (the
 *                      peer published before we started polling, so its lag is
 *                      not observable on this rank)
 *   already_ready_mask bit p set exactly when peer p was already ready at the
 *                      first poll, so the 0 in peer_first_ns[p] is
 *                      distinguishable from "never filled"
 *   work_ns            post-reduce %globaltimer minus t_ready_ns
 *   (last_ready_us_after_publish is derived on the host as
 *    t_ready_ns - t_publish_ns, which is the wait measured from the moment our
 *    own partial was visible; it differs from wait_us by the store + fence +
 *    barrier between t_publish_ns and t_enter_ns.)
 *
 * ROUND-6 SPLIT (the transport problem, answered separately from the expert
 * problem): before this version the trace could not say whether our own
 * publish path is cheap or expensive, so "we wait for a peer" could not be
 * separated from "every rank's publish is slow". The dump now derives, per call
 * and in aggregate:
 *   prep_us          (t_copy_done_ns - t_kernel_start_ns) / 1000: the 64 KiB
 *                    partial copy + the block-wide memory_fence()
 *                    (fence.acq_rel.sys) + the pre-flag __syncthreads()
 *   flag_us          (t_publish_ns - t_copy_done_ns) / 1000: thread 0's
 *                    released rs_ready store and the timestamp right after it
 *   kernel_total_us  (t_ready_ns - t_kernel_start_ns) / 1000: the whole traced
 *                    RS kernel from its first instruction to all peers ready
 * prep_us + flag_us is our own publish path (kernel start -> flag retires);
 * kernel_total_us - prep_us - flag_us is the peer wait inside the kernel, and
 * AGRS_TRACE_PUB keeps the per-call wait_after_publish (= last_ready_us_after_publish)
 * so the previous comparison stays valid.
 *
 * ENGINE-SIDE LAUNCH GAP (same switch, host side of the engine): the device
 * timestamps start only when the RS kernel starts, so they cannot see the
 * launch/queue delay between the local expert chain's last op (the ev_rowout
 * point in ig-ep-cli.rs) and the kernel. The engine therefore records one
 * timing-enabled CUDA event pair per layer -- the first at the ev_rowout point,
 * the second immediately before the RS kernel launch -- and reads the pair once
 * per decode step at the existing take point (after the logits readback drained
 * the stream; no new synchronisation, no per-layer D2H). It prints
 *   AGRS_TRACE_LAUNCH_GAP rank=N step_us_median=.. p90=.. min=.. max=..
 * per step and hands the run-wide median of those per-layer samples to the dump
 * (deep_ep_agrs_trace_note_launch_gap), which prints it as
 * launch_gap_us_median in AGRS_TRACE_ARRIVAL. When no engine sample reached the
 * dump (a pure C-ABI driver, or a run whose decode loop never ran) the field is
 * printed as `na`, never as a misleading 0.00. The engine opens the event pair
 * only when the same switch is armed and the AgRs carrier is active, so the
 * default path creates no event, allocates nothing and issues no extra call.
 *
 * What the new fields discriminate:
 *   - arrival skew      : with a comparable cross-rank clock, peers' own
 *                         t_publish_ns values differ by the same amount the lag
 *                         shows; per-peer lag ~= the peer's t_publish - ours.
 *   - visibility delay  : peers' t_publish_ns values are close to ours while
 *                         their peer_first_ns lag is large, and/or most peers
 *                         are already_ready at our first poll although we still
 *                         wait a long time for the last one.
 *   - launch delay      : already_ready_mask is all ones (or nearly) on the
 *                         ranks that report a long wait, i.e. everyone else had
 *                         published before this rank's kernel even polled.
 *   - our own publish   : prep_us + flag_us is large relative to the peer wait
 *                         on every rank => the transport cost is in the
 *                         publish path itself, not in waiting for a late peer.
 *   - our launch gap    : launch_gap_us_median is large => the queue/event
 *                         delay between the expert chain and the RS kernel is
 *                         the cost, and the kernel's own clock is not to blame.
 *   - genuine peer wait : prep_us + flag_us + launch_gap_us small while
 *                         publish_to_last_ready is large => we really do wait
 *                         for the last peer to publish (arrival skew).
 *
 * CROSS-RANK CLOCK COMPARABILITY (same switch): an absolute t_publish_ns is
 * only comparable across ranks if the per-GPU %globaltimer really is a common
 * timebase. The trace proves or disproves that with a tiny probe kernel: every
 * rank launches it on its own stream immediately after the same device-wide
 * intranode barrier (at buffer_sync, i.e. at startup), so the samples are taken
 * as simultaneously as the API can make them. Each probe writes
 * {seq, globaltimer_ns, clock64()} into HOST-MAPPED (zero-copy) memory; the
 * host writes its own samples to a per-rank file in the rendezvous directory
 * and the dump reads every rank's file, so one rank's log can state whether the
 * clocks agree. Output:
 *   AGRS_TRACE_XRANK_CLOCK rank=N globaltimer_ns=.. clock64=.. seq=..
 *   AGRS_TRACE_XRANK_CLOCK_VERDICT rank=N seq=k ranks_seen=<x>/<world>
 *       spread_us=.. clock64_spread_cycles=.. comparable=<yes|no|unknown>
 *       reason="..."
 * A spread within a few microseconds means absolute cross-rank comparison of
 * t_publish_ns is valid; hundreds of microseconds (or worse) means it is not,
 * and only durations and the already_ready mask may be compared.
 *
 * Slot k comes from an atomicAdd on the per-buffer counter, so slot k is the
 * k-th combine of the process (at 43 layers/step the first 43 slots are the
 * first decode forward). The writes are device-side into a preallocated ring:
 * nothing here is a host call, an allocation or a synchronisation, so the
 * kernels stay CUDA-graph safe. The ring is read back once, at process exit,
 * by deep_ep_agrs_trace_dump() (outside the graph).
 *
 * Timebase: %globaltimer is a free-running per-GPU NANOSECOND counter, so the
 * records and the printed us values need no clock-rate conversion at all.
 * (CUDA 13 removed the cudaDeviceProp clock-rate field, which the earlier
 * cycle-based version used to turn clock64() deltas into time.) The counter is
 * per-GPU: durations are comparable across ranks, and whether the absolute
 * values are comparable is exactly what AGRS_TRACE_XRANK_CLOCK measures.
 *
 * Pure arithmetic + stdio formatting only (no CUDA API), so this header is
 * includable by the CPU-only test and by the g++-built pure host unit test.
 */
#include <cstddef>
#include <cstdint>
#include <cstdio>

namespace deep_ep_a1 {

/* Ring capacity: 65536 slots * 120 B = 7.5 MiB + 8 B header. At 43 AgRs
 * combines per decode step this covers 1524 full decode steps -- more than the
 * 1024-step long cell's 43,989 combines -- so a full long-cell run is recorded
 * end to end (the earlier 8192-slot ring covered only the first ~190 steps,
 * which made `calls=` look like "one step" when the run was long). The counter
 * keeps counting past the capacity and the dump reports AGRS_TRACE_OVERFLOW
 * instead of silently wrapping the ring; to raise the cap for a longer run,
 * raise this constant (the allocation and the dump follow it, no other change).
 * The ring is one separate cudaMalloc (NOT part of the VMM staging region),
 * exactly as before. */
constexpr uint32_t kAgrsTraceRingSlots = 65536;
/* Default number of per-invocation lines printed by the dump. The summary is
 * always printed, whatever this cap is (0 prints the summary only). */
constexpr uint32_t kAgrsTraceDefaultLines = 200;
/* Hard ceiling of the IG_AGRS_WAIT_TRACE_LINES parse; anything above is
 * refused by name instead of being clamped. */
constexpr uint32_t kAgrsTraceMaxLines = 1000000;
/* Peers tracked by one record. The AgRs carrier is the R=1 decode lane of the
 * DP+EP path, where world <= 8 (the DeepEP intranode limit). If a world > 8
 * ever reached this code the extra peers would still be waited on but would
 * not be recorded (the dump reports only the first 8 slots). */
constexpr uint32_t kAgrsTraceMaxPeers = 8;
/* Cross-rank clock probe rounds: every round is one device barrier followed by
 * one probe kernel per rank, i.e. one "simultaneous launch" sample set. */
constexpr uint32_t kAgrsClockProbeRounds = 4;
/* Comparability classes of the cross-rank %globaltimer spread. A spread within
 * 5 us counts as comparable (the barrier release itself is worth a few us); a
 * spread of 100 us or more counts as unsynchronised. In between is reported as
 * inconclusive instead of being forced into either class. */
constexpr uint64_t kAgrsClockComparableSpreadNs = 5000;
constexpr uint64_t kAgrsClockNotComparableSpreadNs = 100000;

/* One recorded combine invocation. All instants are nanoseconds on the same
 * GPU's %globaltimer; wait/work are durations on one GPU (see the header note
 * on cross-rank comparability of absolute values). The three transport-side
 * instants (kernel start, copy done, publish) make our own publish path
 * measurable without any cross-rank clock. */
struct AgrsTraceRecord {
    uint64_t t_kernel_start_ns; /* %globaltimer at the first statement of the kernel body */
    uint64_t t_copy_done_ns;    /* after partial copy + memory_fence + pre-flag __syncthreads */
    uint64_t t_publish_ns;      /* %globaltimer immediately after the released store */
    uint64_t wait_ns;           /* t_ready_ns - t_enter_ns (as in the first version) */
    uint64_t t_ready_ns;        /* %globaltimer when the last peer was seen ready */
    uint64_t peer_first_ns[kAgrsTraceMaxPeers]; /* first ready poll per peer; 0 = already */
    uint64_t work_ns;           /* reduce complete - t_ready_ns */
    uint64_t already_ready_mask; /* bit p: peer p was ready at our first poll */
};

/* One sample of the cross-rank clock probe. `seq` is the round number (1..N),
 * assigned by the host before each launch, so lines from different ranks can be
 * aligned; `clock64_value` is the same-instant SM cycle counter, recorded only
 * as a control (cycle counters have no common origin across GPUs). */
struct AgrsClockProbeSample {
    uint64_t seq;
    uint64_t globaltimer_ns;
    uint64_t clock64_value;
};

/* The host-mapped (zero-copy) probe destination: one kernel per round writes
 * samples[seq - 1]. The host reads it directly, with no D2H copy. */
struct AgrsClockProbe {
    AgrsClockProbeSample samples[kAgrsClockProbeRounds];
};

/* The device ring. `count` is the per-buffer invocation counter incremented by
 * one atomicAdd per traced combine; slots beyond kAgrsTraceRingSlots are
 * dropped (the dump reports AGRS_TRACE_OVERFLOW). The host reads the whole
 * object with one cudaMemcpy at exit. */
struct AgrsTraceRing {
    uint32_t count;
    uint32_t pad;
    AgrsTraceRecord slots[kAgrsTraceRingSlots];
};

/* Strict parse of IG_AGRS_WAIT_TRACE: unset / empty keeps the shipped default
 * (off), only "0" and "1" are accepted, any other spelling is returned as -1
 * (the caller refuses it by name, never clamps). The same convention as
 * IG_EP_AGRS. */
inline int32_t agrs_wait_trace_parse(const char* value) {
    if (value == nullptr || value[0] == '\0') return 0;
    if (value[0] == '0' && value[1] == '\0') return 0;
    if (value[0] == '1' && value[1] == '\0') return 1;
    return -1;
}

/* Strict parse of IG_AGRS_WAIT_TRACE_LINES (the per-invocation line cap):
 * unset / empty keeps kAgrsTraceDefaultLines; only a canonical non-negative
 * decimal (no sign, no leading zero unless it is exactly "0", no whitespace,
 * no trailing junk) no larger than kAgrsTraceMaxLines is accepted; everything
 * else is returned as -1. */
inline int32_t agrs_wait_trace_lines_parse(const char* value) {
    if (value == nullptr || value[0] == '\0') {
        return static_cast<int32_t>(kAgrsTraceDefaultLines);
    }
    if (value[0] < '0' || value[0] > '9') return -1;
    if (value[0] == '0' && value[1] != '\0') return -1;
    uint64_t acc = 0;
    for (const char* p = value; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') return -1;
        acc = acc * 10u + static_cast<uint64_t>(*p - '0');
        if (acc > kAgrsTraceMaxLines) return -1;
    }
    return static_cast<int32_t>(acc);
}

/* Host-side statistics of one dump. `calls` is the raw counter (all
 * invocations, possibly past the ring capacity); `recorded` is the number of
 * slots the statistics were computed over (min(calls, capacity)). The
 * publish_to_ready_* block is the wait measured from t_publish_ns (the instant
 * our own partial became visible) instead of from t_enter_ns, and
 * peers_already_median is the median number of peers that were already ready at
 * our FIRST poll (popcount of already_ready_mask).
 *
 * The round-6 transport split lives in prep_us_median / flag_us_median /
 * kernel_total_us_median, all computed over the same recorded slots. The
 * engine-side launch gap is not a device record: the engine measures it with a
 * CUDA event pair per layer and hands the run-wide median to the dump before
 * this struct is rendered. `launch_gap_samples` is the number of per-layer
 * samples that median covers; 0 prints the field as `na` because no engine
 * measurement reached the dump (a pure C-ABI driver, or no decode step). */
struct AgrsTraceStats {
    uint32_t calls;
    uint32_t recorded;
    double wait_us_median;
    double wait_us_p90;
    double wait_us_min;
    double wait_us_max;
    double work_us_median;
    double publish_to_ready_us_median;
    double publish_to_ready_us_p90;
    double publish_to_ready_us_min;
    double publish_to_ready_us_max;
    double peers_already_median;
    double prep_us_median;
    double flag_us_median;
    double kernel_total_us_median;
    double launch_gap_us_median;
    uint32_t launch_gap_samples;
};

/* Nanoseconds -> microseconds. The device records %globaltimer nanoseconds
 * directly, so this division is the whole conversion: no SM clock rate is
 * involved and nothing here reads a device property. */
inline double agrs_trace_ns_to_us(uint64_t ns) {
    return static_cast<double>(ns) / 1.0e3;
}

/* Microseconds between two %globaltimer instants of ONE GPU. %globaltimer is
 * monotonic on a GPU, so a negative delta can only come from a corrupted or
 * uninitialised record; it is reported as 0.0 (never as a negative time) and the
 * field ordering in the record makes that visible to a reader. */
inline double agrs_trace_us_between(uint64_t later, uint64_t earlier) {
    return later >= earlier ? agrs_trace_ns_to_us(later - earlier) : 0.0;
}

/* Median of an ASCENDING sorted array: the middle element for an odd count,
 * the mean of the two middle elements for an even count. 0.0 for an empty
 * array. */
inline double agrs_trace_median_sorted(const double* sorted, uint32_t n) {
    if (sorted == nullptr || n == 0) return 0.0;
    if ((n & 1u) != 0u) return sorted[n / 2u];
    return 0.5 * (sorted[n / 2u - 1u] + sorted[n / 2u]);
}

/* 90th percentile of an ASCENDING sorted array, nearest-rank definition:
 * rank = ceil(0.9 * n) clamped to [1, n], value = sorted[rank - 1]. Inside
 * integer arithmetic so a boundary cannot move with floating-point rounding.
 * 0.0 for an empty array. */
inline double agrs_trace_p90_sorted(const double* sorted, uint32_t n) {
    if (sorted == nullptr || n == 0) return 0.0;
    uint64_t rank = (9ull * static_cast<uint64_t>(n) + 9ull) / 10ull; /* ceil(9n/10) */
    if (rank < 1ull) rank = 1ull;
    if (rank > static_cast<uint64_t>(n)) rank = static_cast<uint64_t>(n);
    return sorted[static_cast<uint32_t>(rank - 1ull)];
}

/* Render one per-invocation line, exactly:
 *   AGRS_TRACE_PUB rank=N idx=k t_publish_ns=<ns> wait_us=<x.xx> work_us=<x.xx>
 *       last_ready_us_after_publish=<x.xx> already_ready_mask=0x<hex>
 *       prep_us=<x.xx> flag_us=<x.xx> kernel_total_us=<x.xx>
 * t_publish_ns is the raw %globaltimer value of the instant our partial became
 * visible; wait_us is the recorded wait_ns (t_ready - t_enter) divided by 1000;
 * last_ready_us_after_publish is (t_ready_ns - t_publish_ns) / 1000 and is
 * therefore the SAME wait measured from the publish; already_ready_mask is the
 * bitmask of peers that were already ready at our first poll. prep_us is
 * (t_copy_done - t_kernel_start)/1000, flag_us is (t_publish - t_copy_done)/1000
 * (our own publish path: partial copy + fence + barrier, then the released flag
 * store) and kernel_total_us is (t_ready - t_kernel_start)/1000. All existing
 * field names and their order are unchanged; the three new fields are appended
 * so every previous comparison still reads the same prefix. Returns the number
 * of bytes written (excluding the NUL) or -1 when the output does not fit. */
inline int agrs_trace_format_record(char* out, size_t cap, int32_t rank, uint32_t idx,
                                    const AgrsTraceRecord& record) {
    if (out == nullptr || cap == 0) return -1;
    const int n = std::snprintf(
        out, cap,
        "AGRS_TRACE_PUB rank=%d idx=%u t_publish_ns=%llu wait_us=%.2f work_us=%.2f "
        "last_ready_us_after_publish=%.2f already_ready_mask=0x%llx "
        "prep_us=%.2f flag_us=%.2f kernel_total_us=%.2f",
        static_cast<int>(rank), static_cast<unsigned>(idx),
        static_cast<unsigned long long>(record.t_publish_ns),
        agrs_trace_ns_to_us(record.wait_ns), agrs_trace_ns_to_us(record.work_ns),
        agrs_trace_ns_to_us(record.t_ready_ns - record.t_publish_ns),
        static_cast<unsigned long long>(record.already_ready_mask),
        agrs_trace_us_between(record.t_copy_done_ns, record.t_kernel_start_ns),
        agrs_trace_us_between(record.t_publish_ns, record.t_copy_done_ns),
        agrs_trace_us_between(record.t_ready_ns, record.t_kernel_start_ns));
    if (n < 0 || static_cast<size_t>(n) >= cap) return -1;
    return n;
}

/* Render the summary line, exactly:
 *   AGRS_TRACE_SUMMARY rank=N calls=<n> wait_us_median=<x> wait_us_p90=<x>
 *       wait_us_min=<x> wait_us_max=<x> work_us_median=<x>
 * The timebase is stated once by AGRS_TRACE_CLOCK (source=globaltimer ns=1).
 * Returns the number of bytes written (excluding the NUL) or -1 when the
 * output does not fit. */
inline int agrs_trace_format_summary(char* out, size_t cap, int32_t rank,
                                     const AgrsTraceStats& stats) {
    if (out == nullptr || cap == 0) return -1;
    const int n = std::snprintf(
        out, cap,
        "AGRS_TRACE_SUMMARY rank=%d calls=%u wait_us_median=%.2f wait_us_p90=%.2f "
        "wait_us_min=%.2f wait_us_max=%.2f work_us_median=%.2f",
        static_cast<int>(rank), static_cast<unsigned>(stats.calls), stats.wait_us_median,
        stats.wait_us_p90, stats.wait_us_min, stats.wait_us_max, stats.work_us_median);
    if (n < 0 || static_cast<size_t>(n) >= cap) return -1;
    return n;
}

/* Render the arrival aggregate, exactly:
 *   AGRS_TRACE_ARRIVAL rank=N calls=<n>
 *       publish_to_last_ready_us_median=<x> p90=<x> min=<x> max=<x>
 *       peers_already_at_first_poll_median=<x>
 *       prep_us_median=<x> flag_us_median=<x> kernel_total_us_median=<x>
 *       launch_gap_us_median=<x|na>
 * calls is the raw invocation counter; the four wait figures are computed over
 * the recorded slots from (t_ready_ns - t_publish_ns); peers_already_at_first_poll
 * is the median number of peers whose already_ready bit was set at our first
 * poll (0 = we always polled before any peer published, world = every peer was
 * already visible at our first poll). The four appended figures are the
 * transport split: prep_us_median/flag_us_median/kernel_total_us_median over
 * the same recorded slots, and launch_gap_us_median is the engine-measured
 * run-wide median of (expert chain end -> just before the RS kernel launch).
 * launch_gap_us_median is `na` when no engine sample reached the dump
 * (launch_gap_samples == 0), never 0.00 -- a C-ABI-only driver cannot measure
 * it, and printing 0.00 would claim a zero launch gap.
 * Returns the number of bytes written (excluding the NUL) or -1 when the output
 * does not fit. */
inline int agrs_trace_format_arrival(char* out, size_t cap, int32_t rank,
                                     const AgrsTraceStats& stats) {
    if (out == nullptr || cap == 0) return -1;
    char launch_gap[32];
    if (stats.launch_gap_samples == 0) {
        std::snprintf(launch_gap, sizeof(launch_gap), "na");
    } else {
        std::snprintf(launch_gap, sizeof(launch_gap), "%.2f", stats.launch_gap_us_median);
    }
    const int n = std::snprintf(
        out, cap,
        "AGRS_TRACE_ARRIVAL rank=%d calls=%u publish_to_last_ready_us_median=%.2f p90=%.2f "
        "min=%.2f max=%.2f peers_already_at_first_poll_median=%.2f prep_us_median=%.2f "
        "flag_us_median=%.2f kernel_total_us_median=%.2f launch_gap_us_median=%s",
        static_cast<int>(rank), static_cast<unsigned>(stats.calls),
        stats.publish_to_ready_us_median, stats.publish_to_ready_us_p90,
        stats.publish_to_ready_us_min, stats.publish_to_ready_us_max,
        stats.peers_already_median, stats.prep_us_median, stats.flag_us_median,
        stats.kernel_total_us_median, launch_gap);
    if (n < 0 || static_cast<size_t>(n) >= cap) return -1;
    return n;
}

/* Render the per-peer lag line, exactly:
 *   AGRS_TRACE_PEERLAG rank=N p0=<x> p1=<x> ... p7=<x>
 * lag_us[p] is the median of (peer_first_ns[p] - t_publish_ns) over the calls
 * in which peer p was NOT already ready at our first poll; a negative value (or
 * p >= n_peers) means "no sample" and is printed as `na` -- a peer that was
 * always already ready has no observable lag on this rank, and reporting 0.00
 * would claim it was published at the same instant. */
inline int agrs_trace_format_peerlag(char* out, size_t cap, int32_t rank, const double* lag_us,
                                     uint32_t n_peers) {
    if (out == nullptr || cap == 0 || lag_us == nullptr) return -1;
    const int n0 = std::snprintf(out, cap, "AGRS_TRACE_PEERLAG rank=%d", static_cast<int>(rank));
    if (n0 < 0 || static_cast<size_t>(n0) >= cap) return -1;
    size_t used = static_cast<size_t>(n0);
    for (uint32_t p = 0; p < kAgrsTraceMaxPeers; ++p) {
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

/* Render the line that reports how many per-invocation lines the cap hid (the
 * summary still covers every recorded slot). */
inline int agrs_trace_format_elided(char* out, size_t cap, int32_t rank, uint32_t printed,
                                    uint32_t recorded) {
    if (out == nullptr || cap == 0) return -1;
    const int n = std::snprintf(out, cap, "AGRS_TRACE_ELIDED rank=%d printed=%u recorded=%u",
                                static_cast<int>(rank), static_cast<unsigned>(printed),
                                static_cast<unsigned>(recorded));
    if (n < 0 || static_cast<size_t>(n) >= cap) return -1;
    return n;
}

/* Render the line that reports a counter past the ring capacity (the recorded
 * statistics then cover only the first kAgrsTraceRingSlots combines). */
inline int agrs_trace_format_overflow(char* out, size_t cap, int32_t rank, uint32_t calls) {
    if (out == nullptr || cap == 0) return -1;
    const int n = std::snprintf(out, cap, "AGRS_TRACE_OVERFLOW rank=%d calls=%u capacity=%u",
                                static_cast<int>(rank), static_cast<unsigned>(calls),
                                static_cast<unsigned>(kAgrsTraceRingSlots));
    if (n < 0 || static_cast<size_t>(n) >= cap) return -1;
    return n;
}

/* Render one cross-rank clock sample, exactly:
 *   AGRS_TRACE_XRANK_CLOCK rank=N globaltimer_ns=<ns> clock64=<cycles> seq=<k>
 * The dump prints this line for its own rank and WRITES THE SAME LINE to
 * <rendezvous_dir>/agrs_clock_rank<N>.txt, so the cross-rank comparison (and a
 * manual post-mortem) reads the identical format. */
inline int agrs_trace_format_xrank_clock(char* out, size_t cap, int32_t rank,
                                         const AgrsClockProbeSample& sample) {
    if (out == nullptr || cap == 0) return -1;
    const int n = std::snprintf(out, cap,
                                "AGRS_TRACE_XRANK_CLOCK rank=%d globaltimer_ns=%llu clock64=%llu "
                                "seq=%u",
                                static_cast<int>(rank),
                                static_cast<unsigned long long>(sample.globaltimer_ns),
                                static_cast<unsigned long long>(sample.clock64_value),
                                static_cast<unsigned>(sample.seq));
    if (n < 0 || static_cast<size_t>(n) >= cap) return -1;
    return n;
}

/* Strict parse of one AGRS_TRACE_XRANK_CLOCK line (the per-rank file format):
 * exactly the four fields, no trailing junk (trailing whitespace is allowed),
 * seq in [1, kAgrsClockProbeRounds] so a stale or truncated file cannot be
 * mistaken for a current sample. Returns 1 on success, 0 otherwise. */
inline int32_t agrs_trace_parse_xrank_clock(const char* line, int32_t* rank,
                                            AgrsClockProbeSample* sample) {
    if (line == nullptr || rank == nullptr || sample == nullptr) return 0;
    int r = 0;
    unsigned long long gt = 0;
    unsigned long long clk = 0;
    unsigned s = 0;
    int consumed = 0;
    const int n = std::sscanf(line,
                              "AGRS_TRACE_XRANK_CLOCK rank=%d globaltimer_ns=%llu clock64=%llu "
                              "seq=%u%n",
                              &r, &gt, &clk, &s, &consumed);
    if (n != 4 || consumed <= 0) return 0;
    const char* tail = line + consumed;
    while (*tail == ' ' || *tail == '\t' || *tail == '\r' || *tail == '\n') ++tail;
    if (*tail != '\0') return 0;
    if (r < 0 || s == 0 || s > kAgrsClockProbeRounds) return 0;
    *rank = r;
    sample->seq = s;
    sample->globaltimer_ns = gt;
    sample->clock64_value = clk;
    return 1;
}

/* Cross-rank comparability class of one simultaneous-launch round. */
enum AgrsClockClass {
    AGRS_CLOCK_INSUFFICIENT = 0,   /* fewer than two ranks reported a sample */
    AGRS_CLOCK_COMPARABLE = 1,     /* spread <= kAgrsClockComparableSpreadNs */
    AGRS_CLOCK_INCONCLUSIVE = 2,   /* between the two thresholds */
    AGRS_CLOCK_NOT_COMPARABLE = 3, /* spread >= kAgrsClockNotComparableSpreadNs */
};

/* Classify one round. ranks_seen is the number of ranks whose sample for this
 * round was read; spread_ns is max(globaltimer_ns) - min(globaltimer_ns) over
 * those ranks. Pure arithmetic, so the CPU test pins the thresholds. */
inline int32_t agrs_clock_classify(uint32_t ranks_seen, uint64_t spread_ns) {
    if (ranks_seen < 2) return AGRS_CLOCK_INSUFFICIENT;
    if (spread_ns <= kAgrsClockComparableSpreadNs) return AGRS_CLOCK_COMPARABLE;
    if (spread_ns >= kAgrsClockNotComparableSpreadNs) return AGRS_CLOCK_NOT_COMPARABLE;
    return AGRS_CLOCK_INCONCLUSIVE;
}

/* Short machine token of a class (printed as comparable=<token>). */
inline const char* agrs_clock_class_token(int32_t cls) {
    switch (cls) {
        case AGRS_CLOCK_COMPARABLE: return "yes";
        case AGRS_CLOCK_NOT_COMPARABLE: return "no";
        case AGRS_CLOCK_INCONCLUSIVE: return "unknown";
        default: return "unknown";
    }
}

/* Human-readable statement of what the class means for the per-call timestamps,
 * quoted in AGRS_TRACE_XRANK_CLOCK_VERDICT reason="...". */
inline const char* agrs_clock_class_reason(int32_t cls) {
    switch (cls) {
        case AGRS_CLOCK_COMPARABLE:
            return "globaltimer spread within a few us across ranks: absolute t_publish_ns is comparable";
        case AGRS_CLOCK_INCONCLUSIVE:
            return "globaltimer spread between 5 and 100 us: cross-rank absolute comparison is unsafe";
        case AGRS_CLOCK_NOT_COMPARABLE:
            return "globaltimer spread >= 100 us: globaltimer is NOT a common timebase, compare durations only";
        default:
            return "fewer than two ranks reported a probe sample: cross-rank comparison impossible";
    }
}

/* Render one round's verdict, exactly:
 *   AGRS_TRACE_XRANK_CLOCK_VERDICT rank=N seq=k ranks_seen=<x>/<world>
 *       spread_us=<x.xx|na> clock64_spread_cycles=<n> comparable=<yes|no|unknown>
 *       reason="..."
 * spread_us is `na` when fewer than two ranks are visible (there is nothing to
 * spread). clock64_spread_cycles is the same spread over the control cycle
 * counter; it has no common origin across GPUs and is reported only so a reader
 * can see the two counters disagree. */
inline int agrs_trace_format_xrank_verdict(char* out, size_t cap, int32_t rank, uint32_t seq,
                                           uint32_t ranks_seen, uint32_t world, uint64_t spread_ns,
                                           uint64_t clock64_spread, int32_t cls) {
    if (out == nullptr || cap == 0) return -1;
    char spread[32];
    if (ranks_seen < 2) {
        std::snprintf(spread, sizeof(spread), "na");
    } else {
        std::snprintf(spread, sizeof(spread), "%.2f", agrs_trace_ns_to_us(spread_ns));
    }
    const int n = std::snprintf(
        out, cap,
        "AGRS_TRACE_XRANK_CLOCK_VERDICT rank=%d seq=%u ranks_seen=%u/%u spread_us=%s "
        "clock64_spread_cycles=%llu comparable=%s reason=\"%s\"",
        static_cast<int>(rank), static_cast<unsigned>(seq), static_cast<unsigned>(ranks_seen),
        static_cast<unsigned>(world), spread,
        static_cast<unsigned long long>(clock64_spread), agrs_clock_class_token(cls),
        agrs_clock_class_reason(cls));
    if (n < 0 || static_cast<size_t>(n) >= cap) return -1;
    return n;
}

} // namespace deep_ep_a1

#endif /* DEEP_EP_AGRS_TRACE_H */
