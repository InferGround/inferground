/* deep_ep_intranode_combine_trace_test.cpp -- pure-host unit test for the
 * Stage-2 round-6 trace of the VENDORED DeepEP intranode::combine
 * (deep_ep_intranode_combine_trace.h, IG_INTRANODE_COMBINE_TRACE).
 *
 * No CUDA, no device, no DeepEP headers: built with g++ by
 * scripts/dsv4/intranode-combine-trace-check.sh. It pins the arithmetic the dump
 * depends on, so the GPU run only has to produce records:
 *   - strict IG_INTRANODE_COMBINE_TRACE parsing (unset/empty = off, only 0/1,
 *     everything else refused with -1, never clamped);
 *   - the record layout (88 B, 8-byte aligned) and the ring / capacity
 *     arithmetic (calls the slot budget covers at a given block count);
 *   - the per-call reduction over the num_blocks block records of ONE launch:
 *     min start, max sender publish, max receiver ready, max end, per-peer max
 *     first observation, AND of the already-ready masks, and the refusal of a
 *     torn / duplicated / incomplete group;
 *   - the signed ready_after_push delta (a peer set that was already visible
 *     before our own publish makes it negative, and that must NOT be clamped);
 *   - the exact INTRANODE_COMBINE_SUMMARY / ..._TRACE_ARMED / ..._TRACE_OFF /
 *     ..._PEERLAG / ..._TRACE_OVERFLOW / ..._TRACE_BADGROUP strings, including
 *     every `na` degenerate case;
 *   - the median / p90 definitions reused from the AgRs trace, on a group whose
 *     values are known by hand.
 *
 * Exit code 0 and the final line "INTRANODE_COMBINE_TRACE_CPU_OK" mean every
 * check passed.
 *
 * English-only code.
 */
#include <cstdio>
#include <cstring>
#include <string>

#include "deep_ep_intranode_combine_trace.h"

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool condition, const char* what) {
    ++g_checks;
    if (condition) {
        printf("  ok   %s\n", what);
    } else {
        ++g_failures;
        printf("  FAIL %s\n", what);
    }
}

void test_parse() {
    printf("[switch parse]\n");
    using deep_ep_a1::intranode_combine_trace_parse;
    check(intranode_combine_trace_parse(nullptr) == 0, "unset IG_INTRANODE_COMBINE_TRACE -> off");
    check(intranode_combine_trace_parse("") == 0, "empty IG_INTRANODE_COMBINE_TRACE -> off");
    check(intranode_combine_trace_parse("0") == 0, "IG_INTRANODE_COMBINE_TRACE=0 -> off");
    check(intranode_combine_trace_parse("1") == 1, "IG_INTRANODE_COMBINE_TRACE=1 -> armed");
    check(intranode_combine_trace_parse("2") == -1
              && intranode_combine_trace_parse("-1") == -1
              && intranode_combine_trace_parse("01") == -1
              && intranode_combine_trace_parse(" 1") == -1
              && intranode_combine_trace_parse("1 ") == -1
              && intranode_combine_trace_parse("1\n") == -1
              && intranode_combine_trace_parse("true") == -1
              && intranode_combine_trace_parse("yes") == -1,
          "any other IG_INTRANODE_COMBINE_TRACE value is refused (-1, never clamped)");
}

void test_layout() {
    printf("[layout / capacity]\n");
    check(sizeof(deep_ep_a1::IntranodeCombineTraceRecord) == 120,
          "record is 120 B (4 instants + 8 peer instants + mask + 4 u32)");
    check((sizeof(deep_ep_a1::IntranodeCombineTraceRecord) % 8) == 0,
          "record stays 8-byte aligned so the device store is one 120 B blob");
    check(sizeof(deep_ep_a1::IntranodeCombineTraceRing)
              == sizeof(deep_ep_a1::IntranodeCombineTraceRing::slots) + 16,
          "ring is the 16 B header (count/capacity/dropped/reject) plus the slot array");
    using deep_ep_a1::intranode_combine_calls_capacity;
    check(intranode_combine_calls_capacity(20) == 13107,
          "20 blocks cover 13107 calls (262144 slots / 20)");
    check(intranode_combine_calls_capacity(8) == 32768, "8 blocks cover 32768 calls");
    check(intranode_combine_calls_capacity(0) == 0 && intranode_combine_calls_capacity(-2) == 0
              && intranode_combine_calls_capacity(4096) == 0,
          "a non-launchable block count collapses to 0 instead of dividing by zero");
    check(deep_ep_a1::kIntranodeCombineTraceMaxPeers == 8,
          "peer cap is the DeepEP intranode limit (8)");
}

/* A measured run: the FIRST traced call faulted and the ring was the
 * only thing the traced kernel wrote that the shipped one did not. These are the
 * device-side guards that keep that store inside the allocation, pinned here as
 * pure predicates because they are what the kernel executes. A case that used to
 * be an out-of-bounds store candidate is now a named rejection. */
void test_bounds() {
    printf("[bounds: ring slot / capacity / peers / group]\n");
    using namespace deep_ep_a1;
    const uint32_t slots = kIntranodeCombineTraceRingSlots;

    /* capacity predicate: the exact array bound, so slot < capacity => slot < slots */
    check(intranode_combine_trace_capacity_ok(1), "capacity 1 is usable");
    check(intranode_combine_trace_capacity_ok(slots), "capacity == kSlots is usable");
    check(!intranode_combine_trace_capacity_ok(0),
          "capacity 0 (a zeroed/never-written header) is refused");
    check(!intranode_combine_trace_capacity_ok(slots + 1),
          "capacity past the real array is refused (the header is not trusted)");
    check(!intranode_combine_trace_capacity_ok(0xffffffffu),
          "a garbage 0xffffffff capacity is refused");

    /* slot predicate: the write decision of the traced kernel */
    check(intranode_combine_trace_slot_ok(0, slots), "slot 0 with a full budget is written");
    check(intranode_combine_trace_slot_ok(slots - 1, slots),
          "the LAST slot of the budget is written");
    check(!intranode_combine_trace_slot_ok(slots, slots),
          "slot == capacity is DROPPED (ring at capacity: no write past the array)");
    check(!intranode_combine_trace_slot_ok(slots + 1, slots),
          "slot == capacity + 1 is dropped");
    check(!intranode_combine_trace_slot_ok(0xffffffffu, slots),
          "slot 0xffffffff (a wrapped/garbage counter) is dropped");
    check(!intranode_combine_trace_slot_ok(0, 0),
          "any slot with a zero capacity is dropped (never a divide/relax)");
    check(!intranode_combine_trace_slot_ok(4, 4), "slot == a small capacity is dropped");
    check(intranode_combine_trace_slot_ok(3, 4), "slot < a small capacity is written");

    /* stored-records clamp: what the dump is allowed to read back */
    check(intranode_combine_trace_stored_records(0, slots) == 0, "an empty ring stores 0");
    check(intranode_combine_trace_stored_records(40, slots) == 40, "below capacity: as counted");
    check(intranode_combine_trace_stored_records(slots, slots) == slots,
          "at capacity: exactly the budget");
    check(intranode_combine_trace_stored_records(slots + 7, slots) == slots,
          "past capacity: clamped to the budget, never read past the array");
    check(intranode_combine_trace_stored_records(40, 0) == 0,
          "a zero/garbage capacity makes the dump read NOTHING instead of 40 records");

    /* peer predicate: world and the record's fixed 8-entry array */
    check(intranode_combine_trace_peer_ok(0, 8) && intranode_combine_trace_peer_ok(7, 8),
          "peers 0..7 are usable in a world of 8");
    check(!intranode_combine_trace_peer_ok(8, 8),
          "peer 8 does not exist in a world of 8 (no read past peer_first_ns[7])");
    check(!intranode_combine_trace_peer_ok(255, 8),
          "peer index 255 is refused, not masked (no read past peer_first_ns[7])");
    check(!intranode_combine_trace_peer_ok(255, 256),
          "peer 255 is refused even in a world that claims 256 ranks");
    check(!intranode_combine_trace_peer_ok(0, 0), "world 0 has no peers");

    /* reject codes: every guard has a stable, printable name */
    check(std::string(intranode_combine_trace_reject_name(kIntranodeCombineTraceRejectNone))
              == "none"
              && std::string(intranode_combine_trace_reject_name(
                     kIntranodeCombineTraceRejectCapacity)).find("capacity") == 0
              && std::string(intranode_combine_trace_reject_name(
                     kIntranodeCombineTraceRejectSlot)).find("slot") == 0
              && std::string(intranode_combine_trace_reject_name(
                     kIntranodeCombineTraceRejectBlockId)).find("block") == 0
              && std::string(intranode_combine_trace_reject_name(
                     kIntranodeCombineTraceRejectPeers)).find("world") == 0
              && std::string(intranode_combine_trace_reject_name(12345)) == "unknown",
          "each reject code renders a stable reason string");
}

/* One synthetic launch: 4 blocks, block 0/2 senders, block 1/3 receivers, the
 * receiver of block 1 saw peers 0..3 at the given instants and peer 1 was
 * already ready at its first poll. */
void fill_group(deep_ep_a1::IntranodeCombineTraceRecord* r, uint64_t start,
                uint64_t push0, uint64_t push2, uint64_t ready1, uint64_t ready3,
                uint64_t end, uint64_t mask1, uint64_t mask3) {
    std::memset(r, 0, sizeof(*r) * 4);
    r[0].block_id = 0;
    r[1].block_id = 1;
    r[2].block_id = 2;
    r[3].block_id = 3;
    for (int i = 0; i < 4; ++i) {
        r[i].num_blocks = 4;
        r[i].t_kernel_start_ns = start;
        r[i].t_end_ns = end;
        r[i].role = (i % 2) == 0 ? deep_ep_a1::kIntranodeCombineRoleSender
                                 : deep_ep_a1::kIntranodeCombineRoleReceiver;
    }
    r[0].t_pushed_ns = push0;
    r[2].t_pushed_ns = push2;
    r[1].t_ready_ns = ready1;
    r[3].t_ready_ns = ready3;
    r[1].already_ready_mask = mask1;
    r[3].already_ready_mask = mask3;
}

/* Group validation with adversarial records: the dump slices the ring into
 * `blocks`-sized groups and must reject anything the traced kernel could not have
 * written, including a group of valid-looking records from a DIFFERENT launch. */
void test_group_guards() {
    printf("[group guards: block ids, num_blocks, roles]\n");
    using namespace deep_ep_a1;
    IntranodeCombineTraceRecord r[4];
    fill_group(r, 1000, 2000, 3000, 9000, 8000, 12000, 0x2ull, 0x2ull);
    IntranodeCombineCall call = {};
    check(intranode_combine_reduce_call(r, 4, 4, 4, &call),
          "the reference group reduces when the launch is the expected 4 blocks");
    check(!intranode_combine_reduce_call(r, 4, 4, 20, &call),
          "a 4-record group is refused when the host launched 20 blocks");
    check(!intranode_combine_reduce_call(r, 4, 4, 0, &call), "expected_blocks == 0 is refused");
    check(!intranode_combine_reduce_call(r, 4, 4, kIntranodeCombineTraceMaxBlocks + 1, &call),
          "expected_blocks past the sanity bound is refused");

    IntranodeCombineTraceRecord a[4];
    std::memcpy(a, r, sizeof(a));
    a[2].block_id = 3; /* duplicate of a[3] */
    check(!intranode_combine_reduce_call(a, 4, 4, 4, &call), "a duplicated block id is refused");
    std::memcpy(a, r, sizeof(a));
    a[3].block_id = 4; /* >= n */
    check(!intranode_combine_reduce_call(a, 4, 4, 4, &call),
          "block_id >= num_blocks is refused (never used as a shift/index)");
    std::memcpy(a, r, sizeof(a));
    a[3].block_id = 0xffffffffu;
    check(!intranode_combine_reduce_call(a, 4, 4, 4, &call),
          "a garbage 0xffffffff block id is refused");
    std::memcpy(a, r, sizeof(a));
    a[1].role = 7;
    check(!intranode_combine_reduce_call(a, 4, 4, 4, &call), "an unknown role is refused");
    std::memcpy(a, r, sizeof(a));
    a[0].num_blocks = 16; /* a different launch with the same group size */
    check(!intranode_combine_reduce_call(a, 4, 4, 4, &call),
          "a record whose num_blocks is not the launched grid is refused");
    std::memcpy(a, r, sizeof(a));
    a[0].num_blocks = 0xffffffffu;
    check(!intranode_combine_reduce_call(a, 4, 4, 4, &call), "a garbage num_blocks is refused");

    /* A record claiming more ranks than the record's peer array can hold: the
     * peer instant loop reads only peer_first_ns[0..7], so such a group is
     * refused instead of clamping silently. */
    std::memcpy(a, r, sizeof(a));
    check(!intranode_combine_reduce_call(a, 4, 9, 4, &call),
          "a world past the 8-entry peer array is refused");
    check(intranode_combine_reduce_call(a, 4, 8, 4, &call), "a world of 8 is accepted");
}

void test_reduce() {
    printf("[per-call reduction]\n");
    using namespace deep_ep_a1;
    IntranodeCombineTraceRecord r[4];
    /* start 1000, publish completes at 3000 (block 2), ready completes at 9000
     * (block 3), end 12000. Block 1 saw peer 0 at 5000 and peer 2 at 7000; block
     * 3 saw peer 0 at 4500 and peer 2 at 7500. */
    fill_group(r, 1000, 2000, 3000, 9000, 8000, 12000, 0x2ull, 0x2ull);
    r[1].peer_first_ns[0] = 5000;
    r[1].peer_first_ns[2] = 7000;
    r[3].peer_first_ns[0] = 4500;
    r[3].peer_first_ns[2] = 7500;
    IntranodeCombineCall call = {};
    check(intranode_combine_reduce_call(r, 4, 4, 4, &call), "a complete 4-block group reduces");
    check(call.t_kernel_start_ns == 1000, "start = min over blocks");
    check(call.has_pushed && call.t_pushed_ns == 3000, "publish = max over sender blocks only");
    check(call.has_ready && call.t_ready_ns == 9000, "ready = max over receiver blocks only");
    check(call.t_end_ns == 12000, "end = max over all blocks");
    check(call.peer_first_ns[0] == 5000 && call.peer_first_ns[2] == 7500,
          "per-peer first observation = max over channels (peer fully visible)");
    check(call.already_ready_mask == 0x2ull,
          "already-ready mask is ANDed over receiver blocks (bit 1 only)");
    check(call.blocks == 4, "the call remembers how many blocks it covers");

    /* Torn groups must be refused, never averaged in. */
    IntranodeCombineCall bad = {};
    IntranodeCombineTraceRecord dup[4];
    std::memcpy(dup, r, sizeof(dup));
    dup[3].block_id = 2;
    check(!intranode_combine_reduce_call(dup, 4, 4, 4, &bad), "a duplicated block id is refused");
    IntranodeCombineTraceRecord shortg[4];
    std::memcpy(shortg, r, sizeof(shortg));
    shortg[2].num_blocks = 20;
    check(!intranode_combine_reduce_call(shortg, 4, 4, 4, &bad),
          "a record from another launch (num_blocks mismatch) is refused");
    check(!intranode_combine_reduce_call(r, 0, 4, 4, &bad), "an empty group is refused");
    IntranodeCombineTraceRecord senders_only[2];
    std::memset(senders_only, 0, sizeof(senders_only));
    senders_only[0].block_id = 0;
    senders_only[1].block_id = 1;
    senders_only[0].num_blocks = 2;
    senders_only[1].num_blocks = 2;
    senders_only[0].role = kIntranodeCombineRoleSender;
    senders_only[1].role = kIntranodeCombineRoleSender;
    check(!intranode_combine_reduce_call(senders_only, 2, 4, 2, &bad),
          "a group with no receiver block is refused (no ready sample exists)");
    /* Out-of-world peer bits never inflate the popcount. */
    std::memcpy(dup, r, sizeof(dup));
    dup[1].already_ready_mask = 0xffull;
    dup[3].already_ready_mask = 0xffull;
    check(intranode_combine_reduce_call(dup, 4, 2, 4, &bad) && bad.already_ready_mask == 0x3ull,
          "world=2 clears the non-existent peer bits of the AND identity");
}

void test_stats() {
    printf("[statistics]\n");
    using namespace deep_ep_a1;
    /* Three calls with hand-computed values:
     *   call 0: start 0, push 4000, ready 10000, end 20000 -> push 4, wait 6, total 20
     *   call 1: start 0, push 6000, ready 8000,  end 20000 -> push 6, wait 2, total 20
     *   call 2: start 0, push 10000, ready 7000, end 30000 -> push 10, wait -3, total 30
     * peers already: 0, 2, 8 -> median 2, p90 8 (nearest rank ceil(0.9*3)=3). */
    IntranodeCombineCall calls[3] = {};
    calls[0].t_kernel_start_ns = 0;
    calls[0].t_pushed_ns = 4000;
    calls[0].t_ready_ns = 10000;
    calls[0].t_end_ns = 20000;
    calls[0].has_pushed = calls[0].has_ready = true;
    calls[1].t_pushed_ns = 6000;
    calls[1].t_ready_ns = 8000;
    calls[1].t_end_ns = 20000;
    calls[1].has_pushed = calls[1].has_ready = true;
    calls[2].t_pushed_ns = 10000;
    calls[2].t_ready_ns = 7000;
    calls[2].t_end_ns = 30000;
    calls[2].has_pushed = calls[2].has_ready = true;
    calls[0].already_ready_mask = 0x0ull;
    calls[1].already_ready_mask = 0x3ull;
    calls[2].already_ready_mask = 0xffull;
    double pushed[3], ready[3], total[3], already[3];
    IntranodeCombineTraceStats stats = {};
    intranode_combine_trace_stats(calls, 3, &stats, pushed, ready, total, already);
    check(stats.pushed_samples == 3 && stats.ready_samples == 3,
          "three publish and three wait samples");
    check(stats.pushed_us_median == 6.0, "pushed median = 6.00 us (4, 6, 10)");
    check(stats.pushed_us_p90 == 10.0, "pushed p90 = 10.00 us (nearest rank)");
    check(stats.ready_after_push_us_median == 2.0, "wait median = 2.00 us (6, 2, -3)");
    check(stats.ready_after_push_us_min == -3.0 && stats.ready_after_push_us_max == 6.0,
          "wait min/max keep the sign: a publish-bound call reports -3.00 us");
    check(stats.kernel_total_us_median == 20.0, "kernel total median = 20.00 us (20, 20, 30)");
    check(stats.peers_already_median == 2.0, "peers already median = 2 (0, 2, 8)");

    /* A call with no publish sample still contributes its kernel total and its
     * already count, but no pushed / wait sample. */
    calls[0].has_pushed = false;
    intranode_combine_trace_stats(calls, 3, &stats, pushed, ready, total, already);
    check(stats.pushed_samples == 2 && stats.ready_samples == 2,
          "calls without a publish sample drop out of the pushed/wait statistics");
    check(stats.kernel_total_us_median == 20.0, "they still count for the kernel total");

    IntranodeCombineTraceStats empty = {};
    intranode_combine_trace_stats(nullptr, 0, &empty, pushed, ready, total, already);
    check(empty.recorded == 0 && empty.pushed_samples == 0 && empty.ready_samples == 0,
          "no recorded call yields zero samples instead of reading past the array");
}

void test_format() {
    printf("[line formats]\n");
    using namespace deep_ep_a1;
    char line[512];
    int n = intranode_combine_trace_format_armed(line, sizeof(line), 3, 262144, 13107, 20);
    check(n > 0
              && std::string(line)
                     == "INTRANODE_COMBINE_TRACE_ARMED rank=3 slots=262144 "
                        "calls_capacity=13107 blocks=20",
          "arming line is frozen");
    n = intranode_combine_trace_format_off(line, sizeof(line), 3, "IG_INTRANODE_COMBINE_TRACE=0");
    check(n > 0
              && std::string(line)
                     == "INTRANODE_COMBINE_TRACE_OFF rank=3 "
                        "reason=\"IG_INTRANODE_COMBINE_TRACE=0\"",
          "explicit-off line is frozen and quotes its reason");
    n = intranode_combine_trace_format_overflow(line, sizeof(line), 3, 262400, 262144, 13120);
    check(n > 0
              && std::string(line)
                     == "INTRANODE_COMBINE_TRACE_OVERFLOW rank=3 records=262400 "
                        "capacity=262144 calls=13120",
          "overflow is named, never silently wrapped");
    n = intranode_combine_trace_format_badgroup(line, sizeof(line), 3, 7, 20, "num_blocks mismatch");
    check(n > 0
              && std::string(line)
                     == "INTRANODE_COMBINE_TRACE_BADGROUP rank=3 call=7 records=20 "
                        "reason=\"num_blocks mismatch\"",
          "a malformed group is named with its call index");
    n = intranode_combine_trace_format_reject(line, sizeof(line), 3, 5,
                                              kIntranodeCombineTraceRejectSlot);
    check(n > 0
              && std::string(line) == "INTRANODE_COMBINE_TRACE_REJECT rank=3 dropped=5 "
                                      "reason=\"slot-past-capacity\"",
          "a refused record names the guard it hit, so a lost call is never silent");
    /* The launch attribution the round-6 fix adds: a fault inside the traced
     * kernel is named by the launch itself, with its compile site. */
    n = intranode_combine_trace_format_launch_failed(line, sizeof(line),
                                                    "intranode_trace.cu:712",
                                                    "unspecified launch failure");
    check(n > 0
              && std::string(line)
                     == "INTRANODE_COMBINE_TRACE_LAUNCH_FAILED intranode_trace.cu:712: "
                        "unspecified launch failure",
          "a traced-launch fault is attributed to this kernel with its file:line");
    n = intranode_combine_trace_format_prelaunch(line, sizeof(line), "intranode_trace.cu:640",
                                                 "an illegal instruction was encountered");
    check(n > 0
              && std::string(line)
                     == "INTRANODE_COMBINE_TRACE_PRELAUNCH_STICKY intranode_trace.cu:640: "
                        "an illegal instruction was encountered",
          "a sticky error from an EARLIER kernel is named as pre-launch, not blamed here");
    const double lag[4] = {1.5, -1.0, 2.25, -1.0};
    n = intranode_combine_trace_format_peerlag(line, sizeof(line), 3, lag, 3);
    check(n > 0
              && std::string(line) == "INTRANODE_COMBINE_PEERLAG rank=3 p0=1.50 p1=na p2=2.25 "
                                      "p3=na p4=na p5=na p6=na p7=na",
          "peerlag prints `na` for a peer that was always already ready");
    /* The summary with every sample present. */
    IntranodeCombineTraceStats stats = {};
    stats.calls = 13107;
    stats.recorded = 13107;
    stats.blocks = 20;
    stats.pushed_samples = 13107;
    stats.ready_samples = 13107;
    stats.pushed_us_median = 3.25;
    stats.pushed_us_p90 = 5.5;
    stats.ready_after_push_us_median = 96.75;
    stats.ready_after_push_us_p90 = 145.0;
    stats.ready_after_push_us_min = -1.25;
    stats.ready_after_push_us_max = 210.5;
    stats.kernel_total_us_median = 101.5;
    stats.peers_already_median = 6.0;
    n = intranode_combine_trace_format_summary(line, sizeof(line), 3, stats);
    check(n > 0
              && std::string(line)
                     == "INTRANODE_COMBINE_SUMMARY rank=3 calls=13107 "
                        "pushed_us_median=3.25 p90=5.50 ready_after_push_us_median=96.75 "
                        "p90=145.00 min=-1.25 max=210.50 kernel_total_us_median=101.50 "
                        "peers_already_at_first_poll_median=6.00",
          "summary line carries the frozen INTRANODE_COMBINE_SUMMARY format");
    /* The summary with no sample at all: every figure `na`, calls still numeric,
     * so a "the kernel never ran here" run cannot be read as 0.00 us. */
    IntranodeCombineTraceStats none = {};
    n = intranode_combine_trace_format_summary(line, sizeof(line), 3, none);
    check(n > 0
              && std::string(line)
                     == "INTRANODE_COMBINE_SUMMARY rank=3 calls=0 pushed_us_median=na p90=na "
                        "ready_after_push_us_median=na p90=na min=na max=na "
                        "kernel_total_us_median=na peers_already_at_first_poll_median=na",
          "an empty dump prints `na` for every figure instead of a misleading 0.00");
    /* A run with calls but no publish sample (sender blocks never reported). */
    IntranodeCombineTraceStats noready = {};
    noready.calls = 5;
    noready.recorded = 5;
    noready.kernel_total_us_median = 88.0;
    noready.peers_already_median = 8.0;
    n = intranode_combine_trace_format_summary(line, sizeof(line), 3, noready);
    check(n > 0
              && std::string(line) == "INTRANODE_COMBINE_SUMMARY rank=3 calls=5 "
                                      "pushed_us_median=na p90=na ready_after_push_us_median=na "
                                      "p90=na min=na max=na kernel_total_us_median=88.00 "
                                      "peers_already_at_first_poll_median=8.00",
          "a call set without a publish sample keeps the totals and prints `na` for the split");
    check(intranode_combine_trace_format_summary(nullptr, sizeof(line), 3, stats) == -1
              && intranode_combine_trace_format_summary(line, 4, 3, stats) == -1,
          "a null buffer or a too-small buffer is refused (-1), never truncated");
}

} // namespace

int main() {
    printf("deep_ep intranode combine trace pure host test\n");
    test_parse();
    test_layout();
    test_bounds();
    test_group_guards();
    test_reduce();
    test_stats();
    test_format();
    printf("checks=%d failures=%d\n", g_checks, g_failures);
    if (g_failures == 0) {
        printf("INTRANODE_COMBINE_TRACE_CPU_OK\n");
        return 0;
    }
    printf("INTRANODE_COMBINE_TRACE_CPU_FAIL\n");
    return 1;
}
