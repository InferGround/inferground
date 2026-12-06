/* deep_ep_a1_cpu_test.cpp -- CPU-only stub test for the DeepEP A1 adapter.
 *
 * Exercises the parts of the ABI that must be correct before any GPU is
 * involved: argument validation and error-code paths, the NVL buffer size hint
 * (cross-checked against the upstream Config), the host-container layout
 * arithmetic, the peer handshake framing over a socketpair, and the routing /
 * combine dtype conversions. It performs no CUDA work beyond an optional
 * cudaGetDeviceCount probe, so it runs on a CPU-only build host.
 *
 * Exit code 0 and the final line "A1_CPU_OK" mean every check passed.
 */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/socket.h>
#include <unistd.h>
#include <vector>

#include "deep_ep_agrs.h"
#include "deep_ep_cabi.h"
#include "deep_ep_deterministic.h"
#include "deep_ep_intranode_combine_trace.h"
#include "deep_ep_glue.h"
#include "deep_ep_host_container.h"

#include "configs.cuh"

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

bool status_is(deep_ep_status actual, deep_ep_status expected, const char* what) {
    ++g_checks;
    if (actual == expected) {
        printf("  ok   %s (status=%d)\n", what, static_cast<int>(actual));
        return true;
    }
    ++g_failures;
    printf("  FAIL %s (got=%d want=%d, last_error=%s)\n", what, static_cast<int>(actual),
           static_cast<int>(expected), deep_ep_last_error());
    return false;
}

void test_version_and_error() {
    printf("[version/error]\n");
    check(std::strstr(deep_ep_version(), "9af0e0d0e74f3577af1979c9b9e1ac2cad0104ee") != nullptr,
          "version carries the pinned upstream commit");
    check(std::strstr(deep_ep_version(), "dsv4-cabi-a1") != nullptr, "version carries adapter tag");
    std::string before = deep_ep_last_error();
    check(!before.empty(), "last_error is non-empty at startup");
    (void)deep_ep_nvl_size_hint(3, 4096, 20, 6, 256, nullptr);
    check(std::strcmp(deep_ep_last_error(), "ok") != 0, "last_error is updated after a failure");
}

/* Independent reimplementation of upstream Config::get_nvl_buffer_size_hint
 * (v1.2.1, DISABLE_NVSHMEM). Deliberately duplicated here so the test checks
 * the ABI wrapper's parameter handling against a second source of truth. */
size_t reference_nvl_bytes(int32_t num_ranks, int32_t hidden, int32_t num_sms, int32_t send_tokens,
                           int32_t recv_tokens) {
    constexpr int kNumMaxTopK = 128;
    constexpr int kNumMaxScales = 128;
    const int32_t num_rdma_ranks = num_ranks / NUM_MAX_NVL_PEERS > 1 ? num_ranks / NUM_MAX_NVL_PEERS : 1;
    const int32_t num_nvl_ranks = num_ranks < NUM_MAX_NVL_PEERS ? num_ranks : NUM_MAX_NVL_PEERS;
    const int32_t num_channels = num_sms / 2;
    (void)send_tokens;
    const size_t hidden_bytes = static_cast<size_t>(hidden) * sizeof(nv_bfloat16);
    size_t bytes = 0;
    bytes += static_cast<size_t>(num_channels) * num_nvl_ranks * (2 * num_rdma_ranks + 3)
             * sizeof(int);
    bytes += static_cast<size_t>(num_channels) * num_nvl_ranks * recv_tokens * hidden_bytes;
    bytes += static_cast<size_t>(num_channels) * num_nvl_ranks * recv_tokens * kNumMaxTopK
             * sizeof(int64_t);
    bytes += static_cast<size_t>(num_channels) * num_nvl_ranks * recv_tokens * kNumMaxTopK
             * sizeof(float);
    bytes += static_cast<size_t>(num_channels) * num_nvl_ranks * recv_tokens * kNumMaxScales
             * sizeof(float);
    return ((bytes + 127) / 128) * 128;
}

void test_nvl_size_hint() {
    printf("[nvl size hint]\n");
    const int32_t ranks_list[] = {2, 4, 8};
    const int32_t hidden_list[] = {2048, 4096, 7168};
    const int32_t sms_list[] = {16, 20};
    for (int32_t ranks : ranks_list) {
        for (int32_t hidden : hidden_list) {
            for (int32_t sms : sms_list) {
                int64_t got = -1;
                deep_ep_status st = deep_ep_nvl_size_hint(ranks, hidden, sms, 6, 256, &got);
                const int64_t want = static_cast<int64_t>(
                    reference_nvl_bytes(ranks, hidden, sms, 6, 256));
                char label[160];
                snprintf(label, sizeof(label), "hint ranks=%d hidden=%d sms=%d matches upstream",
                         ranks, hidden, sms);
                check(st == DEEP_EP_OK && got == want, label);
            }
        }
    }
    int64_t unused = 0;
    status_is(deep_ep_nvl_size_hint(3, 4096, 20, 6, 256, &unused), DEEP_EP_ERR_UNSUPPORTED_RANKS,
              "rejects num_ranks=3");
    status_is(deep_ep_nvl_size_hint(2, 4097, 20, 6, 256, &unused), DEEP_EP_ERR_UNSUPPORTED_HIDDEN,
              "rejects hidden not multiple of 8");
    status_is(deep_ep_nvl_size_hint(2, 4096, 21, 6, 256, &unused), DEEP_EP_ERR_INVALID_ARG,
              "rejects odd num_sms");
    status_is(deep_ep_nvl_size_hint(2, 4096, 20, 6, 6, &unused), DEEP_EP_ERR_INVALID_ARG,
              "rejects send >= recv tokens");
    status_is(deep_ep_nvl_size_hint(2, 4096, 20, 6, 256, nullptr), DEEP_EP_ERR_INVALID_ARG,
              "rejects null out pointer");
}

void test_host_layout() {
    printf("[host container layout]\n");
    using deep_ep_a1::align_up;
    using deep_ep_a1::host_layout;
    check(align_up(0, 128) == 0, "align_up(0,128)");
    check(align_up(1, 128) == 128, "align_up(1,128)");
    check(align_up(128, 128) == 128, "align_up(128,128)");
    check(align_up(129, 128) == 256, "align_up(129,128)");

    const auto layout = host_layout(0);
    check(layout.barrier_signal_bytes == NUM_MAX_NVL_PEERS * sizeof(int),
          "barrier signal bytes");
    check(layout.buffer_ptr_bytes == NUM_MAX_NVL_PEERS * sizeof(void*), "buffer ptr bytes");
    check(layout.barrier_signal_ptr_bytes == NUM_MAX_NVL_PEERS * sizeof(int*),
          "barrier signal ptr bytes");
    check(layout.total_bytes == layout.barrier_signal_bytes + layout.buffer_ptr_bytes
                                     + layout.barrier_signal_ptr_bytes,
          "total bytes sums the metadata region");

    const auto sized = host_layout(1024 * 1024);
    check(sized.barrier_signal_offset == 1024 * 1024, "barrier signal offset");
    check(sized.buffer_ptrs_gpu_offset == 1024 * 1024 + sized.barrier_signal_bytes,
          "buffer ptrs gpu offset");
    check(sized.barrier_signal_ptrs_gpu_offset
              == sized.buffer_ptrs_gpu_offset + sized.buffer_ptr_bytes,
          "barrier signal ptrs gpu offset");
}

void test_handshake_framing() {
    printf("[peer handshake framing]\n");
    check(deep_ep_a1::host_handshake_msg_size() == 16,
          "handshake message is 16 bytes (rank, pid, fd, switch flags)");
    int fds[2] = {-1, -1};
    check(socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0, "socketpair created");
    if (fds[0] < 0) return;
    check(deep_ep_a1::host_handshake_send(fds[0], 7, 4242, 99, DEEP_EP_FLAG_AGRS), "handshake send");
    int rank = -1;
    int32_t pid = 0;
    int fd = -1;
    int32_t flags = 0;
    check(deep_ep_a1::host_handshake_recv(fds[1], &rank, &pid, &fd, &flags), "handshake recv");
    check(rank == 7 && pid == 4242 && fd == 99, "handshake round-trips identity fields");
    check(flags == DEEP_EP_FLAG_AGRS, "handshake carries the IG_EP_AGRS switch bit");
    /* Negative: a peer with a different switch word is detectable, which is
     * what lets exchange() refuse the split matrix instead of deadlocking. */
    check(deep_ep_a1::host_handshake_send(fds[0], 3, 5, 6, 0), "mismatch handshake send");
    int rank2 = -1;
    int32_t pid2 = 0;
    int fd2 = -1;
    int32_t flags2 = 0;
    check(deep_ep_a1::host_handshake_recv(fds[1], &rank2, &pid2, &fd2, &flags2),
          "mismatch handshake recv");
    check(flags2 != DEEP_EP_FLAG_AGRS && rank2 == 3, "split switch word is observable");
    close(fds[0]);
    close(fds[1]);
}

/* Stage-1.4 S4-lite-EP3 W2: AgRs layout arithmetic and the reduction-order
 * equivalence evidence (W1 B4 / R3). Pure host, no device. */
void test_agrs_layout_and_order() {
    printf("[AgRs layout / reduction order]\n");
    using deep_ep_a1::agrs_layout;
    using deep_ep_a1::agrs_owner_rank;
    using deep_ep_a1::agrs_reduce_order;

    const auto l = agrs_layout(8, 4096, 6);
    check(l.ag_x_off == 80, "flags block is 8 + 8*8 = 72 bytes, 16-byte aligned to 80");
    check(l.ag_ids_off == 80 + 65536, "all-gather rows are world * hidden * 2 bytes");
    check(l.ag_w_off == l.ag_ids_off + 8 * 8 * 6, "id sideband is world * topk * 8 bytes");
    check(l.rs_off == 66192, "reduce-scatter rows start after the 4-byte weight sideband");
    check(l.total_bytes == 131728, "one staging set is 131728 B (~129 KiB)");
    check(l.total_bytes == l.rs_off + 2ull * 8 * 4096, "total sums AG + sideband + RS + flags");

    /* Ownership: the AgRs contribution test must be the same predicate as the
     * DeepEP dispatch mask (contiguous e / experts_per_rank). */
    int mismatches = 0;
    for (uint32_t e = 0; e < 256; ++e) {
        for (uint32_t r = 0; r < 8; ++r) {
            const bool deepep = e >= r * 32 && e < (r + 1) * 32;
            const bool agrs = agrs_owner_rank(e, 256, 8) == r;
            if (deepep != agrs) ++mismatches;
        }
    }
    check(mismatches == 0, "AgRs owner test equals the DeepEP is_token_in_rank mask (8 x 256)");

    /* Reduction order: ascending source rank over the ranks that own at least
     * one expert of the token -- the same list upstream combine builds from
     * send_head >= 0 (intranode.cu:784-792). */
    const uint32_t token_a[6] = {9, 1393, 12, 18990, 200, 77};
    const uint32_t token_b[6] = {0, 1, 2, 3, 4, 5};
    const uint32_t token_c[6] = {255, 255, 31, 32, 33, 34};
    for (const uint32_t* token : {token_a, token_b, token_c}) {
        uint32_t contrib[8] = {};
        uint32_t deepep_order[8] = {};
        uint32_t deepep_n = 0;
        for (int j = 0; j < 6; ++j) {
            contrib[agrs_owner_rank(token[j], 256, 8)] += 1;
        }
        for (uint32_t r = 0; r < 8; ++r) {
            /* upstream: topk_ranks ascending, only ranks the token was sent to */
            if (contrib[r] > 0) deepep_order[deepep_n++] = r;
        }
        uint32_t agrs_order[8] = {};
        const uint32_t agrs_n = agrs_reduce_order(contrib, 8, agrs_order);
        bool same = agrs_n == deepep_n;
        for (uint32_t i = 0; same && i < agrs_n; ++i) same = agrs_order[i] == deepep_order[i];
        check(same, "AgRs reduce order equals the DeepEP combine topk_ranks order");
    }

    /* Accumulation order, bit for bit: both sides walk the contributing ranks
     * ascending with a single fp32 accumulator; a skip vs an explicit +0 only
     * differs for a negative-zero running total, which the last check pins. */
    const float partials[8] = {1.5f, -2.25f, 3.125f, 0.0f, -0.0f, 7.75f, -1.0f, 0.5f};
    const uint32_t contrib2[8] = {1, 1, 0, 0, 1, 1, 0, 1};
    float deepep_sum = 0.0f;
    for (uint32_t r = 0; r < 8; ++r) {
        if (contrib2[r] > 0) deepep_sum += partials[r];
    }
    float agrs_sum = 0.0f;
    uint32_t order2[8] = {};
    const uint32_t n2 = agrs_reduce_order(contrib2, 8, order2);
    for (uint32_t i = 0; i < n2; ++i) agrs_sum += partials[order2[i]];
    check(std::memcmp(&deepep_sum, &agrs_sum, sizeof(float)) == 0,
          "single-accumulator sums are bit-identical (order-equivalence, R3)");

    /* Skip vs explicit +0.0 is exact (W1 B3): the accumulator starts at +0.0
     * (bias is null) and no addition sequence can turn it into -0.0, so adding
     * a non-contributing rank as +0.0 is bit-identical to skipping it. The
     * reduce kernel skips for speed; this pins the equivalence. */
    const float partials3[8] = {1.5f, -2.25f, -0.0f, 0.0f, -0.0f, 7.75f, -1.0f, 0.5f};
    const uint32_t contrib3[8] = {1, 1, 0, 0, 0, 1, 0, 1};
    float skip_sum = 0.0f;
    for (uint32_t r = 0; r < 8; ++r) {
        if (contrib3[r] > 0) skip_sum += partials3[r];
    }
    float zero_sum = 0.0f;
    for (uint32_t r = 0; r < 8; ++r) {
        zero_sum += contrib3[r] > 0 ? partials3[r] : 0.0f;
    }
    check(std::memcmp(&skip_sum, &zero_sum, sizeof(float)) == 0,
          "skip vs explicit +0.0 on a non-contributing rank is bit-identical (B3)");

    /* Stage-1.4 S4-lite-EP3 W2b phase table: the switch is resolved per call
     * width, so a prefill chunk can never be routed into the R=1 carrier and the
     * unset default can never be routed anywhere but the vendored DeepEP path.
     * The C ABI and the engine marker both read this predicate. */
    check(!deep_ep_a1::agrs_phase_is_decode(false, 1),
          "phase: IG_EP_AGRS unset -> DeepEP even at n_tok=1 (default off)");
    check(!deep_ep_a1::agrs_phase_is_decode(false, 64),
          "phase: IG_EP_AGRS unset -> DeepEP at a prefill width");
    check(deep_ep_a1::agrs_phase_is_decode(true, 1),
          "phase: IG_EP_AGRS=1 at n_tok=1 -> AgRs (decode)");
    check(!deep_ep_a1::agrs_phase_is_decode(true, 64),
          "phase: IG_EP_AGRS=1 at n_tok=64 -> DeepEP prefill, not clamped");
    check(!deep_ep_a1::agrs_phase_is_decode(true, 0),
          "phase: IG_EP_AGRS=1 at n_tok=0 stays out of the carrier");
    check(deep_ep_a1::agrs_phase_code(false, 1) == 0
              && deep_ep_a1::agrs_phase_code(true, 1) == 1
              && deep_ep_a1::agrs_phase_code(true, 64) == 0,
          "phase: integer ABI form agrees with the boolean predicate");
}

void test_agrs_wait_trace() {
    printf("[AgRs combine wait trace]\n");
    using deep_ep_a1::agrs_wait_trace_lines_parse;
    using deep_ep_a1::agrs_wait_trace_parse;

    /* Stage-2 round-6 V6: IG_AGRS_WAIT_TRACE is strict 0/1 and defaults off, so
     * an arm that does not name it allocates no ring and launches the shipped
     * kernel; every other spelling is refused by the C ABI (never clamped). */
    check(agrs_wait_trace_parse(nullptr) == 0 && agrs_wait_trace_parse("") == 0
              && agrs_wait_trace_parse("0") == 0,
          "IG_AGRS_WAIT_TRACE unset/empty/0 -> shipped path");
    check(agrs_wait_trace_parse("1") == 1, "IG_AGRS_WAIT_TRACE=1 arms the trace");
    check(agrs_wait_trace_parse("2") == -1 && agrs_wait_trace_parse("01") == -1
              && agrs_wait_trace_parse(" 1") == -1 && agrs_wait_trace_parse("1 ") == -1
              && agrs_wait_trace_parse("true") == -1,
          "any other IG_AGRS_WAIT_TRACE value is refused (never clamped)");
    check(agrs_wait_trace_lines_parse(nullptr) == 200
              && agrs_wait_trace_lines_parse("") == 200
              && agrs_wait_trace_lines_parse("0") == 0
              && agrs_wait_trace_lines_parse("200") == 200,
          "IG_AGRS_WAIT_TRACE_LINES defaults to 200 and parses canonical decimals");
    check(agrs_wait_trace_lines_parse("-1") == -1 && agrs_wait_trace_lines_parse("+1") == -1
              && agrs_wait_trace_lines_parse("01") == -1
              && agrs_wait_trace_lines_parse("1 ") == -1
              && agrs_wait_trace_lines_parse("1000001") == -1,
          "non-canonical or over-ceiling line caps are refused");

    /* The exact strings the lease log will carry are locked here, so the A1 CPU
     * gate covers the dump format as well as the switch. */
    deep_ep_a1::AgrsTraceRecord record = {};
    record.t_kernel_start_ns = 123456789000ull;
    record.t_copy_done_ns = record.t_kernel_start_ns + 12340; /* prep = 12.34 us */
    record.t_publish_ns = record.t_copy_done_ns + 670;       /* flag = 0.67 us */
    record.wait_ns = 80000;                          /* 80.00 us from t_enter */
    record.t_ready_ns = record.t_publish_ns + 80010; /* 80.01 us from publish */
    record.work_ns = 2500;                           /* 2.50 us */
    record.already_ready_mask = 0x81ull;
    char line[512];
    const int n = deep_ep_a1::agrs_trace_format_record(line, sizeof(line), 3, 7, record);
    check(n > 0
              && std::string(line)
                     == "AGRS_TRACE_PUB rank=3 idx=7 t_publish_ns=123456802010 wait_us=80.00 "
                        "work_us=2.50 last_ready_us_after_publish=80.01 "
                        "already_ready_mask=0x81 prep_us=12.34 flag_us=0.67 "
                        "kernel_total_us=93.02",
          "record line carries the frozen AGRS_TRACE_PUB format (existing prefix + split)");
    deep_ep_a1::AgrsTraceStats stats = {};
    stats.calls = 8192;
    stats.recorded = 8192;
    stats.wait_us_median = 80.0;
    stats.wait_us_p90 = 160.0;
    stats.wait_us_min = 0.5;
    stats.wait_us_max = 200.0;
    stats.work_us_median = 2.5;
    stats.publish_to_ready_us_median = 106.25;
    stats.publish_to_ready_us_p90 = 210.0;
    stats.publish_to_ready_us_min = 12.0;
    stats.publish_to_ready_us_max = 525.0;
    stats.peers_already_median = 3.0;
    stats.prep_us_median = 12.34;
    stats.flag_us_median = 0.67;
    stats.kernel_total_us_median = 93.02;
    stats.launch_gap_us_median = 4.25;
    stats.launch_gap_samples = 43;
    const int m = deep_ep_a1::agrs_trace_format_summary(line, sizeof(line), 3, stats);
    check(m > 0
              && std::string(line)
                     == "AGRS_TRACE_SUMMARY rank=3 calls=8192 wait_us_median=80.00 "
                        "wait_us_p90=160.00 wait_us_min=0.50 wait_us_max=200.00 "
                        "work_us_median=2.50",
          "summary line carries the frozen AGRS_TRACE_SUMMARY format");
    const int a = deep_ep_a1::agrs_trace_format_arrival(line, sizeof(line), 3, stats);
    check(a > 0
              && std::string(line)
                     == "AGRS_TRACE_ARRIVAL rank=3 calls=8192 "
                        "publish_to_last_ready_us_median=106.25 p90=210.00 min=12.00 "
                        "max=525.00 peers_already_at_first_poll_median=3.00 "
                        "prep_us_median=12.34 flag_us_median=0.67 "
                        "kernel_total_us_median=93.02 launch_gap_us_median=4.25",
          "arrival aggregate carries the frozen AGRS_TRACE_ARRIVAL format + round-6 split");
    deep_ep_a1::AgrsClockProbeSample sample = {};
    sample.seq = 2;
    sample.globaltimer_ns = 1234567890123ull;
    sample.clock64_value = 987654321ull;
    const int x = deep_ep_a1::agrs_trace_format_xrank_clock(line, sizeof(line), 3, sample);
    check(x > 0
              && std::string(line)
                     == "AGRS_TRACE_XRANK_CLOCK rank=3 globaltimer_ns=1234567890123 "
                        "clock64=987654321 seq=2",
          "cross-rank probe line carries the frozen AGRS_TRACE_XRANK_CLOCK format");
    check(deep_ep_a1::agrs_clock_classify(8, 4000) == deep_ep_a1::AGRS_CLOCK_COMPARABLE
              && deep_ep_a1::agrs_clock_classify(8, 250000)
                     == deep_ep_a1::AGRS_CLOCK_NOT_COMPARABLE
              && deep_ep_a1::agrs_clock_classify(1, 0) == deep_ep_a1::AGRS_CLOCK_INSUFFICIENT,
          "clock comparability classifies 4 us as comparable, 250 us as not, one rank as "
          "insufficient");
    const double wait_sorted[4] = {1.0, 2.0, 3.0, 10.0};
    check(deep_ep_a1::agrs_trace_median_sorted(wait_sorted, 4) == 2.5
              && deep_ep_a1::agrs_trace_p90_sorted(wait_sorted, 4) == 10.0,
          "median = mean of the two middle values; p90 = nearest rank");
    check(deep_ep_a1::agrs_trace_median_sorted(nullptr, 0) == 0.0
              && deep_ep_a1::agrs_trace_p90_sorted(nullptr, 0) == 0.0,
          "empty statistics return 0.0 instead of reading past the array");
}

/* Stage-2 round-6: the vendored intranode::combine trace (short lane). The A1 CPU
 * gate covers the switch, the per-call reduction and the exact dump strings, so a
 * GPU lease only has to produce records. */
void test_intranode_combine_trace() {
    printf("[intranode combine trace]\n");
    using namespace deep_ep_a1;
    check(intranode_combine_trace_parse(nullptr) == 0
              && intranode_combine_trace_parse("") == 0
              && intranode_combine_trace_parse("0") == 0,
          "IG_INTRANODE_COMBINE_TRACE unset/empty/0 -> shipped vendored path");
    check(intranode_combine_trace_parse("1") == 1, "IG_INTRANODE_COMBINE_TRACE=1 arms the trace");
    check(intranode_combine_trace_parse("2") == -1 && intranode_combine_trace_parse("01") == -1
              && intranode_combine_trace_parse(" 1") == -1
              && intranode_combine_trace_parse("1 ") == -1
              && intranode_combine_trace_parse("on") == -1,
          "any other IG_INTRANODE_COMBINE_TRACE value is refused (never clamped)");
    check(sizeof(IntranodeCombineTraceRecord) == 120
              && intranode_combine_calls_capacity(20) == 13107,
          "combine trace record is 120 B and 20 blocks cover 13107 calls");
    check(intranode_combine_us_delta(2000, 1000) == 1.0
              && intranode_combine_us_delta(1000, 2000) == -1.0,
          "the publish->ready delta keeps its sign (a publish-bound call is negative)");

    /* Four blocks: 0/2 senders, 1/3 receivers. start 1000, publish done at 3000,
     * ready done at 9000, end 12000. */
    IntranodeCombineTraceRecord recs[4] = {};
    for (int i = 0; i < 4; ++i) {
        recs[i].block_id = static_cast<uint32_t>(i);
        recs[i].num_blocks = 4;
        recs[i].t_kernel_start_ns = 1000;
        recs[i].t_end_ns = 12000;
        recs[i].role = (i % 2) == 0 ? kIntranodeCombineRoleSender
                                    : kIntranodeCombineRoleReceiver;
    }
    recs[0].t_pushed_ns = 2000;
    recs[2].t_pushed_ns = 3000;
    recs[1].t_ready_ns = 8000;
    recs[3].t_ready_ns = 9000;
    recs[1].already_ready_mask = 0x1ull;
    recs[3].already_ready_mask = 0x3ull;
    recs[1].peer_first_ns[1] = 5000;
    recs[3].peer_first_ns[1] = 6000;
    IntranodeCombineCall call = {};
    check(intranode_combine_reduce_call(recs, 4, 4, 4, &call), "a complete launch group reduces");
    check(call.t_kernel_start_ns == 1000 && call.t_pushed_ns == 3000 && call.t_ready_ns == 9000
              && call.t_end_ns == 12000 && call.already_ready_mask == 0x1ull,
          "start/publish/ready/end and the ANDed already-ready mask are the block reductions");
    check(agrs_trace_us_between(call.t_pushed_ns, call.t_kernel_start_ns) == 2.0
              && intranode_combine_us_delta(call.t_ready_ns, call.t_pushed_ns) == 6.0
              && agrs_trace_us_between(call.t_end_ns, call.t_kernel_start_ns) == 11.0,
          "pushed 2.00 us + wait 6.00 us + kernel total 11.00 us on the hand-computed group");

    IntranodeCombineTraceStats stats = {};
    double pushed[1], ready[1], total[1], already[1];
    intranode_combine_trace_stats(&call, 1, &stats, pushed, ready, total, already);
    check(stats.calls == 0 && stats.recorded == 1, "recorded calls are counted separately");
    char line[512];
    const int n = intranode_combine_trace_format_summary(line, sizeof(line), 3, stats);
    check(n > 0
              && std::string(line)
                     == "INTRANODE_COMBINE_SUMMARY rank=3 calls=0 pushed_us_median=2.00 "
                        "p90=2.00 ready_after_push_us_median=6.00 p90=6.00 min=6.00 max=6.00 "
                        "kernel_total_us_median=11.00 peers_already_at_first_poll_median=1.00",
          "summary line carries the frozen INTRANODE_COMBINE_SUMMARY format");
    const int a = intranode_combine_trace_format_armed(line, sizeof(line), 3, 262144, 13107, 20);
    check(a > 0
              && std::string(line)
                     == "INTRANODE_COMBINE_TRACE_ARMED rank=3 slots=262144 "
                        "calls_capacity=13107 blocks=20",
          "arming line is frozen");
    const int o = intranode_combine_trace_format_off(line, sizeof(line), 3,
                                                     "IG_INTRANODE_COMBINE_TRACE=0");
    check(o > 0
              && std::string(line)
                     == "INTRANODE_COMBINE_TRACE_OFF rank=3 "
                        "reason=\"IG_INTRANODE_COMBINE_TRACE=0\"",
          "explicit-off line is frozen");
}

void test_glue_conversions() {
    printf("[glue conversions]\n");
    const int32_t selected[4] = {0, 3, -1, 5};
    const float weights[4] = {0.5f, 0.25f, 0.0f, 1.0f};
    int64_t packed_idx[4] = {0, 0, 0, 0};
    float packed_w[4] = {0, 0, 0, 0};
    deep_ep_status st =
        deep_ep_glue_pack_topk_host(selected, weights, 1, 4, packed_idx, packed_w);
    check(st == DEEP_EP_OK, "pack_topk_host returns OK");
    check(packed_idx[0] == 0 && packed_idx[1] == 3 && packed_idx[2] == -1 && packed_idx[3] == 5,
          "pack_topk_host preserves ids including -1");
    check(packed_w[0] == 0.5f && packed_w[1] == 0.25f && packed_w[3] == 1.0f,
          "pack_topk_host copies weights");
    status_is(deep_ep_glue_pack_topk_host(nullptr, weights, 1, 4, packed_idx, packed_w),
              DEEP_EP_ERR_INVALID_ARG, "pack_topk_host rejects null");

    const uint16_t bf16[4] = {0x3f80, 0xc000, 0x0000, 0x3f00};
    float f32[4] = {0, 0, 0, 0};
    deep_ep_glue_bf16_to_f32_host(bf16, f32, 4);
    check(f32[0] == 1.0f, "bf16 0x3f80 -> 1.0");
    check(f32[1] == -2.0f, "bf16 0xc000 -> -2.0");
    check(f32[2] == 0.0f, "bf16 0x0000 -> 0.0");
    check(f32[3] == 0.5f, "bf16 0x3f00 -> 0.5");
    check(std::strcmp(deep_ep_glue_version(), "dsv4-deepep-glue-a1") == 0, "glue version tag");
}

void test_abi_validation() {
    printf("[ABI validation]\n");
    deep_ep_buffer* out = reinterpret_cast<deep_ep_buffer*>(0x1);
    status_is(deep_ep_buffer_create(nullptr, "/tmp", &out), DEEP_EP_ERR_INVALID_ARG,
              "create rejects null args");
    check(out == nullptr, "create clears *out on failure");

    deep_ep_init_args args = {};
    args.rank = 0;
    args.num_ranks = 3;
    args.device_id = 0;
    args.num_sms = 20;
    args.num_experts = 256;
    args.num_topk = 6;
    args.hidden = 4096;
    args.expert_alignment = 1;
    status_is(deep_ep_buffer_create(&args, "/tmp", &out), DEEP_EP_ERR_UNSUPPORTED_RANKS,
              "create rejects num_ranks=3");

    args.num_ranks = 4;
    args.rank = 4;
    status_is(deep_ep_buffer_create(&args, "/tmp", &out), DEEP_EP_ERR_INVALID_ARG,
              "create rejects rank >= num_ranks");

    args.rank = 0;
    args.num_experts = 255;
    status_is(deep_ep_buffer_create(&args, "/tmp", &out), DEEP_EP_ERR_INVALID_ARG,
              "create rejects non-divisible num_experts");

    args.num_experts = 256;
    args.num_topk = 40;
    status_is(deep_ep_buffer_create(&args, "/tmp", &out), DEEP_EP_ERR_INVALID_ARG,
              "create rejects num_topk > 32");

    args.num_topk = 6;
    args.hidden = 4095;
    status_is(deep_ep_buffer_create(&args, "/tmp", &out), DEEP_EP_ERR_UNSUPPORTED_HIDDEN,
              "create rejects hidden not multiple of 8");

    args.hidden = 4096;
    args.num_sms = 21;
    status_is(deep_ep_buffer_create(&args, "/tmp", &out), DEEP_EP_ERR_INVALID_ARG,
              "create rejects odd num_sms");

    args.num_sms = 20;
    /* N4-b: the deterministic flag accepts only 0/1 and is refused before any
     * CUDA work, never clamped (the D3 value contract). */
    args.deterministic = 2;
    status_is(deep_ep_buffer_create(&args, "/tmp", &out), DEEP_EP_ERR_INVALID_ARG,
              "create rejects deterministic=2");
    args.deterministic = -1;
    status_is(deep_ep_buffer_create(&args, "/tmp", &out), DEEP_EP_ERR_INVALID_ARG,
              "create rejects deterministic=-1");
    args.deterministic = 0;
    status_is(deep_ep_buffer_create(&args, "", &out), DEEP_EP_ERR_INVALID_ARG,
              "create rejects empty rendezvous dir");

    status_is(deep_ep_buffer_sync(nullptr), DEEP_EP_ERR_INVALID_ARG, "sync rejects null");
    status_is(deep_ep_buffer_barrier(nullptr, nullptr), DEEP_EP_ERR_INVALID_ARG,
              "barrier rejects null");
    status_is(deep_ep_buffer_destroy(nullptr), DEEP_EP_ERR_INVALID_ARG, "destroy rejects null");
    status_is(deep_ep_get_dispatch_layout(nullptr, nullptr, 1, nullptr, nullptr, nullptr, nullptr),
              DEEP_EP_ERR_INVALID_ARG, "layout rejects null buffer");

    deep_ep_dispatch_out dout = {};
    deep_ep_handle* handle = nullptr;
    status_is(deep_ep_dispatch(nullptr, nullptr, nullptr, nullptr, 1, 1, 0, &handle, &dout, nullptr),
              DEEP_EP_ERR_INVALID_ARG, "dispatch rejects null buffer");
    status_is(deep_ep_combine(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr),
              DEEP_EP_ERR_INVALID_ARG, "combine rejects null buffer");
    status_is(deep_ep_handle_get_shapes(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr),
              DEEP_EP_ERR_INVALID_ARG, "handle_get_shapes rejects null");
    deep_ep_handle_destroy(nullptr);
    check(true, "handle_destroy(nullptr) is a no-op");
}

void test_create_without_gpu() {
    printf("[create with/without GPU]\n");
    int device_count = 0;
    cudaError_t err = cudaGetDeviceCount(&device_count);
    deep_ep_init_args args = {};
    args.rank = 0;
    args.num_ranks = 2;
    args.device_id = 0;
    args.num_sms = 20;
    args.num_experts = 256;
    args.num_topk = 6;
    args.hidden = 4096;
    args.expert_alignment = 1;
    char dir_template[] = "/tmp/deepep_a1_XXXXXX";
    char* dir = mkdtemp(dir_template);
    check(dir != nullptr, "temporary rendezvous dir created");
    if (dir == nullptr) return;
    deep_ep_buffer* buf = nullptr;
    deep_ep_status st = deep_ep_buffer_create(&args, dir, &buf);
    if (err != cudaSuccess || device_count == 0) {
        status_is(st, DEEP_EP_ERR_CUDA, "create reports CUDA error when no GPU is present");
        check(buf == nullptr, "create leaves *out null on CUDA failure");
    } else {
        check(st == DEEP_EP_OK, "create succeeds on a GPU host");
        if (st == DEEP_EP_OK) deep_ep_buffer_destroy(buf);
    }
}

void test_det_zero_case() {
    printf("[deterministic zero case]\n");
    /* N4-b: every deterministic launcher must no-op on zero rows/zero length
     * WITHOUT any CUDA work (a <<<0, ...>>> launch is
     * cudaErrorInvalidConfiguration, and this CPU-only host has no device, so
     * a zero call that touched CUDA would fail the return value below). This
     * is the exact path a rank with zero received rows takes under
     * IG_EP_DISPATCH_SPLIT=1 prefill chunks. */
    check(deep_ep_a1::det::hist_launch(nullptr, 0, 8, nullptr, nullptr), "hist zero no-op");
    check(deep_ep_a1::det::scan_launch(nullptr, 0, nullptr), "scan zero no-op");
    check(deep_ep_a1::det::mask_launch(nullptr, 0, 8, nullptr, nullptr), "mask zero no-op");
    check(deep_ep_a1::det::finalize_launch(nullptr, 0, 8, nullptr, nullptr, nullptr),
          "finalize zero no-op");
    check(deep_ep_a1::det::gather_launch(nullptr, nullptr, nullptr, nullptr, 0, 8, 1, nullptr,
                                         nullptr, nullptr, nullptr, nullptr, nullptr),
          "gather zero no-op");
    check(deep_ep_a1::det::unsort_launch(nullptr, 0, 8, nullptr, nullptr, nullptr),
          "unsort zero no-op");
}

} // namespace

int main() {
    printf("deep_ep A1 CPU stub test\n");
    test_version_and_error();
    test_nvl_size_hint();
    test_host_layout();
    test_agrs_layout_and_order();
    test_agrs_wait_trace();
    test_intranode_combine_trace();
    test_handshake_framing();
    test_glue_conversions();
    test_abi_validation();
    test_create_without_gpu();
    test_det_zero_case();
    printf("checks=%d failures=%d\n", g_checks, g_failures);
    if (g_failures == 0) {
        printf("A1_CPU_OK\n");
        return 0;
    }
    printf("A1_CPU_FAIL\n");
    return 1;
}
