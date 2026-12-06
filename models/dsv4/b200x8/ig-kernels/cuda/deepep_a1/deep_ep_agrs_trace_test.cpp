/* deep_ep_agrs_trace_test.cpp -- pure-host unit test for the Stage-2 round-6
 * V6 AgRs combine wait trace (deep_ep_agrs_trace.h).
 *
 * No CUDA, no device, no DeepEP headers: built with g++ by
 * scripts/dsv4/agrs-wait-trace-check.sh. It pins the parts the dump depends on:
 *   - strict IG_AGRS_WAIT_TRACE / IG_AGRS_WAIT_TRACE_LINES parsing,
 *   - the nanosecond -> microsecond conversion (the device records
 *     %globaltimer nanoseconds, so no clock rate is involved),
 *   - the median (middle value / mean of the two middle values) and the p90
 *     (nearest rank, ceil(0.9 n)) definitions,
 *   - the exact AGRS_TRACE_PUB / AGRS_TRACE_SUMMARY / AGRS_TRACE_ARRIVAL /
 *     AGRS_TRACE_PEERLAG / AGRS_TRACE_XRANK_CLOCK / ..._VERDICT /
 *     AGRS_TRACE_ELIDED / AGRS_TRACE_OVERFLOW strings,
 *   - the cross-rank clock classification thresholds and the strict parser of
 *     the AGRS_TRACE_XRANK_CLOCK file line,
 *   - the 120 B record (two new transport instants) and the ring / probe sizes.
 *
 * Exit code 0 and the final line "AGRS_TRACE_CPU_OK" mean every check passed.
 *
 * English-only code.
 */
#include <cstdio>
#include <cstring>
#include <string>

#include "deep_ep_agrs_trace.h"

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

void test_trace_parse() {
    using deep_ep_a1::agrs_wait_trace_parse;
    check(agrs_wait_trace_parse(nullptr) == 0, "unset IG_AGRS_WAIT_TRACE -> off");
    check(agrs_wait_trace_parse("") == 0, "empty IG_AGRS_WAIT_TRACE -> off");
    check(agrs_wait_trace_parse("0") == 0, "IG_AGRS_WAIT_TRACE=0 -> off");
    check(agrs_wait_trace_parse("1") == 1, "IG_AGRS_WAIT_TRACE=1 -> armed");
    check(agrs_wait_trace_parse("2") == -1 && agrs_wait_trace_parse("-1") == -1
              && agrs_wait_trace_parse("01") == -1 && agrs_wait_trace_parse(" 1") == -1
              && agrs_wait_trace_parse("1 ") == -1 && agrs_wait_trace_parse("1\n") == -1
              && agrs_wait_trace_parse("true") == -1,
          "any other IG_AGRS_WAIT_TRACE value is refused (-1, never clamped)");
}

void test_lines_parse() {
    using deep_ep_a1::agrs_wait_trace_lines_parse;
    check(agrs_wait_trace_lines_parse(nullptr) == 200, "unset line cap -> 200");
    check(agrs_wait_trace_lines_parse("") == 200, "empty line cap -> 200");
    check(agrs_wait_trace_lines_parse("0") == 0, "line cap 0 -> summary only");
    check(agrs_wait_trace_lines_parse("7") == 7, "canonical line cap parses");
    check(agrs_wait_trace_lines_parse("1000000") == 1000000, "line cap ceiling accepted");
    check(agrs_wait_trace_lines_parse("-1") == -1 && agrs_wait_trace_lines_parse("+7") == -1
              && agrs_wait_trace_lines_parse("007") == -1 && agrs_wait_trace_lines_parse("7 ") == -1
              && agrs_wait_trace_lines_parse("7x") == -1
              && agrs_wait_trace_lines_parse("1000001") == -1,
          "non-canonical or over-ceiling line caps are refused");
}

void test_math() {
    using deep_ep_a1::agrs_trace_median_sorted;
    using deep_ep_a1::agrs_trace_ns_to_us;
    using deep_ep_a1::agrs_trace_p90_sorted;

    check(agrs_trace_ns_to_us(80000) == 80.0, "80000 ns -> 80 us");
    check(agrs_trace_ns_to_us(2500) == 2.5, "2500 ns -> 2.5 us");
    check(agrs_trace_ns_to_us(0) == 0.0, "0 ns -> 0 us");

    const double four[4] = {1.0, 2.0, 3.0, 10.0};
    check(agrs_trace_median_sorted(four, 4) == 2.5,
          "even median is the mean of the two middle values");
    check(agrs_trace_p90_sorted(four, 4) == 10.0,
          "p90 of 4 values is the 4th (ceil(0.9*4) = 4)");
    const double ten[10] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    check(agrs_trace_median_sorted(ten, 10) == 5.5, "even median of 1..10 is 5.5");
    check(agrs_trace_p90_sorted(ten, 10) == 9.0, "p90 of 1..10 is the 9th");
    const double one[1] = {42.0};
    check(agrs_trace_median_sorted(one, 1) == 42.0 && agrs_trace_p90_sorted(one, 1) == 42.0,
          "single sample: median and p90 are that sample");
    const double eleven[11] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    check(agrs_trace_median_sorted(eleven, 11) == 6.0, "odd median is the middle value");
    check(agrs_trace_p90_sorted(eleven, 11) == 10.0, "p90 of 11 values is the 10th");
    check(agrs_trace_median_sorted(nullptr, 0) == 0.0
              && agrs_trace_p90_sorted(nullptr, 0) == 0.0,
          "empty statistics return 0.0 without reading the array");
}

void test_format_record() {
    using deep_ep_a1::AgrsClockProbeSample;
    using deep_ep_a1::AgrsTraceRecord;
    using deep_ep_a1::AgrsTraceStats;
    using deep_ep_a1::agrs_trace_format_arrival;
    using deep_ep_a1::agrs_trace_format_elided;
    using deep_ep_a1::agrs_trace_format_overflow;
    using deep_ep_a1::agrs_trace_format_peerlag;
    using deep_ep_a1::agrs_trace_format_record;
    using deep_ep_a1::agrs_trace_format_summary;
    using deep_ep_a1::agrs_trace_format_xrank_clock;
    using deep_ep_a1::agrs_trace_format_xrank_verdict;
    using deep_ep_a1::kAgrsTraceRingSlots;

    char line[512];
    AgrsTraceRecord record = {};
    record.t_kernel_start_ns = 123456789000ull;
    record.t_copy_done_ns = record.t_kernel_start_ns + 12340; /* prep = 12.34 us */
    record.t_publish_ns = record.t_copy_done_ns + 670;       /* flag = 0.67 us */
    record.wait_ns = 80000; /* 80.00 us from t_enter */
    record.t_ready_ns = record.t_publish_ns + 80010; /* 80.01 us from publish */
    record.work_ns = 2500; /* 2.50 us */
    record.already_ready_mask = 0x81ull;
    record.peer_first_ns[0] = 0;   /* already ready at the first poll */
    record.peer_first_ns[7] = 987654321ull;
    const int n = agrs_trace_format_record(line, sizeof(line), 3, 7, record);
    check(n > 0
              && std::string(line)
                     == "AGRS_TRACE_PUB rank=3 idx=7 t_publish_ns=123456802010 wait_us=80.00 "
                        "work_us=2.50 last_ready_us_after_publish=80.01 "
                        "already_ready_mask=0x81 prep_us=12.34 flag_us=0.67 "
                        "kernel_total_us=93.02",
          "AGRS_TRACE_PUB line format is frozen (existing prefix + prep/flag/kernel_total)");

    AgrsTraceStats stats = {};
    stats.calls = 8192;
    stats.recorded = 8192;
    stats.wait_us_median = 80.0;
    stats.wait_us_p90 = 160.0;
    stats.wait_us_min = 0.5;
    stats.wait_us_max = 200.0;
    stats.work_us_median = 2.5;
    const int m = agrs_trace_format_summary(line, sizeof(line), 3, stats);
    check(m > 0
              && std::string(line)
                     == "AGRS_TRACE_SUMMARY rank=3 calls=8192 wait_us_median=80.00 "
                        "wait_us_p90=160.00 wait_us_min=0.50 wait_us_max=200.00 "
                        "work_us_median=2.50",
          "AGRS_TRACE_SUMMARY line format is frozen (unchanged)");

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
    const int p = agrs_trace_format_arrival(line, sizeof(line), 3, stats);
    check(p > 0
              && std::string(line)
                     == "AGRS_TRACE_ARRIVAL rank=3 calls=8192 "
                        "publish_to_last_ready_us_median=106.25 p90=210.00 min=12.00 "
                        "max=525.00 peers_already_at_first_poll_median=3.00 "
                        "prep_us_median=12.34 flag_us_median=0.67 "
                        "kernel_total_us_median=93.02 launch_gap_us_median=4.25",
          "AGRS_TRACE_ARRIVAL line format is frozen (existing fields + round-6 split)");
    stats.launch_gap_samples = 0; /* a C-ABI-only driver cannot measure it */
    const int p0 = agrs_trace_format_arrival(line, sizeof(line), 3, stats);
    check(p0 > 0
              && std::string(line).find("launch_gap_us_median=na") != std::string::npos
              && std::string(line).find("launch_gap_us_median=0.00") == std::string::npos,
          "an unmeasured launch gap prints na, never a misleading 0.00");

    const double lag_us[8] = {1.5, -1.0, 2.25, -1.0, -1.0, -1.0, -1.0, -1.0};
    const int q = agrs_trace_format_peerlag(line, sizeof(line), 3, lag_us, 3);
    check(q > 0
              && std::string(line)
                     == "AGRS_TRACE_PEERLAG rank=3 p0=1.50 p1=na p2=2.25 p3=na p4=na p5=na "
                        "p6=na p7=na",
          "AGRS_TRACE_PEERLAG prints `na` for a peer with no observable lag");

    AgrsClockProbeSample sample = {};
    sample.seq = 2;
    sample.globaltimer_ns = 1234567890123ull;
    sample.clock64_value = 987654321ull;
    const int r = agrs_trace_format_xrank_clock(line, sizeof(line), 3, sample);
    check(r > 0
              && std::string(line)
                     == "AGRS_TRACE_XRANK_CLOCK rank=3 globaltimer_ns=1234567890123 "
                        "clock64=987654321 seq=2",
          "AGRS_TRACE_XRANK_CLOCK line format is frozen");

    const int v = agrs_trace_format_xrank_verdict(
        line, sizeof(line), 3, 2, 8, 8, 1250, 555, deep_ep_a1::AGRS_CLOCK_COMPARABLE);
    check(v > 0
              && std::string(line)
                     == "AGRS_TRACE_XRANK_CLOCK_VERDICT rank=3 seq=2 ranks_seen=8/8 "
                        "spread_us=1.25 clock64_spread_cycles=555 comparable=yes "
                        "reason=\"globaltimer spread within a few us across ranks: absolute "
                        "t_publish_ns is comparable\"",
          "AGRS_TRACE_XRANK_CLOCK_VERDICT states the comparability class and its meaning");
    const int v0 = agrs_trace_format_xrank_verdict(
        line, sizeof(line), 3, 0, 0, 8, 0, 0, deep_ep_a1::AGRS_CLOCK_INSUFFICIENT);
    check(v0 > 0 && std::strstr(line, "spread_us=na") != nullptr
              && std::strstr(line, "comparable=unknown") != nullptr
              && std::strstr(line, "fewer than two ranks") != nullptr,
          "an insufficient clock sample prints spread_us=na, never 0.00");

    const int e = agrs_trace_format_elided(line, sizeof(line), 3, 200, 8192);
    check(e > 0 && std::string(line) == "AGRS_TRACE_ELIDED rank=3 printed=200 recorded=8192",
          "AGRS_TRACE_ELIDED line reports the line cap");
    const int f = agrs_trace_format_overflow(line, sizeof(line), 3, 44000);
    check(f > 0
              && std::string(line)
                     == ("AGRS_TRACE_OVERFLOW rank=3 calls=44000 capacity="
                         + std::to_string(kAgrsTraceRingSlots)),
          "AGRS_TRACE_OVERFLOW line reports the ring capacity");

    char* tiny = new char[8];
    volatile size_t tiny_cap = 8; /* opaque to the compiler: no -Wformat-truncation noise */
    check(agrs_trace_format_record(tiny, tiny_cap, 0, 0, record) == -1
              && agrs_trace_format_summary(tiny, tiny_cap, 0, stats) == -1
              && agrs_trace_format_arrival(tiny, tiny_cap, 0, stats) == -1
              && agrs_trace_format_peerlag(tiny, tiny_cap, 0, lag_us, 8) == -1
              && agrs_trace_format_xrank_clock(tiny, tiny_cap, 0, sample) == -1
              && agrs_trace_format_xrank_verdict(tiny, tiny_cap, 0, 1, 8, 8, 0, 0,
                                                 deep_ep_a1::AGRS_CLOCK_COMPARABLE) == -1,
          "a too-small output buffer is reported as -1, never a truncated line");
    delete[] tiny;
}

void test_clock_classify() {
    using namespace deep_ep_a1;
    check(agrs_clock_classify(0, 0) == AGRS_CLOCK_INSUFFICIENT
              && agrs_clock_classify(1, 0) == AGRS_CLOCK_INSUFFICIENT,
          "fewer than two ranks -> insufficient");
    check(agrs_clock_classify(8, 0) == AGRS_CLOCK_COMPARABLE
              && agrs_clock_classify(8, kAgrsClockComparableSpreadNs) == AGRS_CLOCK_COMPARABLE,
          "spread <= 5 us -> comparable");
    check(agrs_clock_classify(8, kAgrsClockComparableSpreadNs + 1) == AGRS_CLOCK_INCONCLUSIVE,
          "spread just above 5 us -> inconclusive, never rounded down");
    check(agrs_clock_classify(8, kAgrsClockNotComparableSpreadNs - 1) == AGRS_CLOCK_INCONCLUSIVE,
          "spread just below 100 us -> inconclusive");
    check(agrs_clock_classify(8, kAgrsClockNotComparableSpreadNs) == AGRS_CLOCK_NOT_COMPARABLE
              && agrs_clock_classify(8, 500000) == AGRS_CLOCK_NOT_COMPARABLE,
          "spread >= 100 us -> not comparable");
    check(std::string(agrs_clock_class_token(AGRS_CLOCK_COMPARABLE)) == "yes"
              && std::string(agrs_clock_class_token(AGRS_CLOCK_NOT_COMPARABLE)) == "no"
              && std::string(agrs_clock_class_token(AGRS_CLOCK_INCONCLUSIVE)) == "unknown"
              && std::string(agrs_clock_class_token(AGRS_CLOCK_INSUFFICIENT)) == "unknown",
          "comparable tokens are yes / no / unknown");
    check(std::strstr(agrs_clock_class_reason(AGRS_CLOCK_NOT_COMPARABLE), "NOT a common timebase")
                  != nullptr
              && std::strstr(agrs_clock_class_reason(AGRS_CLOCK_COMPARABLE), "comparable")
                  != nullptr,
          "the class reasons state the consequence for absolute timestamps");
}

void test_clock_parse() {
    using deep_ep_a1::AgrsClockProbeSample;
    using deep_ep_a1::agrs_trace_parse_xrank_clock;
    AgrsClockProbeSample sample = {};
    int32_t rank = -1;
    const char* good = "AGRS_TRACE_XRANK_CLOCK rank=5 globaltimer_ns=1234567890123 "
                       "clock64=987654321 seq=4\n";
    check(agrs_trace_parse_xrank_clock(good, &rank, &sample) == 1 && rank == 5
              && sample.seq == 4 && sample.globaltimer_ns == 1234567890123ull
              && sample.clock64_value == 987654321ull,
          "a well-formed probe line parses (trailing newline allowed)");
    const char* junk_tail =
        "AGRS_TRACE_XRANK_CLOCK rank=5 globaltimer_ns=1 clock64=2 seq=1 trailing";
    check(agrs_trace_parse_xrank_clock(junk_tail, &rank, &sample) == 0,
          "trailing junk after the four fields is refused");
    const char* seq_zero = "AGRS_TRACE_XRANK_CLOCK rank=5 globaltimer_ns=1 clock64=2 seq=0";
    check(agrs_trace_parse_xrank_clock(seq_zero, &rank, &sample) == 0,
          "seq=0 is refused (a zeroed file must never look like a sample)");
    const char* seq_over = "AGRS_TRACE_XRANK_CLOCK rank=5 globaltimer_ns=1 clock64=2 seq=5";
    check(agrs_trace_parse_xrank_clock(seq_over, &rank, &sample) == 0,
          "seq past kAgrsClockProbeRounds is refused");
    const char* wrong_prefix = "AGRS_TRACE rank=5 globaltimer_ns=1 clock64=2 seq=1";
    check(agrs_trace_parse_xrank_clock(wrong_prefix, &rank, &sample) == 0,
          "a line with the wrong token is refused");
    check(agrs_trace_parse_xrank_clock(nullptr, &rank, &sample) == 0
              && agrs_trace_parse_xrank_clock(good, nullptr, &sample) == 0,
          "null arguments are refused, never dereferenced");
}

void test_ring_size() {
    using deep_ep_a1::AgrsClockProbe;
    using deep_ep_a1::AgrsClockProbeSample;
    using deep_ep_a1::AgrsTraceRecord;
    using deep_ep_a1::AgrsTraceRing;
    check(sizeof(AgrsTraceRecord) == 120,
          "one trace record is 120 B (8x8 peer slots + 7x8 scalars)");
    check(sizeof(AgrsTraceRing)
              == 8 + static_cast<size_t>(deep_ep_a1::kAgrsTraceRingSlots) * sizeof(AgrsTraceRecord),
          "the ring is the 8 B counter header plus the slot array");
    check(sizeof(AgrsTraceRing) == 8 + 65536ul * 120ul,
          "the ring is ~7.5 MiB at 65536 slots (one cudaMalloc outside the VMM region; a "
          "1024-step, 43-layer run needs 43989 slots)");
    check(sizeof(AgrsClockProbeSample) == 24 && sizeof(AgrsClockProbe) == 24 * 4,
          "the clock probe is four 24 B samples in host-mapped memory");
}

} // namespace

int main() {
    printf("deep_ep AgRs wait-trace pure host test\n");
    test_trace_parse();
    test_lines_parse();
    test_math();
    test_format_record();
    test_clock_classify();
    test_clock_parse();
    test_ring_size();
    printf("checks=%d failures=%d\n", g_checks, g_failures);
    if (g_failures == 0) {
        printf("AGRS_TRACE_CPU_OK\n");
        return 0;
    }
    printf("AGRS_TRACE_CPU_FAIL\n");
    return 1;
}
