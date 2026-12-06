/* ig_gemv_fast_shape_test.cpp -- CPU-only host unit test for the Stage-2 W5
 * fast t==1 q8_0 GEMV launch envelope (cuda/ig_gemv_fast_shape.h).
 *
 * The W5-L4 form (IG_GEMV_FAST=1) took every n_tok==1 site inside the base
 * envelope. The step issues 470 GEMV launches and 170 of them are the tiny-N
 * projections whose per-call time is the ~10.25 us launch floor independent of
 * bytes, so W5-L5 adds IG_GEMV_FAST=2: the big-K class only (K >= 1024 = one
 * whole staged chunk per row, and >= 2048 output rows = 256 CTAs, total across
 * bank slices). This test pins the predicate the dispatch in ig_kernels.cu
 * calls, shape by shape, plus its boundaries and mode semantics.
 *
 * The same truth table is asserted in ig_kernels.cu
 * (ig_gemv_fast_shape_selftest, host-only) so a lease's GPU-selftest run
 * covers the dispatch gate too.
 *
 * Exit code 0 and the final line "GEMV_FAST_SHAPE_CPU_OK" mean every check
 * passed.
 */
#include <cstdio>

#include "ig_gemv_fast_shape.h"

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool condition, const char *what) {
    ++g_checks;
    if (condition) {
        printf("  ok   %s\n", what);
    } else {
        ++g_failures;
        printf("  FAIL %s\n", what);
    }
}

/* One production site: in_dim x (out_dim per bank) x n_bank rows, and whether
 * mode 2 must admit it. The expected split is the probe's measured
 * throughput-bound class (scripts/dsv4/w5l4-gemv-probe.py). */
struct Site {
    const char *name;
    unsigned in_dim;
    unsigned out_dim;
    unsigned n_bank;
    bool big;
};

const Site kSites[] = {
    /* Big-K class: 300 launches/step, 6677 MB/step, 5.630 ms/step (bench). */
    {"q_b", 1024, 32768, 1, true},
    {"indexer q_b", 1024, 8192, 1, true},
    {"o_b", 8192, 4096, 1, true},
    {"shexp gate", 4096, 2048, 1, true},
    {"shexp up", 4096, 2048, 1, true},
    {"shexp down", 2048, 4096, 1, true},
    {"compressor ratio 128", 4096, 2048, 1, true},
    {"lm_head", 4096, 129280, 1, true},
    {"o-projection banked", 4096, 1024, 8, true},
    /* Latency-bound: 170 launches/step, 434 MB/step, 1.746 ms/step (bench). */
    {"q_a", 4096, 1024, 1, false},
    {"compressor ratio 4", 4096, 1024, 1, false},
    {"kv_a", 4096, 512, 1, false},
    {"indexer kv", 4096, 256, 1, false},
    {"indexer scale", 4096, 256, 1, false},
    {"indexer proj", 4096, 64, 1, false},
};

}  // namespace

int main() {
    printf("ig_gemv_fast_shape: base envelope\n");
    /* rows/base-envelope edges, mode-independent. */
    check(ig_gemv_fast_env_ok(32u, 1) == 1, "32 blocks (K=1024), aligned: inside");
    check(ig_gemv_fast_env_ok(256u, 1) == 1, "256 blocks (K=8192), aligned: inside");
    check(ig_gemv_fast_env_ok(0u, 1) == 0, "0 blocks refused");
    check(ig_gemv_fast_env_ok(264u, 1) == 0, "264 blocks (>K 8192) refused");
    check(ig_gemv_fast_env_ok(24u, 1) == 1, "24 blocks: 16-B row stride still holds");
    check(ig_gemv_fast_env_ok(32u, 0) == 0, "unaligned weight base refused");

    printf("ig_gemv_fast_shape: production sites (mode 2 = big-K only)\n");
    for (const Site &s : kSites) {
        const unsigned long long blocks = s.in_dim / 32u;
        const unsigned long long rows =
                static_cast<unsigned long long>(s.out_dim) * s.n_bank;
        const int all = ig_gemv_fast_shape_ok(
                DS_GEMV_FAST_ALL, s.in_dim, rows, blocks, 1);
        const int big = ig_gemv_fast_shape_ok(
                DS_GEMV_FAST_BIG, s.in_dim, rows, blocks, 1);
        char what[160];
        snprintf(what, sizeof(what), "%s %ux%u x%u (rows %llu): all=%d big=%d want %d",
                 s.name, s.in_dim, s.out_dim, s.n_bank, rows, all, big,
                 s.big ? 1 : 0);
        /* Mode 1 must keep admitting every site the frozen W5-L4 form took. */
        check(all == 1 && big == (s.big ? 1 : 0), what);
    }

    printf("ig_gemv_fast_shape: mode semantics\n");
    check(ig_gemv_fast_shape_ok(DS_GEMV_FAST_OFF, 1024, 32768, 32, 1) == 0,
          "mode 0 admits nothing");
    check(ig_gemv_fast_shape_ok(3, 1024, 32768, 32, 1) == 0,
          "a value outside {0,1,2} admits nothing");
    check(ig_gemv_fast_shape_ok(DS_GEMV_FAST_BIG, 1024, 32768, 32, 0) == 0,
          "mode 2 keeps the 16-B base-alignment requirement");
    check(ig_gemv_fast_shape_ok(DS_GEMV_FAST_ALL, 8448, 4096, 264, 1) == 0,
          "mode 1 keeps the blocks <= 256 envelope");

    printf("ig_gemv_fast_shape: big-class boundaries\n");
    /* K: one whole 32-block staged chunk is the floor. */
    check(ig_gemv_fast_shape_ok(DS_GEMV_FAST_BIG, 768, 8192, 24, 1) == 0,
          "K=768 (24 blocks, no full chunk) refused by mode 2");
    check(ig_gemv_fast_shape_ok(DS_GEMV_FAST_ALL, 768, 8192, 24, 1) == 1,
          "K=768 still inside the frozen mode-1 envelope");
    check(ig_gemv_fast_shape_ok(DS_GEMV_FAST_BIG, 1024, 2048, 32, 1) == 1,
          "K=1024 (exactly one chunk) admitted at 2048 rows");
    /* Rows: 8 rows per CTA => 2048 rows is 256 CTAs. */
    check(ig_gemv_fast_shape_ok(DS_GEMV_FAST_BIG, 4096, 2047, 128, 1) == 0,
          "2047 rows refused by mode 2");
    check(ig_gemv_fast_shape_ok(DS_GEMV_FAST_BIG, 4096, 2048, 128, 1) == 1,
          "2048 rows admitted by mode 2");
    /* The banked launch counts rows across slices, not per bank. */
    check(ig_gemv_fast_shape_ok(DS_GEMV_FAST_BIG, 4096, 1024, 128, 1) == 0,
          "one 1024-row bank slice refused (128 CTAs)");
    check(ig_gemv_fast_shape_ok(DS_GEMV_FAST_BIG, 4096, 1024u * 8u, 128, 1) == 1,
          "the same slab as an 8-bank launch (1024 CTAs) admitted");

    printf("ig_gemv_fast_shape: %d checks, %d failed\n", g_checks, g_failures);
    if (g_failures != 0) return 1;
    printf("GEMV_FAST_SHAPE_CPU_OK\n");
    return 0;
}
