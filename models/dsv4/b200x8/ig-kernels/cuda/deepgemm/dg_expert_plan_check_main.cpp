/* ROUTE-E0: host-only main for the CPU self-check (mirrors the existing
 * deep_gemm_cabi_selftest_main.cpp split). No CUDA include, no device, no
 * toolkit: this binary builds and runs on any Linux host with a C++17
 * compiler, which is what the CPU-only build leg relies on.
 *
 * Usage: dg_expert_plan_check [--quiet] [--dump-values N]
 *
 *   --dump-values N   print N bit patterns of the shared value source
 *                     (dg_expert::value_at). The Rust lane --paired-dump
 *                     prints the same sequence, so "the two arms of the A/B
 *                     see the same batch of tensors" is a diff, not a claim.
 *
 * Exit: 0 = PASS, 1 = FAIL.
 *
 * English-only code (gate: scripts/check-code-english.sh).
 */
#include "dg_expert_container.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

extern "C" int dg_expert_plan_check(int verbose);

/* One deterministic probe point; kept in lockstep with the Rust twin. */
static void dump_values(int n) {
    for (int i = 0; i < n; ++i) {
        const uint64_t seed = 0xA0ULL + static_cast<uint64_t>(i % 3);
        const uint64_t g = static_cast<uint64_t>(i % 7);
        const uint64_t row = static_cast<uint64_t>(i / 3);
        const uint64_t col = static_cast<uint64_t>(i) * 37ULL + 11ULL;
        const float v = dg_expert::value_at(seed, g, row, col);
        uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        std::printf("%08x\n", bits);
    }
}

int main(int argc, char** argv) {
    int verbose = 1;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--quiet") == 0)
            verbose = 0;
        else if (std::strcmp(argv[i], "--dump-values") == 0 && i + 1 < argc) {
            dump_values(std::atoi(argv[i + 1]));
            return 0;
        }
    }
    return dg_expert_plan_check(verbose) == 0 ? 0 : 1;
}
