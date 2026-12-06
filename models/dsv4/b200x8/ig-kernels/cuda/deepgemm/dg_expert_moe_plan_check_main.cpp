/* ROUTE-E0 stage-2 P2: driver for the CPU-only expert MoE plan self-check.
 *
 * Usage: dg_expert_moe_plan_check [0|1]   (verbose flag, default 1)
 * Exit: 0 = PASS, 1 = FAIL. No CUDA, no device, no switch needed: this is the
 * build-leg gate, like dg_expert_plan_check for ROUTE-E0.
 *
 * English-only code (gate: scripts/check-code-english.sh).
 */
#include "deep_gemm_expert_moe.h"

#include <cstdio>
#include <cstdlib>

int main(int argc, char** argv) {
    int verbose = 1;
    if (argc > 1)
        verbose = std::atoi(argv[1]);
    const int rc = dg_expert_moe_plan_check(verbose);
    return rc == DG_OK ? 0 : 1;
}
