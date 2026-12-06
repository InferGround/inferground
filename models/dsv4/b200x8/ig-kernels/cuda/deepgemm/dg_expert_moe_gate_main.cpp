/* ROUTE-E0 stage-2 P2: driver for the expert MoE device gate.
 *
 * Usage: dg_expert_moe_gate [PACKAGE_ROOT] [--quiet] [--plan-check]
 *   PACKAGE_ROOT  installed DeepGEMM include layout (default $DG_CABI_PKG)
 *   --plan-check  run only the CPU self-check (no device is touched)
 *
 * The lane switch DS_EXPERT_DG is default OFF: with it unset this binary
 * prints a SKIP line and exits 0 without initialising anything.
 * Exit: 0 = PASS or disabled, 1 = FAIL, 2 = usage/bring-up error.
 *
 * English-only code (gate: scripts/check-code-english.sh).
 */
#include "deep_gemm_expert_moe.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

int main(int argc, char** argv) {
    const char* pkg = nullptr;
    int verbose = 1;
    int plan_only = 0;
    /* Argument contract (same as dg_expert_gate_main.cpp): the FIRST positional
     * is the package root; a later all-digit positional is the verbose flag. */
    for (int i = 1; i < argc; ++i) {
        bool all_digits = argv[i][0] != 0;
        for (const char* p = argv[i]; *p != 0; ++p) {
            if (*p < '0' || *p > '9')
                all_digits = false;
        }
        if (std::strcmp(argv[i], "--quiet") == 0)
            verbose = 0;
        else if (std::strcmp(argv[i], "--plan-check") == 0)
            plan_only = 1;
        else if (pkg == nullptr)
            pkg = argv[i];
        else if (all_digits)
            verbose = std::atoi(argv[i]);
    }
    if (pkg == nullptr)
        pkg = std::getenv("DG_CABI_PKG");

    const char* sw = std::getenv("DS_EXPERT_DG");
    if (sw == nullptr || std::strcmp(sw, "1") != 0) {
        std::printf("{\"gate\":\"expert-moe\",\"enabled\":0,"
                    "\"verdict\":\"SKIP\",\"reason\":\"DS_EXPERT_DG unset or != 1\"}\n");
        return 0;
    }
    if (plan_only)
        return dg_expert_moe_plan_check(verbose) == DG_OK ? 0 : 1;
    if (pkg == nullptr || *pkg == 0) {
        std::printf("{\"gate\":\"expert-moe\",\"enabled\":1,\"verdict\":\"FAIL\","
                    "\"stage\":\"arg\",\"error\":\"package root missing (argv[1] or DG_CABI_PKG)\"}\n");
        return 2;
    }
    const int rc = dg_expert_moe_gate(pkg, verbose);
    if (rc == DG_OK)
        return 0;
    if (rc == DG_ERR_EXPERT_DG_DISABLED)
        return 0;
    return 1;
}
