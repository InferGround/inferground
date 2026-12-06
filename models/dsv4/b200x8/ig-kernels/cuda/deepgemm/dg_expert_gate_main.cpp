/* ROUTE-E0: driver for the expert-shape DeepGEMM device gate.
 *
 * Usage: dg_expert_gate [PACKAGE_ROOT] [--quiet] [--plan-check] [--rehearsal N]
 *   PACKAGE_ROOT  installed DeepGEMM include layout (default $DG_CABI_PKG)
 *   --plan-check  run only the CPU self-check (no device is touched)
 *   --rehearsal N prove the event ring and the paired_delta document work, N
 *                 iterations, WITHOUT any performance claim. Writes the document
 *                 to $DG_PAIRED_DELTA_OUT (default paired_delta.json) and folds in
 *                 $DG_PAIRED_PROVENANCE so the run states which binary it used.
 *
 * The lane switch DS_GEMM_EXPERT_ROUTE is default OFF: with it unset this
 * binary prints a SKIP line and exits 0 without initialising anything.
 * Exit: 0 = PASS or disabled, 1 = FAIL, 2 = usage/bring-up error.
 *
 * English-only code (gate: scripts/check-code-english.sh).
 */
#include "deep_gemm_expert_route.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

int main(int argc, char** argv) {
    const char* pkg = nullptr;
    int verbose = 1;
    int plan_only = 0;
    int rehearsal_iters = 0;
    /* Argument contract: the FIRST positional is the package root; a later
     * all-digit positional is the verbose flag (the payload calls
     * "dg_expert_gate <pkg> 1", mirroring the W-D selftest's "<bin> <pkg> 1").
     * The earlier form let every positional overwrite pkg, so the trailing "1"
     * became the package root: dg_init("1") resolved to <cwd>/1/include, the
     * JIT could not find deep_gemm/... and every case died with the parser's
     * empty-path assert. That was the real A5/A6 root cause, and it is a driver
     * bug, not a platform one. */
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
        else if (std::strcmp(argv[i], "--rehearsal") == 0 && i + 1 < argc) {
            rehearsal_iters = std::atoi(argv[++i]);
            if (rehearsal_iters <= 0)
                rehearsal_iters = 5;
        }
        else if (pkg == nullptr)
            pkg = argv[i];
        else if (all_digits)
            verbose = std::atoi(argv[i]);
        /* Any further positional is ignored rather than silently becoming the
         * package root. */
    }
    if (pkg == nullptr)
        pkg = std::getenv("DG_CABI_PKG");

    const char* sw = std::getenv("DS_GEMM_EXPERT_ROUTE");
    if (sw == nullptr || std::strcmp(sw, "1") != 0) {
        std::printf("{\"gate\":\"expert-route\",\"enabled\":0,"
                    "\"verdict\":\"SKIP\",\"reason\":\"DS_GEMM_EXPERT_ROUTE unset or != 1\"}\n");
        return 0;
    }
    if (plan_only)
        return dg_expert_plan_check(verbose) == DG_OK ? 0 : 1;
    if (rehearsal_iters > 0) {
        /* Wiring rehearsal: no package root and no JIT are needed, only cudart. */
        char events[512];
        const int rrc = dg_expert_event_rehearsal(rehearsal_iters, events, sizeof(events));
        if (rrc != DG_OK) {
            std::printf("{\"paired\":\"rehearsal\",\"verdict\":\"FAIL\",\"rc\":%d}\n", rrc);
            return 1;
        }
        const char* prov = std::getenv("DG_PAIRED_PROVENANCE");
        const char* path = std::getenv("DG_PAIRED_DELTA_OUT");
        if (path == nullptr || *path == 0)
            path = "paired_delta.json";
        char doc[2048];
        std::snprintf(doc, sizeof(doc),
                      "{\"paired_delta\":{\"rehearsal\":true,\"device_measured\":true,"
                      "\"performance_claim\":false,\"per_case\":[],\"arms\":[\"deepgemm_mxfp8_mxfp4\","
                      "\"mmq_mxfp4_grouped\",\"mmq_q8_0_grouped\"],\"ratio_withheld\":true,"
                      "\"ratio_withheld_reason\":\"wiring rehearsal only: no performance measurement was "
                      "taken, and the arms keep different timing conventions\"},\"provenance\":{"
                      "\"source\":\"%s\"},\"events\":%s}\n",
                      prov == nullptr ? "unset" : prov, events);
        FILE* f = std::fopen(path, "w");
        if (f == nullptr) {
            std::printf("{\"paired\":\"delta_write_failed\",\"path\":\"%s\"}\n", path);
            return 1;
        }
        std::fputs(doc, f);
        std::fclose(f);
        std::printf("{\"paired\":\"rehearsal\",\"iters\":%d,\"ok\":1,\"delta_path\":\"%s\","
                    "\"events\":%s}\n",
                    rehearsal_iters, path, events);
        return 0;
    }
    if (pkg == nullptr || *pkg == 0) {
        std::printf("{\"gate\":\"expert-route\",\"enabled\":1,\"verdict\":\"FAIL\","
                    "\"stage\":\"arg\",\"error\":\"package root missing (argv[1] or DG_CABI_PKG)\"}\n");
        return 2;
    }
    const int rc = dg_expert_gate(pkg, verbose);
    if (rc == DG_OK)
        return 0;
    if (rc == DG_ERR_DISABLED)
        return 0;
    return 1;
}
