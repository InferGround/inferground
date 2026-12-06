// S1 W-D: executable entry for the DeepGEMM C ABI functional gate.
//
// Usage: deep_gemm_cabi_selftest <package_root> [verbose]
// package_root is the DeepGEMM installed include layout (has include/deep_gemm,
// include/cutlass, include/cute). DS_GEMM_CACHE selects the DeepJIT cache.
// English-only code (gate: scripts/check-code-english.sh).

#include "deep_gemm_cabi.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <deepgemm-package-root> [verbose]\n", argv[0]);
        return 2;
    }
    const int verbose = argc > 2 ? std::atoi(argv[2]) : 1;
    if (dg_init(argv[1]) != DG_OK) {
        std::fprintf(stderr, "dg_init failed: %s\n", dg_last_error());
        return 2;
    }
    return dg_selftest(verbose);
}
