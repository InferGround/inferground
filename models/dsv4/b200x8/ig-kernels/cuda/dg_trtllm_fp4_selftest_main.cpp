/* dg_trtllm_fp4_selftest_main.cpp - driver for the CPU-only self-check.
 *
 * P2-M4. Built by scripts/dsv4/p2-m4-library-selftest.sh (g++, no CUDA
 * toolchain) against dg_trtllm_fp4.cu + dg_trtllm_fp4_dev_stub.cpp, so the
 * library entry's ABI pins, manifest tactics, plan geometry, weight
 * preparation and activation-scale contract are gated on every CPU-only run.
 * Never part of a real build.
 *
 * English-only code (gate: scripts/check-code-english.sh).
 */

#include <cstdio>
#include <string>

extern "C" int dg_trtllm_fp4_selftest(int verbose);

int main(int argc, char** argv) {
  int verbose = 1;
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--quiet") verbose = 0;
  }
  int const failures = dg_trtllm_fp4_selftest(verbose);
  std::printf("DG_TRTLLM_FP4_SELFTEST failures=%d\n", failures);
  return failures == 0 ? 0 : 1;
}
