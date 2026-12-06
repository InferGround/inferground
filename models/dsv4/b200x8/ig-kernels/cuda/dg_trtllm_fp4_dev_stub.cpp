/* dg_trtllm_fp4_dev_stub.cpp - CPU-gate stubs for the device hooks.
 *
 * P2-M4. The host half of the trtllm-gen FP4 expert path (dg_trtllm_fp4.cu) is
 * a host-only translation unit, which is what lets
 * scripts/dsv4/p2-m4-library-selftest.sh build and run its self-check with g++
 * and no CUDA toolchain. This file supplies the three device entry points that
 * build needs, so the linker is satisfied and any accidental device call is an
 * immediate named refusal instead of a silent no-op that would make a gate pass
 * for the wrong reason.
 *
 * Compiled ONLY by that gate script. It is never part of a real build.
 *
 * English-only code (gate: scripts/check-code-english.sh).
 */

#include "dg_trtllm_fp4_dev.h"

#include <cstdio>

namespace {
int refuse(char const* what) {
  std::fprintf(stderr,
               "dg_trtllm_fp4_dev_stub: %s called in a host-only build (the CPU gate does not "
               "run device work)\n",
               what);
  return 1;
}
}  // namespace

extern "C" int dg_trtllm_fp4_dev_quant(const void*, void*, void*, int32_t, int32_t, void*) {
  return refuse("quant");
}
extern "C" int dg_trtllm_fp4_dev_plan(const void*, const void*, const void*, const void*, int32_t,
                                      int32_t, int32_t, int32_t, int32_t, int32_t, void*, void*,
                                      void*, void*, void*, void*, void*, void*, void*) {
  return refuse("plan");
}
extern "C" int dg_trtllm_fp4_dev_selfdot(const DgTrtllmFp4SelfDotArgs*, float*, void*) {
  return refuse("selfdot");
}

extern "C" int dg_trtllm_fp4_dev_probe(const DgTrtllmFp4ProbeArgs*, void*, void*) {
  return refuse("probe");
}
extern "C" int dg_trtllm_fp4_dev_probe_read(const void*, int64_t*, int32_t) {
  return refuse("probe_read");
}

// The table instrumentation is host-only and lives in dg_trtllm_fp4.cu; the
// device half is the plan kernel, so nothing is stubbed for it here.
