/* Stage-2 W2a (G2 gate): masked-capacity planner probes for DeepGEMM.
 *
 * Two additive C ABI entry points, default-inert and read-only unless the
 * caller explicitly moves the planner:
 *
 *   dg_set_mk_alignment(t)   set the SM100 masked/contiguous m-grouped M
 *                            alignment, i.e. the masked launcher BLOCK_M.
 *   dg_expert_moe_block_m    ask the pinned DG heuristics which BLOCK_M they
 *                            would launch for an (E, T, H, K) masked expert
 *                            shape at the current alignment.
 *
 * Why this file exists at all (the G2 falsification gate):
 *   On the pinned DeepGEMM (057ca5964) the masked layout has a SINGLE layout
 *   candidate whose block_m is heuristics_runtime->get_mk_alignment_for_
 *   contiguous_layout() (csrc/jit_kernels/heuristics/sm100.hpp:33-45), and
 *   get_theoretical_mk_alignment_for_contiguous_layout() ignores expected_m
 *   (heuristics/runtime.hpp:57-64 returns 256, i.e. NOT 128, for SM100).
 *   Therefore expected_m CANNOT move BLOCK_M on this pin: the only lever is
 *   the runtime alignment. dg_expert_moe_block_m reports what the planner
 *   actually returns for the wired shape (it runs the same
 *   get_best_config<SM100ArchSpec> the launcher runs), so the G2 measurement
 *   reads the planner rather than our assumption.
 *
 * Placement:
 *   The S1 W-D C ABI sources (deep_gemm_cabi.h/.cpp/deep_gemm_cabi_selftest.cpp)
 *   are hash-pinned by scripts/dsv4/deepgemm-build.sh as "byte-identical". This
 *   TU is compiled into the same libdeep_gemm_cabi.so, so the new symbols sit
 *   next to the W-D ones without touching those pinned files.
 *
 * English-only code (gate: scripts/check-code-english.sh).
 */
#include "deep_gemm_expert_moe.h"

#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <string>

#include "csrc/runtime/jit.hpp"
#include "csrc/runtime/runtime.hpp"
#include "csrc/jit_kernels/impls/sm100_fp8_fp4_gemm_1d1d.hpp"

namespace {

thread_local std::string g_planner_error;

int planner_fail(const std::string& message) {
    g_planner_error = message;
    return -1;
}

// The DeepGEMM host runtime owns a self-managed cuBLASLt handle and its
// destructor double-frees during __cxa_finalize (the M8 teardown fix in
// deep_gemm_cabi.cpp). A probe can be the first and only code that constructs
// `deep_gemm::runtime`, so keep a leaked reference here too; the process is
// exiting anyway and the OS reclaims the address space.
std::shared_ptr<deep_gemm::Runtime>* g_planner_runtime_keepalive = nullptr;

void keep_runtime_alive() {
    if (g_planner_runtime_keepalive == nullptr)
        g_planner_runtime_keepalive =
            new std::shared_ptr<deep_gemm::Runtime>(deep_gemm::runtime.get());
}

// The masked expert shape the engine / device gate wires: A E4M3 [E, T, K],
// B packed E2M1 [E, N, K], D bf16 [E, T, N] with the merged gate|up N = 2H or
// the down N = K. Descriptor fields follow the launcher's own construction in
// csrc/jit_kernels/impls/sm100_fp8_fp4_gemm_1d1d.hpp:254-330.
deep_gemm::GemmDesc masked_desc(int32_t e, int32_t t, int32_t n, int32_t k) {
    return deep_gemm::GemmDesc{
        .gemm_type = deep_gemm::GemmType::MGroupedMasked,
        .kernel_type = deep_gemm::KernelType::Kernel1D1D,
        .m = t,
        .n = n,
        .k = k,
        .num_groups = e,
        .a_dtype = c10::kFloat8_e4m3fn,
        .b_dtype = c10::kInt8,  // kPackedFP4
        .cd_dtype = c10::kBFloat16,
        .major_a = cute::UMMA::Major::K,
        .major_b = cute::UMMA::Major::K,
        .with_accumulation = false,
        .num_sms = 0,  // filled by the caller from deep_gemm::runtime
        .tc_util = 0,
        .compiled_dims = "",
        .expected_m = t,
        .expected_n = n,
        .expected_k = k,
        .expected_num_groups = e,
    };
}

// Planner BLOCK_M for one masked expert GEMM. Host-only: the heuristic runs
// `get_best_config<SM100ArchSpec>` and reads the layout it would launch; no
// kernel is compiled and no device work is enqueued. Requires dg_init (the
// device/SM count comes from deep_gemm::runtime, i.e. DeepJIT).
int block_m_for(int32_t e, int32_t t, int32_t n, int32_t k) {
    if (e < 1 or t < 1 or n < 1 or k < 1)
        return planner_fail("dg_expert_moe_block_m: non-positive shape");
    try {
        auto desc = masked_desc(e, t, n, k);
        keep_runtime_alive();
        desc.num_sms = deep_gemm::runtime->get_num_sms();
        desc.tc_util = deep_gemm::runtime->get_tc_util();
        if (desc.num_sms <= 0)
            return planner_fail("dg_expert_moe_block_m: DG reports no SMs (dg_init not called?)");
        const auto config = deep_gemm::get_best_config<deep_gemm::SM100ArchSpec>(desc);
        if (config.layout.block_m <= 0)
            return planner_fail("dg_expert_moe_block_m: the planner returned block_m <= 0");
        return config.layout.block_m;
    } catch (const std::exception& error) {
        return planner_fail(std::string("dg_expert_moe_block_m: ") + error.what());
    } catch (...) {
        return planner_fail("dg_expert_moe_block_m: unknown exception");
    }
}

}  // namespace

extern "C" const char* dg_expert_moe_planner_error(void) {
    return g_planner_error.c_str();
}

extern "C" int dg_set_mk_alignment(int32_t alignment) {
    // The masked launcher's BLOCK_M is a tcgen05 UMMA N: multiples of 16 up to
    // 256. The engine knob only arms {16, 32, 64, 128}; the ABI is wider on
    // purpose so a future arm does not need a new symbol.
    if (alignment < 16 or alignment > 256 or alignment % 16 != 0) {
        char message[160];
        std::snprintf(message, sizeof(message),
                      "dg_set_mk_alignment: %d is not a multiple of 16 in [16, 256]", alignment);
        return planner_fail(message);
    }
    try {
        deep_gemm::heuristics_runtime->set_mk_alignment_for_contiguous_layout(alignment);
        if (deep_gemm::heuristics_runtime->get_mk_alignment_for_contiguous_layout() != alignment)
            return planner_fail("dg_set_mk_alignment: the DG heuristic did not keep the value");
        g_planner_error.clear();
        return DG_OK;
    } catch (const std::exception& error) {
        return planner_fail(std::string("dg_set_mk_alignment: ") + error.what());
    } catch (...) {
        return planner_fail("dg_set_mk_alignment: unknown exception");
    }
}

extern "C" int dg_expert_moe_block_m(int32_t e, int32_t t, int32_t h, int32_t k) {
    // The G2 shape is the merged gate|up GEMM (N = 2H) and the down GEMM
    // (N = K). Both must plan the SAME block_m; a disagreement means the shape
    // pair no longer shares the masked tile and is reported as an error rather
    // than silently returning one of the two.
    const int block_m_gate_up = block_m_for(e, t, 2 * h, k);
    if (block_m_gate_up <= 0)
        return block_m_gate_up;
    const int block_m_down = block_m_for(e, t, k, h);
    if (block_m_down <= 0)
        return block_m_down;
    if (block_m_down != block_m_gate_up) {
        char message[192];
        std::snprintf(message, sizeof(message),
                      "dg_expert_moe_block_m: gate|up block_m=%d != down block_m=%d",
                      block_m_gate_up, block_m_down);
        return planner_fail(message);
    }
    g_planner_error.clear();
    return block_m_gate_up;
}
