/* ROUTE-E0: C ABI surface of the expert-shape DeepGEMM route lane.
 *
 * Separate from deep_gemm_cabi.h on purpose: the S1 W-D C ABI (deep_gemm_cabi.h
 * and deep_gemm_cabi.cpp) is left byte-identical, so the default-off claim for
 * this lane is provable with a source hash instead of an argument. This header
 * only declares the additive entry points and includes the W-D header, so a
 * caller can still reach every W-D symbol through one include.
 *
 * English-only code (gate: scripts/check-code-english.sh).
 */
#ifndef DEEP_GEMM_EXPERT_ROUTE_H
#define DEEP_GEMM_EXPERT_ROUTE_H

#include "deep_gemm_cabi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* The lane switch is default OFF. Both entry points below refuse to do work
 * unless DS_GEMM_EXPERT_ROUTE is set to 1, and return this code when it is
 * not, so a caller can never reach the expert route by accident. */
#define DG_ERR_DISABLED 3

/* CPU-only self-check: expert-shape plan (world / local experts / masked and
 * contiguous M), the m%128 alignment gate, and the MXFP4 / MXFP8 block-scale
 * container round-trip. No CUDA include, no device, no toolkit. Prints one
 * JSON line per result when verbose != 0. Returns DG_OK or DG_ERR_RUNTIME. */
int dg_expert_plan_check(int32_t verbose);

/* Device gate: builds expert-shape operands in the official MXFP4 (weights) /
 * MXFP8 (activations) containers, runs the masked and the m-grouped contiguous
 * SM100 1D1D launcher through the W-D C ABI, and compares every output element
 * against a host fp32 dequant reference (capability) and against the
 * unquantised fp32 truth (quality). Checks NaN/Inf, checks a canary band around
 * D for the flattened 2D TMA store overrun, and reports per-case segment
 * timings. Calls dg_init(package_root) itself when package_root != NULL.
 * Requires DS_GEMM_EXPERT_ROUTE=1 in the environment. */
int dg_expert_gate(const char* package_root, int32_t verbose);

/* Effective DeepJIT configuration actually in use by this process, as one JSON
 * object (python_library_root / include_dirs / include_prefixes / env origin).
 * Discipline: a JIT/compile call site must print this
 * before the first compile. Implemented in deep_gemm_cabi_jitinfo.cpp so
 * deep_gemm_cabi.cpp stays byte-identical. Returns a thread-local buffer owned
 * by the library; NULL when the JIT has not been constructed. */
const char* dg_jit_info_json(void);

/* ROUTE-E0 paired A/B, parent item vi: md5 of the weight slab each arm actually
 * consumes, built from the same fp32 source (value_at seed 0xB0). which = 0 is
 * the mmq arm ggml MXFP4 slab, 1 is the DeepGEMM E2M1-pair container plus its
 * SF array, 2 is the RFC 1321 known-answer test on the three ASCII letters a b c
 * (rc 0 only when the digest matches the published value). Host-only: no device,
 * no toolkit. */
int dg_expert_slab_md5(int which, int rows, int cols, char* out, int out_cap);

/* Paired A/B wiring rehearsal: create two CUDA events, record them around real
 * stream work, read the elapsed time back, and return a JSON object carrying the
 * counts and both first and last readings plus performance_claim false. It exists
 * so the wiring can be validated in a short lease WITHOUT producing a
 * performance number. 0 = ok. */
int dg_expert_event_rehearsal(int iters, char* out, int out_cap);

#ifdef __cplusplus
}
#endif

#endif  /* DEEP_GEMM_EXPERT_ROUTE_H */
