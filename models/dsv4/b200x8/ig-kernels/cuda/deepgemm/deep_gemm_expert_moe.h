/* ROUTE-E0 stage-2 P2: masked m-grouped expert MoE C ABI (cell-4 items 2 and 5).
 *
 * This is the additive second surface of the expert-shape DeepGEMM lane. It
 * keeps the same discipline as deep_gemm_expert_route.h: the S1 W-D C ABI
 * (deep_gemm_cabi.h / deep_gemm_cabi.cpp) stays byte-identical, every entry
 * point here is default OFF behind DS_EXPERT_DG, and a caller can reach every
 * W-D, ROUTE-E0 and P2 symbol through this one include.
 *
 * Mechanism baseline: vLLM BatchedDeepGemmExperts -- the per-rank masked (token x expert) batch is
 * one masked m-grouped GEMM for gate|up (N = 2H merged, weights in the
 * existing MXFP4 E2M1 container, zero re-conversion), one fused
 * silu-mul-fp8-quant kernel (the item-5 merge, no separate mid quantisation),
 * and one masked m-grouped down GEMM. Three fat kernels per layer instead of
 * the dp4a small-CTA sea.
 *
 * English-only code (gate: scripts/check-code-english.sh).
 */
#ifndef DEEP_GEMM_EXPERT_MOE_H
#define DEEP_GEMM_EXPERT_MOE_H

#include "deep_gemm_expert_route.h"

#ifdef __cplusplus
extern "C" {
#endif

/* The lane switch is default OFF. Both device entry points below refuse to do
 * work unless DS_EXPERT_DG is set to exactly "1", and return this code when it
 * is not, so a caller can never reach the P2 route by accident. Distinct from
 * DG_ERR_DISABLED (the DS_GEMM_EXPERT_ROUTE lane) so the two switches are
 * separable in logs. */
#define DG_ERR_EXPERT_DG_DISABLED 4

/* ---------------------------------------------------------- W2a G2 surface
 *
 * Stage-2 W2a (the G2 falsification gate): the masked launcher's BLOCK_M is
 * not chosen from expected_m on the pinned DG. `get_layout_candidates` has a
 * single candidate for GemmType::MGroupedMasked whose block_m is
 * heuristics_runtime->get_mk_alignment_for_contiguous_layout()
 * (csrc/jit_kernels/heuristics/sm100.hpp:33-45), and
 * get_theoretical_mk_alignment_for_contiguous_layout() ignores expected_m
 * (heuristics/runtime.hpp:57-64). The two entry points below are therefore the
 * whole lever: set the alignment, then ask the planner what it will launch.
 *
 * They are NOT gated on DS_EXPERT_DG by themselves (they touch no device data
 * and launch no kernel); the engine calls them only when DS_EXPERT_T is set,
 * which requires DS_EXPERT_DG=1, and the device gate calls them with the same
 * contract. Implemented in dg_expert_moe_planner.cpp, which is compiled into
 * libdeep_gemm_cabi.so so the S1 W-D hash-pinned sources stay byte-identical.
 */

/* Set the SM100 masked/contiguous m-grouped M alignment (the masked launcher
 * BLOCK_M). `alignment` must be a multiple of 16 in [16, 256]; the G2 knob
 * arms only {16, 32, 64, 128}. Safe to call before dg_init (it only sets the
 * host heuristics; dg_init does not reset them). Returns DG_OK, or -1 with
 * dg_expert_moe_planner_error() set. */
int dg_set_mk_alignment(int32_t alignment);

/* Read-only planner probe: the masked BLOCK_M the current DG heuristics would
 * choose for the wired expert shape (E groups, T = masked capacity rows per
 * group, H = expert intermediate, K = hidden), at the current alignment. It
 * builds the same GemmDesc the masked launcher builds, runs the same
 * get_best_config<SM100ArchSpec>, and requires the merged gate|up (N = 2H) and
 * the down (N = K) GEMMs to agree on BLOCK_M. Host-only: no kernel compile, no
 * launch, no device memory. Requires dg_init (the SM count comes from the DG
 * host runtime). Returns BLOCK_M > 0, or -1 with
 * dg_expert_moe_planner_error() set. */
int dg_expert_moe_block_m(int32_t e, int32_t t, int32_t h, int32_t k);

/* Last error message of the two W2a entry points on this thread (never NULL;
 * empty after success). Distinct from dg_last_error(), which belongs to the
 * pinned W-D TU. */
const char* dg_expert_moe_planner_error(void);

/* CPU-only self-check: the P2 plan (per-rank masked token x expert grouping,
 * merged gate|up [G, 2H, K] MXFP4 container identity, the fused-kernel host
 * twin including its packed UE8M0 word layout, and the shape gates the device
 * entry points enforce). No CUDA include, no device, no toolkit; red-capable
 * negative controls included. Prints one JSON line per check when verbose != 0,
 * and one final verdict line. Returns DG_OK or DG_ERR_RUNTIME. */
int dg_expert_moe_plan_check(int32_t verbose);

/* Item-5 merge: fused silu-mul-fp8-quant, the vLLM
 * persistent_masked_m_silu_mul_quant mechanism baseline ported as a C kernel.
 *
 *   input             bf16 [E, T, 2H]; gate occupies columns [0, H) and up
 *                     columns [H, 2H) of each token row -- exactly the layout
 *                     the merged gate|up masked GEMM writes to D[G, T, 2H].
 *   tokens_per_expert int32 [E]: the masked_m per-group valid token counts
 *                     (0 <= count <= T); empty experts produce all-zero y_q
 *                     and scale byte 127 (scale 1.0), never garbage.
 *   y_q               fp8 e4m3 [E, T, H], row-major.
 *   y_s               int32 packed UE8M0 in the masked A-SF pack layout the
 *                     deep_gemm launcher reads for gran_k_a = 128: word
 *                     (p * T + t) carries the K-run 4p..4p+3 of token row t
 *                     (little-endian bytes, pack_sf recipe). The scale is the
 *                     per-(expert, 128-K-block) tile exponent, replicated into
 *                     every token row of the tile (the launcher reads the SF
 *                     at 128-row tiles for gran_k_a = 128).
 *
 * act_op selects the gated activation, identical to ig_kernels.cu ig_glu:
 * 0 = plain silu (swiglu), 3 = deepseek4 clamped silu (gate one-sided to 10,
 * up clamped to +-10; the engine's decode activation). Any other value is
 * DG_ERR_ARG, so a new activation can never silently reuse the wrong formula.
 *
 * Scale rule: smallest power-of-two E8M0 exponent with scale >= amax / 448,
 * amax over the silu-mul results of the tile, clamped to [0, 254], amax <= 0
 * -> 127 -- the exact rule of ig_fp8_act_quant.cu fp8_scale_byte, so the
 * fused mid quantisation and the engine's standalone quantiser can never
 * drift. Values are clipped to [-448, 448] in bf16 before the E4M3 round.
 *
 * Constraints: E >= 1, T % 4 == 0 (TMA words; use the 128-aligned masked
 * capacity), H % 128 == 0. Stream semantics match dg_gemm_1d1d (NULL = the
 * per-thread stream). Requires DS_EXPERT_DG=1 and a CUDA device. */
int dg_expert_fused_silu_mul_quant(const void* input, const void* tokens_per_expert,
                                   void* y_q, void* y_s,
                                   int32_t e, int32_t t, int32_t h, int32_t act_op,
                                   void* stream);

/* Stage-2 W2 (`IG_EXPERT_FUSE_PASS=1`): the single-pass real-row form of the
 * fused kernel above. Same operands, same per-element formula, same rounding,
 * same scale rule, same packed word layout, so every VALID row's y_q byte and
 * every y_s word are identical to `dg_expert_fused_silu_mul_quant`'s output for
 * the same inputs. What changes is only the loop shape:
 *   - the bf16-rounded activation is computed once and cached in shared memory
 *     (the tile amax still needs the whole tile before the first byte can be
 *     emitted), instead of being recomputed by the quantise pass;
 *   - the pass walks `tokens_per_expert[g]` real rows instead of the padded T,
 *     and writes no padded y_q byte at all (padded rows are unconstrained by
 *     the masked contract and the engine never reads them).
 * The packed y_s word is still written into every row of the expert's T-row
 * tile (the launcher reads the exponent at 128-row granularity), so the whole
 * SF buffer matches the padded kernel's bytes. Requires DS_EXPERT_DG=1. */
int dg_expert_fused_silu_mul_quant_real(const void* input, const void* tokens_per_expert,
                                        void* y_q, void* y_s,
                                        int32_t e, int32_t t, int32_t h, int32_t act_op,
                                        void* stream);

/* Device gate: the full per-rank chain -- one merged gate|up masked m-grouped
 * GEMM (N = 2H, E4M3 x MXFP4), the fused silu-mul-fp8-quant, one down masked
 * m-grouped GEMM -- against a host fp32 dequant reference. Checks capability
 * (kernel vs dequant(container), linf_rel <= 1.5e-2), quality (kernel vs
 * unquantised fp32 truth, ratio <= 1.5), NaN/Inf, the canary band around the
 * output buffers, and reports per-case segment timings. The absolute
 * truth_rel_rms of this twice-quantised chain is ~0.23 by construction and is
 * printed for diagnosis only; the pass bars are the capability cap and the
 * quality ratio. The host reference uses the device's RN-even E4M3 tie rule,
 * so the cap compares two implementations of the same container, not two
 * different quantisers. Calls dg_init (package_root) itself when
 * package_root != NULL. Requires DS_EXPERT_DG=1, a CUDA device, and the same
 * JIT package the ROUTE-E0 gate uses. */
int dg_expert_moe_gate(const char* package_root, int32_t verbose);

#ifdef __cplusplus
}
#endif

#endif  /* DEEP_GEMM_EXPERT_MOE_H */
