/* d41f_abi_permute.h - the q_b weight/scale row permutation, on the device
 * (the q_b half of FlashMLA's load-time layout recipe).
 *
 * Why this entry exists
 * ---------------------
 * DeepInfer permutes `q_b` at construction: `_permute_q_b_proj_for_fused`
 * (deepinfer/model_executor/models/v4_modules/attn.py:111-120) calls the vendor
 * `permute_q_b_proj`, which launches
 * vendor/FlashMLA/csrc/cuda_kernels/sm100/prefill/sparse/
 * fused_norm_rope_attn_rope_cast_fwd/permute_q_b_proj/kernel.cu. The result is an
 * `nn.Parameter` whose layout the fused MLA entry consumes, and the permutation
 * is never repeated per step.
 *
 * The port did the same permutation on the host in
 * `ds41f_weights::layout::q_b_proj_layout`, which cost 984.3 ms of load
 * for the forty layers (measured). This entry runs the same
 * permutation over device memory: the load uploads the checkpoint's weight and
 * its expanded per-row scale words once, the kernel moves both, and the
 * destination buffers are the resident pair the row-SF GEMM already consumes -
 * no new resident allocation, only the source pair as transient scratch.
 *
 * Scope, stated because the saving is often overstated: the vendor kernel moves
 * ROWS. It does not expand the checkpoint's 32x32 block table onto per-row
 * words; that expansion (`SharedBlockSf::expand_rows` plus the int32 packing)
 * still runs on the host and is the ~480 ms the round-4 report left in the
 * device-permute prediction. `q_b_word_table` produces this entry's `scale`
 * input in source row order; the kernel's output is the destination-order table
 * `q_b_proj_layout` produces on the host.
 *
 * Semantics (byte-identical to the host layout)
 * ---------------------------------------------
 * With `rows = h_q * d_q`, source row `r = h * d_q + d` lands at
 *
 *   dest = (d % 16) + h * 16 + (d / 16) * (h_q * 16)
 *
 * exactly the index expression at `permute_q_b_proj/kernel.cu:25-27`. The
 * weight row is copied whole (`q_lora` bytes) and the scale word
 * `(row, word)` is copied whole (`int32`), so no value changes and the
 * dequantised weight is unchanged: the entry is a regrouping, not arithmetic.
 * The weight destination is row-major; the scale destination is MN-major and
 * uses the caller's `stride[1]`, which is the shape the row-SF GEMM's `sfb`
 * descriptor takes (`d41f_abi_lib.h`, `d41f_gemm_fp8_block_row_sf`).
 *
 * Descriptor contract
 * -------------------
 *   * `weight`     : fp8_e4m3, rank 2, shape [rows, q_lora], stride[1] == 1,
 *                    stride[0] >= q_lora and a multiple of 16 (the vendor copy
 *                    is a 16-byte-granular bulk copy);
 *   * `scale`      : i32, rank 2, shape [rows, words], stride[0] == 1,
 *                    stride[1] >= align_up(rows, 4) and a multiple of 4 (the
 *                    DeepGEMM MN-major alignment rule);
 *   * `weight_out` : fp8_e4m3, same shape/stride rule as `weight`;
 *   * `scale_out`  : i32, same shape/stride rule as `scale`;
 *   * h_q, d_q     : positive; d_q a multiple of 16; h_q * d_q == rows;
 *   * the checkpoint table's granularity must be recoverable: with
 *     `gran = q_lora / (4 * words)`, gran is 32 or 128 (the V4.1 recipes);
 *   * the destination data pointers must differ from the source ones: the
 *     kernel reads a row and writes another row of the same table, so an
 *     in-place call would race.
 *
 * Rejections, all before the first output write: D41F_ERR_INVALID for a null
 * descriptor/data, an unknown dtype or an aliased source/destination;
 * D41F_ERR_UNSUPPORTED for a dtype outside the table above or a granularity
 * other than 32/128; D41F_ERR_SHAPE for a rank, extent or stride that does not
 * match the rules, or h_q * d_q != rows.
 *
 * Two bodies, one per build (the d41f_indexer / d41f_top2_row rule)
 * -------------------------------------------------------------------
 * `csrc/permute_qb_ops.cpp` is always compiled: it owns the shared gate
 * `d41f_int_permute_q_b_proj_validate` and the host oracle
 * `d41f_permute_q_b_proj_ref`, and it defines the dispatching entry as a named
 * refusal in a build without the device body. `csrc/d41f_permute_qb_vendor.cu`
 * is compiled by `build.rs`'s FlashMLA branch (nvcc, the vendor include paths)
 * and defines `d41f_permute_q_b_proj` and
 * `d41f_permute_q_b_proj_dispatch_kind`; that is the only configuration that
 * links the vendor kernel object, because the kernel is what the entry calls.
 * A caller holding device pointers must see dispatch kind 1: the oracle reads
 * them on the CPU and the failure is a SIGSEGV rather than a status code.
 */
#ifndef D41F_ABI_PERMUTE_H
#define D41F_ABI_PERMUTE_H

#include <stdint.h>

#include "d41f_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* The row permutation on the device. See the semantics block above. */
int32_t d41f_permute_q_b_proj(const d41f_tensor *weight, const d41f_tensor *scale,
                              d41f_tensor *weight_out, d41f_tensor *scale_out,
                              int32_t h_q, int32_t d_q, void *stream);

/* Which body of `d41f_permute_q_b_proj` this build linked: 1 = the compiled
 * device launcher, 0 = the named refusal of a build without it. */
int32_t d41f_permute_q_b_proj_dispatch_kind(void);

/* Host oracle: always compiled, reads and writes host memory only. It is the
 * byte-identity baseline the device body must reproduce, and the Rust layout
 * test drives it on a synthetic checkpoint. */
int32_t d41f_permute_q_b_proj_ref(const d41f_tensor *weight, const d41f_tensor *scale,
                                  d41f_tensor *weight_out, d41f_tensor *scale_out,
                                  int32_t h_q, int32_t d_q, void *stream);

/* The descriptor gate the two bodies share. Writes nothing on failure; no
 * tensor data is read. On success `*rows` and `*words` hold the logical extents
 * the permutation walks. */
int32_t d41f_int_permute_q_b_proj_validate(const d41f_tensor *weight,
                                           const d41f_tensor *scale,
                                           const d41f_tensor *weight_out,
                                           const d41f_tensor *scale_out, int32_t h_q,
                                           int32_t d_q, int64_t *rows, int64_t *words);

#ifdef __cplusplus
}
#endif

#endif /* D41F_ABI_PERMUTE_H */
