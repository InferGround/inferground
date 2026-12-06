/* d41f_abi_w4a_sched.h - scheduling entries, group "sched".
 *
 * Upstream module: schedule_mtp_varlen.py, factory
 * compute_seqlens_q_by_confidence_rates_tl(nextn). One Python entry that emits
 * two sequential GPU kernels (phase 1 cumulative confidence rates, phase 2
 * global rank count). The host oracle (csrc/w4a_sched_ops.cpp) and the parity
 * tests pin the semantics, including two negative cases that must make a gate red.
 *
 * WIRING: d41f_abi_w4.h includes this header next to the other
 * d41f_abi_w4a_* includes:
 *
 *     #include "d41f_abi_w4a_sched.h"
 *
 * Group rules (on top of the d41f_abi_w4.h contract):
 *   - dtypes are pinned: remap and seqlens_q are i32 (5);
 *     prev_confidence_rates and cum_rates are f32 (0). Anything else is
 *     D41F_ERR_UNSUPPORTED.
 *   - every tensor is contiguous: a 1-D tensor has stride[0] == 1, a 2-D
 *     tensor has stride[1] == 1 and stride[0] == shape[1]. No row pad, unlike
 *     most other d41f_abi_w4a_* groups. The emitted kernels index
 *     `seq * nextn + pos` as a flat offset with `nextn` baked in as the factory constant (see
 *     vendor/TileLang/kernels/w4a/compute_seqlens_q_by_confidence_rates_tl/
 *     nextn1|nextn3/kernel.cu), and the generated host stub (host.c) asserts
 *     shape[1] == nextn while only relaxing the packed-stride check for a
 *     single row. A padded descriptor would therefore be a silent misread on
 *     device, so the host reference rejects it as a shape error.
 *   - nextn is the TileLang factory argument, a runtime scalar here. Only the
 *     `nextn1` and `nextn3` variants are exported (index.json lists those two;
 *     there is no nextn2 artifact under the entry), so a later CUDA binding can
 *     serve 1 and 3 and must return D41F_ERR_UNSUPPORTED for every other
 *     value. The host reference computes any nextn >= 1, which keeps the oracle
 *     usable for the full `nextn in {1,2,3}` matrix.
 *   - every scalar and descriptor is validated before the first write, so a
 *     rejected call leaves cum_rates and seqlens_q untouched. Values held in
 *     device buffers cannot be validated by a launcher, so the remap domain
 *     check belongs to the host reference only (see the entry comment).
 */
#pragma once

#include <stdint.h>

#include "d41f_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* 4.4 schedule_mtp_varlen.py::compute_seqlens_q_by_confidence_rates_tl(nextn)
 *
 * One ABI entry that runs both upstream phases in order on one stream:
 *
 *   remap[num_seqs]                         i32 input, in {-1} u [0, n_prev_seq)
 *   prev_confidence_rates[n_prev_seq,nextn] f32 input
 *   cum_rates[num_seqs,nextn]               f32 output
 *   seqlens_q[num_seqs]                     i32 output
 *   nextn >= 1 (factory argument), total_q (i32 scalar)
 *
 * Phase 1 (upstream `_compute_seqlens_q_by_confidence_rates_kernel`, grid
 * num_seqs, block (128,1,1), smem 0). For every sequence with
 * prev_idx = remap[seq]:
 *
 *     acc = 1
 *     if prev_idx == -1: acc = 0                 # fresh sequence
 *     for pos in [0, nextn):
 *         if prev_idx != -1:
 *             acc = acc * prev_confidence_rates[prev_idx, pos]
 *         cum_rates[seq, pos] = acc
 *
 * so a fresh sequence gets nextn zeros, not ones.
 *
 * Phase 2 (upstream `_compute_seqlens_q_by_confidence_rates_kernel_1`, grid
 * num_seqs, block (128,1,1), smem 512), run after phase 1 has completed:
 *
 *     rank[seq,pos] = |{ (other_seq, other_pos) :
 *           rate(other) > rate(seq,pos)
 *        or (rate(other) == rate(seq,pos)
 *            and other_seq*nextn + other_pos < seq*nextn + pos) }|
 *     extra_budget  = total_q - num_seqs         # int32 arithmetic
 *     num_tokens    = |{ pos : rank[seq,pos] < extra_budget }|
 *     seqlens_q[seq] = 1 + num_tokens            # int32 arithmetic
 *
 * A higher rate wins and a tie goes to the lower flat index
 * (seq * nextn + pos, pos fastest), which is the only deterministic behaviour
 * in the entry. `extra_budget` is the budget BEYOND the single mandatory q
 * position every sequence owns, hence total_q - num_seqs; using total_q without
 * the subtraction inflates seqlens_q. The rank counts all num_seqs*nextn
 * positions, including the querying sequence's own positions, so the best rate
 * has rank 0 and is funded by any positive budget.
 *
 * Contract details the host reference enforces:
 *   - nextn >= 1;
 *   - remap is non-empty and every entry is -1 or in [0, n_prev_seq); an entry
 *     outside that set is D41F_ERR_INVALID and nothing is written;
 *   - num_seqs * nextn must fit int32 (the device flat index and the rank
 *     counter are int32);
 *   - n_prev_seq == 0 is legal and means "the previous batch had no rows": the
 *     prev_confidence_rates descriptor is then [0,nextn] and its data pointer
 *     may be null, provided every remap entry is -1. This mirrors the
 *     generated host stub's `n_prev_seq == 0 || data != NULL` rule. A remap hit
 *     with n_prev_seq == 0 is rejected.
 *   - total_q is unconstrained: a value below num_seqs makes extra_budget
 *     negative (no position is funded) and the subtraction wraps in int32
 *     exactly like the device expression. Rejected only for malformed
 *     descriptors, never for the magnitude of total_q.
 *
 * `n_prev_seq` is derived from prev_confidence_rates->shape[0], `num_seqs`
 * from remap->shape[0]; both must agree with cum_rates and seqlens_q.
 *
 * CUDA TAKEOVER (not bound in this task): both phases are two launches on
 * `stream` in this order, without a PDL attribute. The emitted bodies call
 * cudaGridDependencySynchronize, which is a no-op for a kernel launched without
 * programmatic stream serialization, so plain stream order supplies the
 * phase-1 -> phase-2 dependency and the ABI call is PDL-free sequential:
 *   phase 1: variant nextn1|nextn3, grid (num_seqs,1,1), block (128,1,1),
 *            smem 0, args {cum_rates, prev_confidence_rates, remap,
 *            n_prev_seq, num_seqs};
 *   phase 2: variant nextn1|nextn3, grid (num_seqs,1,1), block (128,1,1),
 *            smem 512, args {cum_rates, seqlens_q, num_seqs, total_q}.
 * Note for the binding task: manifest.json for the second kernel records
 * grid_parsed [num_seqs,128,1], n_grid_dims 2 and
 * grid_confidence "low: host stack has an extra trailing slot"; host.c shows
 * the real stack (4 params, grid = num_seqs, block = (128,1,1), smem = 512,
 * then one trailing 0 slot). Use grid num_seqs / block 128 / smem 512, never
 * the parsed fields. The two variants export identical symbol names, so the
 * launcher TU must rename the factory symbol per include, like the other w4a_*
 * binding files do.
 *
 * The emitted device kernel legalizes an out-of-range prev_idx load to 0.0
 * (TileLang bounds check in kernel.cu) instead of reading out of bounds, so an
 * out-of-contract device call yields zero rates while this host reference
 * rejects it. The CUDA dispatcher cannot read remap values on the host, so the
 * divergence is only observable for out-of-contract input and is recorded here
 * on purpose.
 */
int32_t d41f_seqlens_q_by_confidence_rates(const d41f_tensor *remap,
                                           const d41f_tensor *prev_confidence_rates,
                                           d41f_tensor *cum_rates, d41f_tensor *seqlens_q,
                                           int32_t nextn, int32_t total_q, void *stream);

/* Host reference (oracle) of the entry above.
 *
 * Same signature, same validation, same phases and same int32 arithmetic, but
 * always computed on the host: it is what the parity harness compares against
 * and what the oracle unit tests call. It exists in every build (mock and
 * CUDA).
 *
 * Dispatch rule (no runtime fallback):
 *   - DS41F_WITH_CUDA_OPS=1 and a bound variant: a launcher TU defines
 *     d41f_seqlens_q_by_confidence_rates strongly and calls the two compiled
 *     TileLang kernels; an unbound variant returns D41F_ERR_UNSUPPORTED with a
 *     message naming the requested nextn and the bound variants. It never
 *     silently runs the host reference.
 *   - DS41F_WITH_CUDA_OPS unset/0: the weak definition in w4a_sched_ops.cpp is
 *     the only one, so d41f_seqlens_q_by_confidence_rates is the host
 *     reference (mock build, sandbox).
 */
int32_t d41f_seqlens_q_by_confidence_rates_ref(const d41f_tensor *remap,
                                               const d41f_tensor *prev_confidence_rates,
                                               d41f_tensor *cum_rates, d41f_tensor *seqlens_q,
                                               int32_t nextn, int32_t total_q, void *stream);

#ifdef __cplusplus
}
#endif
