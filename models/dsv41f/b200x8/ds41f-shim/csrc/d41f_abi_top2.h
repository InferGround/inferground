/* d41f_abi_top2.h - the logits row's top-2, computed where the row is.
 *
 * Why this entry exists
 * ---------------------
 * The greedy decode read the lm_head row back on every step: bf16 [1, vocab] is
 * 2 * 129280 = 258560 B across the bus, the host widened it to f32 (517120 B)
 * and scanned it twice for {top1, top2, top1_value, top2_value, nonfinite}
 * (ds41f-cli/src/decode40.rs, `top2_row`). The reference keeps lm_head and its
 * sampler *outside* the decode graph (model_runner.py:337-367, sampler.py:141-142,
 * sampler_utils.py:20-28) and samples on the device. This entry is that
 * structural alignment for the port's own greedy rule; it is NOT a port of the
 * reference sampler (which clamps the temperature and runs a fixed-point CDF,
 * sampling_params.py:76-79, cuda/random_sampling.py:95-158), because the port's
 * acceptance compares an argmax and documents that difference.
 *
 * Semantics (bit-preserving against the host body)
 * ------------------------------------------------
 * BF16 input is widened exactly; F32 input is read unchanged.
 * Both formats use the same comparisons and scalar output contract.
 *
 *   * top1: strict `>` over an ascending scan, so an exact tie keeps the lowest
 *     index. The scan starts at (index 0, -inf), which is also what the host
 *     reports for a row where nothing beats -inf (an all-NaN row, or an
 *     all--inf row): top1_index = 0, top1_value = -inf.
 *   * top2: the same strict `>` over the same row with top1's index skipped, so
 *     an exact tie between the two best values leaves top2 at the lowest other
 *     index and a margin of exactly 0.0. When nothing beats -inf after the skip
 *     (a one-element row, or every other value NaN / -inf) top2_index is
 *     D41F_TOP2_ABSENT (-1) and top2_value is -inf. The host's `Top2::top2` is
 *     None in exactly those cases.
 *   * nonfinite: the number of NaN, +Inf and -Inf values in the row, counted in
 *     the widened form. A NaN never wins a comparison (every comparison with a
 *     NaN is false), so a nonfinite row still reports the indices the host body
 *     reports; the caller refuses on `nonfinite > 0` exactly as it did before.
 *
 * Descriptor contract
 * -------------------
 *   * `logits`: BF16 or F32, rank 1 [n], or rank 2 [1, n]; the
 *     innermost stride is 1 (elements). n >= 1 and n <= INT32_MAX.
 *   * each output: one element, rank 1 with shape [1] and stride 1.
 *     `top1_index`, `top2_index`, `nonfinite` are i32; `top1_value` and
 *     `top2_value` are f32.
 *   * a scalar output is a 1-element tensor rather than a bare pointer, so the
 *     ABI keeps one operand kind and the caller can place the five words in one
 *     small device block (the port reads them back with a single 20-byte copy).
 *
 * Rejections, all before the first output write: D41F_ERR_INVALID for a null
 * descriptor, a null data pointer or an unknown dtype; D41F_ERR_SHAPE for a
 * wrong rank, extent or stride, or an output that is not exactly one element.
 *
 * Two bodies, one per build (the d41f_indexer rule)
 * -------------------------------------------------
 * `csrc/top2_ops.cpp` always defines the host oracle `d41f_top2_row_ref`. The
 * dispatching entry `d41f_top2_row` is defined by `csrc/cuda/d41f_top2_row_cuda.cu`
 * in a build that compiles it (`-DD41F_TOP2_DEVICE=1`, set by build.rs when the
 * translation unit is present) and by `csrc/top2_ops.cpp` in a build without it.
 * A device build without the translation unit refuses by name instead of falling
 * back to the oracle, because the oracle would read cudaMalloc memory on the CPU:
 * that is a SIGSEGV, not a return code.
 */
#ifndef D41F_ABI_TOP2_H
#define D41F_ABI_TOP2_H

#include <stdint.h>

#include "d41f_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* top2_index value meaning "the row has no second candidate": a one-element row,
 * or every value after top1 is NaN / -inf. */
#define D41F_TOP2_ABSENT (-1)

/* The logits row's top-2 on the device. Bf16 input, five one-element outputs.
 * See the semantics block above for the tie-break and the absent sentinel. */
int32_t d41f_top2_row(const d41f_tensor *logits, d41f_tensor *top1_index,
                      d41f_tensor *top2_index, d41f_tensor *top1_value,
                      d41f_tensor *top2_value, d41f_tensor *nonfinite, void *stream);

/* Which body of `d41f_top2_row` this build linked: 1 = the compiled device
 * launcher, 0 = the host oracle (or the named refusal a device build without the
 * translation unit returns). A caller holding device pointers must see 1: the
 * oracle reads them on the CPU and the failure is a SIGSEGV. */
int32_t d41f_top2_row_dispatch_kind(void);

/* Host oracle: always compiled, never launches. Its operands are host memory.
 * Accepts the same descriptors as the dispatching entry, so a test can drive the
 * exact arithmetic the device body reproduces. */
int32_t d41f_top2_row_ref(const d41f_tensor *logits, d41f_tensor *top1_index,
                          d41f_tensor *top2_index, d41f_tensor *top1_value,
                          d41f_tensor *top2_value, d41f_tensor *nonfinite, void *stream);

/* The descriptor gate the two bodies share: ranks, extents, strides, dtypes and
 * `n`. Writes nothing on failure; no device access, no tensor data read. */
int32_t d41f_int_top2_row_validate(const d41f_tensor *logits, const d41f_tensor *top1_index,
                                   const d41f_tensor *top2_index, const d41f_tensor *top1_value,
                                   const d41f_tensor *top2_value, const d41f_tensor *nonfinite,
                                   int64_t *n);

#ifdef __cplusplus
}
#endif

#endif /* D41F_ABI_TOP2_H */
