/* w4c_fused_cuda.cu - CUDA launchers for the first "fused" operator group.
 *
 * Binds the offline TileLang exports vendored under
 * models/dsv41f/b200x8/vendor/TileLang/kernels/w4bcd/ behind three C ABI entries:
 *
 *   d41f_sum_smaller_probs          <- sum_smaller_probs_tl/v4096            (1 variant)
 *   d41f_apply_token_bitmask_by_step <- apply_token_bitmask_by_step_inplace_tl
 *                                       /{v4096_ftp0, v4096_ftp1}            (2 variants)
 *   d41f_fused_sample               <- fused_sample_tl/{v4096_s0_r0, v4096_s1_r0,
 *                                                       v4096_s1_r1}          (3 variants)
 *
 * That is 6 bound variants over 9 kernels: every fused_sample variant is a pair
 * (the LSE kernel, then the sampling/selection body), exactly like upstream.
 *
 * Four rules govern this file, copied from csrc/cuda/w4c_sampling_cuda.cu.
 *
 * 1. The generated kernel.cu is included verbatim; only the kernel symbols are
 *    renamed with macros, because the variants of one entry export the same name.
 *    The export is a read-only artifact: no line of it is edited.
 *
 * 2. Argument order is taken from the variant's manifest.json
 *    (`kernels[].params_cu_order`), never from the source signature we happen to
 *    read: the manifest is the authoritative record of the argument list the
 *    export compiler emitted, including the outputs-first order.
 *
 * 3. Grid/block/smem come from csrc/d41f_w4c_fused_launch_table.h, whose numbers
 *    are reverse-solved from each variant's host.c launch stack. The manifests
 *    report smem 0 for all five entries of this group while host.c pushes 512 B
 *    (fused_sample LSE), 18544 B / 33920 B (fused_sample body), 2048 B
 *    (sum_smaller_probs) and 1024 B (apply_token_bitmask); the header is the
 *    single source and the non-GPU gate in src/w4c_fused.rs re-derives it.
 *
 * 4. Every launch is followed by cudaGetLastError() and a failure is reported
 *    through d41f_internal_set_error with the entry name, the variant name and
 *    the error code, then returned as D41F_ERR_BACKEND. The slot is cleared
 *    before each launch as well, because the CUDA error state is sticky and a
 *    stale failure would be attributed to the next launch. That lesson came out
 *    of binding the gather/kvcache and quant/dflash groups.
 *
 * Factory scalars baked into the device code select the variant:
 *   - sum_smaller_probs: vocab_size 4096 (the row tile and the 512-lane reducer
 *     are code, not arguments);
 *   - apply_token_bitmask: vocab_size 4096 and has_ftp 0 / 1;
 *   - fused_sample: vocab_size 4096 and the (do_sample, do_reject_sampling)
 *     tuple (0,0), (1,0) or (1,1).
 * A tuple with no bound variant returns D41F_ERR_UNSUPPORTED and the message
 * names the tuple. There is no fallback to the host reference.
 *
 * RNG: the exported fused_sample kernels call curand
 * (`curand_init(seq_seeds[row] + seed_offset, sample_positions[row] * 3, 0)` and
 * `curand()`), so the sampled token ids, accept flags and accept probabilities
 * come from Philox4_32_10 *on the device*. The host oracle consumes the ABI's
 * pre-drawn uniform stream instead (d41f_fused_sample_args::rng_uniforms); the
 * two streams are only identical if the caller pre-draws exactly that sequence.
 * The launcher therefore does not read rng_uniforms at all - it is an oracle-side
 * input - and the parity harness compares the deterministic outputs byte for byte
 * and the RNG-dependent ones by device determinism (see src/w4c_fused.rs).
 *
 * Validation here is descriptor-level only (rank, dtype, layout, shape
 * agreement, the geometry each variant hard-codes, and the alignment the emitted
 * vector loads need). The host oracle also validates *values* held in the
 * buffers (mask entries in {0,1}, sample_positions >= 0, in-range ftp rows,
 * per-position vocabulary checks); a CUDA launch cannot read device buffers on
 * the host, so those checks stay with d41f_<op>_ref, exactly as documented for
 * the earlier launchers.
 *
 * Ordering: the exported bodies open with cudaGridDependencySynchronize() and the
 * manifests report pdl=true / pdl_trigger=false. The launches below are plain
 * <<<>>> launches, so the kernels are fully serialized on the stream - strictly
 * stronger than the programmatic dependency they were traced with - and the LSE
 * launch of fused_sample is ordered before the body launch that reads the
 * workspace. Byte results are unaffected.
 */

#include <cuda_runtime.h>

#include <cstdarg>
#include <cstdint>
#include <cstdio>

#include "d41f_abi.h"
#include "d41f_abi_w4c_fused.h"
#include "d41f_internal.h"

/* Launch geometry, single-sourced from csrc/d41f_w4c_fused_launch_table.h. */
#define D41F_W4C_FUSED_LAUNCH(id, threads, smem, grid_dims, kernel, host) kGeom_##id,
enum : int32_t {
#include "d41f_w4c_fused_launch_table.h"
    kGeomCount
};
#undef D41F_W4C_FUSED_LAUNCH

struct LaunchGeometry {
    int32_t threads;
    int64_t smem;
};

#define D41F_W4C_FUSED_LAUNCH(id, threads, smem, grid_dims, kernel, host) {threads, smem},
static const LaunchGeometry kLaunches[] = {
#include "d41f_w4c_fused_launch_table.h"
};
#undef D41F_W4C_FUSED_LAUNCH

static_assert(sizeof(kLaunches) / sizeof(kLaunches[0]) == kGeomCount,
              "launch table and geometry enum disagree");

/* ------------------------------------------------------------------ kernels */

/* The vendored debug.h, which every generated kernel.cu includes, defines
 * non-inline __device__ entities with external linkage. The w4a_*, w4b_* and
 * w4c_sampling launcher TUs already rename them to their own names; this TU needs a fourth set
 * or the link fails with duplicate symbols. The kernels never call them. */
#define debug_print_msg tl_w4c_fused_debug_print_msg
#define debug_print_buffer_value tl_w4c_fused_debug_print_buffer_value

/* sum_smaller_probs_tl: one variant (vocab_size 4096). */
#define _sum_smaller_probs_kernel tl_w4c_sum_smaller_probs_4096
#include "../../../vendor/TileLang/kernels/w4bcd/sum_smaller_probs_tl/v4096/kernel.cu"
#undef _sum_smaller_probs_kernel

/* apply_token_bitmask_by_step_inplace_tl: 2 variants (has_ftp 0 / 1). */
#define _apply_token_bitmask_by_step_inplace_kernel tl_w4c_bitmask_no_ftp_4096
#include "../../../vendor/TileLang/kernels/w4bcd/apply_token_bitmask_by_step_inplace_tl/v4096_ftp0/kernel.cu"
#undef _apply_token_bitmask_by_step_inplace_kernel

#define _apply_token_bitmask_by_step_inplace_kernel tl_w4c_bitmask_ftp_4096
#include "../../../vendor/TileLang/kernels/w4bcd/apply_token_bitmask_by_step_inplace_tl/v4096_ftp1/kernel.cu"
#undef _apply_token_bitmask_by_step_inplace_kernel

/* fused_sample_tl: 3 variants, 2 kernels each (LSE + body). */
#define _fused_sample_kernel tl_w4c_fused_sample_lse_s0r0
#define _fused_sample_kernel_1 tl_w4c_fused_sample_body_s0r0
#include "../../../vendor/TileLang/kernels/w4bcd/fused_sample_tl/v4096_s0_r0/kernel.cu"
#undef _fused_sample_kernel
#undef _fused_sample_kernel_1

#define _fused_sample_kernel tl_w4c_fused_sample_lse_s1r0
#define _fused_sample_kernel_1 tl_w4c_fused_sample_body_s1r0
#include "../../../vendor/TileLang/kernels/w4bcd/fused_sample_tl/v4096_s1_r0/kernel.cu"
#undef _fused_sample_kernel
#undef _fused_sample_kernel_1

#define _fused_sample_kernel tl_w4c_fused_sample_lse_s1r1
#define _fused_sample_kernel_1 tl_w4c_fused_sample_body_s1r1
#include "../../../vendor/TileLang/kernels/w4bcd/fused_sample_tl/v4096_s1_r1/kernel.cu"
#undef _fused_sample_kernel
#undef _fused_sample_kernel_1

#undef debug_print_msg
#undef debug_print_buffer_value

namespace {

/* Reports through the shim's single thread-local slot, like every other TU. */
int32_t failf(int32_t code, const char *format, ...) {
    char message[256];
    va_list args;
    va_start(args, format);
    std::vsnprintf(message, sizeof(message), format, args);
    va_end(args);
    d41f_internal_set_error(message);
    return code;
}

/* The variant the last call on this thread selected. */
thread_local const char *g_last_variant = "";
void note_variant(const char *name) { g_last_variant = name; }

/* Clears a stale sticky error, then launches, then attributes the outcome. */
void clear_error() { (void)cudaGetLastError(); }

int32_t launch_error(const char *entry, const char *variant) {
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return failf(D41F_ERR_BACKEND, "%s[%s]: cudaGetLastError %d (%s)", entry, variant,
                     static_cast<int>(err), cudaGetErrorString(err));
    }
    return D41F_OK;
}

/* The single tuple this group binds. Every variant bakes vocab_size 4096 into
 * its code, so any other vocabulary has no device path. */
constexpr int32_t kBoundVocab = 4096;

/* Descriptor gates: a dtype mismatch is D41F_ERR_UNSUPPORTED (this backing cannot
 * serve that descriptor), a malformed or shape-inconsistent one is
 * D41F_ERR_INVALID / D41F_ERR_SHAPE. */
constexpr int32_t kI32 = D41F_DTYPE_I32;
constexpr int32_t kF32 = D41F_DTYPE_F32;
constexpr int32_t kU8 = D41F_DTYPE_U8;

int32_t require_tensor(const d41f_tensor *tensor, const char *role, int32_t ndim, int32_t dtype) {
    if (tensor == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: descriptor is null", role);
    }
    if (d41f_check_tensor(tensor) != D41F_OK) {
        return failf(D41F_ERR_INVALID, "%s: malformed descriptor", role);
    }
    if (tensor->ndim != ndim) {
        return failf(D41F_ERR_SHAPE, "%s: expected %d-D, got ndim %d", role, static_cast<int>(ndim),
                     static_cast<int>(tensor->ndim));
    }
    if (tensor->dtype != dtype) {
        return failf(D41F_ERR_UNSUPPORTED, "%s: dtype %d is not the variant's dtype %d", role,
                     static_cast<int>(tensor->dtype), static_cast<int>(dtype));
    }
    return D41F_OK;
}

int32_t require_flat(const d41f_tensor *tensor, const char *role, int32_t dtype, int64_t len) {
    int32_t rc = require_tensor(tensor, role, 1, dtype);
    if (rc != D41F_OK) {
        return rc;
    }
    if (tensor->shape[0] != len) {
        return failf(D41F_ERR_SHAPE, "%s: has %lld elements, expected %lld", role,
                     static_cast<long long>(tensor->shape[0]), static_cast<long long>(len));
    }
    if (tensor->stride[0] != 1) {
        return failf(D41F_ERR_UNSUPPORTED, "%s: 1-D tensor must be dense, stride[0] is %lld", role,
                     static_cast<long long>(tensor->stride[0]));
    }
    return D41F_OK;
}

/* Strided 2-D with a dense last axis; the row stride is used verbatim. */
int32_t require_matrix(const d41f_tensor *tensor, const char *role, int32_t dtype, int64_t rows,
                       int64_t cols) {
    int32_t rc = require_tensor(tensor, role, 2, dtype);
    if (rc != D41F_OK) {
        return rc;
    }
    if (tensor->shape[0] != rows || tensor->shape[1] != cols) {
        return failf(D41F_ERR_SHAPE, "%s: shape is [%lld, %lld], expected [%lld, %lld]", role,
                     static_cast<long long>(tensor->shape[0]),
                     static_cast<long long>(tensor->shape[1]), static_cast<long long>(rows),
                     static_cast<long long>(cols));
    }
    if (tensor->stride[1] != 1) {
        return failf(D41F_ERR_UNSUPPORTED, "%s: last axis must be dense, stride[1] is %lld", role,
                     static_cast<long long>(tensor->stride[1]));
    }
    if (tensor->stride[0] < cols) {
        return failf(D41F_ERR_SHAPE, "%s: stride[0] %lld is below the row width %lld", role,
                     static_cast<long long>(tensor->stride[0]), static_cast<long long>(cols));
    }
    return D41F_OK;
}

/* 1-D, shape-checked, stride free (the kernels take an explicit stride). */
int32_t require_vector(const d41f_tensor *tensor, const char *role, int32_t dtype, int64_t len) {
    int32_t rc = require_tensor(tensor, role, 1, dtype);
    if (rc != D41F_OK) {
        return rc;
    }
    if (tensor->shape[0] != len) {
        return failf(D41F_ERR_SHAPE, "%s: has %lld elements, expected %lld", role,
                     static_cast<long long>(tensor->shape[0]), static_cast<long long>(len));
    }
    return D41F_OK;
}

/* A 64-bit payload described as an 8-byte u8 view (the dflash convention). */
int32_t require_u64_view(const d41f_tensor *tensor, const char *role, int64_t count) {
    return require_flat(tensor, role, kU8, count * 8);
}

/* 16-byte alignment and a 4-element row stride, as the emitted vector loads need. */
int32_t require_aligned(const d41f_tensor *tensor, const char *role, int64_t elements_per_row) {
    if (reinterpret_cast<uintptr_t>(tensor->data) % 16u != 0u) {
        return failf(D41F_ERR_UNSUPPORTED, "%s: base pointer is not 16-byte aligned", role);
    }
    if (elements_per_row % 4 != 0) {
        return failf(D41F_ERR_UNSUPPORTED, "%s: row stride %lld is not a multiple of 4 elements",
                     role, static_cast<long long>(elements_per_row));
    }
    return D41F_OK;
}

const int32_t *i32c(const d41f_tensor *t) { return static_cast<const int32_t *>(t->data); }
int32_t *i32m(d41f_tensor *t) { return static_cast<int32_t *>(t->data); }
const float *f32c(const d41f_tensor *t) { return static_cast<const float *>(t->data); }
float *f32m(d41f_tensor *t) { return static_cast<float *>(t->data); }
const uint8_t *u8c(const d41f_tensor *t) { return static_cast<const uint8_t *>(t->data); }
/* apply_token_bitmask masks logits in place: the ABI declares the descriptor const
 * because the descriptor is not modified, only the f32 buffer it points at. */
float *f32_inplace(const d41f_tensor *t) { return static_cast<float *>(const_cast<void *>(t->data)); }
uint8_t *u8m(d41f_tensor *t) { return static_cast<uint8_t *>(t->data); }
const uint64_t *u64c(const d41f_tensor *t) {
    return reinterpret_cast<const uint64_t *>(t->data);
}

}  // namespace

extern "C" {

/* Number of bound variants in this translation unit: sum_smaller_probs 1 +
 * apply_token_bitmask 2 + fused_sample 3. */
int32_t d41f_cuda_w4c_fused_variant_count(void) { return 6; }

/* Weak: w4a_meta_decode_cuda.cu carries the strong definition, and a link that
 * only pulls this object still resolves it. */
__attribute__((weak)) uint32_t d41f_cuda_ops_active(void) { return 1u; }

const char *d41f_cuda_w4c_fused_last_variant(void) { return g_last_variant; }

/* ------------------------------------------------------------------------- */
/* 1. d41f_sum_smaller_probs                                                  */
/* ------------------------------------------------------------------------- */

/* sum_smaller_probs_tl/v4096: grid num_tokens, block 512, 2048 B of shared
 * memory (the 512-lane reducer workspace). One CTA per row; thread 0 stores.
 * The baked vocabulary is 4096, so a different vocab_size has no device path. */
int32_t d41f_sum_smaller_probs(const d41f_tensor *logprobs, const d41f_tensor *sample_results,
                               d41f_tensor *output, int32_t vocab_size, void *stream) {
    constexpr const char *entry = "d41f_sum_smaller_probs";
    constexpr const char *variant = "sum_smaller_probs_tl/v4096";
    if (vocab_size != kBoundVocab) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "%s: no bound variant for (vocab_size %d, 512 threads, 2048 B smem); the "
                     "only compiled tuple is vocab_size %d",
                     entry, static_cast<int>(vocab_size), static_cast<int>(kBoundVocab));
    }
    if (logprobs == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: logprobs descriptor is null", entry);
    }
    const int64_t num_tokens = logprobs->shape[0];
    int32_t rc = require_matrix(logprobs, "logprobs", kF32, num_tokens, vocab_size);
    if (rc != D41F_OK) return rc;
    rc = require_aligned(logprobs, "logprobs", logprobs->stride[0]);
    if (rc != D41F_OK) return rc;
    rc = require_flat(sample_results, "sample_results", kI32, num_tokens);
    if (rc != D41F_OK) return rc;
    rc = require_flat(output, "output", kF32, num_tokens);
    if (rc != D41F_OK) return rc;

    note_variant(variant);
    clear_error();
    const LaunchGeometry &geom = kLaunches[kGeom_sum_smaller_probs_4096];
    tl_w4c_sum_smaller_probs_4096<<<static_cast<unsigned>(num_tokens), geom.threads, geom.smem,
                                   static_cast<cudaStream_t>(stream)>>>(
        f32c(logprobs), f32m(output), i32c(sample_results), static_cast<int32_t>(logprobs->stride[0]),
        static_cast<int32_t>(num_tokens));
    return launch_error(entry, variant);
}

/* ------------------------------------------------------------------------- */
/* 2. d41f_apply_token_bitmask_by_step                                        */
/* ------------------------------------------------------------------------- */

/* apply_token_bitmask_by_step_inplace_tl: grid (1, num_rows), block 128, 1024 B
 * of shared memory (the 4096-bit mask tile). Two variants: has_ftp 0 (the row
 * index is the logits row) and has_ftp 1 (the logits row is ftp[request] + step).
 * Both bake vocab_size 4096. */
int32_t d41f_apply_token_bitmask_by_step(const d41f_tensor *logits, const d41f_tensor *bitmask,
                                         const d41f_tensor *indices, const d41f_tensor *ftp,
                                         int32_t vocab_size, int32_t has_ftp, int32_t step,
                                         void *stream) {
    constexpr const char *entry = "d41f_apply_token_bitmask_by_step";
    if (vocab_size != kBoundVocab) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "%s: no bound variant for (vocab_size %d, has_ftp %d, step %d); the only "
                     "compiled tuples are vocab_size %d with has_ftp 0 or 1",
                     entry, static_cast<int>(vocab_size), static_cast<int>(has_ftp),
                     static_cast<int>(step), static_cast<int>(kBoundVocab));
    }
    if (has_ftp != 0 && has_ftp != 1) {
        return failf(D41F_ERR_INVALID, "%s: has_ftp must be 0 or 1, got %d", entry,
                     static_cast<int>(has_ftp));
    }
    if (has_ftp != 0 && ftp == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: has_ftp requires the ftp descriptor", entry);
    }
    if (has_ftp == 0 && ftp != nullptr) {
        return failf(D41F_ERR_INVALID, "%s: ftp must be null when has_ftp is 0", entry);
    }
    if (logits == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: logits descriptor is null", entry);
    }
    if (logits->ndim != 2) {
        return failf(D41F_ERR_SHAPE, "%s: logits must be 2-D, got ndim %d", entry,
                     static_cast<int>(logits->ndim));
    }
    const int64_t logits_rows = logits->shape[0];
    int32_t rc = require_matrix(logits, "logits", kF32, logits_rows, vocab_size);
    if (rc != D41F_OK) return rc;
    rc = require_aligned(logits, "logits", logits->stride[0]);
    if (rc != D41F_OK) return rc;

    const int64_t words_per_row = (static_cast<int64_t>(vocab_size) + 31) / 32;
    rc = require_tensor(bitmask, "bitmask", 2, kI32);
    if (rc != D41F_OK) return rc;
    if (bitmask->shape[1] != words_per_row) {
        return failf(D41F_ERR_SHAPE,
                     "%s: bitmask has %lld words per row, ceil(vocab/32) is %lld", entry,
                     static_cast<long long>(bitmask->shape[1]),
                     static_cast<long long>(words_per_row));
    }
    if (bitmask->stride[1] != 1) {
        return failf(D41F_ERR_UNSUPPORTED, "%s: bitmask last axis must be dense, stride[1] is "
                     "%lld", entry, static_cast<long long>(bitmask->stride[1]));
    }
    if (bitmask->stride[0] < words_per_row) {
        return failf(D41F_ERR_SHAPE, "%s: bitmask stride[0] %lld is smaller than %lld words",
                     entry, static_cast<long long>(bitmask->stride[0]),
                     static_cast<long long>(words_per_row));
    }
    if (indices == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: indices descriptor is null", entry);
    }
    const int64_t num_rows = indices->shape[0];
    rc = require_flat(indices, "indices", kI32, num_rows);
    if (rc != D41F_OK) return rc;
    int64_t num_requests = 0;
    if (has_ftp != 0) {
        rc = require_tensor(ftp, "ftp", 1, kI32);
        if (rc != D41F_OK) return rc;
        if (ftp->stride[0] != 1) {
            return failf(D41F_ERR_UNSUPPORTED, "%s: ftp must be contiguous, stride[0] is %lld",
                         entry, static_cast<long long>(ftp->stride[0]));
        }
        num_requests = ftp->shape[0];
    }

    const LaunchGeometry &geom =
        kLaunches[has_ftp != 0 ? kGeom_bitmask_ftp_4096 : kGeom_bitmask_no_ftp_4096];
    const dim3 grid(1u, static_cast<unsigned>(num_rows), 1u);
    clear_error();
    if (has_ftp != 0) {
        note_variant("apply_token_bitmask_by_step_inplace_tl/v4096_ftp1");
        tl_w4c_bitmask_ftp_4096<<<grid, geom.threads, geom.smem,
                                 static_cast<cudaStream_t>(stream)>>>(
            i32c(bitmask), i32c(ftp), i32c(indices), f32_inplace(logits),
            static_cast<int32_t>(bitmask->shape[0]), static_cast<int32_t>(bitmask->stride[0]),
            static_cast<int32_t>(logits_rows), static_cast<int32_t>(logits->stride[0]),
            static_cast<int32_t>(num_requests), static_cast<int32_t>(num_rows),
            static_cast<int32_t>(step));
        return launch_error(entry, "apply_token_bitmask_by_step_inplace_tl/v4096_ftp1");
    }
    note_variant("apply_token_bitmask_by_step_inplace_tl/v4096_ftp0");
    tl_w4c_bitmask_no_ftp_4096<<<grid, geom.threads, geom.smem,
                                static_cast<cudaStream_t>(stream)>>>(
        i32c(bitmask), i32c(indices), f32_inplace(logits), static_cast<int32_t>(bitmask->shape[0]),
        static_cast<int32_t>(bitmask->stride[0]), static_cast<int32_t>(logits_rows),
        static_cast<int32_t>(logits->stride[0]), static_cast<int32_t>(num_rows));
    return launch_error(entry, "apply_token_bitmask_by_step_inplace_tl/v4096_ftp0");
}

/* ------------------------------------------------------------------------- */
/* 3. d41f_fused_sample                                                       */
/* ------------------------------------------------------------------------- */

/* fused_sample_tl/{v4096_s0_r0, v4096_s1_r0, v4096_s1_r1}: 2 launches per call,
 * grid total_q, block 128; the LSE kernel takes 512 B of shared memory and the
 * body 18544 B (no reject sampling) or 33920 B (reject sampling). The pair is
 * ordered on the stream, so the body sees the finished workspace.
 *
 * rng_uniforms / rng_draws are an oracle-side input: the device variants draw
 * through curand (see the file header), so the launcher ignores them. */
int32_t d41f_fused_sample(const d41f_fused_sample_args *args, void *stream) {
    constexpr const char *entry = "d41f_fused_sample";
    if (args == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: args is null", entry);
    }
    if (args->flags & ~(D41F_FUSED_SAMPLE_DO_SAMPLE | D41F_FUSED_SAMPLE_DO_REJECT_SAMPLING)) {
        return failf(D41F_ERR_INVALID, "%s: unknown flags 0x%x", entry,
                     static_cast<unsigned>(args->flags));
    }
    const bool do_sample = (args->flags & D41F_FUSED_SAMPLE_DO_SAMPLE) != 0;
    const bool do_reject = (args->flags & D41F_FUSED_SAMPLE_DO_REJECT_SAMPLING) != 0;
    if (do_reject && !do_sample) {
        return failf(D41F_ERR_INVALID, "%s: do_reject_sampling requires do_sample", entry);
    }
    if (args->vocab_size != kBoundVocab) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "%s: no bound variant for (vocab_size %d, do_sample %d, "
                     "do_reject_sampling %d); the compiled tuples are vocab_size %d with "
                     "(0,0), (1,0) and (1,1)",
                     entry, static_cast<int>(args->vocab_size), do_sample ? 1 : 0,
                     do_reject ? 1 : 0, static_cast<int>(kBoundVocab));
    }
    if (args->logits == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: logits descriptor is null", entry);
    }
    if (args->logits->ndim != 2) {
        return failf(D41F_ERR_SHAPE, "%s: logits must be 2-D, got ndim %d", entry,
                     static_cast<int>(args->logits->ndim));
    }
    const int64_t total_q = args->logits->shape[0];
    const int64_t vocab = args->logits->shape[1];
    if (vocab != args->vocab_size) {
        return failf(D41F_ERR_SHAPE, "%s: logits has %lld columns, vocab_size is %d", entry,
                     static_cast<long long>(vocab), static_cast<int>(args->vocab_size));
    }
    int32_t rc = require_matrix(args->logits, "logits", kF32, total_q, vocab);
    if (rc != D41F_OK) return rc;
    rc = require_aligned(args->logits, "logits", args->logits->stride[0]);
    if (rc != D41F_OK) return rc;
    rc = require_matrix(args->logprobs, "logprobs", kF32, total_q, vocab);
    if (rc != D41F_OK) return rc;
    rc = require_aligned(args->logprobs, "logprobs", args->logprobs->stride[0]);
    if (rc != D41F_OK) return rc;
    rc = require_flat(args->lse_workspace, "lse_workspace", kF32, total_q * 2);
    if (rc != D41F_OK) return rc;
    rc = require_vector(args->temperatures, "temperatures", kF32, total_q);
    if (rc != D41F_OK) return rc;
    rc = require_vector(args->top_p, "top_p", kF32, total_q);
    if (rc != D41F_OK) return rc;
    rc = require_vector(args->top_k, "top_k", kI32, total_q);
    if (rc != D41F_OK) return rc;
    rc = require_flat(args->sample_positions, "sample_positions", kI32, total_q);
    if (rc != D41F_OK) return rc;
    rc = require_u64_view(args->seq_seeds, "seq_seeds", total_q);
    if (rc != D41F_OK) return rc;
    rc = require_flat(args->is_verify, "is_verify", kU8, total_q);
    if (rc != D41F_OK) return rc;
    rc = require_flat(args->candidate_token_ids, "candidate_token_ids", kI32, total_q);
    if (rc != D41F_OK) return rc;
    if (do_reject) {
        if (args->last_nextn_token_logprobs == nullptr) {
            return failf(D41F_ERR_INVALID, "%s: do_reject_sampling needs "
                         "last_nextn_token_logprobs", entry);
        }
        if (args->last_nextn_token_logprobs->ndim != 2 ||
            args->last_nextn_token_logprobs->shape[1] != vocab) {
            return failf(D41F_ERR_SHAPE, "%s: last_nextn_token_logprobs must be [pool_rows, %lld]",
                         entry, static_cast<long long>(vocab));
        }
        const int64_t pool_rows = args->last_nextn_token_logprobs->shape[0];
        rc = require_matrix(args->last_nextn_token_logprobs, "last_nextn_token_logprobs", kF32,
                            pool_rows, vocab);
        if (rc != D41F_OK) return rc;
        rc = require_flat(args->mtp_info_read_rows, "mtp_info_read_rows", kI32, total_q);
        if (rc != D41F_OK) return rc;
        rc = require_flat(args->last_next_n_token_ids, "last_next_n_token_ids", kI32, pool_rows);
        if (rc != D41F_OK) return rc;
        rc = require_flat(args->accept_result_verify, "accept_result_verify", kU8, total_q);
        if (rc != D41F_OK) return rc;
        rc = require_flat(args->draft_selected_logprobs, "draft_selected_logprobs", kF32, total_q);
        if (rc != D41F_OK) return rc;
        rc = require_flat(args->accept_probs, "accept_probs", kF32, total_q);
        if (rc != D41F_OK) return rc;
    }

    const int32_t total_q_i32 = static_cast<int32_t>(total_q);
    const int32_t logits_stride = static_cast<int32_t>(args->logits->stride[0]);
    const int32_t logprobs_stride = static_cast<int32_t>(args->logprobs->stride[0]);
    const int32_t temp_stride = static_cast<int32_t>(args->temperatures->stride[0]);
    const int32_t k_stride = static_cast<int32_t>(args->top_k->stride[0]);
    const int32_t p_stride = static_cast<int32_t>(args->top_p->stride[0]);
    const unsigned grid = static_cast<unsigned>(total_q);
    const cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);

    if (!do_sample) {
        constexpr const char *variant = "fused_sample_tl/v4096_s0_r0";
        note_variant(variant);
        clear_error();
        tl_w4c_fused_sample_lse_s0r0<<<grid, kLaunches[kGeom_fused_sample_lse_s0r0].threads,
                                     kLaunches[kGeom_fused_sample_lse_s0r0].smem, cuda_stream>>>(
            f32c(args->logits), f32m(args->lse_workspace), f32c(args->temperatures), logits_stride,
            temp_stride, total_q_i32);
        int32_t rc2 = launch_error(entry, variant);
        if (rc2 != D41F_OK) return rc2;
        clear_error();
        tl_w4c_fused_sample_body_s0r0<<<grid, kLaunches[kGeom_fused_sample_body_s0r0].threads,
                                      kLaunches[kGeom_fused_sample_body_s0r0].smem, cuda_stream>>>(
            f32c(args->logits), f32m(args->logprobs), f32c(args->lse_workspace),
            f32c(args->temperatures), i32c(args->top_k), f32c(args->top_p), k_stride,
            logits_stride, logprobs_stride, p_stride, temp_stride, total_q_i32);
        return launch_error(entry, variant);
    }
    if (!do_reject) {
        constexpr const char *variant = "fused_sample_tl/v4096_s1_r0";
        note_variant(variant);
        clear_error();
        tl_w4c_fused_sample_lse_s1r0<<<grid, kLaunches[kGeom_fused_sample_lse_s1r0].threads,
                                     kLaunches[kGeom_fused_sample_lse_s1r0].smem, cuda_stream>>>(
            f32c(args->logits), f32m(args->lse_workspace), f32c(args->temperatures), logits_stride,
            temp_stride, total_q_i32);
        int32_t rc2 = launch_error(entry, variant);
        if (rc2 != D41F_OK) return rc2;
        clear_error();
        tl_w4c_fused_sample_body_s1r0<<<grid, kLaunches[kGeom_fused_sample_body_s1r0].threads,
                                      kLaunches[kGeom_fused_sample_body_s1r0].smem, cuda_stream>>>(
            i32m(args->candidate_token_ids), f32c(args->logits), f32m(args->logprobs),
            f32c(args->lse_workspace), i32c(args->sample_positions), u64c(args->seq_seeds),
            f32c(args->temperatures), i32c(args->top_k), f32c(args->top_p), k_stride,
            logits_stride, logprobs_stride, p_stride, static_cast<int32_t>(args->seed_offset),
            temp_stride, total_q_i32);
        return launch_error(entry, variant);
    }
    constexpr const char *variant = "fused_sample_tl/v4096_s1_r1";
    note_variant(variant);
    clear_error();
    tl_w4c_fused_sample_lse_s1r1<<<grid, kLaunches[kGeom_fused_sample_lse_s1r1].threads,
                                 kLaunches[kGeom_fused_sample_lse_s1r1].smem, cuda_stream>>>(
        f32c(args->logits), f32m(args->lse_workspace), f32c(args->temperatures), logits_stride,
        temp_stride, total_q_i32);
    int32_t rc2 = launch_error(entry, variant);
    if (rc2 != D41F_OK) return rc2;
    clear_error();
    tl_w4c_fused_sample_body_s1r1<<<grid, kLaunches[kGeom_fused_sample_body_s1r1].threads,
                                  kLaunches[kGeom_fused_sample_body_s1r1].smem, cuda_stream>>>(
        f32m(args->accept_probs), reinterpret_cast<signed char *>(u8m(args->accept_result_verify)),
        i32m(args->candidate_token_ids), f32m(args->draft_selected_logprobs),
        reinterpret_cast<const signed char *>(u8c(args->is_verify)),
        i32c(args->last_next_n_token_ids), f32c(args->last_nextn_token_logprobs),
        f32c(args->logits), f32m(args->logprobs), f32c(args->lse_workspace),
        i32c(args->mtp_info_read_rows), i32c(args->sample_positions), u64c(args->seq_seeds),
        f32c(args->temperatures), i32c(args->top_k), f32c(args->top_p), k_stride,
        static_cast<int32_t>(args->last_nextn_token_logprobs->stride[0]), logits_stride,
        logprobs_stride, p_stride,
        static_cast<int32_t>(args->last_nextn_token_logprobs->shape[0]),
        static_cast<int32_t>(args->seed_offset), temp_stride, total_q_i32);
    return launch_error(entry, variant);
}

}  // extern "C"
