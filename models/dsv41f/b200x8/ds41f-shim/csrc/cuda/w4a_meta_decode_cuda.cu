/* w4a_meta_decode_cuda.cu - CUDA launchers for the "meta" and "decode"
 * operator groups (8 ABI entries, 15 bound variants).
 *
 * Source of truth for every argument list, grid, block and dynamic-smem value is
 * the exported manifest
 *   models/dsv41f/b200x8/vendor/TileLang/kernels/w4a/<entry>/<variant>/manifest.json
 * (`kernels[].params_cu_order`, `grid`, `block`, `dyn_smem`). The generated
 * `kernel.cu` of each bound variant is included below, one at a time, with its
 * `extern "C"` kernel symbol renamed by a macro so two variants of the same
 * entry (which export the same symbol name) can live in one translation unit.
 *
 * Dispatch policy:
 *   - every entry selects a variant from a table of the factory arguments the
 *     kernel was traced with; the tuple is compared byte for byte and the
 *     ratio tables are compared element by element;
 *   - a tuple with no bound variant returns D41F_ERR_UNSUPPORTED and the message
 *     names the tuple. There is no fallback to the host reference;
 *   - before the first launch every descriptor, shape, stride and scalar the
 *     launch depends on is validated, so a rejected call writes nothing.
 *
 * Ratio tables: the TileLang tracer unrolls `ca_ratios`/`dense_ratios`/
 * `sparse_ratios`/`compress_ratios` at trace time, so the generated signatures
 * carry no ratio argument at all - the ratio values are compile-time constants
 * of the variant (confirm: no ratio name appears in any params_cu_order).
 * `d41f_ratio_table` is therefore validated against the variant's baked tuple on
 * the host and never staged in device memory: staging would add a copy the
 * kernel cannot read.
 *
 * PDL: every exported kernel starts with cudaGridDependencySynchronize() and the
 * manifests report pdl=true / pdl_trigger=false. The launches below are plain
 * `<<<>>>` launches, so the kernels are fully serialized on the stream - a
 * strictly stronger ordering than the programmatic dependency they were traced
 * with. The cp-mirror pair keeps the upstream order (prefix, then scatter).
 *
 * Device-resident values are not re-read on the host (that would need a
 * synchronizing copy per call): bounds that depend on tensor *contents*
 * (write_slots range, valid_lens range, monotone offsets, the cu_lens table) are
 * enforced by d41f_<op>_ref, which stays the oracle, and are the caller's
 * responsibility on this path.
 */

#include <cuda_runtime.h>

#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "d41f_abi.h"
#include "d41f_abi_w4a_decode.h"
#include "d41f_abi_w4a_meta.h"
#include "d41f_internal.h"

namespace {

constexpr int32_t kF32 = D41F_DTYPE_F32;
constexpr int32_t kBF16 = D41F_DTYPE_BF16;
constexpr int32_t kI32 = D41F_DTYPE_I32;
constexpr int32_t kU8 = D41F_DTYPE_U8;

int32_t failf(int32_t code, const char *format, ...) {
    char message[320];
    va_list args;
    va_start(args, format);
    std::vsnprintf(message, sizeof(message), format, args);
    va_end(args);
    d41f_internal_set_error(message);
    return code;
}

int32_t unsupported(const char *entry, const char *format, ...) {
    char tuple[192];
    va_list args;
    va_start(args, format);
    std::vsnprintf(tuple, sizeof(tuple), format, args);
    va_end(args);
    return failf(D41F_ERR_UNSUPPORTED,
                 "%s: no CUDA variant for (%s); the bound variants are the exported "
                 "manifests under vendor/TileLang/kernels/w4a/%s", entry, tuple, entry);
}

int32_t require(const d41f_tensor *t, const char *role, int32_t dtype, int32_t ndim) {
    if (t == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: descriptor is null", role);
    }
    if (t->data == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: data is null", role);
    }
    if (t->dtype != dtype) {
        return failf(D41F_ERR_INVALID, "%s: dtype %d is not %d", role,
                     static_cast<int>(t->dtype), static_cast<int>(dtype));
    }
    if (t->ndim != ndim) {
        return failf(D41F_ERR_INVALID, "%s: ndim %d is not %d", role,
                     static_cast<int>(t->ndim), static_cast<int>(ndim));
    }
    return D41F_OK;
}

/* Innermost stride 1: the kernels index the last axis as a packed row. */
int32_t require_packed(const d41f_tensor *t, const char *role) {
    if (t->stride[t->ndim - 1] != 1) {
        return failf(D41F_ERR_INVALID, "%s: innermost stride %lld is not 1", role,
                     static_cast<long long>(t->stride[t->ndim - 1]));
    }
    return D41F_OK;
}

int32_t extent_eq(const d41f_tensor *t, const char *role, int dim, int64_t want) {
    if (t->shape[dim] != want) {
        return failf(D41F_ERR_SHAPE, "%s: extent[%d] %lld is not %lld", role, dim,
                     static_cast<long long>(t->shape[dim]), static_cast<long long>(want));
    }
    return D41F_OK;
}

int32_t extent_at_least(const d41f_tensor *t, const char *role, int dim, int64_t want) {
    if (t->shape[dim] < want) {
        return failf(D41F_ERR_SHAPE, "%s: extent[%d] %lld is below %lld", role, dim,
                     static_cast<long long>(t->shape[dim]), static_cast<long long>(want));
    }
    return D41F_OK;
}

/* 2-D row-major with an optional row pad: stride[0] >= shape[1]. */
int32_t require_matrix(const d41f_tensor *t, const char *role) {
    int32_t rc = require_packed(t, role);
    if (rc != D41F_OK) {
        return rc;
    }
    if (t->stride[0] < t->shape[1]) {
        return failf(D41F_ERR_INVALID, "%s: row stride %lld is below the row length %lld", role,
                     static_cast<long long>(t->stride[0]),
                     static_cast<long long>(t->shape[1]));
    }
    return D41F_OK;
}

/* 3-D row-major with an optional outer pad: stride[d] >= shape[d+1]*stride[d+1]. */
int32_t require_tensor3(const d41f_tensor *t, const char *role) {
    int32_t rc = require_packed(t, role);
    if (rc == D41F_OK && t->stride[1] < t->shape[2]) {
        rc = failf(D41F_ERR_INVALID, "%s: stride[1] %lld is below shape[2] %lld", role,
                   static_cast<long long>(t->stride[1]),
                   static_cast<long long>(t->shape[2]));
    }
    if (rc == D41F_OK && t->stride[0] < t->shape[1] * t->stride[1]) {
        rc = failf(D41F_ERR_INVALID, "%s: stride[0] %lld is below shape[1]*stride[1] %lld", role,
                   static_cast<long long>(t->stride[0]),
                   static_cast<long long>(t->shape[1] * t->stride[1]));
    }
    return rc;
}

const int *i32c(const d41f_tensor *t) { return static_cast<const int *>(t->data); }
int *i32m(d41f_tensor *t) { return static_cast<int *>(t->data); }
const float *f32c(const d41f_tensor *t) { return static_cast<const float *>(t->data); }
float *f32m(d41f_tensor *t) { return static_cast<float *>(t->data); }
const signed char *i8c(const d41f_tensor *t) {
    return static_cast<const signed char *>(t->data);
}
signed char *i8m(d41f_tensor *t) { return static_cast<signed char *>(t->data); }

int32_t launch_error(const char *entry) {
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return failf(D41F_ERR_BACKEND, "%s: %s", entry, cudaGetErrorString(err));
    }
    return D41F_OK;
}

int64_t ceildiv(int64_t value, int64_t divisor) { return (value + divisor - 1) / divisor; }

/* Ratio-table equality against the variant's compile-time tuple. `table` may be
 * a null pointer with count 0 (the empty tuple upstream passes as `()`). */
int32_t require_ratios(const d41f_ratio_table *table, const char *role, const int32_t *want,
                       int32_t count, int32_t block_size) {
    if (table == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: table is null", role);
    }
    if (table->count != count) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "%s: %d ratios do not match the variant's baked tuple of %d", role,
                     static_cast<int>(table->count), static_cast<int>(count));
    }
    if (count > 0 && table->values == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: values is null with count %d", role, count);
    }
    for (int32_t i = 0; i < count; ++i) {
        const int32_t value = table->values[i];
        if (value < 1 || value > block_size) {
            return failf(D41F_ERR_INVALID, "%s: ratio[%d]=%d is outside [1,%d]", role,
                         static_cast<int>(i), static_cast<int>(value),
                         static_cast<int>(block_size));
        }
        if (value != want[i]) {
            return failf(D41F_ERR_UNSUPPORTED,
                         "%s: ratio[%d]=%d does not match the variant's baked %d", role,
                         static_cast<int>(i), static_cast<int>(value),
                         static_cast<int>(want[i]));
        }
    }
    return D41F_OK;
}

}  // namespace

/* ------------------------------------------------------------------------- */
/* Generated kernels, one include per bound variant.                          */
/* ------------------------------------------------------------------------- */

/* store_mtp_info_tl: 3 variants, all nextn = 3. */
#define _store_mtp_info_kernel tl_store_mtp_info_v1024_i0_c0
#include "../../../vendor/TileLang/kernels/w4a/store_mtp_info_tl/v1024_i0_c0/kernel.cu"
#undef _store_mtp_info_kernel

#define _store_mtp_info_kernel tl_store_mtp_info_v4096_i1_c1
#include "../../../vendor/TileLang/kernels/w4a/store_mtp_info_tl/v4096_i1_c1/kernel.cu"
#undef _store_mtp_info_kernel

#define _store_mtp_info_kernel tl_store_mtp_info_v4097_i1_c0
#include "../../../vendor/TileLang/kernels/w4a/store_mtp_info_tl/v4097_i1_c0/kernel.cu"
#undef _store_mtp_info_kernel

/* candidate_block_max_tl: 2 kernels per variant (prep + reduce). */
#define _candidate_block_max_kernel tl_candidate_block_max_bs64_prep
#define _candidate_block_max_kernel_1 tl_candidate_block_max_bs64_reduce
#include "../../../vendor/TileLang/kernels/w4a/candidate_block_max_tl/bs64_mml32768/kernel.cu"
#undef _candidate_block_max_kernel
#undef _candidate_block_max_kernel_1

#define _candidate_block_max_kernel tl_candidate_block_max_bs128_prep
#define _candidate_block_max_kernel_1 tl_candidate_block_max_bs128_reduce
#include "../../../vendor/TileLang/kernels/w4a/candidate_block_max_tl/bs128_mml32768/kernel.cu"
#undef _candidate_block_max_kernel
#undef _candidate_block_max_kernel_1

/* get_candidate_compact_lens_tl: 2 variants. */
#define _get_candidate_compact_lens_kernel tl_compact_lens_topk1024
#include "../../../vendor/TileLang/kernels/w4a/get_candidate_compact_lens_tl/topk1024_bs64/kernel.cu"
#undef _get_candidate_compact_lens_kernel

#define _get_candidate_compact_lens_kernel tl_compact_lens_topk128
#include "../../../vendor/TileLang/kernels/w4a/get_candidate_compact_lens_tl/topk128_bs64/kernel.cu"
#undef _get_candidate_compact_lens_kernel

/* restore_candidate_indices_inplace_tl: has_offset 0 / 1. */
#define _restore_candidate_indices_inplace_kernel tl_restore_offset0
#include "../../../vendor/TileLang/kernels/w4a/restore_candidate_indices_inplace_tl/offset0/kernel.cu"
#undef _restore_candidate_indices_inplace_kernel

#define _restore_candidate_indices_inplace_kernel tl_restore_offset1
#include "../../../vendor/TileLang/kernels/w4a/restore_candidate_indices_inplace_tl/offset1/kernel.cu"
#undef _restore_candidate_indices_inplace_kernel

/* prepare_v4_decode_metadata_tl: full (CA + dense + sparse) and noca. */
#define _prepare_v4_decode_metadata_kernel tl_prepare_decode_full
#include "../../../vendor/TileLang/kernels/w4a/prepare_v4_decode_metadata_tl/full/kernel.cu"
#undef _prepare_v4_decode_metadata_kernel

#define _prepare_v4_decode_metadata_kernel tl_prepare_decode_noca
#include "../../../vendor/TileLang/kernels/w4a/prepare_v4_decode_metadata_tl/noca/kernel.cu"
#undef _prepare_v4_decode_metadata_kernel

/* copy_block_tables_tl: max_seqlen_q 4 / 8. */
#define _copy_block_tables_kernel tl_copy_block_tables_q4
#include "../../../vendor/TileLang/kernels/w4a/copy_block_tables_tl/q4_b64/kernel.cu"
#undef _copy_block_tables_kernel

#define _copy_block_tables_kernel tl_copy_block_tables_q8
#include "../../../vendor/TileLang/kernels/w4a/copy_block_tables_tl/q8_b2048_blk1024/kernel.cu"
#undef _copy_block_tables_kernel

/* prepare_cp_mirror_tl: the two phases of one upstream prim_func, per variant. */
#define _prepare_cp_mirror_kernel tl_cp_mirror_cp2_prefix
#define _prepare_cp_mirror_kernel_1 tl_cp_mirror_cp2_scatter
#include "../../../vendor/TileLang/kernels/w4a/prepare_cp_mirror_tl/cp2_r4_128/kernel.cu"
#undef _prepare_cp_mirror_kernel
#undef _prepare_cp_mirror_kernel_1

#define _prepare_cp_mirror_kernel tl_cp_mirror_cp4_prefix
#define _prepare_cp_mirror_kernel_1 tl_cp_mirror_cp4_scatter
#include "../../../vendor/TileLang/kernels/w4a/prepare_cp_mirror_tl/cp4_r4_8_128/kernel.cu"
#undef _prepare_cp_mirror_kernel
#undef _prepare_cp_mirror_kernel_1

extern "C" {

/* Number of bound variants in this translation unit. Used by the Rust side to
 * pin the dispatch table and to keep this object linked. */
int32_t d41f_cuda_w4a_meta_decode_variant_count(void) { return 15; }

/* 1 from this translation unit only: it is compiled by nvcc, so a value of 1
 * cannot come from the host reference. The parity harnesses assert it before
 * they trust a comparison. */
uint32_t d41f_cuda_ops_active(void) { return 1u; }

/* Name of the variant the last call on this thread selected. The parity
 * harnesses use it to prove the dispatch table, not just the arithmetic. */
static thread_local const char *g_last_variant = "";

const char *d41f_cuda_last_variant(void) { return g_last_variant; }

static void note_variant(const char *name) { g_last_variant = name; }

/* ------------------------------------------------------------------------- */
/* 4.5 d41f_store_mtp_info                                                    */
/* ------------------------------------------------------------------------- */

static int32_t launch_store(const char *entry, const d41f_tensor *write_slots,
                            const d41f_tensor *token_ids, const d41f_tensor *logprobs,
                            const d41f_tensor *logprobs_index, const d41f_tensor *confidence,
                            d41f_tensor *token_ids_pool, d41f_tensor *logprobs_pool,
                            d41f_tensor *logprobs_index_pool, d41f_tensor *confidence_pool,
                            int32_t variant, void *stream) {
    (void)entry;
    const int64_t req_cnt = write_slots->shape[0];
    const int64_t pool_rows = token_ids_pool->shape[0];
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const dim3 grid(static_cast<unsigned>(req_cnt * 3), 1, 1);
    const int pool_rows_i = static_cast<int>(pool_rows);
    const int req_cnt_i = static_cast<int>(req_cnt);

    switch (variant) {
        case 0: /* v1024_i0_c0: no index, no confidence */
            note_variant("store_mtp_info_tl/v1024_i0_c0");
            tl_store_mtp_info_v1024_i0_c0<<<grid, 256, 0, s>>>(
                f32c(logprobs), f32m(logprobs_pool), i32c(token_ids), i32m(token_ids_pool),
                i32c(write_slots), pool_rows_i, req_cnt_i);
            break;
        case 1: /* v4096_i1_c1: index + confidence */
            note_variant("store_mtp_info_tl/v4096_i1_c1");
            tl_store_mtp_info_v4096_i1_c1<<<grid, 256, 0, s>>>(
                f32c(confidence), f32m(confidence_pool), f32c(logprobs), i32c(logprobs_index),
                i32m(logprobs_index_pool), f32m(logprobs_pool), i32c(token_ids),
                i32m(token_ids_pool), i32c(write_slots), pool_rows_i, req_cnt_i);
            break;
        default: /* v4097_i1_c0: index only, 512 threads */
            note_variant("store_mtp_info_tl/v4097_i1_c0");
            tl_store_mtp_info_v4097_i1_c0<<<grid, 512, 0, s>>>(
                f32c(logprobs), i32c(logprobs_index), i32m(logprobs_index_pool),
                f32m(logprobs_pool), i32c(token_ids), i32m(token_ids_pool), i32c(write_slots),
                pool_rows_i, req_cnt_i);
            break;
    }
    return launch_error(entry);
}

int32_t d41f_store_mtp_info(const d41f_tensor *write_slots, const d41f_tensor *token_ids,
                            const d41f_tensor *logprobs, const d41f_tensor *logprobs_index,
                            const d41f_tensor *confidence, d41f_tensor *token_ids_pool,
                            d41f_tensor *logprobs_pool, d41f_tensor *logprobs_index_pool,
                            d41f_tensor *confidence_pool, int32_t nextn, int32_t vocab_size,
                            int32_t has_index, int32_t has_confidence, void *stream) {
    const char *entry = "d41f_store_mtp_info";
    /* Variant table: (nextn, vocab_size, has_index, has_confidence). */
    int32_t variant = -1;
    if (nextn == 3 && vocab_size == 1024 && has_index == 0 && has_confidence == 0) {
        variant = 0;
    } else if (nextn == 3 && vocab_size == 4096 && has_index == 1 && has_confidence == 1) {
        variant = 1;
    } else if (nextn == 3 && vocab_size == 4097 && has_index == 1 && has_confidence == 0) {
        variant = 2;
    }
    if (variant < 0) {
        return unsupported(entry, "nextn=%d, vocab_size=%d, has_index=%d, has_confidence=%d",
                           static_cast<int>(nextn), static_cast<int>(vocab_size),
                           static_cast<int>(has_index), static_cast<int>(has_confidence));
    }

    int32_t rc = require(write_slots, "store_mtp_info: write_slots", kI32, 1);
    if (rc == D41F_OK) rc = require(token_ids, "store_mtp_info: token_ids", kI32, 2);
    if (rc == D41F_OK) rc = require(logprobs, "store_mtp_info: logprobs", kF32, 3);
    if (rc == D41F_OK) rc = require(token_ids_pool, "store_mtp_info: token_ids_pool", kI32, 1);
    if (rc == D41F_OK) rc = require(logprobs_pool, "store_mtp_info: logprobs_pool", kF32, 2);
    if (rc != D41F_OK) return rc;
    rc = require_packed(write_slots, "store_mtp_info: write_slots");
    if (rc == D41F_OK) rc = require_packed(token_ids_pool, "store_mtp_info: token_ids_pool");
    if (rc == D41F_OK) rc = require_tensor3(logprobs, "store_mtp_info: logprobs");
    if (rc == D41F_OK) rc = require_matrix(logprobs_pool, "store_mtp_info: logprobs_pool");
    if (rc != D41F_OK) return rc;

    const int64_t req_cnt = write_slots->shape[0];
    if (req_cnt < 1) {
        return failf(D41F_ERR_SHAPE, "store_mtp_info: req_cnt %lld is empty",
                     static_cast<long long>(req_cnt));
    }
    const int64_t pool_rows = token_ids_pool->shape[0];
    if (pool_rows < 1 || pool_rows % nextn != 0) {
        return failf(D41F_ERR_SHAPE,
                     "store_mtp_info: pool_rows %lld is not a positive multiple of nextn %d",
                     static_cast<long long>(pool_rows), static_cast<int>(nextn));
    }
    rc = extent_eq(token_ids, "store_mtp_info: token_ids", 0, req_cnt);
    if (rc == D41F_OK) rc = extent_eq(token_ids, "store_mtp_info: token_ids", 1, nextn);
    if (rc == D41F_OK) rc = extent_eq(logprobs, "store_mtp_info: logprobs", 0, req_cnt);
    if (rc == D41F_OK) rc = extent_eq(logprobs, "store_mtp_info: logprobs", 1, nextn);
    if (rc == D41F_OK) rc = extent_eq(logprobs, "store_mtp_info: logprobs", 2, vocab_size);
    if (rc == D41F_OK) rc = extent_eq(logprobs_pool, "store_mtp_info: logprobs_pool", 0, pool_rows);
    if (rc == D41F_OK) rc = extent_eq(logprobs_pool, "store_mtp_info: logprobs_pool", 1, vocab_size);
    if (rc != D41F_OK) return rc;

    if (has_index == 1) {
        rc = require(logprobs_index, "store_mtp_info: logprobs_index", kI32, 3);
        if (rc == D41F_OK) rc = require_tensor3(logprobs_index, "store_mtp_info: logprobs_index");
        if (rc == D41F_OK) rc = extent_eq(logprobs_index, "store_mtp_info: logprobs_index", 0, req_cnt);
        if (rc == D41F_OK) rc = extent_eq(logprobs_index, "store_mtp_info: logprobs_index", 1, nextn);
        if (rc == D41F_OK) rc = extent_eq(logprobs_index, "store_mtp_info: logprobs_index", 2, vocab_size);
        if (rc == D41F_OK) rc = require(logprobs_index_pool, "store_mtp_info: logprobs_index_pool", kI32, 2);
        if (rc == D41F_OK) rc = require_matrix(logprobs_index_pool, "store_mtp_info: logprobs_index_pool");
        if (rc == D41F_OK) rc = extent_eq(logprobs_index_pool, "store_mtp_info: logprobs_index_pool", 0, pool_rows);
        if (rc == D41F_OK) rc = extent_eq(logprobs_index_pool, "store_mtp_info: logprobs_index_pool", 1, vocab_size);
    } else if (logprobs_index != nullptr || logprobs_index_pool != nullptr) {
        rc = failf(D41F_ERR_INVALID,
                   "store_mtp_info: has_index=0 but a logprobs_index descriptor was supplied");
    }
    if (rc != D41F_OK) return rc;

    if (has_confidence == 1) {
        rc = require(confidence, "store_mtp_info: confidence", kF32, 2);
        if (rc == D41F_OK) rc = require_matrix(confidence, "store_mtp_info: confidence");
        if (rc == D41F_OK) rc = extent_eq(confidence, "store_mtp_info: confidence", 0, req_cnt);
        if (rc == D41F_OK) rc = extent_eq(confidence, "store_mtp_info: confidence", 1, nextn);
        if (rc == D41F_OK) rc = require(confidence_pool, "store_mtp_info: confidence_pool", kF32, 1);
        if (rc == D41F_OK) rc = require_packed(confidence_pool, "store_mtp_info: confidence_pool");
        if (rc == D41F_OK) rc = extent_eq(confidence_pool, "store_mtp_info: confidence_pool", 0, pool_rows);
    } else if (confidence != nullptr || confidence_pool != nullptr) {
        rc = failf(D41F_ERR_INVALID,
                   "store_mtp_info: has_confidence=0 but a confidence descriptor was supplied");
    }
    if (rc != D41F_OK) return rc;

    return launch_store(entry, write_slots, token_ids, logprobs, logprobs_index, confidence,
                        token_ids_pool, logprobs_pool, logprobs_index_pool, confidence_pool,
                        variant, stream);
}

/* ------------------------------------------------------------------------- */
/* 4.7.1 d41f_candidate_block_max                                             */
/* ------------------------------------------------------------------------- */

/* The reduce kernel's grid is the injected SM count times ctas_per_sm, which the
 * export froze at 148 (B200/GB100). It is a scheduling constant only: a device
 * with a different SM count still gets correct results, just a different tile
 * balance. */
constexpr unsigned kCandidateBlockMaxGrid = 148u;

static int32_t launch_candidate_block_max(const char *entry, int32_t variant,
                                          const d41f_tensor *logits,
                                          const d41f_tensor *valid_lens,
                                          d41f_tensor *block_scores, d41f_tensor *valid_blocks,
                                          d41f_tensor *task_ids, d41f_tensor *num_tasks,
                                          void *stream) {
    const int num_rows = static_cast<int>(valid_lens->shape[0]);
    const int logits_stride = static_cast<int>(logits->stride[0]);
    const int score_stride = static_cast<int>(block_scores->stride[0]);
    const int valid_blocks_size = static_cast<int>(valid_blocks->shape[0]);
    note_variant(variant == 0 ? "candidate_block_max_tl/bs64_mml32768"
                             : "candidate_block_max_tl/bs128_mml32768");
    const dim3 prep_grid(static_cast<unsigned>((num_rows + 255) >> 8), 1, 1);
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);

    if (variant == 0) {
        tl_candidate_block_max_bs64_prep<<<prep_grid, 128, 512, s>>>(
            i32m(num_tasks), i32m(task_ids), i32m(valid_blocks), i32c(valid_lens), num_rows,
            valid_blocks_size);
        if (cudaGetLastError() != cudaSuccess) return launch_error(entry);
        tl_candidate_block_max_bs64_reduce<<<kCandidateBlockMaxGrid, 1024, 0, s>>>(
            static_cast<bfloat16_t *>(static_cast<void *>(block_scores->data)),
            static_cast<const bfloat16_t *>(logits->data), i32c(num_tasks), i32c(task_ids),
            i32c(valid_blocks), logits_stride, num_rows, score_stride);
    } else {
        tl_candidate_block_max_bs128_prep<<<prep_grid, 128, 512, s>>>(
            i32m(num_tasks), i32m(task_ids), i32m(valid_blocks), i32c(valid_lens), num_rows,
            valid_blocks_size);
        if (cudaGetLastError() != cudaSuccess) return launch_error(entry);
        tl_candidate_block_max_bs128_reduce<<<kCandidateBlockMaxGrid, 1024, 0, s>>>(
            static_cast<bfloat16_t *>(static_cast<void *>(block_scores->data)),
            static_cast<const bfloat16_t *>(logits->data), i32c(num_tasks), i32c(task_ids),
            i32c(valid_blocks), logits_stride, num_rows, score_stride);
    }
    return launch_error(entry);
}

int32_t d41f_candidate_block_max(const d41f_tensor *logits, const d41f_tensor *valid_lens,
                                 d41f_tensor *block_scores, d41f_tensor *valid_blocks,
                                 d41f_tensor *task_ids, d41f_tensor *num_tasks,
                                 int32_t max_model_len, int32_t block_size, void *stream) {
    const char *entry = "d41f_candidate_block_max";
    /* Variant table: (max_model_len, block_size). */
    int32_t variant = -1;
    if (max_model_len == 32768 && block_size == 64) {
        variant = 0;
    } else if (max_model_len == 32768 && block_size == 128) {
        variant = 1;
    }
    if (variant < 0) {
        return unsupported(entry, "max_model_len=%d, block_size=%d", static_cast<int>(max_model_len),
                           static_cast<int>(block_size));
    }
    int32_t rc = require(logits, "candidate_block_max: logits", kBF16, 2);
    if (rc == D41F_OK) rc = require(valid_lens, "candidate_block_max: valid_lens", kI32, 1);
    if (rc == D41F_OK) rc = require(block_scores, "candidate_block_max: block_scores", kBF16, 2);
    if (rc == D41F_OK) rc = require(valid_blocks, "candidate_block_max: valid_blocks", kI32, 1);
    if (rc == D41F_OK) rc = require(task_ids, "candidate_block_max: task_ids", kI32, 1);
    if (rc == D41F_OK) rc = require(num_tasks, "candidate_block_max: num_tasks", kI32, 1);
    if (rc != D41F_OK) return rc;
    rc = require_matrix(logits, "candidate_block_max: logits");
    if (rc == D41F_OK) rc = require_matrix(block_scores, "candidate_block_max: block_scores");
    if (rc == D41F_OK) rc = require_packed(valid_lens, "candidate_block_max: valid_lens");
    if (rc == D41F_OK) rc = require_packed(valid_blocks, "candidate_block_max: valid_blocks");
    if (rc == D41F_OK) rc = require_packed(task_ids, "candidate_block_max: task_ids");
    if (rc == D41F_OK) rc = require_packed(num_tasks, "candidate_block_max: num_tasks");
    if (rc != D41F_OK) return rc;

    const int64_t num_rows = valid_lens->shape[0];
    const int64_t num_blocks = ceildiv(max_model_len, block_size);
    if (num_rows < 1) {
        return failf(D41F_ERR_SHAPE, "candidate_block_max: num_rows is empty");
    }
    rc = extent_eq(logits, "candidate_block_max: logits", 0, num_rows);
    if (rc == D41F_OK) rc = extent_eq(logits, "candidate_block_max: logits", 1, max_model_len);
    if (rc == D41F_OK) rc = extent_eq(block_scores, "candidate_block_max: block_scores", 0, num_rows);
    if (rc == D41F_OK) rc = extent_eq(block_scores, "candidate_block_max: block_scores", 1, num_blocks);
    /* The prep kernel's guard is the DECLARED extent, and it writes in 2-row
     * chunks, so a buffer that merely covers num_rows can still be written past
     * its end (the sanitizer caught exactly that). Require the padded extent the
     * header pins: align(num_rows, 4), and a multiple of 4. */
    if (rc == D41F_OK) {
        const int64_t padded = ceildiv(num_rows, 4) * 4;
        if (valid_blocks == nullptr || valid_blocks->shape[0] < padded ||
            valid_blocks->shape[0] % 4 != 0) {
            return failf(D41F_ERR_SHAPE,
                         "candidate_block_max: valid_blocks needs align(num_rows,4)=%lld entries "
                         "and a multiple of 4, got %lld",
                         static_cast<long long>(padded),
                         static_cast<long long>(valid_blocks == nullptr ? -1 : valid_blocks->shape[0]));
        }
    }
    if (rc == D41F_OK) rc = extent_at_least(valid_blocks, "candidate_block_max: valid_blocks", 0, num_rows);
    if (rc == D41F_OK) rc = extent_eq(num_tasks, "candidate_block_max: num_tasks", 0, 1);
    if (rc != D41F_OK) return rc;
    /* Task-table capacity, from the same constants the header pins. */
    const int64_t max_tasks_per_group = ceildiv(max_model_len, 2 * 8192);
    const int64_t num_groups = ceildiv(num_rows, 2);
    rc = extent_at_least(task_ids, "candidate_block_max: task_ids", 0,
                         num_groups * max_tasks_per_group);
    if (rc != D41F_OK) return rc;

    return launch_candidate_block_max(entry, variant, logits, valid_lens, block_scores,
                                      valid_blocks, task_ids, num_tasks, stream);
}

/* ------------------------------------------------------------------------- */
/* 4.7.2 d41f_candidate_compact_lens                                          */
/* ------------------------------------------------------------------------- */

int32_t d41f_candidate_compact_lens(const d41f_tensor *candidate_blocks,
                                    const d41f_tensor *valid_lens, d41f_tensor *compact_lens,
                                    int32_t topk_blocks, int32_t block_size, void *stream) {
    const char *entry = "d41f_candidate_compact_lens";
    /* Variant table: (topk_blocks, block_size). */
    int32_t variant = -1;
    if (topk_blocks == 1024 && block_size == 64) {
        variant = 0;
    } else if (topk_blocks == 128 && block_size == 64) {
        variant = 1;
    }
    if (variant < 0) {
        return unsupported(entry, "topk_blocks=%d, block_size=%d",
                           static_cast<int>(topk_blocks), static_cast<int>(block_size));
    }
    int32_t rc = require(candidate_blocks, "candidate_compact_lens: candidate_blocks", kI32, 2);
    if (rc == D41F_OK) rc = require(valid_lens, "candidate_compact_lens: valid_lens", kI32, 1);
    if (rc == D41F_OK) rc = require(compact_lens, "candidate_compact_lens: compact_lens", kI32, 1);
    if (rc == D41F_OK) rc = require_matrix(candidate_blocks, "candidate_compact_lens: candidate_blocks");
    if (rc == D41F_OK) rc = require_packed(valid_lens, "candidate_compact_lens: valid_lens");
    if (rc == D41F_OK) rc = require_packed(compact_lens, "candidate_compact_lens: compact_lens");
    if (rc != D41F_OK) return rc;
    const int64_t num_rows = valid_lens->shape[0];
    if (num_rows < 1) return failf(D41F_ERR_SHAPE, "candidate_compact_lens: num_rows is empty");
    rc = extent_eq(candidate_blocks, "candidate_compact_lens: candidate_blocks", 0, num_rows);
    if (rc == D41F_OK) rc = extent_eq(candidate_blocks, "candidate_compact_lens: candidate_blocks", 1, topk_blocks);
    if (rc == D41F_OK) rc = extent_eq(compact_lens, "candidate_compact_lens: compact_lens", 0, num_rows);
    if (rc != D41F_OK) return rc;

    note_variant(variant == 0 ? "get_candidate_compact_lens_tl/topk1024_bs64"
                             : "get_candidate_compact_lens_tl/topk128_bs64");
    const int candidate_stride = static_cast<int>(candidate_blocks->stride[0]);
    const int num_rows_i = static_cast<int>(num_rows);
    const dim3 grid(static_cast<unsigned>(num_rows), 1, 1);
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (variant == 0) {
        tl_compact_lens_topk1024<<<grid, 32, 0, s>>>(i32c(candidate_blocks), i32m(compact_lens),
                                                    i32c(valid_lens), candidate_stride, num_rows_i);
    } else {
        tl_compact_lens_topk128<<<grid, 32, 0, s>>>(i32c(candidate_blocks), i32m(compact_lens),
                                                   i32c(valid_lens), candidate_stride, num_rows_i);
    }
    return launch_error(entry);
}

/* ------------------------------------------------------------------------- */
/* 4.7.3 d41f_candidate_restore_indices                                       */
/* ------------------------------------------------------------------------- */

int32_t d41f_candidate_restore_indices(d41f_tensor *compact_indices,
                                       const d41f_tensor *candidate_blocks,
                                       const d41f_tensor *output_idx_offset, int32_t topk_tokens,
                                       int32_t topk_blocks, int32_t block_size,
                                       int32_t has_offset, void *stream) {
    const char *entry = "d41f_candidate_restore_indices";
    /* Variant table: (topk_tokens, topk_blocks, block_size, has_offset). */
    int32_t variant = -1;
    if (topk_tokens == 2048 && topk_blocks == 1024 && block_size == 64 && has_offset == 0) {
        variant = 0;
    } else if (topk_tokens == 2048 && topk_blocks == 1024 && block_size == 64 && has_offset == 1) {
        variant = 1;
    }
    if (variant < 0) {
        return unsupported(entry, "topk_tokens=%d, topk_blocks=%d, block_size=%d, has_offset=%d",
                           static_cast<int>(topk_tokens), static_cast<int>(topk_blocks),
                           static_cast<int>(block_size), static_cast<int>(has_offset));
    }
    int32_t rc = require(compact_indices, "candidate_restore_indices: compact_indices", kI32, 2);
    if (rc == D41F_OK) rc = require(candidate_blocks, "candidate_restore_indices: candidate_blocks", kI32, 2);
    if (rc == D41F_OK) rc = require_matrix(compact_indices, "candidate_restore_indices: compact_indices");
    if (rc == D41F_OK) rc = require_matrix(candidate_blocks, "candidate_restore_indices: candidate_blocks");
    if (rc != D41F_OK) return rc;
    const int64_t num_rows = compact_indices->shape[0];
    if (num_rows < 1) return failf(D41F_ERR_SHAPE, "candidate_restore_indices: num_rows is empty");
    rc = extent_eq(compact_indices, "candidate_restore_indices: compact_indices", 1, topk_tokens);
    if (rc == D41F_OK) rc = extent_eq(candidate_blocks, "candidate_restore_indices: candidate_blocks", 0, num_rows);
    if (rc == D41F_OK) rc = extent_eq(candidate_blocks, "candidate_restore_indices: candidate_blocks", 1, topk_blocks);
    if (rc != D41F_OK) return rc;
    if (has_offset == 1) {
        rc = require(output_idx_offset, "candidate_restore_indices: output_idx_offset", kI32, 1);
        if (rc == D41F_OK) rc = require_packed(output_idx_offset, "candidate_restore_indices: output_idx_offset");
        if (rc == D41F_OK) rc = extent_eq(output_idx_offset, "candidate_restore_indices: output_idx_offset", 0, num_rows);
    } else if (output_idx_offset != nullptr) {
        /* Upstream always allocates it; a descriptor with has_offset == 0 is
         * accepted and ignored (header contract), so nothing to check. */
        rc = D41F_OK;
    }
    if (rc != D41F_OK) return rc;

    note_variant(variant == 0 ? "restore_candidate_indices_inplace_tl/offset0"
                             : "restore_candidate_indices_inplace_tl/offset1");
    const int candidate_stride = static_cast<int>(candidate_blocks->stride[0]);
    const int index_stride = static_cast<int>(compact_indices->stride[0]);
    const int num_rows_i = static_cast<int>(num_rows);
    const dim3 grid(static_cast<unsigned>(ceildiv(topk_tokens, 512)),
                    static_cast<unsigned>(num_rows), 1);
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (variant == 0) {
        tl_restore_offset0<<<grid, 128, 4096, s>>>(i32c(candidate_blocks), i32m(compact_indices),
                                                  candidate_stride, index_stride, num_rows_i);
    } else {
        tl_restore_offset1<<<grid, 128, 4096, s>>>(i32c(candidate_blocks), i32m(compact_indices),
                                                  i32c(output_idx_offset), candidate_stride,
                                                  index_stride, num_rows_i);
    }
    return launch_error(entry);
}

/* ------------------------------------------------------------------------- */
/* 4.8 d41f_prepare_decode_metadata                                           */
/* ------------------------------------------------------------------------- */

/* Baked factory tuples of the two bound variants. */
struct DecodeVariant {
    int32_t max_seqlen_q;
    int32_t max_num_blocks;
    int32_t window_size;
    int32_t swa_block_size;
    int32_t block_size;
    int32_t force_load_balance;
    int32_t ca[2];
    int32_t ca_count;
    int32_t dense[1];
    int32_t dense_count;
    int32_t sparse[2];
    int32_t sparse_count;
    int32_t kernel; /* 0 = full, 1 = noca */
};

constexpr DecodeVariant kDecodeVariants[] = {
    {4, 64, 1024, 64, 128, 0, {4, 8}, 2, {4}, 1, {4, 128}, 2, 0},
    {4, 64, 1024, 64, 128, 1, {0, 0}, 0, {0}, 0, {4, 0}, 1, 1},
};
constexpr int32_t kDecodeVariantCount = 2;

static int32_t decode_variant_index(int32_t max_seqlen_q, int32_t max_num_blocks,
                                    int32_t window_size, int32_t swa_block_size,
                                    int32_t block_size, int32_t force_load_balance) {
    for (int32_t i = 0; i < kDecodeVariantCount; ++i) {
        const DecodeVariant &v = kDecodeVariants[i];
        if (v.max_seqlen_q == max_seqlen_q && v.max_num_blocks == max_num_blocks &&
            v.window_size == window_size && v.swa_block_size == swa_block_size &&
            v.block_size == block_size && v.force_load_balance == force_load_balance) {
            return i;
        }
    }
    return -1;
}

int32_t d41f_prepare_decode_metadata(
    const d41f_tensor *seqlens_q, const d41f_tensor *seqlens_k, const d41f_tensor *cu_seqlens_q,
    const d41f_tensor *block_tables_in, const d41f_tensor *block_tables_offsets,
    const d41f_tensor *state_block_idx_in, const d41f_tensor *is_placeholder,
    const d41f_ratio_table *ca_ratios, const d41f_ratio_table *dense_ratios,
    const d41f_ratio_table *sparse_ratios, int32_t max_seqlen_q, int32_t max_num_blocks,
    int32_t window_size, int32_t swa_block_size, int32_t block_size, int32_t force_load_balance,
    d41f_tensor *positions, d41f_tensor *valid_token_mask, d41f_tensor *gate_force_random,
    d41f_tensor *fix_routing_mask, d41f_tensor *context_lens, d41f_tensor *klen,
    d41f_tensor *kv_ca_index_offset_len, d41f_tensor *kv_swa_index_offset_len,
    d41f_tensor *slot_mapping_store_swa, d41f_tensor *query_indices,
    d41f_tensor *state_block_idx_out, d41f_tensor *positions_c,
    d41f_tensor *slot_mapping_store_ca, void *stream) {
    const char *entry = "d41f_prepare_decode_metadata";
    const int32_t index = decode_variant_index(max_seqlen_q, max_num_blocks, window_size,
                                               swa_block_size, block_size, force_load_balance);
    if (index < 0) {
        return unsupported(entry,
                           "max_seqlen_q=%d, max_num_blocks=%d, window_size=%d, "
                           "swa_block_size=%d, block_size=%d, force_load_balance=%d",
                           static_cast<int>(max_seqlen_q), static_cast<int>(max_num_blocks),
                           static_cast<int>(window_size), static_cast<int>(swa_block_size),
                           static_cast<int>(block_size), static_cast<int>(force_load_balance));
    }
    const DecodeVariant &variant = kDecodeVariants[index];

    int32_t rc = require(seqlens_q, "prepare_decode_metadata: seqlens_q", kI32, 1);
    if (rc == D41F_OK) rc = require(seqlens_k, "prepare_decode_metadata: seqlens_k", kI32, 1);
    if (rc == D41F_OK) rc = require(cu_seqlens_q, "prepare_decode_metadata: cu_seqlens_q", kI32, 1);
    if (rc == D41F_OK) rc = require(block_tables_in, "prepare_decode_metadata: block_tables_in", kI32, 1);
    if (rc == D41F_OK) rc = require(block_tables_offsets, "prepare_decode_metadata: block_tables_offsets", kI32, 1);
    if (rc == D41F_OK) rc = require(state_block_idx_in, "prepare_decode_metadata: state_block_idx_in", kI32, 1);
    if (rc == D41F_OK) rc = require(is_placeholder, "prepare_decode_metadata: is_placeholder", kU8, 1);
    if (rc == D41F_OK) rc = require(positions, "prepare_decode_metadata: positions", kI32, 1);
    if (rc == D41F_OK) rc = require(valid_token_mask, "prepare_decode_metadata: valid_token_mask", kU8, 1);
    if (rc == D41F_OK) rc = require(gate_force_random, "prepare_decode_metadata: gate_force_random", kU8, 1);
    if (rc == D41F_OK) rc = require(fix_routing_mask, "prepare_decode_metadata: fix_routing_mask", kU8, 1);
    if (rc == D41F_OK) rc = require(context_lens, "prepare_decode_metadata: context_lens", kI32, 1);
    if (rc == D41F_OK) rc = require(klen, "prepare_decode_metadata: klen", kI32, 2);
    if (rc == D41F_OK) rc = require(kv_swa_index_offset_len, "prepare_decode_metadata: kv_swa_index_offset_len", kI32, 2);
    if (rc == D41F_OK) rc = require(slot_mapping_store_swa, "prepare_decode_metadata: slot_mapping_store_swa", kI32, 1);
    if (rc == D41F_OK) rc = require(query_indices, "prepare_decode_metadata: query_indices", kI32, 1);
    if (rc == D41F_OK) rc = require(state_block_idx_out, "prepare_decode_metadata: state_block_idx_out", kI32, 1);
    if (variant.kernel == 0) {
        if (rc == D41F_OK) rc = require(kv_ca_index_offset_len, "prepare_decode_metadata: kv_ca_index_offset_len", kI32, 3);
        if (rc == D41F_OK) rc = require(positions_c, "prepare_decode_metadata: positions_c", kI32, 2);
        if (rc == D41F_OK) rc = require(slot_mapping_store_ca, "prepare_decode_metadata: slot_mapping_store_ca", kI32, 2);
    }
    if (rc != D41F_OK) return rc;

    rc = require_packed(seqlens_q, "prepare_decode_metadata: seqlens_q");
    if (rc == D41F_OK) rc = require_packed(seqlens_k, "prepare_decode_metadata: seqlens_k");
    if (rc == D41F_OK) rc = require_packed(cu_seqlens_q, "prepare_decode_metadata: cu_seqlens_q");
    if (rc == D41F_OK) rc = require_packed(block_tables_in, "prepare_decode_metadata: block_tables_in");
    if (rc == D41F_OK) rc = require_packed(block_tables_offsets, "prepare_decode_metadata: block_tables_offsets");
    if (rc == D41F_OK) rc = require_packed(state_block_idx_in, "prepare_decode_metadata: state_block_idx_in");
    if (rc == D41F_OK) rc = require_packed(is_placeholder, "prepare_decode_metadata: is_placeholder");
    if (rc == D41F_OK) rc = require_packed(positions, "prepare_decode_metadata: positions");
    if (rc == D41F_OK) rc = require_packed(valid_token_mask, "prepare_decode_metadata: valid_token_mask");
    if (rc == D41F_OK) rc = require_packed(gate_force_random, "prepare_decode_metadata: gate_force_random");
    if (rc == D41F_OK) rc = require_packed(fix_routing_mask, "prepare_decode_metadata: fix_routing_mask");
    if (rc == D41F_OK) rc = require_packed(context_lens, "prepare_decode_metadata: context_lens");
    if (rc == D41F_OK) rc = require_packed(slot_mapping_store_swa, "prepare_decode_metadata: slot_mapping_store_swa");
    if (rc == D41F_OK) rc = require_packed(query_indices, "prepare_decode_metadata: query_indices");
    if (rc == D41F_OK) rc = require_packed(state_block_idx_out, "prepare_decode_metadata: state_block_idx_out");
    if (rc == D41F_OK) rc = require_matrix(klen, "prepare_decode_metadata: klen");
    if (rc == D41F_OK) rc = require_matrix(kv_swa_index_offset_len, "prepare_decode_metadata: kv_swa_index_offset_len");
    if (rc == D41F_OK && variant.kernel == 0) {
        rc = require_tensor3(kv_ca_index_offset_len, "prepare_decode_metadata: kv_ca_index_offset_len");
        if (rc == D41F_OK) rc = require_matrix(positions_c, "prepare_decode_metadata: positions_c");
        if (rc == D41F_OK) rc = require_matrix(slot_mapping_store_ca, "prepare_decode_metadata: slot_mapping_store_ca");
    }
    if (rc != D41F_OK) return rc;

    rc = require_ratios(ca_ratios, "prepare_decode_metadata: ca_ratios", variant.ca,
                        variant.ca_count, block_size);
    if (rc == D41F_OK) rc = require_ratios(dense_ratios, "prepare_decode_metadata: dense_ratios",
                                           variant.dense, variant.dense_count, block_size);
    if (rc == D41F_OK) rc = require_ratios(sparse_ratios, "prepare_decode_metadata: sparse_ratios",
                                           variant.sparse, variant.sparse_count, block_size);
    if (rc != D41F_OK) return rc;

    const int64_t n_seq = seqlens_q->shape[0];
    const int64_t total_blocks = block_tables_in->shape[0];
    const int64_t total_q = positions->shape[0];
    const int64_t ns = variant.ca_count > variant.sparse_count ? variant.ca_count : variant.sparse_count;
    const int64_t nd = variant.dense_count > 0 ? variant.dense_count : 0;
    const int64_t nc = variant.ca_count > 0 ? variant.ca_count : 0;
    (void)ns;
    (void)nd;
    (void)nc;
    rc = extent_eq(seqlens_k, "prepare_decode_metadata: seqlens_k", 0, n_seq);
    if (rc == D41F_OK) rc = extent_eq(cu_seqlens_q, "prepare_decode_metadata: cu_seqlens_q", 0, n_seq);
    if (rc == D41F_OK) rc = extent_eq(state_block_idx_in, "prepare_decode_metadata: state_block_idx_in", 0, n_seq);
    if (rc == D41F_OK) rc = extent_eq(is_placeholder, "prepare_decode_metadata: is_placeholder", 0, n_seq);
    if (rc == D41F_OK) rc = extent_eq(block_tables_offsets, "prepare_decode_metadata: block_tables_offsets", 0, n_seq + 1);
    if (rc == D41F_OK) rc = extent_eq(kv_swa_index_offset_len, "prepare_decode_metadata: kv_swa_index_offset_len", 0, total_q);
    if (rc == D41F_OK) rc = extent_eq(kv_swa_index_offset_len, "prepare_decode_metadata: kv_swa_index_offset_len", 1, 2);
    if (rc == D41F_OK) rc = extent_eq(valid_token_mask, "prepare_decode_metadata: valid_token_mask", 0, total_q);
    if (rc == D41F_OK) rc = extent_eq(gate_force_random, "prepare_decode_metadata: gate_force_random", 0, total_q);
    if (rc == D41F_OK) rc = extent_eq(fix_routing_mask, "prepare_decode_metadata: fix_routing_mask", 0, total_q);
    if (rc == D41F_OK) rc = extent_eq(context_lens, "prepare_decode_metadata: context_lens", 0, total_q);
    if (rc == D41F_OK) rc = extent_eq(slot_mapping_store_swa, "prepare_decode_metadata: slot_mapping_store_swa", 0, total_q);
    if (rc == D41F_OK) rc = extent_eq(query_indices, "prepare_decode_metadata: query_indices", 0, total_q);
    if (rc == D41F_OK) rc = extent_eq(state_block_idx_out, "prepare_decode_metadata: state_block_idx_out", 0, total_q);
    if (rc != D41F_OK) return rc;
    if (total_q < n_seq) {
        return failf(D41F_ERR_SHAPE,
                     "prepare_decode_metadata: total_q %lld is below n_seq %lld",
                     static_cast<long long>(total_q), static_cast<long long>(n_seq));
    }
    /* Ratio rows: max(len, 1) rows, each wide enough for the written token set
     * (the row pad beyond that is legal and never written). */
    const int64_t klen_rows = variant.sparse_count > 0 ? variant.sparse_count : 1;
    rc = extent_eq(klen, "prepare_decode_metadata: klen", 0, klen_rows);
    if (rc == D41F_OK && klen->shape[1] < total_q) {
        rc = failf(D41F_ERR_SHAPE, "prepare_decode_metadata: klen row length %lld is below total_q %lld",
                   static_cast<long long>(klen->shape[1]), static_cast<long long>(total_q));
    }
    if (rc != D41F_OK) return rc;

    note_variant(variant.kernel == 0 ? "prepare_v4_decode_metadata_tl/full"
                                     : "prepare_v4_decode_metadata_tl/noca");
    const int n_seq_i = static_cast<int>(n_seq);
    const int total_blocks_i = static_cast<int>(total_blocks);
    const int total_q_i = static_cast<int>(total_q);
    const int klen_stride = static_cast<int>(klen->stride[0]);
    const dim3 grid(static_cast<unsigned>(n_seq), 1, 1);
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);

    if (variant.kernel == 0) {
        const int kv_ca_stride = static_cast<int>(kv_ca_index_offset_len->stride[0]);
        const int pos_ca_stride = static_cast<int>(positions_c->stride[0]);
        const int slot_ca_stride = static_cast<int>(slot_mapping_store_ca->stride[0]);
        if (kv_ca_index_offset_len->shape[1] < total_q ||
            positions_c->shape[1] < total_q || slot_mapping_store_ca->shape[1] < total_q) {
            return failf(D41F_ERR_SHAPE,
                         "prepare_decode_metadata: a ratio row is narrower than total_q %lld",
                         static_cast<long long>(total_q));
        }
        tl_prepare_decode_full<<<grid, 128, 0, s>>>(
            i32c(block_tables_in), i32c(block_tables_offsets), i32m(context_lens),
            i32c(cu_seqlens_q), i8m(fix_routing_mask), i8m(gate_force_random),
            i8c(is_placeholder), i32m(klen), i32m(kv_ca_index_offset_len),
            i32m(kv_swa_index_offset_len), i32m(positions), i32m(positions_c),
            i32m(query_indices), i32c(seqlens_k), i32c(seqlens_q), i32m(slot_mapping_store_ca),
            i32m(slot_mapping_store_swa), i32c(state_block_idx_in), i32m(state_block_idx_out),
            i8m(valid_token_mask), klen_stride, kv_ca_stride, n_seq_i, pos_ca_stride,
            slot_ca_stride, total_blocks_i, total_q_i);
    } else {
        tl_prepare_decode_noca<<<grid, 128, 0, s>>>(
            i32m(context_lens), i32c(cu_seqlens_q), i8m(fix_routing_mask),
            i8m(gate_force_random), i8c(is_placeholder), i32m(klen),
            i32m(kv_swa_index_offset_len), i32m(positions), i32m(query_indices),
            i32c(seqlens_k), i32c(seqlens_q), i32m(slot_mapping_store_swa),
            i32c(state_block_idx_in), i32m(state_block_idx_out), i8m(valid_token_mask),
            klen_stride, n_seq_i, total_q_i);
    }
    return launch_error(entry);
}

/* ------------------------------------------------------------------------- */
/* 4.8 d41f_copy_block_tables                                                 */
/* ------------------------------------------------------------------------- */

int32_t d41f_copy_block_tables(const d41f_tensor *seqlens_q, const d41f_tensor *cu_seqlens_q,
                               const d41f_tensor *block_tables_in,
                               const d41f_tensor *block_tables_offsets,
                               d41f_tensor *block_tables_out, int32_t max_seqlen_q,
                               int32_t max_num_blocks, void *stream) {
    const char *entry = "d41f_copy_block_tables";
    /* Variant table: (max_seqlen_q, max_num_blocks). */
    int32_t variant = -1;
    if (max_seqlen_q == 4 && max_num_blocks == 64) {
        variant = 0;
    } else if (max_seqlen_q == 8 && max_num_blocks == 2048) {
        variant = 1;
    }
    if (variant < 0) {
        return unsupported(entry, "max_seqlen_q=%d, max_num_blocks=%d",
                           static_cast<int>(max_seqlen_q), static_cast<int>(max_num_blocks));
    }
    int32_t rc = require(seqlens_q, "copy_block_tables: seqlens_q", kI32, 1);
    if (rc == D41F_OK) rc = require(cu_seqlens_q, "copy_block_tables: cu_seqlens_q", kI32, 1);
    if (rc == D41F_OK) rc = require(block_tables_in, "copy_block_tables: block_tables_in", kI32, 1);
    if (rc == D41F_OK) rc = require(block_tables_offsets, "copy_block_tables: block_tables_offsets", kI32, 1);
    if (rc == D41F_OK) rc = require(block_tables_out, "copy_block_tables: block_tables_out", kI32, 2);
    if (rc != D41F_OK) return rc;
    rc = require_packed(seqlens_q, "copy_block_tables: seqlens_q");
    if (rc == D41F_OK) rc = require_packed(cu_seqlens_q, "copy_block_tables: cu_seqlens_q");
    if (rc == D41F_OK) rc = require_packed(block_tables_in, "copy_block_tables: block_tables_in");
    if (rc == D41F_OK) rc = require_packed(block_tables_offsets, "copy_block_tables: block_tables_offsets");
    if (rc == D41F_OK) rc = require_matrix(block_tables_out, "copy_block_tables: block_tables_out");
    if (rc != D41F_OK) return rc;

    const int64_t n_seq = seqlens_q->shape[0];
    const int64_t total_blocks = block_tables_in->shape[0];
    const int64_t total_q = block_tables_out->shape[0];
    rc = extent_eq(cu_seqlens_q, "copy_block_tables: cu_seqlens_q", 0, n_seq);
    if (rc == D41F_OK) rc = extent_eq(block_tables_offsets, "copy_block_tables: block_tables_offsets", 0, n_seq + 1);
    if (rc == D41F_OK) rc = extent_eq(block_tables_out, "copy_block_tables: block_tables_out", 1, max_num_blocks);
    if (rc != D41F_OK) return rc;
    if (n_seq < 1 || total_q < 1 || max_seqlen_q < 1) {
        return failf(D41F_ERR_SHAPE, "copy_block_tables: empty call");
    }
    if (n_seq * static_cast<int64_t>(max_seqlen_q) > total_q) {
        return failf(D41F_ERR_SHAPE,
                     "copy_block_tables: n_seq*max_seqlen_q %lld writes past total_q %lld",
                     static_cast<long long>(n_seq * static_cast<int64_t>(max_seqlen_q)),
                     static_cast<long long>(total_q));
    }

    note_variant(variant == 0 ? "copy_block_tables_tl/q4_b64"
                             : "copy_block_tables_tl/q8_b2048_blk1024");
    const int n_seq_i = static_cast<int>(n_seq);
    const int total_blocks_i = static_cast<int>(total_blocks);
    const int total_q_i = static_cast<int>(total_q);
    const dim3 grid(static_cast<unsigned>(n_seq), static_cast<unsigned>(max_seqlen_q), 1);
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (variant == 0) {
        tl_copy_block_tables_q4<<<grid, 128, 0, s>>>(i32c(block_tables_in),
                                                     i32c(block_tables_offsets),
                                                     i32m(block_tables_out), i32c(cu_seqlens_q),
                                                     i32c(seqlens_q), n_seq_i, total_blocks_i,
                                                     total_q_i);
    } else {
        tl_copy_block_tables_q8<<<grid, 128, 0, s>>>(i32c(block_tables_in),
                                                     i32c(block_tables_offsets),
                                                     i32m(block_tables_out), i32c(cu_seqlens_q),
                                                     i32c(seqlens_q), n_seq_i, total_blocks_i,
                                                     total_q_i);
    }
    return launch_error(entry);
}

/* ------------------------------------------------------------------------- */
/* 4.9 d41f_prepare_cp_mirror_prefix / _scatter                               */
/* ------------------------------------------------------------------------- */

/* Baked factory tuples of the two bound variants. */
struct CpVariant {
    int32_t cp_size;
    int32_t ratios[3];
    int32_t count;
    int32_t kernel; /* 0 = cp2_r4_128, 1 = cp4_r4_8_128 */
};

constexpr CpVariant kCpVariants[] = {
    {2, {4, 128, 0}, 2, 0},
    {4, {4, 8, 128}, 3, 1},
};
constexpr int32_t kCpVariantCount = 2;

static int32_t cp_variant_index(int32_t cp_size, const d41f_ratio_table *compress_ratios,
                                int32_t *ratio_count) {
    for (int32_t i = 0; i < kCpVariantCount; ++i) {
        const CpVariant &v = kCpVariants[i];
        if (v.cp_size == cp_size && compress_ratios != nullptr &&
            compress_ratios->count == v.count) {
            *ratio_count = v.count;
            return i;
        }
    }
    return -1;
}

int32_t d41f_prepare_cp_mirror_prefix(const d41f_tensor *cu_seqlens_q,
                                      const d41f_tensor *cu_seqlens_k, d41f_tensor *cu_lens,
                                      int32_t cp_size, const d41f_ratio_table *compress_ratios,
                                      void *stream) {
    const char *entry = "d41f_prepare_cp_mirror_prefix";
    int32_t ratio_count = 0;
    const int32_t index = cp_variant_index(cp_size, compress_ratios, &ratio_count);
    if (index < 0) {
        return unsupported(entry, "cp_size=%d, len(compress_ratios)=%d",
                           static_cast<int>(cp_size),
                           compress_ratios == nullptr ? -1 : static_cast<int>(compress_ratios->count));
    }
    const CpVariant &variant = kCpVariants[index];
    int32_t rc = require(cu_seqlens_q, "prepare_cp_mirror_prefix: cu_seqlens_q", kI32, 1);
    if (rc == D41F_OK) rc = require(cu_seqlens_k, "prepare_cp_mirror_prefix: cu_seqlens_k", kI32, 1);
    if (rc == D41F_OK) rc = require(cu_lens, "prepare_cp_mirror_prefix: cu_lens", kI32, 2);
    if (rc != D41F_OK) return rc;
    rc = require_packed(cu_seqlens_q, "prepare_cp_mirror_prefix: cu_seqlens_q");
    if (rc == D41F_OK) rc = require_packed(cu_seqlens_k, "prepare_cp_mirror_prefix: cu_seqlens_k");
    if (rc == D41F_OK) rc = require_matrix(cu_lens, "prepare_cp_mirror_prefix: cu_lens");
    if (rc != D41F_OK) return rc;
    rc = require_ratios(compress_ratios, "prepare_cp_mirror_prefix: compress_ratios",
                        variant.ratios, variant.count, 1 << 30);
    if (rc != D41F_OK) return rc;

    const int64_t batch_size = cu_seqlens_q->shape[0] - 1;
    if (batch_size < 1) {
        return failf(D41F_ERR_SHAPE, "prepare_cp_mirror_prefix: batch_size is empty");
    }
    rc = extent_eq(cu_seqlens_k, "prepare_cp_mirror_prefix: cu_seqlens_k", 0, batch_size + 1);
    if (rc == D41F_OK) rc = extent_eq(cu_lens, "prepare_cp_mirror_prefix: cu_lens", 0, ratio_count + 1);
    if (rc == D41F_OK) rc = extent_eq(cu_lens, "prepare_cp_mirror_prefix: cu_lens", 1, batch_size + 1);
    if (rc != D41F_OK) return rc;

    note_variant(variant.kernel == 0 ? "prepare_cp_mirror_tl/cp2_r4_128"
                                     : "prepare_cp_mirror_tl/cp4_r4_8_128");
    const int batch_i = static_cast<int>(batch_size);
    const dim3 grid(static_cast<unsigned>(ratio_count + 1), 1, 1);
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (variant.kernel == 0) {
        tl_cp_mirror_cp2_prefix<<<grid, 256, 1024, s>>>(i32m(cu_lens), i32c(cu_seqlens_k),
                                                        i32c(cu_seqlens_q), batch_i);
    } else {
        tl_cp_mirror_cp4_prefix<<<grid, 256, 1024, s>>>(i32m(cu_lens), i32c(cu_seqlens_k),
                                                        i32c(cu_seqlens_q), batch_i);
    }
    return launch_error(entry);
}

int32_t d41f_prepare_cp_mirror_scatter(const d41f_tensor *cu_seqlens_q,
                                       const d41f_tensor *cu_seqlens_k,
                                       const d41f_tensor *cu_lens,
                                       d41f_tensor *mirror_cp_reverse_index,
                                       d41f_tensor *mirror_cp_index, d41f_tensor *ks_out,
                                       d41f_tensor *ke_out, int32_t cp_size, int32_t cp_rank,
                                       const d41f_ratio_table *compress_ratios, void *stream) {
    const char *entry = "d41f_prepare_cp_mirror_scatter";
    int32_t ratio_count = 0;
    const int32_t index = cp_variant_index(cp_size, compress_ratios, &ratio_count);
    if (index < 0) {
        return unsupported(entry, "cp_size=%d, len(compress_ratios)=%d, cp_rank=%d",
                           static_cast<int>(cp_size),
                           compress_ratios == nullptr ? -1 : static_cast<int>(compress_ratios->count),
                           static_cast<int>(cp_rank));
    }
    const CpVariant &variant = kCpVariants[index];
    int32_t rc = require(cu_seqlens_q, "prepare_cp_mirror_scatter: cu_seqlens_q", kI32, 1);
    if (rc == D41F_OK) rc = require(cu_seqlens_k, "prepare_cp_mirror_scatter: cu_seqlens_k", kI32, 1);
    if (rc == D41F_OK) rc = require(cu_lens, "prepare_cp_mirror_scatter: cu_lens", kI32, 2);
    if (rc == D41F_OK) rc = require(mirror_cp_reverse_index, "prepare_cp_mirror_scatter: mirror_cp_reverse_index", kI32, 1);
    if (rc == D41F_OK) rc = require(mirror_cp_index, "prepare_cp_mirror_scatter: mirror_cp_index", kI32, 1);
    if (rc == D41F_OK) rc = require(ks_out, "prepare_cp_mirror_scatter: ks_out", kI32, 2);
    if (rc == D41F_OK) rc = require(ke_out, "prepare_cp_mirror_scatter: ke_out", kI32, 2);
    if (rc != D41F_OK) return rc;
    rc = require_packed(cu_seqlens_q, "prepare_cp_mirror_scatter: cu_seqlens_q");
    if (rc == D41F_OK) rc = require_packed(cu_seqlens_k, "prepare_cp_mirror_scatter: cu_seqlens_k");
    if (rc == D41F_OK) rc = require_matrix(cu_lens, "prepare_cp_mirror_scatter: cu_lens");
    if (rc == D41F_OK) rc = require_packed(mirror_cp_reverse_index, "prepare_cp_mirror_scatter: mirror_cp_reverse_index");
    if (rc == D41F_OK) rc = require_packed(mirror_cp_index, "prepare_cp_mirror_scatter: mirror_cp_index");
    if (rc == D41F_OK) rc = require_matrix(ks_out, "prepare_cp_mirror_scatter: ks_out");
    if (rc == D41F_OK) rc = require_matrix(ke_out, "prepare_cp_mirror_scatter: ke_out");
    if (rc != D41F_OK) return rc;
    rc = require_ratios(compress_ratios, "prepare_cp_mirror_scatter: compress_ratios",
                        variant.ratios, variant.count, 1 << 30);
    if (rc != D41F_OK) return rc;

    if (cp_rank < 0 || cp_rank >= 2 * cp_size) {
        return failf(D41F_ERR_INVALID, "prepare_cp_mirror_scatter: cp_rank %d is outside [0,%d)",
                     static_cast<int>(cp_rank), static_cast<int>(2 * cp_size));
    }
    const int64_t batch_size = cu_seqlens_q->shape[0] - 1;
    const int64_t total_q = mirror_cp_reverse_index->shape[0];
    const int64_t output_len = mirror_cp_index->shape[0];
    if (batch_size < 1 || output_len < 0) {
        return failf(D41F_ERR_SHAPE, "prepare_cp_mirror_scatter: empty call");
    }
    rc = extent_eq(cu_seqlens_k, "prepare_cp_mirror_scatter: cu_seqlens_k", 0, batch_size + 1);
    if (rc == D41F_OK) rc = extent_eq(cu_lens, "prepare_cp_mirror_scatter: cu_lens", 0, ratio_count + 1);
    if (rc == D41F_OK) rc = extent_eq(cu_lens, "prepare_cp_mirror_scatter: cu_lens", 1, batch_size + 1);
    if (rc == D41F_OK) rc = extent_eq(ks_out, "prepare_cp_mirror_scatter: ks_out", 0, ratio_count);
    if (rc == D41F_OK) rc = extent_eq(ke_out, "prepare_cp_mirror_scatter: ke_out", 0, ratio_count);
    if (rc == D41F_OK) rc = extent_at_least(ks_out, "prepare_cp_mirror_scatter: ks_out", 1, output_len);
    if (rc == D41F_OK) rc = extent_at_least(ke_out, "prepare_cp_mirror_scatter: ke_out", 1, output_len);
    if (rc != D41F_OK) return rc;

    const int batch_i = static_cast<int>(batch_size);
    const int output_len_i = static_cast<int>(output_len);
    const int total_q_i = static_cast<int>(total_q);
    note_variant(variant.kernel == 0 ? "prepare_cp_mirror_tl/cp2_r4_128"
                                     : "prepare_cp_mirror_tl/cp4_r4_8_128");
    const unsigned blocks = static_cast<unsigned>(((total_q + 255) >> 8) + ((output_len + 255) >> 8));
    const dim3 grid(blocks == 0 ? 1u : blocks, 1, 1);
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (variant.kernel == 0) {
        tl_cp_mirror_cp2_scatter<<<grid, 256, 0, s>>>(
            i32c(cu_lens), i32c(cu_seqlens_k), i32c(cu_seqlens_q), i32m(ke_out), i32m(ks_out),
            i32m(mirror_cp_index), i32m(mirror_cp_reverse_index), batch_i, cp_rank, output_len_i,
            total_q_i);
    } else {
        tl_cp_mirror_cp4_scatter<<<grid, 256, 0, s>>>(
            i32c(cu_lens), i32c(cu_seqlens_k), i32c(cu_seqlens_q), i32m(ke_out), i32m(ks_out),
            i32m(mirror_cp_index), i32m(mirror_cp_reverse_index), batch_i, cp_rank, output_len_i,
            total_q_i);
    }
    return launch_error(entry);
}

}  /* extern "C" */
