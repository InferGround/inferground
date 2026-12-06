/* w4c_sampling_cuda.cu - CUDA launchers for the "sampling" operator group.
 *
 * Binds the offline TileLang exports vendored under
 * models/dsv41f/b200x8/vendor/TileLang/kernels/w4bcd/ behind the six C ABI entries:
 *
 *   d41f_sampler_prepare_verification_metadata <- prepare_verification_metadata_tl/steps3
 *   d41f_sampler_expand_sampling_params         <- expand_sampling_params_tl/default
 *   d41f_sampler_map_lookup                     <- map_lookup_tl/{topk32_by_index_i32,
 *                                                               topk64_by_key_f32}
 *   d41f_sampler_remap_draft_topk               <- remap_draft_topk_tl/topk64_v4096
 *   d41f_sampler_get_accept_result              <- get_accept_result_tl/{golden0,golden1}
 *   d41f_sampler_finalize_verification          <- finalize_verification_tl/{ssp0_conf0_s3_st1,
 *                                                                         ssp1_conf1_s3_st2}
 *
 * That is 9 bound variants over 11 kernels: every finalize_verification variant is
 * a pair (a one-CTA zeroing launch followed by the per-row launch), exactly like
 * the upstream module.
 *
 * Four rules govern this file, copied from csrc/cuda/w4a_meta_decode_cuda.cu and
 * csrc/cuda/w4b_gather_kvcache_cuda.cu.
 *
 * 1. The generated kernel.cu is included verbatim (only the kernel symbols are
 *    renamed with macros, because two variants of one entry export the same
 *    name). The export is a read-only artifact: no line of it is edited.
 *
 * 2. Argument order is taken from the variant's manifest.json
 *    (`kernels[].params_cu_order`), never from the source signature we happen to
 *    read: the manifest is the authoritative record of what the export compiler
 *    emitted, including the outputs-first order.
 *
 * 3. Grid/block come from `host_c_authoritative`, not from the parsed grid: every
 *    variant in this group reports grid_confidence "low" (no kernel carries a
 *    __launch_bounds__ anchor in the host stack), so the raw launch stack in
 *    host.c is the only authority. Eight of the nine variants use 0 dynamic
 *    shared memory; remap_draft_topk_tl/topk64_v4096 asks for 103424 bytes (its
 *    `extern __shared__ float pool[25856]`) and therefore needs the
 *    cudaFuncAttributeMaxDynamicSharedMemorySize opt-in before its first launch.
 *
 * 4. Every launch is followed by cudaGetLastError() and a failure is reported
 *    through d41f_internal_set_error with the entry name, the variant name and
 *    the error code, then returned as D41F_ERR_BACKEND. The slot is cleared with
 *    cudaGetLastError() *before* each launch as well: the CUDA error state is
 *    sticky, so without the clear a failure of launch N would be reported again
 *    against launch N+1 and the second attribution would be a lie. That lesson
 *    came out of binding the gather/kvcache and quant/dflash groups.
 *
 * The *factory* scalars of these kernels are baked into the device code, so the
 * variant is selected from the ABI scalars and from the descriptor geometry the
 * kernel hard-codes:
 *   - map_lookup: force_topk 32 with an i32 value (BY_INDEX) or force_topk 64
 *     with an f32 value (BY_KEY);
 *   - remap_draft_topk: force_topk 64 and a 25856-float shared pool, so
 *     vocab_size must stay inside that pool;
 *   - get_accept_result: has_golden 0 / 1;
 *   - finalize_verification: num_steps 3 plus the (has_sum_smaller_probs,
 *     has_confidence, num_stop_tokens) tuple: (0,0,any) or (1,1,2).
 * A tuple with no bound variant returns D41F_ERR_UNSUPPORTED and the message
 * names the tuple. There is no fallback to the host reference; a call either
 * reaches a compiled kernel or is rejected.
 *
 * Validation here is descriptor-level only (rank, dtype, layout, shape
 * agreement, the geometry each variant hard-codes, and the alignment the emitted
 * vector loads need). The host oracle also validates *values* held in the
 * buffers (ftp tiling total_q, row_to_req ranges, 0/1 masks, the vocabulary
 * range of every remapped index, monotone read_rows, the confidence pool range);
 * a CUDA launch cannot read device buffers on the host, so those checks stay with
 * d41f_<op>_ref, exactly as documented for the earlier launchers.
 *
 * Ordering: the exported bodies open with cudaGridDependencySynchronize() and the
 * manifests report pdl=true / pdl_trigger=false. The launches below are plain
 * <<<>>> launches, so the kernels are fully serialized on the stream - a strictly
 * stronger ordering than the programmatic dependency they were traced with - and
 * the zeroing launch of finalize_verification is ordered before the row launch it
 * feeds. Byte results are unaffected.
 */

#include <cuda_runtime.h>

#include <cstdarg>
#include <cstdint>
#include <cstdio>

#include "d41f_abi.h"
#include "d41f_abi_w4c_sampling.h"
#include "d41f_internal.h"

/* Launch geometry, single-sourced from csrc/d41f_w4c_sampling_launch_table.h.
 * That header's numbers are reverse-solved from each variant's host.c launch
 * stack, because the exporter's derived `dyn_smem` / `host_c_authoritative.smem`
 * fields under-report dynamic shared memory in this export batch. The same header
 * is parsed by the non-GPU gate in src/w4c_sampling.rs, so a table edit that the
 * export does not support turns that test red. */
#define D41F_W4C_LAUNCH(id, threads, smem, kernel, host) kGeom_##id,
enum : int32_t {
#include "d41f_w4c_sampling_launch_table.h"
    kGeomCount
};
#undef D41F_W4C_LAUNCH

struct LaunchGeometry {
    int32_t threads;
    int64_t smem;
};

#define D41F_W4C_LAUNCH(id, threads, smem, kernel, host) {threads, smem},
static const LaunchGeometry kLaunches[] = {
#include "d41f_w4c_sampling_launch_table.h"
};
#undef D41F_W4C_LAUNCH

static_assert(sizeof(kLaunches) / sizeof(kLaunches[0]) == kGeomCount,
              "launch table and geometry enum disagree");

/* Variant table, single-sourced from csrc/d41f_w4c_sampling_variants.h. The entry
 * functions below select through classify(), so the table IS the dispatch policy:
 * a tuple with no row is rejected, a tuple with two rows is a table bug. The same
 * header is parsed by the non-GPU gate in src/w4c_sampling.rs. */
#define D41F_W4C_VARIANT(id, entry, k0, k1, k2, k3, name) kVar_##id,
enum : int32_t {
#include "d41f_w4c_sampling_variants.h"
    kVarCount
};
#undef D41F_W4C_VARIANT

struct VariantRow {
    int32_t entry;
    int32_t key[4];
    const char *name;
};

#define D41F_W4C_VARIANT(id, entry, k0, k1, k2, k3, name) {entry, {k0, k1, k2, k3}, name},
constexpr VariantRow kVariantRows[] = {
#include "d41f_w4c_sampling_variants.h"
};
#undef D41F_W4C_VARIANT

/* The entry ids of d41f_w4c_sampling_variants.h. */
constexpr int32_t kEntryPrepare = 0;
constexpr int32_t kEntryExpand = 1;
constexpr int32_t kEntryMapLookup = 2;
constexpr int32_t kEntryRemap = 3;
constexpr int32_t kEntryAccept = 4;
constexpr int32_t kEntryFinalize = 5;

/* -1 = no row matches, -2 = more than one row matches (a table bug). */
constexpr int32_t classify(int32_t entry, int32_t k0, int32_t k1, int32_t k2, int32_t k3) {
    const int32_t keys[4] = {k0, k1, k2, k3};
    int32_t found = -1;
    for (int32_t row = 0; row < kVarCount; ++row) {
        if (kVariantRows[row].entry != entry) {
            continue;
        }
        bool matches = true;
        for (int32_t slot = 0; slot < 4; ++slot) {
            if (kVariantRows[row].key[slot] != -1 && kVariantRows[row].key[slot] != keys[slot]) {
                matches = false;
                break;
            }
        }
        if (!matches) {
            continue;
        }
        if (found >= 0) {
            return -2;
        }
        found = row;
    }
    return found;
}

constexpr const char *variant_name(int32_t id) { return kVariantRows[id].name; }

/* ------------------------------------------------------------------ kernels */
/* One include per bound variant. The kernel symbols are the same in every variant
 * of one entry, so each include renames them to a variant-unique name. */

/* The vendored debug.h, which every generated kernel.cu includes, defines
 * non-inline __device__ entities with external linkage. The w4a_* and w4b_* launcher
 * TUs already rename them to their own names; this TU needs a third set or the
 * link fails with duplicate symbols. The kernels never call them. */
#define debug_print_msg tl_w4c_samp_debug_print_msg
#define debug_print_buffer_value tl_w4c_samp_debug_print_buffer_value

/* prepare_verification_metadata_tl: one variant (num_steps is dropped upstream). */
#define _prepare_verification_metadata_kernel tl_w4c_prepare_metadata_steps3
#include "../../../vendor/TileLang/kernels/w4bcd/prepare_verification_metadata_tl/steps3/kernel.cu"
#undef _prepare_verification_metadata_kernel

/* expand_sampling_params_tl: one variant (no factory arguments). */
#define _expand_sampling_params_kernel tl_w4c_expand_params_default
#include "../../../vendor/TileLang/kernels/w4bcd/expand_sampling_params_tl/default/kernel.cu"
#undef _expand_sampling_params_kernel

/* map_lookup_tl: 2 variants (i32 BY_INDEX top-32, f32 BY_KEY top-64). */
#define _map_lookup_kernel tl_w4c_map_lookup_by_index_topk32_i32
#include "../../../vendor/TileLang/kernels/w4bcd/map_lookup_tl/topk32_by_index_i32/kernel.cu"
#undef _map_lookup_kernel

#define _map_lookup_kernel tl_w4c_map_lookup_by_key_topk64_f32
#include "../../../vendor/TileLang/kernels/w4bcd/map_lookup_tl/topk64_by_key_f32/kernel.cu"
#undef _map_lookup_kernel

/* remap_draft_topk_tl: one variant (force_topk 64, 25856-float shared pool). */
#define _remap_draft_topk_kernel tl_w4c_remap_draft_topk_topk64_v4096
#include "../../../vendor/TileLang/kernels/w4bcd/remap_draft_topk_tl/topk64_v4096/kernel.cu"
#undef _remap_draft_topk_kernel

/* get_accept_result_tl: 2 variants (has_golden 0 / 1). */
#define _get_accept_result_kernel tl_w4c_get_accept_result_golden0
#include "../../../vendor/TileLang/kernels/w4bcd/get_accept_result_tl/golden0/kernel.cu"
#undef _get_accept_result_kernel

#define _get_accept_result_kernel tl_w4c_get_accept_result_golden1
#include "../../../vendor/TileLang/kernels/w4bcd/get_accept_result_tl/golden1/kernel.cu"
#undef _get_accept_result_kernel

/* finalize_verification_tl: 2 variants, 2 kernels each (init + per-row). */
#define _finalize_verification_kernel tl_w4c_finalize_ssp0_conf0_init
#define _finalize_verification_kernel_1 tl_w4c_finalize_ssp0_conf0_row
#include "../../../vendor/TileLang/kernels/w4bcd/finalize_verification_tl/ssp0_conf0_s3_st1/kernel.cu"
#undef _finalize_verification_kernel
#undef _finalize_verification_kernel_1

#define _finalize_verification_kernel tl_w4c_finalize_ssp1_conf1_init
#define _finalize_verification_kernel_1 tl_w4c_finalize_ssp1_conf1_row
#include "../../../vendor/TileLang/kernels/w4bcd/finalize_verification_tl/ssp1_conf1_s3_st2/kernel.cu"
#undef _finalize_verification_kernel
#undef _finalize_verification_kernel_1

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

/* The exported kernel symbols of one entry collide across variants; each include
 * renames them through the macros above. */
thread_local const char *g_last_variant = "";
void note_variant(const char *name) { g_last_variant = name; }

/* Clears a stale sticky error, then launches, then attributes the outcome.
 * `entry` and `variant` reach the error slot, so a device failure names the exact
 * launch that produced it. */
int32_t launch_error(const char *entry, const char *variant) {
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return failf(D41F_ERR_BACKEND, "%s[%s]: cudaGetLastError %d (%s)", entry, variant,
                     static_cast<int>(err), cudaGetErrorString(err));
    }
    return D41F_OK;
}

void clear_error() { (void)cudaGetLastError(); }

constexpr int64_t ceildiv(int64_t value, int64_t divisor) {
    return (value + divisor - 1) / divisor;
}

/* Descriptor gates. `dtype` is the expected d41f dtype code; a mismatch is
 * D41F_ERR_UNSUPPORTED (this backing cannot serve that descriptor), while a
 * malformed or shape-inconsistent descriptor is D41F_ERR_INVALID/SHAPE. */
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

/* 1-D and dense. */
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

/* A 64-bit payload described as an 8-byte u8 view (the dflash convention): the
 * ABI has no 64-bit dtype code. */
int32_t require_u64_view(const d41f_tensor *tensor, const char *role, int64_t count) {
    return require_flat(tensor, role, D41F_DTYPE_U8, count * 8);
}

/* 16-byte alignment, as the emitted vector loads/stores need. */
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
const int8_t *i8c(const d41f_tensor *t) { return static_cast<const int8_t *>(t->data); }
int8_t *i8m(d41f_tensor *t) { return static_cast<int8_t *>(t->data); }
const uint64_t *u64c(const d41f_tensor *t) { return static_cast<const uint64_t *>(t->data); }
uint64_t *u64m(d41f_tensor *t) { return static_cast<uint64_t *>(t->data); }

constexpr int32_t kI32 = D41F_DTYPE_I32;
constexpr int32_t kF32 = D41F_DTYPE_F32;
constexpr int32_t kU8 = D41F_DTYPE_U8;

/* The baked factory scalars of the bound variants. */
constexpr int32_t kMapByIndexTopk = 32;  /* map_lookup_tl/topk32_by_index_i32 */
constexpr int32_t kMapByKeyTopk = 64;    /* map_lookup_tl/topk64_by_key_f32 */
constexpr int32_t kRemapTopk = 64;       /* remap_draft_topk_tl/topk64_v4096 */
constexpr int32_t kRemapPoolFloats = 25856; /* sizeof its shared pool: 103424 bytes */
constexpr int32_t kFinalizeNumSteps = 3; /* both finalize variants trace num_steps 3 */
constexpr int32_t kFinalizeStopTokens = 2; /* ssp1_conf1_s3_st2 traces num_stop_tokens 2 */

}  // namespace

extern "C" {

/* Number of bound variants in this translation unit. Used by the Rust side to
 * pin the dispatch table and to keep this object linked. */
int32_t d41f_cuda_w4c_sampling_variant_count(void) { return 9; }

/* Weak: w4a_meta_decode_cuda.cu carries the strong definition, and a link that
 * only pulls this object still resolves it. */
__attribute__((weak)) uint32_t d41f_cuda_ops_active(void) { return 1u; }

/* Name of the variant the last call on this thread selected. The thread-local is
 * static here, so this accessor is the only way to read it. */
const char *d41f_cuda_w4c_sampling_last_variant(void) { return g_last_variant; }

/* ------------------------------------------------------------------------- */
/* 6.1 d41f_sampler_prepare_verification_metadata                             */
/* ------------------------------------------------------------------------- */

/* prepare_verification_metadata_tl/steps3: grid req_cnt, block 32, smem 0.
 * `num_steps` is dropped upstream (`del num_steps`) and never reaches device code,
 * so this single variant serves every num_steps. */
int32_t d41f_sampler_prepare_verification_metadata(const d41f_tensor *ftp,
                                                   const d41f_tensor *seqlen_q,
                                                   d41f_tensor *row_to_req,
                                                   d41f_tensor *local_step,
                                                   d41f_tensor *is_verify, void *stream) {
    constexpr const char *entry = "d41f_sampler_prepare_verification_metadata";
    constexpr int32_t variant_id = classify(kEntryPrepare, 0, 0, 0, 0);
    static_assert(variant_id >= 0, "the prepare variant must be in the table");
    const char *variant = variant_name(variant_id);
    if (ftp == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: ftp descriptor is null", entry);
    }
    if (d41f_check_tensor(ftp) != D41F_OK) {
        return failf(D41F_ERR_INVALID, "%s: ftp descriptor is malformed", entry);
    }
    const int64_t req_cnt = ftp->shape[0];
    const int64_t total_q = row_to_req != nullptr ? row_to_req->shape[0] : 0;
    int32_t rc = require_flat(ftp, "ftp", kI32, req_cnt);
    if (rc != D41F_OK) return rc;
    rc = require_flat(seqlen_q, "seqlen_q", kI32, req_cnt);
    if (rc != D41F_OK) return rc;
    rc = require_flat(row_to_req, "row_to_req", kI32, total_q);
    if (rc != D41F_OK) return rc;
    rc = require_flat(local_step, "local_step", kI32, total_q);
    if (rc != D41F_OK) return rc;
    rc = require_flat(is_verify, "is_verify", kU8, total_q);
    if (rc != D41F_OK) return rc;

    note_variant(variant);
    clear_error();
    tl_w4c_prepare_metadata_steps3<<<static_cast<unsigned>(req_cnt),
                                     kLaunches[kGeom_prepare_metadata_steps3].threads,
                                     kLaunches[kGeom_prepare_metadata_steps3].smem,
                                     static_cast<cudaStream_t>(stream)>>>(
        i32c(ftp), i8m(is_verify), i32m(local_step), i32m(row_to_req), i32c(seqlen_q),
        static_cast<int32_t>(req_cnt), static_cast<int32_t>(total_q));
    return launch_error(entry, variant);
}

/* ------------------------------------------------------------------------- */
/* 6.2 d41f_sampler_expand_sampling_params                                    */
/* ------------------------------------------------------------------------- */

/* expand_sampling_params_tl/default: grid ceildiv(total_q, 64), block 64, smem 0.
 * The kernel writes the packed row index directly (no output stride argument), so
 * every output must be dense 1-D. */
int32_t d41f_sampler_expand_sampling_params(const d41f_tensor *temperatures,
                                            const d41f_tensor *top_ps,
                                            const d41f_tensor *top_ks,
                                            const d41f_tensor *sample_positions,
                                            const d41f_tensor *seq_seeds,
                                            const d41f_tensor *row_to_req,
                                            const d41f_tensor *local_step,
                                            d41f_tensor *temperatures_q, d41f_tensor *top_ps_q,
                                            d41f_tensor *top_ks_q, d41f_tensor *sample_positions_q,
                                            d41f_tensor *seq_seeds_q, void *stream) {
    constexpr const char *entry = "d41f_sampler_expand_sampling_params";
    constexpr int32_t variant_id = classify(kEntryExpand, 0, 0, 0, 0);
    static_assert(variant_id >= 0, "the expand variant must be in the table");
    const char *variant = variant_name(variant_id);
    if (temperatures == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: temperatures descriptor is null", entry);
    }
    if (d41f_check_tensor(temperatures) != D41F_OK) {
        return failf(D41F_ERR_INVALID, "%s: temperatures descriptor is malformed", entry);
    }
    const int64_t req_cnt = temperatures->shape[0];
    const int64_t total_q = row_to_req != nullptr ? row_to_req->shape[0] : 0;
    int32_t rc = require_flat(temperatures, "temperatures", kF32, req_cnt);
    if (rc != D41F_OK) return rc;
    rc = require_flat(top_ps, "top_ps", kF32, req_cnt);
    if (rc != D41F_OK) return rc;
    rc = require_flat(top_ks, "top_ks", kI32, req_cnt);
    if (rc != D41F_OK) return rc;
    rc = require_flat(sample_positions, "sample_positions", kI32, req_cnt);
    if (rc != D41F_OK) return rc;
    rc = require_u64_view(seq_seeds, "seq_seeds", req_cnt);
    if (rc != D41F_OK) return rc;
    rc = require_flat(row_to_req, "row_to_req", kI32, total_q);
    if (rc != D41F_OK) return rc;
    rc = require_flat(local_step, "local_step", kI32, total_q);
    if (rc != D41F_OK) return rc;
    rc = require_flat(temperatures_q, "temperatures_q", kF32, total_q);
    if (rc != D41F_OK) return rc;
    rc = require_flat(top_ps_q, "top_ps_q", kF32, total_q);
    if (rc != D41F_OK) return rc;
    rc = require_flat(top_ks_q, "top_ks_q", kI32, total_q);
    if (rc != D41F_OK) return rc;
    rc = require_flat(sample_positions_q, "sample_positions_q", kI32, total_q);
    if (rc != D41F_OK) return rc;
    rc = require_u64_view(seq_seeds_q, "seq_seeds_q", total_q);
    if (rc != D41F_OK) return rc;

    note_variant(variant);
    clear_error();
    tl_w4c_expand_params_default<<<static_cast<unsigned>(ceildiv(total_q, 64)),
                                  kLaunches[kGeom_expand_params_default].threads,
                                  kLaunches[kGeom_expand_params_default].smem,
                                  static_cast<cudaStream_t>(stream)>>>(
        i32c(local_step), i32c(row_to_req), i32c(sample_positions), i32m(sample_positions_q),
        u64c(seq_seeds), u64m(seq_seeds_q), f32c(temperatures), f32m(temperatures_q), i32c(top_ks),
        i32m(top_ks_q), f32c(top_ps), f32m(top_ps_q), static_cast<int32_t>(req_cnt),
        static_cast<int32_t>(total_q));
    return launch_error(entry, variant);
}

/* ------------------------------------------------------------------------- */
/* 6.3 d41f_sampler_map_lookup                                                */
/* ------------------------------------------------------------------------- */

/* Two variants, selected by (mode, value_dtype, force_topk):
 *   BY_INDEX + i32 + 32 -> map_lookup_tl/topk32_by_index_i32
 *                          grid ceildiv(total_q, 32), block 32
 *   BY_KEY   + f32 + 64 -> map_lookup_tl/topk64_by_key_f32
 *                          grid total_q, block 256, key row read as 16 int4
 * Any other tuple is D41F_ERR_UNSUPPORTED naming it. */
int32_t d41f_sampler_map_lookup(const d41f_tensor *key, const d41f_tensor *value,
                                const d41f_tensor *query, d41f_tensor *out, int32_t force_topk,
                                int32_t mode, int32_t value_dtype, void *stream) {
    constexpr const char *entry = "d41f_sampler_map_lookup";
    int32_t rc = require_tensor(value, "value", 2, value_dtype);
    if (rc != D41F_OK) return rc;
    const int64_t rows = value->shape[0];
    if (force_topk <= 0) {
        return failf(D41F_ERR_INVALID, "%s: force_topk is %d", entry,
                     static_cast<int>(force_topk));
    }
    if (value->dtype != D41F_DTYPE_F32 && value->dtype != D41F_DTYPE_I32) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "%s: value dtype %d is neither f32 nor i32 for variant selection", entry,
                     static_cast<int>(value->dtype));
    }
    if (out == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: out descriptor is null", entry);
    }
    if (out->dtype != value_dtype) {
        return failf(D41F_ERR_INVALID,
                     "%s: out dtype %d disagrees with value dtype %d (the ABI ties them)", entry,
                     static_cast<int>(out->dtype), static_cast<int>(value_dtype));
    }
    rc = require_matrix(value, "value", value_dtype, rows, force_topk);
    if (rc != D41F_OK) return rc;
    rc = require_matrix(query, "query", kI32, rows, 1);
    if (rc != D41F_OK) return rc;
    rc = require_matrix(out, "out", value_dtype, rows, 1);
    if (rc != D41F_OK) return rc;

    const int32_t variant_id = classify(kEntryMapLookup, mode, value_dtype, force_topk, 0);
    if (variant_id < 0) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "%s: no bound variant for mode=%d value_dtype=%d force_topk=%d (bound "
                     "tuples: BY_INDEX/i32/%d and BY_KEY/f32/%d)",
                     entry, static_cast<int>(mode), static_cast<int>(value_dtype),
                     static_cast<int>(force_topk), static_cast<int>(kMapByIndexTopk),
                     static_cast<int>(kMapByKeyTopk));
    }
    const char *variant = variant_name(variant_id);
    if (variant_id == kVar_map_lookup_by_index) {
        /* `key` is ignored by BY_INDEX; upstream passes None there. */
        note_variant(variant);
        clear_error();
        tl_w4c_map_lookup_by_index_topk32_i32<<<static_cast<unsigned>(ceildiv(rows, 32)),
                                                kLaunches[kGeom_map_lookup_by_index_topk32_i32]
                                                    .threads,
                                                kLaunches[kGeom_map_lookup_by_index_topk32_i32].smem,
                                                static_cast<cudaStream_t>(stream)>>>(
            i32m(out), i32c(query), i32c(value), static_cast<int32_t>(out->stride[0]),
            static_cast<int32_t>(query->stride[0]), static_cast<int32_t>(rows),
            static_cast<int32_t>(value->stride[0]));
        return launch_error(entry, variant);
    }
    if (variant_id == kVar_map_lookup_by_key) {
        rc = require_matrix(key, "key", kI32, rows, force_topk);
        if (rc != D41F_OK) return rc;
        /* The emitted body stages the key row with 16 int4 loads from lane 0..15,
         * so the row base must be 16-byte aligned for every row. */
        rc = require_aligned(key, "key", key->stride[0]);
        if (rc != D41F_OK) return rc;
        note_variant(variant);
        clear_error();
        tl_w4c_map_lookup_by_key_topk64_f32<<<static_cast<unsigned>(rows),
                                              kLaunches[kGeom_map_lookup_by_key_topk64_f32].threads,
                                              kLaunches[kGeom_map_lookup_by_key_topk64_f32].smem,
                                              static_cast<cudaStream_t>(stream)>>>(
            i32c(key), f32m(out), i32c(query), f32c(value), static_cast<int32_t>(key->stride[0]),
            static_cast<int32_t>(out->stride[0]), static_cast<int32_t>(query->stride[0]),
            static_cast<int32_t>(rows), static_cast<int32_t>(value->stride[0]));
        return launch_error(entry, variant);
    }
    /* Unreachable unless the variant table names a row this entry does not launch. */
    return failf(D41F_ERR_BACKEND, "%s: variant table selected %s, which this entry does not launch",
                 entry, variant);
}

/* ------------------------------------------------------------------------- */
/* 6.4 d41f_sampler_remap_draft_topk                                          */
/* ------------------------------------------------------------------------- */

/* remap_draft_topk_tl/topk64_v4096: grid total_q, block 256, smem 103424 bytes.
 * vocab_size never reaches device code (the exporter proved it), but it bounds the
 * index range the kernel writes into its 25856-float shared pool, so a larger
 * vocabulary is rejected instead of overflowing that pool. */
int32_t d41f_sampler_remap_draft_topk(const d41f_tensor *draft_topk_index,
                                      const d41f_tensor *draft_topk_logprobs,
                                      const d41f_tensor *draft_token_ids_pool,
                                      const d41f_tensor *target_topk_index,
                                      const d41f_tensor *read_rows,
                                      d41f_tensor *aligned_logprobs,
                                      d41f_tensor *draft_local_ids, d41f_tensor *identity_rows,
                                      int32_t force_topk, int32_t vocab_size, void *stream) {
    constexpr const char *entry = "d41f_sampler_remap_draft_topk";
    constexpr size_t kPoolBytes =
        static_cast<size_t>(kRemapPoolFloats) * sizeof(float); /* 103424, see the table */
    const int32_t variant_id = classify(kEntryRemap, force_topk, 0, 0, 0);
    if (variant_id < 0) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "%s: no bound variant for force_topk=%d (the bound variant bakes %d)", entry,
                     static_cast<int>(force_topk), static_cast<int>(kRemapTopk));
    }
    const char *variant = variant_name(variant_id);
    if (vocab_size <= 0 || vocab_size > kRemapPoolFloats) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "%s: vocab_size %d is outside the variant's shared pool [1, %d]", entry,
                     static_cast<int>(vocab_size), static_cast<int>(kRemapPoolFloats));
    }
    if (draft_topk_index == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: draft_topk_index descriptor is null", entry);
    }
    if (d41f_check_tensor(draft_topk_index) != D41F_OK) {
        return failf(D41F_ERR_INVALID, "%s: draft_topk_index descriptor is malformed", entry);
    }
    const int64_t pool_rows = draft_topk_index->shape[0];
    const int64_t total_q = target_topk_index != nullptr ? target_topk_index->shape[0] : 0;
    int32_t rc = require_matrix(draft_topk_index, "draft_topk_index", kI32, pool_rows, force_topk);
    if (rc != D41F_OK) return rc;
    rc = require_matrix(draft_topk_logprobs, "draft_topk_logprobs", kF32, pool_rows, force_topk);
    if (rc != D41F_OK) return rc;
    rc = require_flat(draft_token_ids_pool, "draft_token_ids_pool", kI32, pool_rows);
    if (rc != D41F_OK) return rc;
    rc = require_matrix(target_topk_index, "target_topk_index", kI32, total_q, force_topk);
    if (rc != D41F_OK) return rc;
    rc = require_flat(read_rows, "read_rows", kI32, total_q);
    if (rc != D41F_OK) return rc;
    rc = require_matrix(aligned_logprobs, "aligned_logprobs", kF32, total_q, force_topk);
    if (rc != D41F_OK) return rc;
    rc = require_flat(draft_local_ids, "draft_local_ids", kI32, total_q);
    if (rc != D41F_OK) return rc;
    rc = require_flat(identity_rows, "identity_rows", kI32, total_q);
    if (rc != D41F_OK) return rc;

    /* One opt-in per process: 103424 bytes is far above the 48 KiB default. */
    static bool pool_opt_in = false;
    if (!pool_opt_in) {
        const cudaError_t opt_in = cudaFuncSetAttribute(
            tl_w4c_remap_draft_topk_topk64_v4096,
            cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kPoolBytes));
        if (opt_in != cudaSuccess) {
            (void)cudaGetLastError();
            return failf(D41F_ERR_BACKEND,
                         "%s[%s]: cudaFuncSetAttribute(MaxDynamicSharedMemorySize=%zu) failed "
                         "with error %d (%s)",
                         entry, variant, kPoolBytes, static_cast<int>(opt_in),
                         cudaGetErrorString(opt_in));
        }
        pool_opt_in = true;
    }

    static_assert(kRemapPoolFloats * static_cast<int32_t>(sizeof(float)) == 103424,
                  "the shared pool this entry opts into is 103424 bytes");
    note_variant(variant);
    clear_error();
    tl_w4c_remap_draft_topk_topk64_v4096<<<static_cast<unsigned>(total_q),
                                           kLaunches[kGeom_remap_draft_topk_topk64_v4096].threads,
                                           static_cast<size_t>(
                                               kLaunches[kGeom_remap_draft_topk_topk64_v4096].smem),
                                           static_cast<cudaStream_t>(stream)>>>(
        f32m(aligned_logprobs), i32m(draft_local_ids), i32c(draft_token_ids_pool),
        i32c(draft_topk_index), f32c(draft_topk_logprobs), i32m(identity_rows), i32c(read_rows),
        i32c(target_topk_index), static_cast<int32_t>(aligned_logprobs->stride[0]),
        static_cast<int32_t>(pool_rows), static_cast<int32_t>(target_topk_index->stride[0]),
        static_cast<int32_t>(total_q));
    return launch_error(entry, variant);
}

/* ------------------------------------------------------------------------- */
/* 6.5 d41f_sampler_get_accept_result                                         */
/* ------------------------------------------------------------------------- */

/* get_accept_result_tl/{golden0,golden1}: grid ceildiv(total_q, 32), block 32,
 * smem 0. `has_golden` picks the variant; the golden tensors are required exactly
 * on the golden1 path and rejected on the golden0 one. */
int32_t d41f_sampler_get_accept_result(const d41f_tensor *raw_accept, const d41f_tensor *golden,
                                       const d41f_tensor *draft_token_ids_pool,
                                       const d41f_tensor *read_rows,
                                       const d41f_tensor *candidate_token_ids,
                                       const d41f_tensor *is_verify, const d41f_tensor *ftp,
                                       const d41f_tensor *row_to_req, d41f_tensor *token_ids_out,
                                       d41f_tensor *accept_out, d41f_tensor *is_final_out,
                                       int32_t has_golden, void *stream) {
    constexpr const char *entry = "d41f_sampler_get_accept_result";
    if (has_golden != 0 && has_golden != 1) {
        return failf(D41F_ERR_INVALID, "%s: has_golden must be 0 or 1, got %d", entry,
                     static_cast<int>(has_golden));
    }
    if (raw_accept == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: raw_accept descriptor is null", entry);
    }
    if (d41f_check_tensor(raw_accept) != D41F_OK) {
        return failf(D41F_ERR_INVALID, "%s: raw_accept descriptor is malformed", entry);
    }
    const int64_t total_q = raw_accept->shape[0];
    const int64_t req_cnt = ftp != nullptr ? ftp->shape[0] : 0;
    int32_t rc = require_flat(raw_accept, "raw_accept", kU8, total_q);
    if (rc != D41F_OK) return rc;
    rc = require_flat(is_verify, "is_verify", kU8, total_q);
    if (rc != D41F_OK) return rc;
    rc = require_flat(candidate_token_ids, "candidate_token_ids", kI32, total_q);
    if (rc != D41F_OK) return rc;
    rc = require_flat(row_to_req, "row_to_req", kI32, total_q);
    if (rc != D41F_OK) return rc;
    rc = require_flat(ftp, "ftp", kI32, req_cnt);
    if (rc != D41F_OK) return rc;
    rc = require_flat(token_ids_out, "token_ids_out", kI32, total_q);
    if (rc != D41F_OK) return rc;
    rc = require_flat(accept_out, "accept_out", kU8, total_q);
    if (rc != D41F_OK) return rc;
    rc = require_flat(is_final_out, "is_final_out", kU8, total_q);
    if (rc != D41F_OK) return rc;

    const unsigned grid = static_cast<unsigned>(ceildiv(total_q, 32));
    const cudaStream_t s = static_cast<cudaStream_t>(stream);

    const int32_t variant_id = classify(kEntryAccept, has_golden, 0, 0, 0);
    if (variant_id < 0) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "%s: no bound variant for has_golden=%d (the bound variants bake 0 and 1)",
                     entry, static_cast<int>(has_golden));
    }
    const char *variant = variant_name(variant_id);
    if (variant_id == kVar_accept_golden0) {
        if (golden != nullptr || draft_token_ids_pool != nullptr || read_rows != nullptr) {
            return failf(D41F_ERR_INVALID,
                         "%s: golden / draft_token_ids_pool / read_rows must be null when "
                         "has_golden is 0",
                         entry);
        }
        note_variant(variant);
        clear_error();
        tl_w4c_get_accept_result_golden0<<<grid,
            kLaunches[kGeom_get_accept_result_golden0].threads,
            static_cast<size_t>(kLaunches[kGeom_get_accept_result_golden0].smem), s>>>(
            i8m(accept_out), i32c(candidate_token_ids), i32c(ftp), i8m(is_final_out),
            i8c(is_verify), i8c(raw_accept), i32c(row_to_req), i32m(token_ids_out),
            static_cast<int32_t>(req_cnt), static_cast<int32_t>(total_q));
        return launch_error(entry, variant);
    }

    if (golden == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: has_golden is 1 but the golden descriptor is null",
                     entry);
    }
    if (draft_token_ids_pool == nullptr) {
        return failf(D41F_ERR_INVALID,
                     "%s: has_golden is 1 but the draft_token_ids_pool descriptor is null", entry);
    }
    if (read_rows == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: has_golden is 1 but the read_rows descriptor is null",
                     entry);
    }
    if (d41f_check_tensor(draft_token_ids_pool) != D41F_OK) {
        return failf(D41F_ERR_INVALID, "%s: draft_token_ids_pool descriptor is malformed", entry);
    }
    const int64_t pool_rows = draft_token_ids_pool->shape[0];
    rc = require_flat(golden, "golden", kI32, total_q);
    if (rc != D41F_OK) return rc;
    rc = require_flat(draft_token_ids_pool, "draft_token_ids_pool", kI32, pool_rows);
    if (rc != D41F_OK) return rc;
    rc = require_flat(read_rows, "read_rows", kI32, total_q);
    if (rc != D41F_OK) return rc;

    note_variant(variant);
    clear_error();
    tl_w4c_get_accept_result_golden1<<<grid,
        kLaunches[kGeom_get_accept_result_golden1].threads,
        static_cast<size_t>(kLaunches[kGeom_get_accept_result_golden1].smem), s>>>(
        i8m(accept_out), i32c(candidate_token_ids), i32c(draft_token_ids_pool), i32c(ftp),
        i32c(golden), i8m(is_final_out), i8c(is_verify), i8c(raw_accept), i32c(read_rows),
        i32c(row_to_req), i32m(token_ids_out), static_cast<int32_t>(pool_rows),
        static_cast<int32_t>(req_cnt), static_cast<int32_t>(total_q));
    return launch_error(entry, variant);
}

/* ------------------------------------------------------------------------- */
/* 6.6 d41f_sampler_finalize_verification                                     */
/* ------------------------------------------------------------------------- */

/* Two launches per call, both variants: the one-CTA zeroing kernel (grid 1, block
 * 32) and the per-row kernel (grid total_q, block 128). The zeroing launch feeds
 * the atomic counters and the confidence scalar the row launch reads, so the two
 * are issued in that order on the same stream.
 *
 * Variant selection: num_steps must be 3 (both exports trace num_steps 3).
 *   flags == 0                        -> ssp0_conf0_s3_st1 (num_stop_tokens unread)
 *   flags == HAS_SUM|HAS_CONFIDENCE   -> ssp1_conf1_s3_st2 (num_stop_tokens must be 2)
 * Anything else (one flag without the other) has no bound variant. */
int32_t d41f_sampler_finalize_verification(const d41f_sampler_finalize_verification_args *args,
                                           void *stream) {
    constexpr const char *entry = "d41f_sampler_finalize_verification";
    if (args == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: args is null", entry);
    }
    const uint32_t known =
        D41F_SAMPLER_FINALIZE_HAS_SUM_SMALLER_PROBS | D41F_SAMPLER_FINALIZE_HAS_CONFIDENCE;
    if ((args->flags & ~known) != 0u) {
        return failf(D41F_ERR_INVALID, "%s: flags 0x%x carries an unknown bit", entry,
                     static_cast<unsigned>(args->flags));
    }
    const bool has_sum = (args->flags & D41F_SAMPLER_FINALIZE_HAS_SUM_SMALLER_PROBS) != 0u;
    const bool has_conf = (args->flags & D41F_SAMPLER_FINALIZE_HAS_CONFIDENCE) != 0u;
    if (args->num_stop_tokens < 0) {
        return failf(D41F_ERR_INVALID, "%s: num_stop_tokens is %d", entry,
                     static_cast<int>(args->num_stop_tokens));
    }
    const int32_t variant_id =
        classify(kEntryFinalize, has_sum ? 1 : 0, has_conf ? 1 : 0, args->num_steps,
                 args->num_stop_tokens);
    if (variant_id < 0) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "%s: no bound variant for (has_sum_smaller_probs=%d, has_confidence=%d, "
                     "num_steps=%d, num_stop_tokens=%d); the bound tuples are (0,0,%d,*) and "
                     "(1,1,%d,%d)",
                     entry, has_sum ? 1 : 0, has_conf ? 1 : 0, static_cast<int>(args->num_steps),
                     static_cast<int>(args->num_stop_tokens),
                     static_cast<int>(kFinalizeNumSteps), static_cast<int>(kFinalizeNumSteps),
                     static_cast<int>(kFinalizeStopTokens));
    }
    const char *variant = variant_name(variant_id);

    if (args->effective_accept == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: effective_accept descriptor is null", entry);
    }
    if (d41f_check_tensor(args->effective_accept) != D41F_OK) {
        return failf(D41F_ERR_INVALID, "%s: effective_accept descriptor is malformed", entry);
    }
    const int64_t total_q = args->effective_accept->shape[0];
    const int64_t req_cnt = args->ftp != nullptr ? args->ftp->shape[0] : 0;
    const int64_t num_steps = args->num_steps;

    int32_t rc = require_flat(args->effective_accept, "effective_accept", kU8, total_q);
    if (rc != D41F_OK) return rc;
    rc = require_flat(args->is_final_input, "is_final_input", kU8, total_q);
    if (rc != D41F_OK) return rc;
    rc = require_flat(args->is_verify, "is_verify", kU8, total_q);
    if (rc != D41F_OK) return rc;
    rc = require_flat(args->effective_token_ids, "effective_token_ids", kI32, total_q);
    if (rc != D41F_OK) return rc;
    rc = require_flat(args->token_logprobs, "token_logprobs", kF32, total_q);
    if (rc != D41F_OK) return rc;
    rc = require_flat(args->row_to_req, "row_to_req", kI32, total_q);
    if (rc != D41F_OK) return rc;
    rc = require_flat(args->ftp, "ftp", kI32, req_cnt);
    if (rc != D41F_OK) return rc;
    /* seqlen_q is validated and never read by device code; the export takes it. */
    rc = require_flat(args->seqlen_q, "seqlen_q", kI32, req_cnt);
    if (rc != D41F_OK) return rc;
    rc = require_flat(args->last_valid_offset, "last_valid_offset", kI32, req_cnt);
    if (rc != D41F_OK) return rc;
    rc = require_flat(args->num_generated_tokens, "num_generated_tokens", kI32, num_steps);
    if (rc != D41F_OK) return rc;
    rc = require_flat(args->num_verified_tokens, "num_verified_tokens", kI32, num_steps);
    if (rc != D41F_OK) return rc;
    rc = require_flat(args->batch_confidence_error, "batch_confidence_error", kF32, 1);
    if (rc != D41F_OK) return rc;
    rc = require_flat(args->sampled_token_ids, "sampled_token_ids", kI32, req_cnt);
    if (rc != D41F_OK) return rc;
    rc = require_flat(args->sampled_token_logprobs, "sampled_token_logprobs", kF32, req_cnt);
    if (rc != D41F_OK) return rc;
    rc = require_flat(args->verified_token_ids, "verified_token_ids", kI32, total_q);
    if (rc != D41F_OK) return rc;
    rc = require_flat(args->verified_token_logprobs, "verified_token_logprobs", kF32, total_q);
    if (rc != D41F_OK) return rc;

    /* The sum_smaller_probs group: all three or none. */
    const d41f_tensor *sum_inputs[3] = {args->sum_smaller_probs, args->sampled_sum_smaller_probs,
                                        args->verified_sum_smaller_probs};
    const char *sum_roles[3] = {"sum_smaller_probs", "sampled_sum_smaller_probs",
                                "verified_sum_smaller_probs"};
    const int64_t sum_lengths[3] = {total_q, req_cnt, total_q};
    if (has_sum) {
        for (int index = 0; index < 3; ++index) {
            rc = require_flat(sum_inputs[index], sum_roles[index], kF32, sum_lengths[index]);
            if (rc != D41F_OK) return rc;
        }
    } else {
        for (int index = 0; index < 3; ++index) {
            if (sum_inputs[index] != nullptr) {
                return failf(D41F_ERR_INVALID,
                             "%s: %s must be null when HAS_SUM_SMALLER_PROBS is clear", entry,
                             sum_roles[index]);
            }
        }
    }

    /* The confidence group: accept_probs / confidence_pool / mtp rows and the
     * emitted_stop_token output all ride on has_confidence. */
    const d41f_tensor *conf_inputs[4] = {args->accept_probs, args->confidence_pool,
                                         args->mtp_info_read_rows, args->emitted_stop_token};
    const char *conf_roles[4] = {"accept_probs", "confidence_pool", "mtp_info_read_rows",
                                 "emitted_stop_token"};
    if (has_conf) {
        rc = require_flat(args->accept_probs, "accept_probs", kF32, total_q);
        if (rc != D41F_OK) return rc;
        if (args->confidence_pool == nullptr) {
            return failf(D41F_ERR_INVALID, "%s: confidence_pool descriptor is null", entry);
        }
        if (d41f_check_tensor(args->confidence_pool) != D41F_OK) {
            return failf(D41F_ERR_INVALID, "%s: confidence_pool descriptor is malformed", entry);
        }
        const int64_t pool_rows = args->confidence_pool->shape[0];
        rc = require_flat(args->confidence_pool, "confidence_pool", kF32, pool_rows);
        if (rc != D41F_OK) return rc;
        rc = require_flat(args->mtp_info_read_rows, "mtp_info_read_rows", kI32, total_q);
        if (rc != D41F_OK) return rc;
        rc = require_flat(args->emitted_stop_token, "emitted_stop_token", kU8, req_cnt);
        if (rc != D41F_OK) return rc;
        rc = require_matrix(args->stop_token_ids, "stop_token_ids", kI32, req_cnt,
                            args->num_stop_tokens);
        if (rc != D41F_OK) return rc;
    } else {
        for (int index = 0; index < 4; ++index) {
            if (conf_inputs[index] != nullptr) {
                return failf(D41F_ERR_INVALID,
                             "%s: %s must be null when HAS_CONFIDENCE is clear", entry,
                             conf_roles[index]);
            }
        }
        if (args->stop_token_ids != nullptr) {
            return failf(D41F_ERR_INVALID,
                         "%s: stop_token_ids must be null when HAS_CONFIDENCE is clear", entry);
        }
    }

    /* The top-k payload: present together or absent together. Device code always
     * stores the four top-k outputs densely with row stride topk_n, so their
     * stride[0] must be exactly topk_n; the two inputs may be strided. */
    int64_t topk_n = 0;
    if (args->top_logprobs != nullptr) {
        if (d41f_check_tensor(args->top_logprobs) != D41F_OK) {
            return failf(D41F_ERR_INVALID, "%s: top_logprobs descriptor is malformed", entry);
        }
        if (args->top_logprobs->ndim != 2) {
            return failf(D41F_ERR_SHAPE, "%s: top_logprobs must be 2-D, got ndim %d", entry,
                         static_cast<int>(args->top_logprobs->ndim));
        }
        topk_n = args->top_logprobs->shape[1];
    }
    d41f_tensor *top_outputs[4] = {args->sampled_top_logprobs, args->sampled_top_token_ids,
                                   args->verified_top_logprobs, args->verified_top_token_ids};
    const char *top_roles[4] = {"sampled_top_logprobs", "sampled_top_token_ids",
                                "verified_top_logprobs", "verified_top_token_ids"};
    if (topk_n == 0) {
        if (args->top_logprobs != nullptr || args->top_token_ids != nullptr) {
            return failf(D41F_ERR_SHAPE,
                         "%s: top_logprobs / top_token_ids must be null when the top-k width "
                         "is 0",
                         entry);
        }
        for (int index = 0; index < 4; ++index) {
            if (top_outputs[index] != nullptr) {
                return failf(D41F_ERR_INVALID,
                             "%s: %s must be null when the top-k width is 0", entry,
                             top_roles[index]);
            }
        }
    } else {
        rc = require_matrix(args->top_logprobs, "top_logprobs", kF32, total_q, topk_n);
        if (rc != D41F_OK) return rc;
        rc = require_matrix(args->top_token_ids, "top_token_ids", kI32, total_q, topk_n);
        if (rc != D41F_OK) return rc;
        const char *shape_roles[4] = {"sampled_top_logprobs", "sampled_top_token_ids",
                                      "verified_top_logprobs", "verified_top_token_ids"};
        const int32_t shape_dtypes[4] = {kF32, kI32, kF32, kI32};
        const int64_t shape_rows[4] = {req_cnt, req_cnt, total_q, total_q};
        for (int index = 0; index < 4; ++index) {
            rc = require_matrix(top_outputs[index], shape_roles[index], shape_dtypes[index],
                                shape_rows[index], topk_n);
            if (rc != D41F_OK) return rc;
            if (top_outputs[index]->stride[0] != topk_n) {
                return failf(D41F_ERR_UNSUPPORTED,
                             "%s: %s: row stride %lld must be exactly topk_n %lld (device code "
                             "stores it densely)",
                             entry, shape_roles[index],
                             static_cast<long long>(top_outputs[index]->stride[0]),
                             static_cast<long long>(topk_n));
            }
        }
    }

    const int32_t total_q_i = static_cast<int32_t>(total_q);
    const int32_t req_cnt_i = static_cast<int32_t>(req_cnt);
    const int32_t topk_n_i = static_cast<int32_t>(topk_n);
    const int32_t top_logprobs_stride =
        topk_n > 0 ? static_cast<int32_t>(args->top_logprobs->stride[0]) : 0;
    const int32_t top_token_ids_stride =
        topk_n > 0 ? static_cast<int32_t>(args->top_token_ids->stride[0]) : 0;
    const cudaStream_t s = static_cast<cudaStream_t>(stream);

    if (!has_conf) {
        note_variant(variant);
        clear_error();
        tl_w4c_finalize_ssp0_conf0_init<<<1,
            kLaunches[kGeom_finalize_ssp0_conf0_init].threads,
            static_cast<size_t>(kLaunches[kGeom_finalize_ssp0_conf0_init].smem), s>>>(
            f32m(args->batch_confidence_error), i32m(args->num_generated_tokens),
            i32m(args->num_verified_tokens));
        rc = launch_error(entry, variant);
        if (rc != D41F_OK) return rc;
        clear_error();
        tl_w4c_finalize_ssp0_conf0_row<<<static_cast<unsigned>(total_q),
            kLaunches[kGeom_finalize_ssp0_conf0_row].threads,
            static_cast<size_t>(kLaunches[kGeom_finalize_ssp0_conf0_row].smem), s>>>(
            i8c(args->effective_accept), i32c(args->effective_token_ids), i32c(args->ftp),
            i8c(args->is_final_input), i8c(args->is_verify), i32m(args->last_valid_offset),
            i32m(args->num_generated_tokens), i32m(args->num_verified_tokens),
            i32c(args->row_to_req), i32m(args->sampled_token_ids),
            f32m(args->sampled_token_logprobs),
            topk_n > 0 ? f32m(args->sampled_top_logprobs) : nullptr,
            topk_n > 0 ? i32m(args->sampled_top_token_ids) : nullptr,
            f32c(args->token_logprobs),
            topk_n > 0 ? f32c(args->top_logprobs) : nullptr,
            topk_n > 0 ? i32c(args->top_token_ids) : nullptr, i32m(args->verified_token_ids),
            f32m(args->verified_token_logprobs),
            topk_n > 0 ? f32m(args->verified_top_logprobs) : nullptr,
            topk_n > 0 ? i32m(args->verified_top_token_ids) : nullptr, req_cnt_i,
            top_logprobs_stride, top_token_ids_stride, topk_n_i, total_q_i);
        return launch_error(entry, variant);
    }

    {
        note_variant(variant);
        clear_error();
        tl_w4c_finalize_ssp1_conf1_init<<<1,
            kLaunches[kGeom_finalize_ssp1_conf1_init].threads,
            static_cast<size_t>(kLaunches[kGeom_finalize_ssp1_conf1_init].smem), s>>>(
            f32m(args->batch_confidence_error), i32m(args->num_generated_tokens),
            i32m(args->num_verified_tokens));
        rc = launch_error(entry, variant);
        if (rc != D41F_OK) return rc;
        clear_error();
        tl_w4c_finalize_ssp1_conf1_row<<<static_cast<unsigned>(total_q),
            kLaunches[kGeom_finalize_ssp1_conf1_row].threads,
            static_cast<size_t>(kLaunches[kGeom_finalize_ssp1_conf1_row].smem), s>>>(
            f32c(args->accept_probs), f32m(args->batch_confidence_error),
            f32c(args->confidence_pool), i8c(args->effective_accept),
            i32c(args->effective_token_ids), i8m(args->emitted_stop_token), i32c(args->ftp),
            i8c(args->is_final_input), i8c(args->is_verify), i32m(args->last_valid_offset),
            i32c(args->mtp_info_read_rows), i32m(args->num_generated_tokens),
            i32m(args->num_verified_tokens), i32c(args->row_to_req),
            f32m(args->sampled_sum_smaller_probs), i32m(args->sampled_token_ids),
            f32m(args->sampled_token_logprobs),
            topk_n > 0 ? f32m(args->sampled_top_logprobs) : nullptr,
            topk_n > 0 ? i32m(args->sampled_top_token_ids) : nullptr,
            i32c(args->stop_token_ids), f32c(args->sum_smaller_probs),
            f32c(args->token_logprobs), topk_n > 0 ? f32c(args->top_logprobs) : nullptr,
            topk_n > 0 ? i32c(args->top_token_ids) : nullptr,
            f32m(args->verified_sum_smaller_probs), i32m(args->verified_token_ids),
            f32m(args->verified_token_logprobs),
            topk_n > 0 ? f32m(args->verified_top_logprobs) : nullptr,
            topk_n > 0 ? i32m(args->verified_top_token_ids) : nullptr,
            static_cast<int32_t>(args->confidence_pool->shape[0]), req_cnt_i, top_logprobs_stride,
            top_token_ids_stride, topk_n_i, total_q_i);
        return launch_error(entry, variant);
    }
}

}  // extern "C"
