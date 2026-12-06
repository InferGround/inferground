/* w4b_quant_dflash_cuda.cu - CUDA launchers for the "quant" and "dflash"
 * operator groups (7 ABI entries, 13 bound variants).
 *
 * Source of truth for every argument list, grid, block and dynamic-smem value is
 * the exported manifest
 *   models/dsv41f/b200x8/vendor/TileLang/kernels/w4bcd/<entry>/<variant>/manifest.json
 * (`kernels[].host_c_authoritative`, which reverse-solves the launch stack from
 * host.c). Eleven of the thirteen variants carry no `__launch_bounds__` in the
 * device code, so `grid_confidence` is `low` for them: the grid below is the
 * host-side one, not an anchor-derived guess. The generated `kernel.cu` of each
 * bound variant is included once with its `extern "C"` symbol renamed, because
 * two variants of one entry export the same symbol name.
 *
 * Dispatch policy (identical to csrc/cuda/w4a_meta_decode_cuda.cu):
 *   - every entry selects a variant from a table of the factory arguments the
 *     kernel was traced with; the tuple is compared element by element;
 *   - a tuple with no bound variant returns D41F_ERR_UNSUPPORTED and the message
 *     names the tuple. There is no fallback to the host reference;
 *   - before the first launch every descriptor, shape, stride and scalar the
 *     launch depends on is validated, so a rejected call writes nothing.
 *
 * Two entries run two kernels in order (compress prefill / compress decode).
 * The decode pair is a producer/consumer: kernel 0 stores the current token into
 * `state_cache` and kernel 1 reads that slot back to emit the window average, so
 * the launches are issued on the caller's stream in that order.
 *
 * PDL: every exported kernel starts with cudaGridDependencySynchronize() and the
 * manifests report pdl=true. These are plain `<<<>>>` launches, i.e. a strictly
 * stronger ordering than the programmatic dependency they were traced with.
 *
 * Device-resident values are not re-read on the host (that would need a
 * synchronizing copy per call): bounds that depend on tensor *contents*
 * (cu_seqlens monotonicity, context_lens >= 1, compressed_batch_mapping range)
 * stay enforced by d41f_<op>_ref, which remains the oracle, and are the caller's
 * responsibility on this path.
 *
 * d41f_detect_outlier_and_abort is the one entry whose kernel produces no
 * output buffer: upstream prints and calls T.device_assert(False). The launch is
 * therefore a guard; on a clean scan it writes nothing and the report says
 * `found == 0`, while a rejected element aborts the launch (the device assert
 * poisons the stream, which is louder than a report field). See the header.
 */

#include <cuda_runtime.h>

#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "d41f_abi.h"
#include "d41f_abi_w4b_dflash.h"
#include "d41f_abi_w4b_quant.h"
#include "d41f_internal.h"
#include "d41f_compress_prefill_native_launch.h"

namespace {

constexpr int32_t kF32 = D41F_DTYPE_F32;
constexpr int32_t kBF16 = D41F_DTYPE_BF16;
constexpr int32_t kFP8 = D41F_DTYPE_FP8_E4M3;
constexpr int32_t kI32 = D41F_DTYPE_I32;
constexpr int32_t kU8 = D41F_DTYPE_U8;

/* Name of the variant the last call on this thread selected; also part of every
 * backend error message. */
static thread_local const char *g_last_variant = "";
void note_variant(const char *name) { g_last_variant = name; }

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
                 "manifests under vendor/TileLang/kernels/w4bcd/%s", entry, tuple, entry);
}

int32_t require(const d41f_tensor *t, const char *role, int32_t dtype, int32_t ndim) {
    if (t == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: descriptor is null", role);
    }
    if (t->data == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: data is null", role);
    }
    if (t->dtype != dtype) {
        return failf(D41F_ERR_UNSUPPORTED, "%s: dtype %d is not %d", role,
                     static_cast<int>(t->dtype), static_cast<int>(dtype));
    }
    if (t->ndim != ndim) {
        return failf(D41F_ERR_SHAPE, "%s: ndim %d is not %d", role, static_cast<int>(t->ndim),
                     static_cast<int>(ndim));
    }
    return D41F_OK;
}

/* Innermost stride 1: the kernels index the last axis as a packed row.
 *
 * Every helper below dereferences the descriptor, so it must first prove the
 * pointer is non-null: an optional tensor (residual, sf, y_origin, x1, ...) is a
 * null pointer whenever its flag is off, and reading `t->stride` through it is a
 * host segfault - no CUDA error, `compute-sanitizer` reports 0 errors, and the
 * process dies with SIGSEGV. That exact crash happened here (norm, flags 0). */
int32_t require_packed(const d41f_tensor *t, const char *role) {
    if (t == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: descriptor is null", role);
    }
    if (t->ndim < 1 || t->ndim > 4) {
        return failf(D41F_ERR_SHAPE, "%s: ndim %d is out of range", role,
                     static_cast<int>(t->ndim));
    }
    if (t->stride[t->ndim - 1] != 1) {
        return failf(D41F_ERR_SHAPE, "%s: innermost stride %lld is not 1", role,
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

/* 2-D row-major with an optional row pad: stride[0] >= shape[1]. */
int32_t require_matrix(const d41f_tensor *t, const char *role) {
    int32_t rc = require_packed(t, role);
    if (rc != D41F_OK) {
        return rc;
    }
    if (t->stride[0] < t->shape[1]) {
        return failf(D41F_ERR_SHAPE, "%s: row stride %lld is below the row length %lld", role,
                     static_cast<long long>(t->stride[0]),
                     static_cast<long long>(t->shape[1]));
    }
    return D41F_OK;
}

/* 3-D row-major with an optional outer pad: stride[d] >= shape[d+1]*stride[d+1]. */
int32_t require_tensor3(const d41f_tensor *t, const char *role) {
    int32_t rc = require_packed(t, role);
    if (rc == D41F_OK && t->stride[1] < t->shape[2]) {
        rc = failf(D41F_ERR_SHAPE, "%s: stride[1] %lld is below shape[2] %lld", role,
                   static_cast<long long>(t->stride[1]), static_cast<long long>(t->shape[2]));
    }
    if (rc == D41F_OK && t->stride[0] < t->shape[1] * t->stride[1]) {
        rc = failf(D41F_ERR_SHAPE, "%s: stride[0] %lld is below shape[1]*stride[1] %lld", role,
                   static_cast<long long>(t->stride[0]),
                   static_cast<long long>(t->shape[1] * t->stride[1]));
    }
    return rc;
}

/* 1-D packed. */
int32_t require_flat(const d41f_tensor *t, const char *role) { return require_packed(t, role); }

const int *i32c(const d41f_tensor *t) { return static_cast<const int *>(t->data); }
int *i32m(const d41f_tensor *t) { return static_cast<int *>(t->data); }
const float *f32c(const d41f_tensor *t) { return static_cast<const float *>(t->data); }
float *f32m(const d41f_tensor *t) { return static_cast<float *>(t->data); }
/* Set by DS41F_CUDA_STRICT_SYNC=1: after every launch sequence, synchronize the
 * caller's stream before reading the error. Without it a device-side fault is
 * reported by whichever later API call first synchronizes (in a test binary that
 * is the *next* test's cudaMalloc, which is how a sticky 700 hides its origin).
 * Off by default: it serializes the stream. */
bool strict_sync() {
    static const bool enabled = std::getenv("DS41F_CUDA_STRICT_SYNC") != nullptr;
    return enabled;
}

/* Close the launch out. Attribution carries the entry, the variant the launcher
 * just selected (g_last_variant) and the numeric cudaError_t, so a failure names
 * the kernel instead of surfacing as the next allocation's 700. */
int32_t backend_error(const char *entry, cudaError_t err) {
    return failf(D41F_ERR_BACKEND, "%s [%s]: %s (%d)", entry, g_last_variant,
                 cudaGetErrorString(err), static_cast<int>(err));
}

int32_t launch_error(const char *entry, cudaStream_t stream) {
    if (strict_sync()) {
        const cudaError_t sync_err = cudaStreamSynchronize(stream);
        if (sync_err != cudaSuccess) {
            (void)cudaGetLastError();
            return backend_error(entry, sync_err);
        }
    }
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return backend_error(entry, err);
    }
    return D41F_OK;
}

int64_t ceildiv(int64_t value, int64_t divisor) { return (value + divisor - 1) / divisor; }
int64_t align_up(int64_t value, int64_t multiple) {
    return (value + multiple - 1) / multiple * multiple;
}
int64_t imin(int64_t a, int64_t b) { return a < b ? a : b; }

}  // namespace

/* ------------------------------------------------------------------------- */
/* Generated kernels, one include per bound variant.                          */
/* ------------------------------------------------------------------------- */

/* norm_tl: 2 variants (bf16 residual add, fp8 cast + packed ue8m0 sf). */
#define _norm_kernel tl_norm_bf16_resid
#include "../../../vendor/TileLang/kernels/w4bcd/norm_tl/bf16_resid/kernel.cu"
#undef _norm_kernel

#define _norm_kernel tl_norm_fp8_ue8m0
#include "../../../vendor/TileLang/kernels/w4bcd/norm_tl/fp8_ue8m0_sf/kernel.cu"
#undef _norm_kernel

/* norm_tl 5120-wide pair (w6norm): the text layer's hidden width. Same symbol,
 * same 128 threads and the same 512 B AllReduce workspace as the 4096 pair; only
 * `d` (five 1024-wide tiles instead of four) and the sf group count differ. */
#define _norm_kernel tl_norm_d5120_bf16_resid
#include "../../../vendor/TileLang/kernels/w6norm/norm_tl/d5120_bf16_resid/kernel.cu"
#undef _norm_kernel

#define _norm_kernel tl_norm_d5120_fp8_ue8m0_sf
#include "../../../vendor/TileLang/kernels/w6norm/norm_tl/d5120_fp8_ue8m0_sf/kernel.cu"
#undef _norm_kernel

/* The layer's other 5120 spellings: plain bf16 (xdim 2 and 3, no residual), the
 * eps = 1e-20 residual variant, and the fp8 pair without the residual/origin
 * flags (30). The flag set decides the signature, so these have their own
 * argument lists - see the switch in d41f_norm. */
#define _norm_kernel tl_norm_d5120_plain_x2
#include "../../../vendor/TileLang/kernels/w6norm/norm_tl/d5120_bf16_plain_x2/kernel.cu"
#undef _norm_kernel

#define _norm_kernel tl_norm_d5120_plain_x3
#include "../../../vendor/TileLang/kernels/w6norm/norm_tl/d5120_bf16_plain_x3/kernel.cu"
#undef _norm_kernel

#define _norm_kernel tl_norm_d5120_resid_eps1e20
#include "../../../vendor/TileLang/kernels/w6norm/norm_tl/d5120_bf16_resid_x3_eps1e20/kernel.cu"
#undef _norm_kernel

#define _norm_kernel tl_norm_d5120_fp8_npc128_nr
#include "../../../vendor/TileLang/kernels/w6norm/norm_tl/d5120_fp8_ue8m0_npc128_nr/kernel.cu"
#undef _norm_kernel

#define _norm_kernel tl_norm_d5120_fp8_npc32
#include "../../../vendor/TileLang/kernels/w6norm/norm_tl/d5120_fp8_ue8m0_npc32/kernel.cu"
#undef _norm_kernel

/* The layer's s8_q_a_norm: q_lora = 1280, plain bf16, xdim 2. Its exported launch
 * shape differs from the 5120 family - 32 threads and no dynamic shared memory
 * (`__launch_bounds__(32, 1)` and a 11-slot stack, i.e. no trailing smem slot) -
 * which is exactly why every launch below reads (threads, smem) from its
 * kLaunches row instead of a per-entry constant. */
#define _norm_kernel tl_norm_d1280_plain_x2
#include "../../../vendor/TileLang/kernels/w6norm/norm_tl/d1280_bf16_plain_x2/kernel.cu"
#undef _norm_kernel

/* The vision tower's d = 1024 pair. Same 128 threads and 512 B AllReduce
 * workspace as the 5120 family, but a 4-row tile: the grid is
 * ceildiv(seqlen, 4) (times batch for xdim 3), so the launcher's grid needs the
 * row's blk_m, not just its thread count. The literal 4096 that appears in their
 * .cu is that tile's flat base (`blk_m * d` = 4 * 1024), not a width. */
#define _norm_kernel tl_norm_d1024_bf16_resid
#include "../../../vendor/TileLang/kernels/w6norm/norm_tl/d1024_bf16_resid/kernel.cu"
#undef _norm_kernel

#define _norm_kernel tl_norm_d1024_bf16_plain
#include "../../../vendor/TileLang/kernels/w6norm/norm_tl/d1024_bf16_plain/kernel.cu"
#undef _norm_kernel

/* A1: the reference's one call - fp8 values, row-major packed ue8m0 scales and
 * the bf16 pre-cast value in one launch (`return_bf16=True, **cast_kwargs`).
 * Same JIT factory and the same 128 B/thread norm body as the rows above; no
 * residual operand (HAS_RESIDUAL clear) and `y_origin` present (RETURN_ORIGIN).
 * The 1280 row keeps the 1280 family's 32-thread / 0-smem launch shape. */
#define _norm_kernel tl_norm_d5120_fp8_npc32_origin
#include "../../../vendor/TileLang/kernels/w6norm/norm_tl/d5120_fp8_ue8m0_npc32_rm_origin/kernel.cu"
#undef _norm_kernel

#define _norm_kernel tl_norm_d1280_fp8_npc32_origin
#include "../../../vendor/TileLang/kernels/w6norm/norm_tl/d1280_fp8_ue8m0_npc32_rm_origin/kernel.cu"
#undef _norm_kernel

/* detect_outlier_and_abort_tl: 1 variant (bf16, max_abs 1e4). */
#define _detect_outlier_and_abort_kernel tl_outlier_bf16_1e4
#include "../../../vendor/TileLang/kernels/w4bcd/detect_outlier_and_abort_tl/bf16_1e4/kernel.cu"
#undef _detect_outlier_and_abort_kernel

/* compress_and_update_state_prefill_tl: 3 variants, 2 kernels each. */
#define _compress_and_update_state_prefill_kernel tl_prefill_r1_idx0
#define _compress_and_update_state_prefill_kernel_1 tl_prefill_r1_idx0_1
#include "../../../vendor/TileLang/kernels/w4bcd/compress_and_update_state_prefill_tl/r1_idx0/kernel.cu"
#undef _compress_and_update_state_prefill_kernel
#undef _compress_and_update_state_prefill_kernel_1

#define _compress_and_update_state_prefill_kernel tl_prefill_r2_idx0
#define _compress_and_update_state_prefill_kernel_1 tl_prefill_r2_idx0_1
#include "../../../vendor/TileLang/kernels/w4bcd/compress_and_update_state_prefill_tl/r2_idx0/kernel.cu"
#undef _compress_and_update_state_prefill_kernel
#undef _compress_and_update_state_prefill_kernel_1

#define _compress_and_update_state_prefill_kernel tl_prefill_r2_idx1
#define _compress_and_update_state_prefill_kernel_1 tl_prefill_r2_idx1_1
#include "../../../vendor/TileLang/kernels/w4bcd/compress_and_update_state_prefill_tl/r2_idx1/kernel.cu"
#undef _compress_and_update_state_prefill_kernel
#undef _compress_and_update_state_prefill_kernel_1

/* compress_and_update_state_decode_tl: 2 variants, 2 kernels each. */
#define _compress_and_update_state_decode_kernel tl_decode_r1
#define _compress_and_update_state_decode_kernel_1 tl_decode_r1_1
#include "../../../vendor/TileLang/kernels/w4bcd/compress_and_update_state_decode_tl/r1/kernel.cu"
#undef _compress_and_update_state_decode_kernel
#undef _compress_and_update_state_decode_kernel_1

#define _compress_and_update_state_decode_kernel tl_decode_r2
#define _compress_and_update_state_decode_kernel_1 tl_decode_r2_1
#include "../../../vendor/TileLang/kernels/w4bcd/compress_and_update_state_decode_tl/r2/kernel.cu"
#undef _compress_and_update_state_decode_kernel
#undef _compress_and_update_state_decode_kernel_1

/* confidence_head_fused_tl: 2 variants (markov off / rank 64 on). */
#define _confidence_head_fused_kernel tl_conf_e1024_r0_m0
#include "../../../vendor/TileLang/kernels/w4bcd/confidence_head_fused_tl/e1024_r0_m0/kernel.cu"
#undef _confidence_head_fused_kernel

#define _confidence_head_fused_kernel tl_conf_e2048_r64_m1
#include "../../../vendor/TileLang/kernels/w4bcd/confidence_head_fused_tl/e2048_r64_m1/kernel.cu"
#undef _confidence_head_fused_kernel

/* dflash_input_store_tl: 1 variant (n_embed 2048, hc_mult 1). */
#define _dflash_input_store_kernel tl_input_store_e2048
#include "../../../vendor/TileLang/kernels/w4bcd/dflash_input_store_tl/e2048_hc1/kernel.cu"
#undef _dflash_input_store_kernel

/* copy_dflash_decode_input_tl: driver inputs off / on. */
#define _copy_dflash_decode_input_kernel tl_copy_dflash_drv0
#include "../../../vendor/TileLang/kernels/w4bcd/copy_dflash_decode_input_tl/drv0/kernel.cu"
#undef _copy_dflash_decode_input_kernel

#define _copy_dflash_decode_input_kernel tl_copy_dflash_drv1
#include "../../../vendor/TileLang/kernels/w4bcd/copy_dflash_decode_input_tl/drv1/kernel.cu"
#undef _copy_dflash_decode_input_kernel

/* Launch geometry, one row per (variant, kernel), in the order the entries launch
 * them. `threads` and `smem` come from the exported host stack, NOT from the
 * manifest's parsed `dyn_smem` / `host_c_authoritative.smem` fields: for this
 * batch those two fields report 0 for four kernels that actually launch with
 * 512 bytes of dynamic shared memory (norm x2, confidence_head x2). The stack is
 * authoritative: `TVMFFIFunctionCall(<sym>_packed, stack, count, ...)` with
 * `count == params + n_grid_dims + 4` carries one extra slot between block.z and
 * the (unpassed) stream, and that slot is the dynamic shared memory size.
 * `norm_tl/_norm_kernel` is the case that matters: the kernel reduces through
 * `tl::AllReduce<SumOp, 128, ...>::run(x, workspace)` where workspace is
 * `buf_dyn_shmem`, so launching with 0 writes past the CTA's dynamic window.
 *
 * d41f_cuda_w4b_quant_dflash_kernel_*() expose the table so a non-GPU test can
 * pin it against the exported host.c files. */
struct BoundLaunch {
    const char *name; /* variant directory name, then the kernel role */
    int32_t threads;
    int32_t smem;
    int32_t blk_m;    /* rows one CTA covers; the grid divides seqlen by it */
};

constexpr BoundLaunch kLaunches[] = {
    {"norm_tl/bf16_resid", 128, 512, 1},
    {"norm_tl/fp8_ue8m0_sf", 128, 512, 1},
    {"detect_outlier_and_abort_tl/bf16_1e4", 256, 0, 1},
    {"compress_and_update_state_prefill_tl/r1_idx0#0", 32, 0, 1},
    {"compress_and_update_state_prefill_tl/r1_idx0#1", 64, 0, 1},
    {"compress_and_update_state_prefill_tl/r2_idx0#0", 32, 0, 1},
    {"compress_and_update_state_prefill_tl/r2_idx0#1", 64, 0, 1},
    {"compress_and_update_state_prefill_tl/r2_idx1#0", 32, 0, 1},
    {"compress_and_update_state_prefill_tl/r2_idx1#1", 64, 0, 1},
    {"compress_and_update_state_decode_tl/r1#0", 32, 0, 1},
    {"compress_and_update_state_decode_tl/r1#1", 32, 0, 1},
    {"compress_and_update_state_decode_tl/r2#0", 32, 0, 1},
    {"compress_and_update_state_decode_tl/r2#1", 32, 0, 1},
    {"confidence_head_fused_tl/e1024_r0_m0", 128, 512, 1},
    {"confidence_head_fused_tl/e2048_r64_m1", 128, 512, 1},
    {"dflash_input_store_tl/e2048_hc1", 128, 0, 1},
    {"copy_dflash_decode_input_tl/drv0", 128, 0, 1},
    {"copy_dflash_decode_input_tl/drv1", 128, 0, 1},
    /* The 5120-wide norm pair (text layer hidden width). Appended so the
     * indices above stay stable. `smem = 512` is the AllReduce workspace, read
     * from the raw host stack exactly like the 4096 pair: the 5120 manifests also
     * report `dyn_smem`/`host_c_authoritative.smem` = 512 (the w6norm export fixed
     * the parser defect the w4bcd batch has), and the two independent sources
     * agree with the 512 already bound for the 4096 pair. */
    {"norm_tl/d5120_bf16_resid", 128, 512, 1},
    {"norm_tl/d5120_fp8_ue8m0_sf", 128, 512, 1},
    /* The remaining 5120 spellings the layer asks for. Same 128 threads
     * and the same 512 B AllReduce workspace; the smem is again the extra trailing
     * slot of each host.c stack, and every w6norm manifest agrees with it. */
    {"norm_tl/d5120_bf16_plain_x2", 128, 512, 1},
    {"norm_tl/d5120_bf16_plain_x3", 128, 512, 1},
    {"norm_tl/d5120_bf16_resid_x3_eps1e20", 128, 512, 1},
    {"norm_tl/d5120_fp8_ue8m0_npc128_nr", 128, 512, 1},
    {"norm_tl/d5120_fp8_ue8m0_npc32", 128, 512, 1},
    /* 1280 wide (s8_q_a_norm): 32 threads and no dynamic smem, both reverse-solved
     * from its own host.c (`__launch_bounds__(32, 1)`, block [32,1,1], and an
     * 11-slot launch stack = 7 params + 1 grid dim + 3 block dims, i.e. no trailing
     * smem slot). The 512 B of the 5120 family must NOT be copied here. */
    {"norm_tl/d1280_bf16_plain_x2", 32, 0, 1},
    /* The vision tower's d = 1024 pair: 128 threads and 512 B of shared memory
     * (NOT the 1280 row's 32/0 - copying that would be wrong on both axes), and a
     * 4-row tile, so the grid is ceildiv(seqlen, 4). */
    {"norm_tl/d1024_bf16_resid", 128, 512, 4},
    {"norm_tl/d1024_bf16_plain", 128, 512, 4},
    /* A1: one call for bf16 + fp8 + row-major packed scales. The 5120 row keeps
     * the family's 128 threads and 512 B AllReduce workspace; the 1280 row keeps
     * the 1280 family's 32 threads and no smem. Both grids are ceildiv(seqlen,1). */
    {"norm_tl/d5120_fp8_ue8m0_npc32_rm_origin", 128, 512, 1},
    {"norm_tl/d1280_fp8_ue8m0_npc32_rm_origin", 32, 0, 1},
};
constexpr int32_t kLaunchCount = static_cast<int32_t>(sizeof(kLaunches) / sizeof(kLaunches[0]));

/* The bf16 element type comes from the included TileLang headers, so these two
 * accessors live after the includes. */
namespace {

const bfloat16_t *bf16c(const d41f_tensor *t) {
    return static_cast<const bfloat16_t *>(t->data);
}
bfloat16_t *bf16m(d41f_tensor *t) { return static_cast<bfloat16_t *>(t->data); }

}  // namespace

extern "C" {

/* Number of bound variants in this translation unit. Used by the Rust side to
 * pin the dispatch table and to keep this object linked. */
int32_t d41f_cuda_w4b_quant_dflash_variant_count(void) { return 17; }

/* Weak: w4a_meta_decode_cuda.cu carries the strong definition, and a link that
 * only pulls this object still resolves it. */
__attribute__((weak)) uint32_t d41f_cuda_ops_active(void) { return 1u; }

/* Name of the variant the last call on this thread selected. The meta/decode
 * launcher owns d41f_cuda_last_variant(); the thread-local behind it is static
 * there, so this translation unit exposes its own accessor. */
const char *d41f_cuda_w4b_quant_dflash_last_variant(void) { return g_last_variant; }

/* Launch geometry introspection, in launch order (18 rows). A non-GPU test pins
 * these against the exported host.c launch stacks, so a wrong dynamic-smem or
 * block size is caught without a device. */
int32_t d41f_cuda_w4b_quant_dflash_kernel_count(void) { return kLaunchCount; }

const char *d41f_cuda_w4b_quant_dflash_kernel_name(int32_t index) {
    if (index < 0 || index >= kLaunchCount) return "";
    return kLaunches[index].name;
}

int32_t d41f_cuda_w4b_quant_dflash_kernel_threads(int32_t index) {
    if (index < 0 || index >= kLaunchCount) return -1;
    return kLaunches[index].threads;
}

int32_t d41f_cuda_w4b_quant_dflash_kernel_smem(int32_t index) {
    if (index < 0 || index >= kLaunchCount) return -1;
    return kLaunches[index].smem;
}

/* Rows one CTA of that kernel covers: the grid is ceildiv(seqlen, blk_m) (times
 * batch when xdim is 3). 4 for the d = 1024 pair, 1 everywhere else. */
int32_t d41f_cuda_w4b_quant_dflash_kernel_blk_m(int32_t index) {
    if (index < 0 || index >= kLaunchCount) return -1;
    return kLaunches[index].blk_m;
}

/* ------------------------------------------------------------------------- */
/* 5.1 d41f_norm                                                              */
/* ------------------------------------------------------------------------- */

/* Variant indices come from d41f_norm_variant() in w4b_quant_ops.cpp, so the
 * launcher and the sandbox tests share one table. Each bound variant bakes `d`
 * (the row width) and a dense row stride of `d` elements: the kernels index the
 * row as `...+ i*1024 + tid*8` with no row-stride argument, and the 5120 pair is
 * the same code with five 1024-wide tiles instead of four. `d` is therefore part
 * of the dispatch tuple, not a runtime value. */
constexpr int32_t kNorm4096Bf16Resid = 0;
constexpr int32_t kNorm4096Fp8Sf = 1;
constexpr int32_t kNorm5120Bf16Resid = 2;
constexpr int32_t kNorm5120Fp8Sf = 3;
constexpr int32_t kNorm5120PlainX2 = 4;
constexpr int32_t kNorm5120PlainX3 = 5;
constexpr int32_t kNorm5120ResidEps1e20 = 6;
constexpr int32_t kNorm5120Fp8Npc128Nr = 7;
constexpr int32_t kNorm5120Fp8Npc32 = 8;
constexpr int32_t kNorm1280PlainX2 = 9;
constexpr int32_t kNorm1024Bf16Resid = 10;
constexpr int32_t kNorm1024Bf16Plain = 11;
/* A1: one call for bf16 + fp8 + row-major packed ue8m0 scales. */
constexpr int32_t kNorm5120FusedOrigin = 12;
constexpr int32_t kNorm1280FusedOrigin = 13;
static_assert(D41F_NORM_VARIANT_COUNT == 14, "the norm variant table changed; update this TU");

/* variant index -> kLaunches row. One table so the grid (which needs blk_m) and
 * the launch (which needs threads/smem) cannot disagree about the row. */
constexpr int32_t kNormLaunchRow[D41F_NORM_VARIANT_COUNT] = {
    0, 1, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29,
};

/* The 5120-wide variants sit at the end of kLaunches so the indices the earlier
 * entries use stay stable. */

int32_t d41f_norm(const d41f_tensor *x, d41f_tensor *y, const d41f_tensor *w,
                  const d41f_tensor *residual, d41f_tensor *residual_out, d41f_tensor *sf,
                  d41f_tensor *shared_sf, d41f_tensor *y_origin, const d41f_norm_args *args,
                  void *stream) {
    const char *entry = "d41f_norm";
    if (args == nullptr) {
        return failf(D41F_ERR_INVALID, "norm: args is null");
    }
    const uint32_t all_flags = D41F_NORM_HAS_RESIDUAL | D41F_NORM_DO_FP8_CAST |
                               D41F_NORM_TMA_ALIGNED_SF | D41F_NORM_ROUND_SF |
                               D41F_NORM_PACKED_UE8M0 | D41F_NORM_RETURN_ORIGIN;
    if ((args->flags & ~all_flags) != 0) {
        return failf(D41F_ERR_INVALID, "norm: flags 0x%x carry unknown bits",
                     static_cast<unsigned>(args->flags));
    }
    if (args->reduce_dtype != kF32) {
        return failf(D41F_ERR_UNSUPPORTED, "norm: reduce_dtype %d is not f32",
                     static_cast<int>(args->reduce_dtype));
    }
    /* Variant table: (d, flags, xdim, num_per_channels) against the shared table. */
    const int64_t d = x != nullptr ? x->shape[2] : 0;
    const int32_t variant =
        d41f_norm_variant(static_cast<int32_t>(d), args->flags, args->xdim,
                          args->num_per_channels, args->shared_sf_block_m, args->eps,
                          args->out_scale);
    if (variant == D41F_NORM_VARIANT_NONE) {
        return unsupported(entry, "d=%lld, flags=0x%x, xdim=%d, num_per_channels=%d, eps=%g, "
                                  "out_scale=%g, shared_sf_block_m=%d",
                           static_cast<long long>(d), static_cast<unsigned>(args->flags),
                           static_cast<int>(args->xdim),
                           static_cast<int>(args->num_per_channels),
                           static_cast<double>(args->eps), static_cast<double>(args->out_scale),
                           static_cast<int>(args->shared_sf_block_m));
    }
    const int64_t dim = d41f_norm_variant_dim(variant);
    const bool fp8 = d41f_norm_variant_is_fp8(variant) == 1;
    if (x == nullptr || dim <= 0) {
        return unsupported(entry, "d=%lld (no bound kernel for that row width)",
                           static_cast<long long>(d));
    }

    /* The flag set is the row key, so it also decides the signature: HAS_RESIDUAL
     * decides whether the kernel takes the residual operands and RETURN_ORIGIN
     * whether it writes y_origin. A descriptor that does not match the row is a
     * caller bug, not something to route to a neighbour kernel. The rule itself
     * lives in w4b_quant_ops.cpp and the reference applies the same one. */
    const bool has_residual = (args->flags & D41F_NORM_HAS_RESIDUAL) != 0;
    const bool return_origin = (args->flags & D41F_NORM_RETURN_ORIGIN) != 0;
    /* The scale-factor layout and packing bits: the TMA bit selects the 4-D
     * col-major descriptor and its validation, its absence the 3-D row-major one.
     * The kernel writes whichever layout its row was traced with, so the flag set
     * (a row key) and the descriptor have to agree before the launch. */
    const bool tma_sf = (args->flags & D41F_NORM_TMA_ALIGNED_SF) != 0;
    const bool packed_sf = (args->flags & D41F_NORM_PACKED_UE8M0) != 0;
    {
        const int32_t presence =
            d41f_norm_check_presence(args->flags, residual, residual_out, sf, y_origin);
        if (presence != D41F_OK) {
            return presence;
        }
    }
    int32_t rc = require(x, "norm: x", kBF16, 3);
    if (rc == D41F_OK) rc = require(y, "norm: y", fp8 ? kFP8 : kBF16, 3);
    if (rc == D41F_OK) rc = require(w, "norm: w", kBF16, 1);
    if (rc != D41F_OK) return rc;
    if (has_residual) {
        rc = require(residual, "norm: residual", kBF16, 3);
        if (rc == D41F_OK) rc = require(residual_out, "norm: residual_out", kBF16, 3);
        if (rc != D41F_OK) return rc;
    } else if (residual != nullptr || residual_out != nullptr) {
        return failf(D41F_ERR_INVALID,
                     "norm: this variant was traced without HAS_RESIDUAL, so residual and "
                     "residual_out must be null");
    }
    if (fp8) {
        /* The TMA bit decides the rank: col-major packed is the 4-D
         * [b, s, ceil(ds/4), 4] form, row-major packed the 3-D [b, s, ds] one.
         * The layout is checked below, where both shapes are known. */
        rc = require(sf, "norm: sf", kU8, tma_sf ? 4 : 3);
        if (rc != D41F_OK) return rc;
    } else if (sf != nullptr) {
        return failf(D41F_ERR_INVALID, "norm: this variant has no fp8 cast, so sf must be null");
    }
    if (return_origin) {
        rc = require(y_origin, "norm: y_origin", kBF16, 3);
        if (rc != D41F_OK) return rc;
    } else if (y_origin != nullptr) {
        return failf(D41F_ERR_INVALID,
                     "norm: this variant was traced without RETURN_ORIGIN, so y_origin must be "
                     "null");
    }
    if (shared_sf != nullptr) {
        return failf(D41F_ERR_UNSUPPORTED, "norm: every bound variant bakes shared_sf_block_m=0");
    }
    rc = require_tensor3(x, "norm: x");
    if (rc == D41F_OK) rc = require_tensor3(y, "norm: y");
    /* residual / residual_out / y_origin are optional: they are absent exactly
     * when their flag is off, so each check is conditional. */
    if (rc == D41F_OK && residual != nullptr) rc = require_tensor3(residual, "norm: residual");
    if (rc == D41F_OK && residual_out != nullptr) {
        rc = require_tensor3(residual_out, "norm: residual_out");
    }
    if (rc == D41F_OK && y_origin != nullptr) rc = require_tensor3(y_origin, "norm: y_origin");
    if (rc == D41F_OK) rc = require_flat(w, "norm: w");
    if (rc != D41F_OK) return rc;

    const int64_t batch = x->shape[0];
    const int64_t seqlen = x->shape[1];
    if (batch < 1 || seqlen < 1) {
        return failf(D41F_ERR_SHAPE, "norm: empty geometry (%lld x %lld)",
                     static_cast<long long>(batch), static_cast<long long>(seqlen));
    }
    rc = extent_eq(x, "norm: x", 2, dim);
    if (rc == D41F_OK) rc = extent_eq(w, "norm: w", 0, dim);
    if (rc != D41F_OK) return rc;
    /* The row stride is a compile-time constant of each kernel. */
    const d41f_tensor *rows[5] = {x, y, residual, residual_out, y_origin};
    const char *names[5] = {"norm: x", "norm: y", "norm: residual", "norm: residual_out",
                            "norm: y_origin"};
    for (int32_t i = 0; i < 5; ++i) {
        if (rows[i] == nullptr) continue;
        if (rows[i]->shape[0] != batch || rows[i]->shape[1] != seqlen ||
            rows[i]->shape[2] != dim) {
            return failf(D41F_ERR_SHAPE, "%s: must share x's [%lld,%lld,%d] geometry", names[i],
                         static_cast<long long>(batch), static_cast<long long>(seqlen),
                         static_cast<int>(dim));
        }
        if (rows[i]->stride[1] != dim) {
            return failf(D41F_ERR_SHAPE,
                         "%s: row stride %lld is not the baked %d (the kernel has no row-stride "
                         "argument)", names[i], static_cast<long long>(rows[i]->stride[1]),
                         static_cast<int>(dim));
        }
    }
    if (fp8) {
        const int64_t ds = dim / args->num_per_channels;
        if (tma_sf) {
            /* Col-major packed ue8m0 bytes: sf[b, s, g/4, g%4] with
             * stride (ads*row, 4, row, 1), row = align(seqlen,4)*4 -- the exact
             * layout the exported store `sf[b*ads*row + g4*row + s*4 + g%4]` uses. */
            /* ds = d / num_per_channels is the `sf_stride_s` factory argument (32 and
             * 40 at npc 128, 160 at npc 32), and ads = ceil(ds/4) is the number of
             * group-of-four planes. The exported store is
             * `sf[b*c*ads*16 + g4*c*16 + s*4 + g%4]` in every case - only the g4
             * stride (c*16) and the plane count change with npc, so one formula
             * covers npc 32 and 128. */
            const int64_t ads = (ds + 3) / 4;
            const int64_t row = align_up(seqlen, 4) * 4;
            rc = extent_eq(sf, "norm: sf", 0, batch);
            if (rc == D41F_OK) rc = extent_eq(sf, "norm: sf", 1, seqlen);
            if (rc == D41F_OK) rc = extent_eq(sf, "norm: sf", 2, ads);
            if (rc == D41F_OK) rc = extent_eq(sf, "norm: sf", 3, 4);
            if (rc == D41F_OK && (sf->stride[0] != ads * row || sf->stride[1] != 4 ||
                                  sf->stride[2] != row || sf->stride[3] != 1)) {
                rc = failf(D41F_ERR_SHAPE,
                           "norm: sf must be strided (%lld,4,%lld,1) for the baked col-major packed "
                           "layout, got (%lld,%lld,%lld,%lld)",
                           static_cast<long long>(ads * row), static_cast<long long>(row),
                           static_cast<long long>(sf->stride[0]),
                           static_cast<long long>(sf->stride[1]),
                           static_cast<long long>(sf->stride[2]),
                           static_cast<long long>(sf->stride[3]));
            }
        } else if (packed_sf) {
            /* Row-major packed ue8m0 bytes: sf[b, s, g] u8 with stride
             * (sf_stride_b, ds, 1). `ds` is the `sf_stride_s` factory argument
             * (the kernel indexes `s*ds + g`); the batch stride stays a runtime
             * symbol, which is why only the last two are checked here. This is
             * the layout the fused origin variants (flags 58) write and the one
             * the port's fp8 GEMM consumes. */
            rc = require(sf, "norm: sf", kU8, 3);
            if (rc == D41F_OK) rc = extent_eq(sf, "norm: sf", 0, batch);
            if (rc == D41F_OK) rc = extent_eq(sf, "norm: sf", 1, seqlen);
            if (rc == D41F_OK) rc = extent_eq(sf, "norm: sf", 2, ds);
            if (rc == D41F_OK && (sf->stride[2] != 1 || sf->stride[1] != ds)) {
                rc = failf(D41F_ERR_SHAPE,
                           "norm: row-major packed sf must be strided (...,%lld,1), got "
                           "(...,%lld,%lld)",
                           static_cast<long long>(ds), static_cast<long long>(sf->stride[1]),
                           static_cast<long long>(sf->stride[2]));
            }
        } else {
            return failf(D41F_ERR_UNSUPPORTED,
                         "norm: fp8 without TMA_ALIGNED_SF or PACKED_UE8M0 has no bound row");
        }
        if (rc != D41F_OK) return rc;
    }

    /* The grid is `ceildiv(seqlen, blk_m)` (times batch when xdim is 3): the
     * d = 1024 kernels tile four rows per CTA, every other bound variant one. */
    const BoundLaunch &launch = kLaunches[kNormLaunchRow[variant]];
    const int64_t per_batch = ceildiv(seqlen, launch.blk_m > 0 ? launch.blk_m : 1);
    const int64_t grid_x = (args->xdim == 2 ? 1 : batch) * per_batch;
    const int batch_i = static_cast<int>(batch);
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const dim3 grid(static_cast<unsigned>(grid_x), 1, 1);

    note_variant(d41f_norm_variant_name(variant));
    /* One case per bound variant, grouped by the signature the flag set bakes:
     *   residual (11 args)   flags 1
     *   cast     (14 args)   flags 63 (residual + origin)
     *   plain    (7 args)    flags 0
     *   cast-nr  (8 args)    flags 30 (no residual, no origin)
     *   cast-fused (11 args) flags 58 (origin, row-major packed sf) */
    switch (variant) {
        case kNorm4096Bf16Resid:
            tl_norm_bf16_resid<<<grid, launch.threads, launch.smem, s>>>(
                bf16c(residual), bf16m(residual_out), bf16c(w), bf16c(x), bf16m(y), batch_i,
                static_cast<int>(residual_out->stride[0]), static_cast<int>(residual->stride[0]),
                static_cast<int>(seqlen), static_cast<int>(x->stride[0]),
                static_cast<int>(y->stride[0]));
            break;
        case kNorm4096Fp8Sf:
            tl_norm_fp8_ue8m0<<<grid, launch.threads, launch.smem, s>>>(
                bf16c(residual), bf16m(residual_out), static_cast<uchar *>(sf->data), bf16c(w),
                bf16c(x), static_cast<fp8_e4_t *>(y->data), bf16m(y_origin), batch_i,
                static_cast<int>(residual_out->stride[0]), static_cast<int>(residual->stride[0]),
                static_cast<int>(seqlen), static_cast<int>(x->stride[0]),
                static_cast<int>(y_origin->stride[0]), static_cast<int>(y->stride[0]));
            break;
        case kNorm5120Bf16Resid:
            tl_norm_d5120_bf16_resid<<<grid, launch.threads, launch.smem, s>>>(
                bf16c(residual), bf16m(residual_out), bf16c(w), bf16c(x), bf16m(y), batch_i,
                static_cast<int>(residual_out->stride[0]), static_cast<int>(residual->stride[0]),
                static_cast<int>(seqlen), static_cast<int>(x->stride[0]),
                static_cast<int>(y->stride[0]));
            break;
        case kNorm5120Fp8Sf:
            tl_norm_d5120_fp8_ue8m0_sf<<<grid, launch.threads, launch.smem, s>>>(
                bf16c(residual), bf16m(residual_out), static_cast<uchar *>(sf->data), bf16c(w),
                bf16c(x), static_cast<fp8_e4_t *>(y->data), bf16m(y_origin), batch_i,
                static_cast<int>(residual_out->stride[0]), static_cast<int>(residual->stride[0]),
                static_cast<int>(seqlen), static_cast<int>(x->stride[0]),
                static_cast<int>(y_origin->stride[0]), static_cast<int>(y->stride[0]));
            break;
        case kNorm5120PlainX2:
            tl_norm_d5120_plain_x2<<<grid, launch.threads, launch.smem, s>>>(
                bf16c(w), bf16c(x), bf16m(y), batch_i, static_cast<int>(seqlen),
                static_cast<int>(x->stride[0]), static_cast<int>(y->stride[0]));
            break;
        case kNorm5120PlainX3:
            tl_norm_d5120_plain_x3<<<grid, launch.threads, launch.smem, s>>>(
                bf16c(w), bf16c(x), bf16m(y), batch_i, static_cast<int>(seqlen),
                static_cast<int>(x->stride[0]), static_cast<int>(y->stride[0]));
            break;
        case kNorm5120ResidEps1e20:
            tl_norm_d5120_resid_eps1e20<<<grid, launch.threads, launch.smem, s>>>(
                bf16c(residual), bf16m(residual_out), bf16c(w), bf16c(x), bf16m(y), batch_i,
                static_cast<int>(residual_out->stride[0]), static_cast<int>(residual->stride[0]),
                static_cast<int>(seqlen), static_cast<int>(x->stride[0]),
                static_cast<int>(y->stride[0]));
            break;
        case kNorm5120Fp8Npc128Nr:
            tl_norm_d5120_fp8_npc128_nr<<<grid, launch.threads, launch.smem, s>>>(
                static_cast<uchar *>(sf->data), bf16c(w), bf16c(x),
                static_cast<fp8_e4_t *>(y->data), batch_i, static_cast<int>(seqlen),
                static_cast<int>(x->stride[0]), static_cast<int>(y->stride[0]));
            break;
        case kNorm5120Fp8Npc32:
            tl_norm_d5120_fp8_npc32<<<grid, launch.threads, launch.smem, s>>>(
                static_cast<uchar *>(sf->data), bf16c(w), bf16c(x),
                static_cast<fp8_e4_t *>(y->data), batch_i, static_cast<int>(seqlen),
                static_cast<int>(x->stride[0]), static_cast<int>(y->stride[0]));
            break;
        case kNorm1280PlainX2:
            /* The one norm variant whose launch is not 128 x 512: 32 threads, no
             * dynamic smem. Taken from kLaunches[25], never from a constant. */
            tl_norm_d1280_plain_x2<<<grid, launch.threads, launch.smem, s>>>(
                bf16c(w), bf16c(x), bf16m(y), batch_i, static_cast<int>(seqlen),
                static_cast<int>(x->stride[0]), static_cast<int>(y->stride[0]));
            break;
        case kNorm1024Bf16Resid:
            tl_norm_d1024_bf16_resid<<<grid, launch.threads, launch.smem, s>>>(
                bf16c(residual), bf16m(residual_out), bf16c(w), bf16c(x), bf16m(y), batch_i,
                static_cast<int>(residual_out->stride[0]), static_cast<int>(residual->stride[0]),
                static_cast<int>(seqlen), static_cast<int>(x->stride[0]),
                static_cast<int>(y->stride[0]));
            break;
        case kNorm1024Bf16Plain:
            tl_norm_d1024_bf16_plain<<<grid, launch.threads, launch.smem, s>>>(
                bf16c(w), bf16c(x), bf16m(y), batch_i, static_cast<int>(seqlen),
                static_cast<int>(x->stride[0]), static_cast<int>(y->stride[0]));
            break;
        case kNorm5120FusedOrigin:
            /* A1: the reference's one call - fp8 values, row-major packed e8m0
             * scales, and the bf16 pre-cast value, in one launch. No residual
             * (HAS_RESIDUAL clear), so the kernel takes no residual operands.
             *
             * The scalar tail is alphabetical over the buffers' dynamic strides
             * that survive codegen: `batch, seqlen, sf_stride_b, x_stride_b,
             * y_origin_stride_b, y_stride_b`. `sf_stride_b` is here because the
             * row-major sf descriptor's batch stride is a runtime symbol (the
             * col-major rows above do not carry it, since their sf strides are
             * all constants). The exported manifest's `params_cu_order` is the
             * authority: if it does not list `sf_stride_b`, delete this one
             * argument - nothing else moves. The row stride is NOT a parameter;
             * `sf_stride_s` = 160 = d/32 is baked in. */
            tl_norm_d5120_fp8_npc32_origin<<<grid, launch.threads, launch.smem, s>>>(
                static_cast<uchar *>(sf->data), bf16c(w), bf16c(x),
                static_cast<fp8_e4_t *>(y->data), bf16m(y_origin), batch_i,
                static_cast<int>(seqlen), static_cast<int>(sf->stride[0]),
                static_cast<int>(x->stride[0]), static_cast<int>(y_origin->stride[0]),
                static_cast<int>(y->stride[0]));
            break;
        case kNorm1280FusedOrigin:
            /* Same signature as the 5120 fused row; 40 = 1280/32 scale bytes per
             * row, and the launch shape is the 1280 family's 32 threads / 0 smem. */
            tl_norm_d1280_fp8_npc32_origin<<<grid, launch.threads, launch.smem, s>>>(
                static_cast<uchar *>(sf->data), bf16c(w), bf16c(x),
                static_cast<fp8_e4_t *>(y->data), bf16m(y_origin), batch_i,
                static_cast<int>(seqlen), static_cast<int>(sf->stride[0]),
                static_cast<int>(x->stride[0]), static_cast<int>(y_origin->stride[0]),
                static_cast<int>(y->stride[0]));
            break;
        default:
            /* The selector returned an index this switch does not know: the table
             * and the launcher disagree, which is a defect, not a caller error. */
            return failf(D41F_ERR_UNSUPPORTED,
                         "%s [%s]: variant index %d has no launch case", entry,
                         d41f_norm_variant_name(variant), static_cast<int>(variant));
    }
    return launch_error(entry, s);
}

/* ------------------------------------------------------------------------- */
/* 5.2 d41f_detect_outlier_and_abort                                          */
/* ------------------------------------------------------------------------- */

int32_t d41f_detect_outlier_and_abort(const d41f_tensor *data, int64_t id, float max_abs,
                                      d41f_outlier_report *report, void *stream) {
    const char *entry = "d41f_detect_outlier_and_abort";
    if (report == nullptr) {
        return failf(D41F_ERR_INVALID, "detect_outlier_and_abort: report is null");
    }
    if (data == nullptr) {
        return failf(D41F_ERR_INVALID, "detect_outlier_and_abort: data is null");
    }
    if (!(max_abs == 1.0e4f)) {
        return unsupported(entry, "max_abs=%g", static_cast<double>(max_abs));
    }
    if (data->dtype != kBF16) {
        return unsupported(entry, "dtype=%d", static_cast<int>(data->dtype));
    }
    int32_t rc = require(data, "detect_outlier_and_abort: data", kBF16, 1);
    if (rc == D41F_OK) rc = require_flat(data, "detect_outlier_and_abort: data");
    if (rc != D41F_OK) return rc;
    const int64_t numel = data->shape[0];
    if (numel < 1) {
        return failf(D41F_ERR_SHAPE, "detect_outlier_and_abort: numel is empty");
    }
    if (numel > 0x7fffffffLL) {
        return failf(D41F_ERR_SHAPE, "detect_outlier_and_abort: numel %lld exceeds int32",
                     static_cast<long long>(numel));
    }

    note_variant("detect_outlier_and_abort_tl/bf16_1e4");
    const dim3 grid(static_cast<unsigned>(ceildiv(numel, 1024)), 1, 1);
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    tl_outlier_bf16_1e4<<<grid, kLaunches[2].threads, kLaunches[2].smem, s>>>(bf16c(data), id, static_cast<int>(numel));
    rc = launch_error(entry, s);
    if (rc != D41F_OK) return rc;
    /* The kernel has no output buffer: it prints and device-asserts. A launch
     * that was not rejected is a clean scan, which is what the report says. */
    d41f_outlier_report result{};
    result.offset = -1;
    result.value = 0.0f;
    result.found = 0;
    /* Written in full, padding included (see the same note in d41f_..._ref): the
     * struct is 24 bytes with four trailing pad bytes because offset is 8-byte
     * aligned, and an indeterminate tail would make a byte comparison flaky. */
    std::memset(report, 0, sizeof(*report));
    *report = result;
    return D41F_OK;
}

/* ------------------------------------------------------------------------- */
/* 5.3 d41f_compress_and_update_state_prefill                                 */
/* ------------------------------------------------------------------------- */

/* Both kernels bake DIM = 128 (row indexed as `bx*128 + tid*4`). */
constexpr int64_t kCompressDim = 128;

static int32_t compress_state_cache(const d41f_tensor *state_cache, const char *role,
                                    int64_t dim, int64_t *size, int64_t *stride0) {
    int32_t rc = require(state_cache, role, kF32, 4);
    if (rc != D41F_OK) return rc;
    if (state_cache->shape[2] != 2 || state_cache->shape[3] != dim) {
        return failf(D41F_ERR_SHAPE, "%s: must be [slots,size,2,%lld]", role,
                     static_cast<long long>(dim));
    }
    if (state_cache->stride[1] != 2 * dim || state_cache->stride[2] != dim ||
        state_cache->stride[3] != 1) {
        return failf(D41F_ERR_SHAPE,
                     "%s: the frozen inner strides are (*,%lld,%lld,1), got (%lld,%lld,%lld)", role,
                     static_cast<long long>(2 * dim), static_cast<long long>(dim),
                     static_cast<long long>(state_cache->stride[1]),
                     static_cast<long long>(state_cache->stride[2]),
                     static_cast<long long>(state_cache->stride[3]));
    }
    if (state_cache->shape[0] < 1 || state_cache->shape[1] < 1) {
        return failf(D41F_ERR_SHAPE, "%s: needs positive slot and page counts", role);
    }
    *size = state_cache->shape[1];
    *stride0 = state_cache->stride[0];
    return D41F_OK;
}

static int32_t compress_prefill_validated(
    const d41f_tensor *score, const d41f_tensor *latent, d41f_tensor *state_cache,
    const d41f_tensor *state_block_idx, const d41f_tensor *compressed_batch_mapping,
    const d41f_tensor *cu_seqlens_q, const d41f_tensor *cu_seqlens_k,
    const d41f_tensor *cu_compressed_seqlens_q, const d41f_tensor *mirror_cp_reverse_index,
    d41f_tensor *kv_compressed, int32_t compress_ratio, int32_t has_index, void *stream, bool native_math) {
    const char *entry = native_math ? "d41f_compress_and_update_state_prefill_native"
                                    : "d41f_compress_and_update_state_prefill";
    if (native_math && (compress_ratio != 2 || has_index != 0)) {
        return unsupported(entry, "native prefill requires ratio2 and has_index0");
    }
    /* Variant table: (compress_ratio, has_index). */
    int32_t variant = -1;
    if (compress_ratio == 1 && has_index == 0) {
        variant = 0;
    } else if (compress_ratio == 2 && has_index == 0) {
        variant = 1;
    } else if (compress_ratio == 2 && has_index == 1) {
        variant = 2;
    }
    if (variant < 0) {
        return unsupported(entry, "compress_ratio=%d, has_index=%d",
                           static_cast<int>(compress_ratio), static_cast<int>(has_index));
    }

    int32_t rc = require(score, "compress_prefill: score", kF32, 2);
    if (rc == D41F_OK) rc = require(latent, "compress_prefill: latent", kF32, 2);
    if (rc == D41F_OK) rc = require(compressed_batch_mapping,
                                    "compress_prefill: compressed_batch_mapping", kI32, 1);
    if (rc == D41F_OK) rc = require(cu_seqlens_q, "compress_prefill: cu_seqlens_q", kI32, 1);
    if (rc == D41F_OK) rc = require(cu_seqlens_k, "compress_prefill: cu_seqlens_k", kI32, 1);
    if (rc == D41F_OK) rc = require(cu_compressed_seqlens_q,
                                    "compress_prefill: cu_compressed_seqlens_q", kI32, 1);
    if (rc == D41F_OK) rc = require(state_block_idx, "compress_prefill: state_block_idx", kI32, 1);
    if (rc == D41F_OK) rc = require(kv_compressed, "compress_prefill: kv_compressed", kBF16, 2);
    if (rc != D41F_OK) return rc;
    rc = require_matrix(score, "compress_prefill: score");
    if (rc == D41F_OK) rc = require_matrix(latent, "compress_prefill: latent");
    if (rc == D41F_OK) rc = require_flat(compressed_batch_mapping,
                                         "compress_prefill: compressed_batch_mapping");
    if (rc == D41F_OK) rc = require_flat(cu_seqlens_q, "compress_prefill: cu_seqlens_q");
    if (rc == D41F_OK) rc = require_flat(cu_seqlens_k, "compress_prefill: cu_seqlens_k");
    if (rc == D41F_OK)
        rc = require_flat(cu_compressed_seqlens_q, "compress_prefill: cu_compressed_seqlens_q");
    if (rc == D41F_OK) rc = require_flat(state_block_idx, "compress_prefill: state_block_idx");
    if (rc == D41F_OK) rc = require_packed(kv_compressed, "compress_prefill: kv_compressed");
    if (rc != D41F_OK) return rc;

    if (cu_seqlens_q->shape[0] < 2) {
        return failf(D41F_ERR_SHAPE,
                     "compress_prefill: cu_seqlens_q needs num_seqs+1 entries, has %lld",
                     static_cast<long long>(cu_seqlens_q->shape[0]));
    }
    const int64_t num_seqs = cu_seqlens_q->shape[0] - 1;
    rc = extent_eq(cu_seqlens_k, "compress_prefill: cu_seqlens_k", 0, num_seqs + 1);
    if (rc == D41F_OK)
        rc = extent_eq(cu_compressed_seqlens_q, "compress_prefill: cu_compressed_seqlens_q", 0,
                       num_seqs + 1);
    if (rc == D41F_OK) rc = extent_eq(state_block_idx, "compress_prefill: state_block_idx", 0, num_seqs);
    if (rc != D41F_OK) return rc;

    const int64_t dim = score->shape[1];
    if (dim != kCompressDim) {
        return failf(D41F_ERR_SHAPE,
                     "compress_prefill: DIM %lld is not the baked %lld", static_cast<long long>(dim),
                     static_cast<long long>(kCompressDim));
    }
    rc = extent_eq(latent, "compress_prefill: latent", 1, dim);
    if (rc == D41F_OK) rc = extent_eq(latent, "compress_prefill: latent", 0, score->shape[0]);
    if (rc != D41F_OK) return rc;

    int64_t total_q = score->shape[0];
    if (variant == 2) {
        rc = require(mirror_cp_reverse_index, "compress_prefill: mirror_cp_reverse_index", kI32, 1);
        if (rc == D41F_OK)
            rc = require_flat(mirror_cp_reverse_index, "compress_prefill: mirror_cp_reverse_index");
        if (rc != D41F_OK) return rc;
        total_q = mirror_cp_reverse_index->shape[0];
    } else if (mirror_cp_reverse_index != nullptr) {
        return failf(D41F_ERR_INVALID,
                     "compress_prefill: has_index=0 but a mirror index was supplied");
    }

    const int64_t total_c = compressed_batch_mapping->shape[0];
    rc = extent_eq(kv_compressed, "compress_prefill: kv_compressed", 0, total_c);
    if (rc == D41F_OK) rc = extent_eq(kv_compressed, "compress_prefill: kv_compressed", 1, dim);
    if (rc != D41F_OK) return rc;
    if (kv_compressed->stride[0] != dim) {
        return failf(D41F_ERR_SHAPE,
                     "compress_prefill: kv_compressed row stride %lld is not the baked %lld",
                     static_cast<long long>(kv_compressed->stride[0]),
                     static_cast<long long>(dim));
    }
    int64_t cache_size = 0;
    int64_t cache_stride0 = 0;
    rc = compress_state_cache(state_cache, "compress_prefill: state_cache", dim, &cache_size,
                              &cache_stride0);
    if (rc != D41F_OK) return rc;

    const int32_t total_c_i = static_cast<int>(total_c);
    const int32_t num_seqs_i = static_cast<int>(num_seqs);
    const int32_t total_q_i = static_cast<int>(total_q);
    const int32_t cache_size_i = static_cast<int>(cache_size);
    const int64_t latent_stride0 = latent->stride[0];
    const int64_t score_stride0 = score->stride[0];
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);

    if (native_math) {
        const d41f_native_compress_prefill_args launch = {
            i32c(compressed_batch_mapping), i32c(cu_compressed_seqlens_q),
            i32c(cu_seqlens_k), i32c(cu_seqlens_q),
            reinterpret_cast<uint16_t *>(bf16m(kv_compressed)),
            f32c(latent), f32c(score), i32c(state_block_idx), f32m(state_cache),
            latent_stride0, score_stride0, cache_stride0,
            cache_size_i, total_c_i, num_seqs_i, total_q_i,
            static_cast<uint32_t>(kLaunches[5].threads), static_cast<uint32_t>(kLaunches[5].smem),
            static_cast<uint32_t>(kLaunches[6].threads), static_cast<uint32_t>(kLaunches[6].smem),
            static_cast<uint32_t>(imin(32, imin(cache_size, total_q))), stream
        };
        const cudaError_t error = static_cast<cudaError_t>(d41f_native_compress_prefill_launch(&launch));
        return error == cudaSuccess ? D41F_OK : backend_error(entry, error);
    }

    /* Kernel 0: one CTA per compressed row, 32 threads. */
    const dim3 grid0(static_cast<unsigned>(total_c), 1, 1);
    /* Kernel 1: num_seqs x min(32, min(state_cache_size, total_q)), 64 threads.
     * host.c: `v = min(state_cache_size, total_q); grid.y = min(32, v)`. */
    const dim3 grid1(static_cast<unsigned>(num_seqs),
                     static_cast<unsigned>(imin(32, imin(cache_size, total_q))), 1);

    switch (variant) {
        case 0:
            note_variant("compress_and_update_state_prefill_tl/r1_idx0");
            tl_prefill_r1_idx0<<<grid0, kLaunches[3].threads, kLaunches[3].smem, s>>>(
                i32c(compressed_batch_mapping), i32c(cu_compressed_seqlens_q), i32c(cu_seqlens_q),
                bf16m(kv_compressed), f32c(latent), f32c(score), i32c(state_block_idx),
                latent_stride0, score_stride0, total_c_i);
            break;
        case 1:
            note_variant("compress_and_update_state_prefill_tl/r2_idx0");
            tl_prefill_r2_idx0<<<grid0, kLaunches[5].threads, kLaunches[5].smem, s>>>(
                i32c(compressed_batch_mapping), i32c(cu_compressed_seqlens_q), i32c(cu_seqlens_k),
                i32c(cu_seqlens_q), bf16m(kv_compressed), f32c(latent), f32c(score),
                i32c(state_block_idx), f32c(state_cache), latent_stride0, score_stride0,
                cache_size_i, cache_stride0, total_c_i);
            break;
        default:
            note_variant("compress_and_update_state_prefill_tl/r2_idx1");
            tl_prefill_r2_idx1<<<grid0, kLaunches[7].threads, kLaunches[7].smem, s>>>(
                i32c(compressed_batch_mapping), i32c(cu_compressed_seqlens_q), i32c(cu_seqlens_k),
                i32c(cu_seqlens_q), bf16m(kv_compressed), f32c(latent),
                i32c(mirror_cp_reverse_index), f32c(score), i32c(state_block_idx),
                f32c(state_cache), latent_stride0, score_stride0, cache_size_i, cache_stride0,
                total_c_i, total_q_i);
            break;
    }
    /* Kernel 0 must be clean before kernel 1 reads what it wrote. Checking the
     * error here (rather than only at the end) keeps the attribution on the
     * kernel that actually failed. */
    {
        const cudaError_t first_err = cudaGetLastError();
        if (first_err != cudaSuccess) return backend_error(entry, first_err);
    }

    switch (variant) {
        case 0:
            tl_prefill_r1_idx0_1<<<grid1, kLaunches[4].threads, kLaunches[4].smem, s>>>(
                i32c(cu_seqlens_k), i32c(cu_seqlens_q), f32c(latent), f32c(score),
                i32c(state_block_idx), f32m(state_cache), latent_stride0, num_seqs_i,
                score_stride0, cache_size_i, cache_stride0, total_q_i);
            break;
        case 1:
            tl_prefill_r2_idx0_1<<<grid1, kLaunches[6].threads, kLaunches[6].smem, s>>>(
                i32c(cu_seqlens_k), i32c(cu_seqlens_q), f32c(latent), f32c(score),
                i32c(state_block_idx), f32m(state_cache), latent_stride0, num_seqs_i,
                score_stride0, cache_size_i, cache_stride0, total_q_i);
            break;
        default:
            tl_prefill_r2_idx1_1<<<grid1, kLaunches[8].threads, kLaunches[8].smem, s>>>(
                i32c(cu_seqlens_k), i32c(cu_seqlens_q), f32c(latent), i32c(mirror_cp_reverse_index),
                f32c(score), i32c(state_block_idx), f32m(state_cache), latent_stride0, num_seqs_i,
                score_stride0, cache_size_i, cache_stride0, total_q_i);
            break;
    }
    return launch_error(entry, s);
}

int32_t d41f_compress_and_update_state_prefill(
    const d41f_tensor *score, const d41f_tensor *latent, d41f_tensor *state_cache,
    const d41f_tensor *state_block_idx, const d41f_tensor *compressed_batch_mapping,
    const d41f_tensor *cu_seqlens_q, const d41f_tensor *cu_seqlens_k,
    const d41f_tensor *cu_compressed_seqlens_q, const d41f_tensor *mirror_cp_reverse_index,
    d41f_tensor *kv_compressed, int32_t compress_ratio, int32_t has_index, void *stream) {
    return compress_prefill_validated(
        score, latent, state_cache, state_block_idx, compressed_batch_mapping,
        cu_seqlens_q, cu_seqlens_k, cu_compressed_seqlens_q, mirror_cp_reverse_index,
        kv_compressed, compress_ratio, has_index, stream, false);
}

int32_t d41f_compress_and_update_state_prefill_native(
    const d41f_tensor *score, const d41f_tensor *latent, d41f_tensor *state_cache,
    const d41f_tensor *state_block_idx, const d41f_tensor *compressed_batch_mapping,
    const d41f_tensor *cu_seqlens_q, const d41f_tensor *cu_seqlens_k,
    const d41f_tensor *cu_compressed_seqlens_q, const d41f_tensor *mirror_cp_reverse_index,
    d41f_tensor *kv_compressed, int32_t compress_ratio, int32_t has_index, void *stream) {
    return compress_prefill_validated(
        score, latent, state_cache, state_block_idx, compressed_batch_mapping,
        cu_seqlens_q, cu_seqlens_k, cu_compressed_seqlens_q, mirror_cp_reverse_index,
        kv_compressed, compress_ratio, has_index, stream, true);
}

/* ------------------------------------------------------------------------- */
/* 5.4 d41f_compress_and_update_state_decode                                  */
/* ------------------------------------------------------------------------- */

int32_t d41f_compress_and_update_state_decode(const d41f_tensor *score, const d41f_tensor *latent,
                                              d41f_tensor *state_cache,
                                              const d41f_tensor *state_block_idx,
                                              const d41f_tensor *context_lens,
                                              d41f_tensor *kv_compressed, int32_t compress_ratio,
                                              void *stream) {
    const char *entry = "d41f_compress_and_update_state_decode";
    /* Variant table: (compress_ratio). */
    int32_t variant = -1;
    if (compress_ratio == 1) {
        variant = 0;
    } else if (compress_ratio == 2) {
        variant = 1;
    }
    if (variant < 0) {
        return unsupported(entry, "compress_ratio=%d", static_cast<int>(compress_ratio));
    }

    int32_t rc = require(score, "compress_decode: score", kF32, 2);
    if (rc == D41F_OK) rc = require(latent, "compress_decode: latent", kF32, 2);
    if (rc == D41F_OK) rc = require(state_block_idx, "compress_decode: state_block_idx", kI32, 1);
    if (rc == D41F_OK) rc = require(context_lens, "compress_decode: context_lens", kI32, 1);
    if (rc == D41F_OK) rc = require(kv_compressed, "compress_decode: kv_compressed", kBF16, 2);
    if (rc != D41F_OK) return rc;
    rc = require_matrix(score, "compress_decode: score");
    if (rc == D41F_OK) rc = require_matrix(latent, "compress_decode: latent");
    if (rc == D41F_OK) rc = require_flat(state_block_idx, "compress_decode: state_block_idx");
    if (rc == D41F_OK) rc = require_flat(context_lens, "compress_decode: context_lens");
    if (rc == D41F_OK) rc = require_packed(kv_compressed, "compress_decode: kv_compressed");
    if (rc != D41F_OK) return rc;

    const int64_t total_q = score->shape[0];
    if (total_q < 1) {
        return failf(D41F_ERR_SHAPE, "compress_decode: score has no rows");
    }
    const int64_t dim = score->shape[1];
    if (dim != kCompressDim) {
        return failf(D41F_ERR_SHAPE, "compress_decode: DIM %lld is not the baked %lld",
                     static_cast<long long>(dim), static_cast<long long>(kCompressDim));
    }
    rc = extent_eq(latent, "compress_decode: latent", 0, total_q);
    if (rc == D41F_OK) rc = extent_eq(latent, "compress_decode: latent", 1, dim);
    if (rc == D41F_OK) rc = extent_eq(state_block_idx, "compress_decode: state_block_idx", 0, total_q);
    if (rc == D41F_OK) rc = extent_eq(context_lens, "compress_decode: context_lens", 0, total_q);
    if (rc == D41F_OK) rc = extent_eq(kv_compressed, "compress_decode: kv_compressed", 0, total_q);
    if (rc == D41F_OK) rc = extent_eq(kv_compressed, "compress_decode: kv_compressed", 1, dim);
    if (rc != D41F_OK) return rc;
    if (kv_compressed->stride[0] != dim) {
        return failf(D41F_ERR_SHAPE,
                     "compress_decode: kv_compressed row stride %lld is not the baked %lld",
                     static_cast<long long>(kv_compressed->stride[0]),
                     static_cast<long long>(dim));
    }
    int64_t cache_size = 0;
    int64_t cache_stride0 = 0;
    rc = compress_state_cache(state_cache, "compress_decode: state_cache", dim, &cache_size,
                              &cache_stride0);
    if (rc != D41F_OK) return rc;

    const int32_t total_q_i = static_cast<int>(total_q);
    const int32_t cache_size_i = static_cast<int>(cache_size);
    const int64_t latent_stride0 = latent->stride[0];
    const int64_t score_stride0 = score->stride[0];
    const dim3 grid(static_cast<unsigned>(total_q), 1, 1);
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);

    /* Kernel 0 stores the current token, kernel 1 consumes that slot. */
    if (variant == 0) {
        note_variant("compress_and_update_state_decode_tl/r1");
        tl_decode_r1<<<grid, kLaunches[9].threads, kLaunches[9].smem, s>>>(
            i32c(context_lens), f32c(latent), f32c(score), i32c(state_block_idx),
            f32m(state_cache), latent_stride0, score_stride0, cache_size_i, cache_stride0,
            total_q_i);
    } else {
        note_variant("compress_and_update_state_decode_tl/r2");
        tl_decode_r2<<<grid, kLaunches[11].threads, kLaunches[11].smem, s>>>(
            i32c(context_lens), bf16m(kv_compressed), f32c(latent), f32c(score),
            i32c(state_block_idx), f32m(state_cache), latent_stride0, score_stride0, cache_size_i,
            cache_stride0, total_q_i);
    }
    /* Kernel 0 must be clean before kernel 1 reads what it wrote. Checking the
     * error here (rather than only at the end) keeps the attribution on the
     * kernel that actually failed. */
    {
        const cudaError_t first_err = cudaGetLastError();
        if (first_err != cudaSuccess) return backend_error(entry, first_err);
    }

    if (variant == 0) {
        tl_decode_r1_1<<<grid, kLaunches[10].threads, kLaunches[10].smem, s>>>(i32c(context_lens), bf16m(kv_compressed),
                                           i32c(state_block_idx), f32c(state_cache), cache_size_i,
                                           cache_stride0, total_q_i);
    } else {
        tl_decode_r2_1<<<grid, kLaunches[12].threads, kLaunches[12].smem, s>>>(i32c(context_lens), bf16m(kv_compressed),
                                           i32c(state_block_idx), f32c(state_cache), cache_size_i,
                                           cache_stride0, total_q_i);
    }
    return launch_error(entry, s);
}

/* ------------------------------------------------------------------------- */
/* 5.5 d41f_dflash_confidence_head                                            */
/* ------------------------------------------------------------------------- */

int32_t d41f_dflash_confidence_head(const d41f_tensor *x0, const d41f_tensor *x1,
                                    const d41f_tensor *weight, d41f_tensor *out, int32_t n_embed,
                                    int32_t markov_rank, int32_t has_markov_emb, float temp,
                                    void *stream) {
    const char *entry = "d41f_dflash_confidence_head";
    /* Variant table: (n_embed, markov_rank, has_markov_emb). */
    int32_t variant = -1;
    if (n_embed == 1024 && markov_rank == 0 && has_markov_emb == 0) {
        variant = 0;
    } else if (n_embed == 2048 && markov_rank == 64 && has_markov_emb == 1) {
        variant = 1;
    }
    if (variant < 0) {
        return unsupported(entry, "n_embed=%d, markov_rank=%d, has_markov_emb=%d",
                           static_cast<int>(n_embed), static_cast<int>(markov_rank),
                           static_cast<int>(has_markov_emb));
    }
    if (!(temp > 0.0f) || !(temp < 3.5e38f)) {
        return failf(D41F_ERR_INVALID, "confidence_head: temp %g is not finite and positive",
                     static_cast<double>(temp));
    }
    int32_t rc = require(x0, "confidence_head: x0", kBF16, 2);
    if (rc == D41F_OK) rc = require(weight, "confidence_head: weight", kBF16, 1);
    if (rc == D41F_OK) rc = require(out, "confidence_head: out", kF32, 1);
    if (rc != D41F_OK) return rc;
    rc = require_matrix(x0, "confidence_head: x0");
    if (rc == D41F_OK) rc = require_flat(weight, "confidence_head: weight");
    if (rc != D41F_OK) return rc;
    /* out is a strided column upstream (`torch.empty(N*7)[::7]`): only element
     * r * out_stride is written, so stride[0] >= 1 is legal and a dense-only
     * check would reject the caller's own layout. */
    if (out->stride[0] < 1) {
        return failf(D41F_ERR_SHAPE, "confidence_head: out stride[0] %lld must be >= 1",
                     static_cast<long long>(out->stride[0]));
    }

    const int64_t n = x0->shape[0];
    if (n < 1) return failf(D41F_ERR_SHAPE, "confidence_head: no rows");
    rc = extent_eq(x0, "confidence_head: x0", 1, n_embed);
    if (rc == D41F_OK) rc = extent_eq(weight, "confidence_head: weight", 0, n_embed + markov_rank);
    if (rc == D41F_OK) rc = extent_eq(out, "confidence_head: out", 0, n);
    if (rc != D41F_OK) return rc;
    if (x0->stride[0] % 8 != 0) {
        return failf(D41F_ERR_UNSUPPORTED, "confidence_head: x0 row stride %lld is not a multiple "
                                           "of 8",
                     static_cast<long long>(x0->stride[0]));
    }
    if (variant == 1) {
        rc = require(x1, "confidence_head: x1", kBF16, 2);
        if (rc == D41F_OK) rc = require_matrix(x1, "confidence_head: x1");
        if (rc == D41F_OK) rc = extent_eq(x1, "confidence_head: x1", 0, n);
        if (rc == D41F_OK) rc = extent_eq(x1, "confidence_head: x1", 1, markov_rank);
        if (rc != D41F_OK) return rc;
    }

    const int hidden_stride = static_cast<int>(x0->stride[0]);
    const int n_i = static_cast<int>(n);
    const int out_stride = static_cast<int>(out->stride[0]);
    const dim3 grid(static_cast<unsigned>(n), 1, 1);
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (variant == 0) {
        note_variant("confidence_head_fused_tl/e1024_r0_m0");
        tl_conf_e1024_r0_m0<<<grid, kLaunches[13].threads, kLaunches[13].smem, s>>>(f32m(out), bf16c(weight), bf16c(x0), hidden_stride,
                                                 n_i, out_stride, temp);
    } else {
        note_variant("confidence_head_fused_tl/e2048_r64_m1");
        tl_conf_e2048_r64_m1<<<grid, kLaunches[14].threads, kLaunches[14].smem, s>>>(f32m(out), bf16c(weight), bf16c(x0), bf16c(x1),
                                                  hidden_stride, n_i, out_stride, temp);
    }
    return launch_error(entry, s);
}

/* ------------------------------------------------------------------------- */
/* 5.6 d41f_dflash_input_store                                                */
/* ------------------------------------------------------------------------- */

int32_t d41f_dflash_input_store(const d41f_tensor *x, d41f_tensor *out, int32_t n_embed,
                                int32_t hc_mult, void *stream) {
    const char *entry = "d41f_dflash_input_store";
    /* Variant table: (n_embed, hc_mult). */
    int32_t variant = -1;
    if (n_embed == 2048 && hc_mult == 1) {
        variant = 0;
    }
    if (variant < 0) {
        return unsupported(entry, "n_embed=%d, hc_mult=%d", static_cast<int>(n_embed),
                           static_cast<int>(hc_mult));
    }
    int32_t rc = require(x, "input_store: x", kBF16, 3);
    if (rc == D41F_OK) rc = require(out, "input_store: out", kBF16, 2);
    if (rc != D41F_OK) return rc;
    rc = require_tensor3(x, "input_store: x");
    if (rc == D41F_OK) rc = require_packed(out, "input_store: out");
    if (rc != D41F_OK) return rc;
    const int64_t n = x->shape[0];
    if (n < 1) return failf(D41F_ERR_SHAPE, "input_store: no rows");
    rc = extent_eq(x, "input_store: x", 1, hc_mult);
    if (rc == D41F_OK) rc = extent_eq(x, "input_store: x", 2, n_embed);
    if (rc == D41F_OK) rc = extent_eq(out, "input_store: out", 0, n);
    if (rc == D41F_OK) rc = extent_eq(out, "input_store: out", 1, n_embed);
    if (rc != D41F_OK) return rc;
    if (out->stride[0] % 4 != 0) {
        return failf(D41F_ERR_UNSUPPORTED, "input_store: out row stride %lld is not a multiple of 4",
                     static_cast<long long>(out->stride[0]));
    }

    note_variant("dflash_input_store_tl/e2048_hc1");
    /* One CTA per (row, 1024-column tile): host.c launches
     * grid(n, ceildiv(n_embed, 1024)) with 128 threads. */
    const dim3 grid(static_cast<unsigned>(n),
                    static_cast<unsigned>(ceildiv(n_embed, 1024)), 1);
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    tl_input_store_e2048<<<grid, kLaunches[15].threads, kLaunches[15].smem, s>>>(bf16m(out), bf16c(x), static_cast<int>(n),
                                              static_cast<int>(out->stride[0]));
    return launch_error(entry, s);
}

/* ------------------------------------------------------------------------- */
/* 5.7 d41f_dflash_copy_decode_input                                          */
/* ------------------------------------------------------------------------- */

/* The nine 1-D tensors of one request group, in the ABI order (the header lists
 * them; field 7 is the u8 byte view of the u64 seq_seeds). */
struct CopyGroup {
    const d41f_tensor *first_token_positions;
    const d41f_tensor *last_valid_offset;
    const d41f_tensor *golden_tokens;
    const d41f_tensor *sample_positions;
    const d41f_tensor *temperatures;
    const d41f_tensor *top_ps;
    const d41f_tensor *top_ks;
    const d41f_tensor *seq_seeds;
    const d41f_tensor *mtp_info_write_slots;
    d41f_tensor *out_first_token_positions;
    d41f_tensor *out_last_valid_offset;
    d41f_tensor *out_golden_tokens;
    d41f_tensor *out_sample_positions;
    d41f_tensor *out_temperatures;
    d41f_tensor *out_top_ps;
    d41f_tensor *out_top_ks;
    d41f_tensor *out_seq_seeds;
    d41f_tensor *out_mtp_info_write_slots;
};

constexpr int32_t kCopyFields = 9;
constexpr int32_t kCopyFieldDtype[kCopyFields] = {kI32, kI32, kI32, kI32, kF32,
                                                 kF32, kI32, kU8,  kI32};

int32_t d41f_dflash_copy_decode_input(
    const d41f_tensor *src_first_token_positions, const d41f_tensor *src_last_valid_offset,
    const d41f_tensor *src_golden_tokens, const d41f_tensor *src_sample_positions,
    const d41f_tensor *src_temperatures, const d41f_tensor *src_top_ps,
    const d41f_tensor *src_top_ks, const d41f_tensor *src_seq_seeds,
    const d41f_tensor *src_mtp_info_write_slots,
    const d41f_tensor *padding_first_token_positions, const d41f_tensor *padding_last_valid_offset,
    const d41f_tensor *padding_golden_tokens, const d41f_tensor *padding_sample_positions,
    const d41f_tensor *padding_temperatures, const d41f_tensor *padding_top_ps,
    const d41f_tensor *padding_top_ks, const d41f_tensor *padding_seq_seeds,
    const d41f_tensor *padding_mtp_info_write_slots, d41f_tensor *dst_first_token_positions,
    d41f_tensor *dst_last_valid_offset, d41f_tensor *dst_golden_tokens,
    d41f_tensor *dst_sample_positions, d41f_tensor *dst_temperatures, d41f_tensor *dst_top_ps,
    d41f_tensor *dst_top_ks, d41f_tensor *dst_seq_seeds, d41f_tensor *dst_mtp_info_write_slots,
    int32_t has_driver_inputs, void *stream) {
    const char *entry = "d41f_dflash_copy_decode_input";
    /* Variant table: (has_driver_inputs). */
    int32_t variant = -1;
    if (has_driver_inputs == 0) {
        variant = 0;
    } else if (has_driver_inputs == 1) {
        variant = 1;
    }
    if (variant < 0) {
        return unsupported(entry, "has_driver_inputs=%d", static_cast<int>(has_driver_inputs));
    }

    int32_t rc = require(src_first_token_positions, "copy_decode_input: src.first_token_positions",
                         kI32, 1);
    if (rc == D41F_OK)
        rc = require_flat(src_first_token_positions, "copy_decode_input: src.first_token_positions");
    if (rc == D41F_OK)
        rc = require(dst_first_token_positions, "copy_decode_input: dst.first_token_positions", kI32,
                     1);
    if (rc == D41F_OK)
        rc = require_flat(dst_first_token_positions, "copy_decode_input: dst.first_token_positions");
    if (rc != D41F_OK) return rc;
    const int64_t src_req_cnt = src_first_token_positions->shape[0];
    const int64_t dst_req_cnt = dst_first_token_positions->shape[0];
    if (src_req_cnt < 1 || dst_req_cnt < 1) {
        return failf(D41F_ERR_SHAPE, "copy_decode_input: request counts are empty (%lld, %lld)",
                     static_cast<long long>(src_req_cnt), static_cast<long long>(dst_req_cnt));
    }
    const int64_t tail = dst_req_cnt - src_req_cnt;
    if (tail < 0) {
        return failf(D41F_ERR_SHAPE, "copy_decode_input: dst_req_cnt %lld is below src_req_cnt %lld",
                     static_cast<long long>(dst_req_cnt), static_cast<long long>(src_req_cnt));
    }
    int64_t padding_req_cnt = 0;
    if (tail > 0) {
        if (padding_first_token_positions == nullptr) {
            return failf(D41F_ERR_INVALID,
                         "copy_decode_input: a %lld-row tail needs the padding group",
                         static_cast<long long>(tail));
        }
        rc = require(padding_first_token_positions,
                     "copy_decode_input: padding.first_token_positions", kI32, 1);
        if (rc == D41F_OK)
            rc = require_flat(padding_first_token_positions,
                              "copy_decode_input: padding.first_token_positions");
        if (rc != D41F_OK) return rc;
        padding_req_cnt = padding_first_token_positions->shape[0];
        if (padding_req_cnt < tail) {
            return failf(D41F_ERR_SHAPE,
                         "copy_decode_input: padding holds %lld rows, the tail needs %lld",
                         static_cast<long long>(padding_req_cnt), static_cast<long long>(tail));
        }
    } else if (padding_first_token_positions != nullptr) {
        padding_req_cnt = padding_first_token_positions->shape[0];
    }

    if (variant == 0) {
        /* Only field 0 moves; the other eight descriptors are neither read nor
         * written, so they are accepted and ignored (the header allows them to be
         * null, not requires it). */
    } else {
        CopyGroup src{};
        src.first_token_positions = src_first_token_positions;
        src.last_valid_offset = src_last_valid_offset;
        src.golden_tokens = src_golden_tokens;
        src.sample_positions = src_sample_positions;
        src.temperatures = src_temperatures;
        src.top_ps = src_top_ps;
        src.top_ks = src_top_ks;
        src.seq_seeds = src_seq_seeds;
        src.mtp_info_write_slots = src_mtp_info_write_slots;
        CopyGroup dst{};
        dst.out_first_token_positions = dst_first_token_positions;
        dst.out_last_valid_offset = dst_last_valid_offset;
        dst.out_golden_tokens = dst_golden_tokens;
        dst.out_sample_positions = dst_sample_positions;
        dst.out_temperatures = dst_temperatures;
        dst.out_top_ps = dst_top_ps;
        dst.out_top_ks = dst_top_ks;
        dst.out_seq_seeds = dst_seq_seeds;
        dst.out_mtp_info_write_slots = dst_mtp_info_write_slots;

        /* CopyGroup keeps the dst pointers at the end, so a group-shaped check
         * needs one flattened pass; the row counts are checked per field. */
        const d41f_tensor *srcs[kCopyFields] = {
            src.first_token_positions, src.last_valid_offset, src.golden_tokens,
            src.sample_positions,      src.temperatures,     src.top_ps,
            src.top_ks,                src.seq_seeds,        src.mtp_info_write_slots};
        d41f_tensor *dsts[kCopyFields] = {
            dst.out_first_token_positions, dst.out_last_valid_offset, dst.out_golden_tokens,
            dst.out_sample_positions,      dst.out_temperatures,     dst.out_top_ps,
            dst.out_top_ks,                dst.out_seq_seeds,        dst.out_mtp_info_write_slots};
        const char *names[kCopyFields] = {"first_token_positions", "last_valid_offset",
                                          "golden_tokens",        "sample_positions",
                                          "temperatures",         "top_ps",
                                          "top_ks",               "seq_seeds",
                                          "mtp_info_write_slots"};
        for (int32_t f = 0; f < kCopyFields; ++f) {
            char role[96];
            std::snprintf(role, sizeof(role), "copy_decode_input: src.%s", names[f]);
            rc = require(srcs[f], role, kCopyFieldDtype[f], 1);
            if (rc == D41F_OK) rc = require_flat(srcs[f], role);
            if (rc != D41F_OK) return rc;
            const int64_t want = f == 7 ? 8 * src_req_cnt : src_req_cnt;
            if (srcs[f]->shape[0] != want) {
                return failf(D41F_ERR_SHAPE, "%s: has %lld elements, expected %lld", role,
                             static_cast<long long>(srcs[f]->shape[0]),
                             static_cast<long long>(want));
            }
            std::snprintf(role, sizeof(role), "copy_decode_input: dst.%s", names[f]);
            rc = require(dsts[f], role, kCopyFieldDtype[f], 1);
            if (rc == D41F_OK) rc = require_flat(dsts[f], role);
            if (rc != D41F_OK) return rc;
            const int64_t dst_want = f == 7 ? 8 * dst_req_cnt : dst_req_cnt;
            if (dsts[f]->shape[0] != dst_want) {
                return failf(D41F_ERR_SHAPE, "%s: has %lld elements, expected %lld", role,
                             static_cast<long long>(dsts[f]->shape[0]),
                             static_cast<long long>(dst_want));
            }
        }
        if (tail > 0) {
            const d41f_tensor *pads[kCopyFields] = {
                padding_first_token_positions, padding_last_valid_offset, padding_golden_tokens,
                padding_sample_positions,      padding_temperatures,     padding_top_ps,
                padding_top_ks,                padding_seq_seeds,        padding_mtp_info_write_slots};
            for (int32_t f = 0; f < kCopyFields; ++f) {
                char role[96];
                std::snprintf(role, sizeof(role), "copy_decode_input: padding.%s", names[f]);
                rc = require(pads[f], role, kCopyFieldDtype[f], 1);
                if (rc == D41F_OK) rc = require_flat(pads[f], role);
                if (rc != D41F_OK) return rc;
                const int64_t want = f == 7 ? 8 * padding_req_cnt : padding_req_cnt;
                if (pads[f]->shape[0] != want) {
                    return failf(D41F_ERR_SHAPE, "%s: has %lld elements, expected %lld", role,
                                 static_cast<long long>(pads[f]->shape[0]),
                                 static_cast<long long>(want));
                }
            }
        }
    }

    const int32_t src_i = static_cast<int>(src_req_cnt);
    const int32_t dst_i = static_cast<int>(dst_req_cnt);
    const int32_t padding_i = static_cast<int>(padding_req_cnt);
    const dim3 grid(static_cast<unsigned>(ceildiv(dst_req_cnt, 128)), 1, 1);
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);

    if (variant == 0) {
        note_variant("copy_dflash_decode_input_tl/drv0");
        tl_copy_dflash_drv0<<<grid, kLaunches[16].threads, kLaunches[16].smem, s>>>(
            i32m(dst_first_token_positions), i32c(padding_first_token_positions),
            i32c(src_first_token_positions), dst_i, padding_i, src_i);
    } else {
        note_variant("copy_dflash_decode_input_tl/drv1");
        tl_copy_dflash_drv1<<<grid, kLaunches[17].threads, kLaunches[17].smem, s>>>(
            i32m(dst_first_token_positions), i32m(dst_golden_tokens),
            i32m(dst_last_valid_offset), i32m(dst_mtp_info_write_slots),
            i32m(dst_sample_positions),
            static_cast<uint64_t *>(dst_seq_seeds->data), f32m(dst_temperatures),
            i32m(dst_top_ks), f32m(dst_top_ps), i32c(padding_first_token_positions),
            i32c(padding_golden_tokens), i32c(padding_last_valid_offset),
            i32c(padding_mtp_info_write_slots), i32c(padding_sample_positions),
            padding_seq_seeds == nullptr
                ? nullptr
                : static_cast<const uint64_t *>(padding_seq_seeds->data),
            f32c(padding_temperatures), i32c(padding_top_ks), f32c(padding_top_ps),
            i32c(src_first_token_positions), i32c(src_golden_tokens),
            i32c(src_last_valid_offset), i32c(src_mtp_info_write_slots),
            i32c(src_sample_positions), static_cast<const uint64_t *>(src_seq_seeds->data),
            f32c(src_temperatures), i32c(src_top_ks), f32c(src_top_ps), dst_i, padding_i, src_i);
    }
    return launch_error(entry, s);
}

}  // extern "C"
