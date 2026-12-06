/* w4a_idx_kv_cuda.cu - CUDA binding for the "idx" and "kv" groups.
 *
 * Binds the offline TileLang exports vendored under
 * models/dsv41f/b200x8/vendor/TileLang/kernels/w4a/ behind the five C ABI entries:
 *
 *   d41f_swa_index_expand   <- expand_swa_index_tl/{width64,width1024,width4096}
 *   d41f_kv_index_cat       <- kv_index_cat_tl/{w128_t128_s128,
 *                                               w512_t512_s640,
 *                                               w2048_t1024_s2176}
 *   d41f_seqlens_k_zos      <- compute_seqlens_k_zos_tl/{nextn1,nextn3}
 *   d41f_load_kv_index      <- load_kv_index_tl/{contig_bs0_len1024,
 *                                                ring_bs64_len1500,
 *                                                bt1_bs64_len1024}
 *   d41f_dflash_get_input   <- get_fused_dflash_get_input_tl/{swa128_pad256_m0_g0,
 *                                                            swa64_pad512_m1_g1}
 *
 * Three rules govern this file.
 *
 * 1. The generated kernel.cu is included verbatim (only the factory symbol is
 *    renamed with a macro, because every variant of one factory exports the
 *    same name). The export is a read-only artifact: no line of it is edited.
 *
 * 2. Argument order is taken from the variant's manifest.json
 *    (`kernels[0].params_cu_order`), never from the source signature we happen
 *    to read: the manifest is the authoritative record of what the export
 *    compiler emitted, including the outputs-first order.
 *
 * 3. Every emitted store is a *flat tile base* of rows_per_tile * width, not a
 *    row stride: expand_swa_index_tl/width64 uses 4*64=256, width1024 uses
 *    4*1024=4096 and width4096 uses 4*4096=16384 plus a blockIdx.y column tile;
 *    kv_index_cat_tl/w128 writes 4*128=512 elements per CTA. Reading those
 *    constants as a row stride is the classic misreading; the host.c of each
 *    variant asserts output.shape[1] == width and the SASS matches this table.
 *    The variant tuple is still the dispatch key, so an unsupported tuple is a
 *    loud D41F_ERR_UNSUPPORTED.
 *
 * The CUDA runtime is resolved at first launch with dlopen/dlsym instead of a
 * link-time -lcudart: the shim archive is also linked into test binaries built
 * without any CUDA library on the link line, and a missing runtime has to be a
 * reported D41F_ERR_BACKEND, not a link failure. Launches use
 * cudaLaunchKernel (no PDL attribute): the emitted bodies call
 * cudaGridDependencySynchronize/cudaTriggerProgrammaticLaunchCompletion, which
 * are no-ops for a kernel launched without programmatic stream serialization,
 * and the byte results are unaffected.
 *
 * Validation here is descriptor-level only (rank, dtype, packed layout, shape
 * agreement, variant tuple). The host oracle also validates *values* held in
 * the buffers (e.g. a remap entry out of range, a negative offset); a CUDA
 * launch cannot read device buffers on the host, so those checks stay with
 * d41f_<op>_ref, exactly as documented for the device kernels.
 */

#include <cuda_runtime.h>
#include <dlfcn.h>

#include <cstdarg>
#include <cstdint>
#include <cstdio>

#include "d41f_abi.h"
#include "d41f_abi_w4a_idx.h"
#include "d41f_abi_w4a_kv.h"
#include "d41f_internal.h"

/* ------------------------------------------------------------------ kernels */
/* One include per bound variant. The factory symbol is the same in every
 * variant, so each include renames it to a variant-unique name. */

/* The vendored debug.h, which every generated kernel.cu includes, defines two
 * non-inline __device__ entities with external linkage. A second launcher TU
 * including the same header (w4a_meta_decode_cuda.cu) would collide with this
 * one at link time, so they are renamed per TU exactly like the factory
 * symbols. The kernels never call them; the rename only gives each TU its own
 * definitions and leaves the vendor header untouched. */
#define debug_print_msg tl_w4a_idx_kv_debug_print_msg
#define debug_print_buffer_value tl_w4a_idx_kv_debug_print_buffer_value

#define _expand_swa_index_kernel _expand_swa_index_kernel_w64
#include "../../../vendor/TileLang/kernels/w4a/expand_swa_index_tl/width64/kernel.cu"
#undef _expand_swa_index_kernel

#define _expand_swa_index_kernel _expand_swa_index_kernel_w1024
#include "../../../vendor/TileLang/kernels/w4a/expand_swa_index_tl/width1024/kernel.cu"
#undef _expand_swa_index_kernel

#define _expand_swa_index_kernel _expand_swa_index_kernel_w4096
#include "../../../vendor/TileLang/kernels/w4a/expand_swa_index_tl/width4096/kernel.cu"
#undef _expand_swa_index_kernel

#define _kv_index_cat_kernel _kv_index_cat_kernel_w512_t512_s640
#include "../../../vendor/TileLang/kernels/w4a/kv_index_cat_tl/w512_t512_s640/kernel.cu"
#undef _kv_index_cat_kernel

#define _kv_index_cat_kernel _kv_index_cat_kernel_w128_t128_s128
#include "../../../vendor/TileLang/kernels/w4a/kv_index_cat_tl/w128_t128_s128/kernel.cu"
#undef _kv_index_cat_kernel

#define _kv_index_cat_kernel _kv_index_cat_kernel_w2048_t1024_s2176
#include "../../../vendor/TileLang/kernels/w4a/kv_index_cat_tl/w2048_t1024_s2176/kernel.cu"
#undef _kv_index_cat_kernel

#define _compute_seqlens_k_zos_kernel _compute_seqlens_k_zos_kernel_nextn1
#include "../../../vendor/TileLang/kernels/w4a/compute_seqlens_k_zos_tl/nextn1/kernel.cu"
#undef _compute_seqlens_k_zos_kernel

#define _compute_seqlens_k_zos_kernel _compute_seqlens_k_zos_kernel_nextn3
#include "../../../vendor/TileLang/kernels/w4a/compute_seqlens_k_zos_tl/nextn3/kernel.cu"
#undef _compute_seqlens_k_zos_kernel

#define _load_kv_index_kernel _load_kv_index_kernel_contig_bs0_len1024
#include "../../../vendor/TileLang/kernels/w4a/load_kv_index_tl/contig_bs0_len1024/kernel.cu"
#undef _load_kv_index_kernel

#define _load_kv_index_kernel _load_kv_index_kernel_ring_bs64_len1500
#include "../../../vendor/TileLang/kernels/w4a/load_kv_index_tl/ring_bs64_len1500/kernel.cu"
#undef _load_kv_index_kernel

#define _load_kv_index_kernel _load_kv_index_kernel_bt1_bs64_len1024
#include "../../../vendor/TileLang/kernels/w4a/load_kv_index_tl/bt1_bs64_len1024/kernel.cu"
#undef _load_kv_index_kernel

#define _get_fused_dflash_get_input_kernel _dflash_m0_g0
#include "../../../vendor/TileLang/kernels/w4a/get_fused_dflash_get_input_tl/swa128_pad256_m0_g0/kernel.cu"
#undef _get_fused_dflash_get_input_kernel

#define _get_fused_dflash_get_input_kernel _dflash_m1_g1
#include "../../../vendor/TileLang/kernels/w4a/get_fused_dflash_get_input_tl/swa64_pad512_m1_g1/kernel.cu"
#undef _get_fused_dflash_get_input_kernel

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

/* cudaLaunchKernel, resolved once per process. */
using LaunchFn = cudaError_t (*)(const void *, dim3, dim3, void **, size_t, cudaStream_t);

LaunchFn launch_fn() {
    static LaunchFn fn = []() -> LaunchFn {
        static const char *const names[] = {"libcudart.so.13", "libcudart.so.12",
                                           "libcudart.so", nullptr};
        for (int i = 0; names[i] != nullptr; ++i) {
            void *handle = dlopen(names[i], RTLD_NOW | RTLD_LOCAL);
            if (handle == nullptr) {
                continue;
            }
            auto resolved = reinterpret_cast<LaunchFn>(dlsym(handle, "cudaLaunchKernel"));
            if (resolved != nullptr) {
                return resolved;
            }
        }
        return nullptr;
    }();
    return fn;
}

int32_t launch(const void *kernel, dim3 grid, dim3 block, void **args, void *stream) {
    LaunchFn fn = launch_fn();
    if (fn == nullptr) {
        return failf(D41F_ERR_BACKEND,
                     "w4a cuda: no CUDA runtime (cudaLaunchKernel) available; set "
                     "DS41F_WITH_CUDA_OPS only on a host with libcudart");
    }
    cudaError_t status = fn(kernel, grid, block, args, 0, static_cast<cudaStream_t>(stream));
    if (status != cudaSuccess) {
        return failf(D41F_ERR_BACKEND, "w4a cuda: cudaLaunchKernel failed with error %d",
                     static_cast<int>(status));
    }
    return D41F_OK;
}

/* Row-major packed: stride[i] == product of shape[i+1..]. */
bool is_packed(const d41f_tensor *tensor) {
    int64_t expected = 1;
    for (int32_t axis = tensor->ndim - 1; axis >= 0; --axis) {
        if (tensor->stride[axis] != expected) {
            return false;
        }
        expected *= tensor->shape[axis];
    }
    return true;
}

/* Descriptor gate shared by every entry: non-null, well formed, i32/u8, rank and
 * packed layout. `dtype` is the expected d41f dtype code. */
int32_t require(const d41f_tensor *tensor, const char *role, int32_t ndim, int32_t dtype) {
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
        return failf(D41F_ERR_UNSUPPORTED, "%s: dtype %d is not %d", role,
                     static_cast<int>(tensor->dtype), static_cast<int>(dtype));
    }
    if (!is_packed(tensor)) {
        return failf(D41F_ERR_UNSUPPORTED, "%s: CUDA kernels need a packed (contiguous) tensor", role);
    }
    return D41F_OK;
}

int32_t require_i32(const d41f_tensor *tensor, const char *role, int32_t ndim) {
    return require(tensor, role, ndim, D41F_DTYPE_I32);
}

/* kv_index_cat outputs are row-major with an explicit row stride (out_stride),
 * so they are the one place where "packed" does not apply. */
int32_t require_row_strided(const d41f_tensor *tensor, const char *role) {
    if (tensor == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: descriptor is null", role);
    }
    if (d41f_check_tensor(tensor) != D41F_OK) {
        return failf(D41F_ERR_INVALID, "%s: malformed descriptor", role);
    }
    if (tensor->ndim != 2) {
        return failf(D41F_ERR_SHAPE, "%s: expected 2-D, got ndim %d", role,
                     static_cast<int>(tensor->ndim));
    }
    if (tensor->dtype != D41F_DTYPE_I32) {
        return failf(D41F_ERR_UNSUPPORTED, "%s: dtype %d is not int32 (5)", role,
                     static_cast<int>(tensor->dtype));
    }
    if (tensor->stride[1] != 1 || tensor->stride[0] < tensor->shape[1]) {
        return failf(D41F_ERR_UNSUPPORTED, "%s: row-major layout required", role);
    }
    return D41F_OK;
}

int32_t check_count(const d41f_tensor *tensor, const char *role, int64_t value) {
    if (tensor->shape[0] != value) {
        return failf(D41F_ERR_SHAPE, "%s: has %lld rows, expected %lld", role,
                     static_cast<long long>(tensor->shape[0]), static_cast<long long>(value));
    }
    return D41F_OK;
}

}  // namespace

/* Variant bookkeeping for the parity harnesses. The meta/decode launcher owns
 * d41f_cuda_last_variant(); this translation unit cannot write that thread-local
 * (it is static there), so it exposes its own accessor instead of defining a
 * duplicate symbol. d41f_cuda_ops_active is defined weakly here so a link that
 * only pulls this object still resolves it, while the strong definition in
 * w4a_meta_decode_cuda.cu wins whenever that object is linked too. */
static thread_local const char *g_last_variant = "";

static void note_variant(const char *name) { g_last_variant = name; }

extern "C" void d41f_cuda_ops_anchor(void) {}

extern "C" {

__attribute__((weak)) uint32_t d41f_cuda_ops_active(void) { return 1u; }

int32_t d41f_cuda_w4a_idx_kv_variant_count(void) { return 13; }

const char *d41f_cuda_w4a_idx_kv_last_variant(void) { return g_last_variant; }

}  // extern "C"

extern "C" {

/* --------------------------------------------------------------------- 4.1 */
int32_t d41f_swa_index_expand(const d41f_tensor *pivots, d41f_tensor *output, int32_t width,
                              void *stream) {
    int32_t rc = require_i32(pivots, "swa_index_expand: pivots", 2);
    if (rc == D41F_OK) {
        rc = require_i32(output, "swa_index_expand: output", 2);
    }
    if (rc != D41F_OK) {
        return rc;
    }
    if (pivots->shape[1] != 4) {
        return failf(D41F_ERR_SHAPE, "swa_index_expand: pivots must be [n,4]");
    }
    if (width <= 0 || output->shape[1] != width) {
        return failf(D41F_ERR_SHAPE, "swa_index_expand: width %d does not match output width %lld",
                     static_cast<int>(width), static_cast<long long>(output->shape[1]));
    }
    rc = check_count(output, "swa_index_expand: output", pivots->shape[0]);
    if (rc != D41F_OK) {
        return rc;
    }
    const void *kernel = nullptr;
    const char *variant = nullptr;
    unsigned grid_y = 1;
    switch (width) {
        case 64:
            kernel = reinterpret_cast<const void *>(&_expand_swa_index_kernel_w64);
            variant = "expand_swa_index_tl/width64";
            break;
        case 1024:
            kernel = reinterpret_cast<const void *>(&_expand_swa_index_kernel_w1024);
            variant = "expand_swa_index_tl/width1024";
            break;
        case 4096:
            kernel = reinterpret_cast<const void *>(&_expand_swa_index_kernel_w4096);
            variant = "expand_swa_index_tl/width4096";
            /* One CTA covers 4 rows x 1024 columns; grid.y is the column tile. */
            grid_y = 4;
            break;
        default:
            return failf(D41F_ERR_UNSUPPORTED,
                         "swa_index_expand: no CUDA kernel for variant (width=%d); bound "
                         "variants are {width=64, width=1024, width=4096}",
                         static_cast<int>(width));
    }
    const int32_t n = static_cast<int32_t>(pivots->shape[0]);
    int *out = static_cast<int *>(output->data);
    const int *piv = static_cast<const int *>(pivots->data);
    int count = n;
    void *args[] = {&out, &piv, &count};
    note_variant(variant);
    return launch(kernel, dim3(static_cast<unsigned>((n + 3) >> 2), grid_y, 1), dim3(128, 1, 1),
                  args, stream);
}

/* --------------------------------------------------------------------- 4.2 */
int32_t d41f_kv_index_cat(const d41f_tensor *kv_index, const d41f_tensor *kv_ca_index,
                          d41f_tensor *kv_index_out, d41f_tensor *kv_ca_index_out,
                          int32_t total_k_swa, int32_t total_k, void *stream) {
    int32_t rc = require_i32(kv_index, "kv_index_cat: kv_index", 2);
    if (rc == D41F_OK) {
        rc = require_i32(kv_ca_index, "kv_index_cat: kv_ca_index", 2);
    }
    if (rc == D41F_OK) {
        rc = require_row_strided(kv_index_out, "kv_index_cat: kv_index_out");
    }
    if (rc == D41F_OK) {
        rc = require_row_strided(kv_ca_index_out, "kv_index_cat: kv_ca_index_out");
    }
    if (rc != D41F_OK) {
        return rc;
    }
    const int64_t total_q = kv_index->shape[0];
    const int32_t window_size = static_cast<int32_t>(kv_index->shape[1]);
    const int32_t topk_tokens = static_cast<int32_t>(kv_ca_index->shape[1]);
    const int32_t out_stride = static_cast<int32_t>(kv_index_out->stride[0]);
    rc = check_count(kv_ca_index, "kv_index_cat: kv_ca_index", total_q);
    if (rc == D41F_OK) {
        rc = check_count(kv_index_out, "kv_index_cat: kv_index_out", total_q);
    }
    if (rc == D41F_OK) {
        rc = check_count(kv_ca_index_out, "kv_index_cat: kv_ca_index_out", total_q);
    }
    if (rc != D41F_OK) {
        return rc;
    }
    if (kv_index_out->shape[1] != window_size || kv_ca_index_out->shape[1] != topk_tokens) {
        return failf(D41F_ERR_SHAPE,
                     "kv_index_cat: output widths (%lld,%lld) disagree with the inputs (%d,%d)",
                     static_cast<long long>(kv_index_out->shape[1]),
                     static_cast<long long>(kv_ca_index_out->shape[1]),
                     static_cast<int>(window_size), static_cast<int>(topk_tokens));
    }
    if (kv_ca_index_out->stride[0] != out_stride) {
        return failf(D41F_ERR_SHAPE, "kv_index_cat: the two outputs must share out_stride");
    }
    const int32_t rows = static_cast<int32_t>(total_q);
    const void *kernel = nullptr;
    const char *variant = nullptr;
    unsigned grid_x = 0;
    unsigned block_x = 0;
    if (window_size == 128 && topk_tokens == 128 && out_stride == 128) {
        kernel = reinterpret_cast<const void *>(&_kv_index_cat_kernel_w128_t128_s128);
        variant = "kv_index_cat_tl/w128_t128_s128";
        grid_x = static_cast<unsigned>((rows + 3) >> 2);
        block_x = 128;
    } else if (window_size == 512 && topk_tokens == 512 && out_stride == 640) {
        kernel = reinterpret_cast<const void *>(&_kv_index_cat_kernel_w512_t512_s640);
        variant = "kv_index_cat_tl/w512_t512_s640";
        grid_x = static_cast<unsigned>((rows + 3) >> 2);
        block_x = 128;
    } else if (window_size == 2048 && topk_tokens == 1024 && out_stride == 2176) {
        /* One CTA per row, 512 threads: 512*4 = 2048 swa columns, 256*4 = 1024 ca. */
        kernel = reinterpret_cast<const void *>(&_kv_index_cat_kernel_w2048_t1024_s2176);
        variant = "kv_index_cat_tl/w2048_t1024_s2176";
        grid_x = static_cast<unsigned>(rows);
        block_x = 512;
    } else {
        return failf(D41F_ERR_UNSUPPORTED,
                     "kv_index_cat: no CUDA kernel for variant (dtype=int32, window_size=%d, "
                     "topk_tokens=%d, out_stride=%d); bound variants are "
                     "{(int32, 128, 128, 128), (int32, 512, 512, 640), "
                     "(int32, 2048, 1024, 2176)}",
                     static_cast<int>(window_size), static_cast<int>(topk_tokens),
                     static_cast<int>(out_stride));
    }
    const int *swa_in = static_cast<const int *>(kv_index->data);
    const int *ca_in = static_cast<const int *>(kv_ca_index->data);
    int *swa_out = static_cast<int *>(kv_index_out->data);
    int *ca_out = static_cast<int *>(kv_ca_index_out->data);
    int32_t k = total_k;
    int32_t k_swa = total_k_swa;
    int32_t count = rows;
    void *args[] = {&ca_in, &ca_out, &swa_in, &swa_out, &k, &k_swa, &count};
    note_variant(variant);
    return launch(kernel, dim3(grid_x, 1, 1), dim3(block_x, 1, 1), args, stream);
}

/* --------------------------------------------------------------------- 4.3 */
int32_t d41f_seqlens_k_zos(d41f_tensor *seqlens_k, const d41f_tensor *seqlens_q,
                           const d41f_tensor *remap, const d41f_tensor *prev_num_accepted_tokens,
                           int32_t nextn, void *stream) {
    int32_t rc = require_i32(seqlens_k, "seqlens_k_zos: seqlens_k", 1);
    if (rc == D41F_OK) {
        rc = require_i32(seqlens_q, "seqlens_k_zos: seqlens_q", 1);
    }
    if (rc == D41F_OK) {
        rc = require_i32(remap, "seqlens_k_zos: remap", 1);
    }
    if (rc == D41F_OK) {
        rc = require_i32(prev_num_accepted_tokens, "seqlens_k_zos: prev_num_accepted_tokens", 1);
    }
    if (rc != D41F_OK) {
        return rc;
    }
    const int64_t n_seq = seqlens_k->shape[0];
    if (seqlens_q->shape[0] != n_seq || remap->shape[0] != n_seq) {
        return failf(D41F_ERR_SHAPE, "seqlens_k_zos: seqlens_q/remap must match seqlens_k");
    }
    if (nextn < 1) {
        return failf(D41F_ERR_INVALID, "seqlens_k_zos: nextn must be >= 1, got %d",
                     static_cast<int>(nextn));
    }
    const void *kernel = nullptr;
    const char *variant = nullptr;
    if (nextn == 1) {
        kernel = reinterpret_cast<const void *>(&_compute_seqlens_k_zos_kernel_nextn1);
        variant = "compute_seqlens_k_zos_tl/nextn1";
    } else if (nextn == 3) {
        kernel = reinterpret_cast<const void *>(&_compute_seqlens_k_zos_kernel_nextn3);
        variant = "compute_seqlens_k_zos_tl/nextn3";
    } else {
        return failf(D41F_ERR_UNSUPPORTED,
                     "seqlens_k_zos: no CUDA kernel for variant (nextn=%d); bound variants are "
                     "{nextn=1, nextn=3}",
                     static_cast<int>(nextn));
    }
    const int *prev = static_cast<const int *>(prev_num_accepted_tokens->data);
    const int *rm = static_cast<const int *>(remap->data);
    int *sk = static_cast<int *>(seqlens_k->data);
    const int *sq = static_cast<const int *>(seqlens_q->data);
    int32_t n_prev = static_cast<int32_t>(prev_num_accepted_tokens->shape[0]);
    int32_t n = static_cast<int32_t>(n_seq);
    void *args[] = {&prev, &rm, &sk, &sq, &n_prev, &n};
    note_variant(variant);
    return launch(kernel, dim3(static_cast<unsigned>((n + 127) >> 7), 1, 1), dim3(128, 1, 1),
                  args, stream);
}

/* --------------------------------------------------------------------- 4.6a */
int32_t d41f_load_kv_index(const d41f_tensor *kv_index_offset_len,
                           const d41f_tensor *flatten_block_tables, d41f_tensor *kv_index,
                           int32_t index_length, int32_t block_size, int32_t has_block_tables,
                           void *stream) {
    int32_t rc = require_i32(kv_index_offset_len, "load_kv_index: kv_index_offset_len", 2);
    if (rc == D41F_OK) {
        rc = require_i32(kv_index, "load_kv_index: kv_index", 2);
    }
    if (rc != D41F_OK) {
        return rc;
    }
    if (has_block_tables != 0 && has_block_tables != 1) {
        return failf(D41F_ERR_INVALID, "load_kv_index: has_block_tables must be 0 or 1, got %d",
                     static_cast<int>(has_block_tables));
    }
    if (has_block_tables) {
        rc = require_i32(flatten_block_tables, "load_kv_index: flatten_block_tables", 1);
        if (rc != D41F_OK) {
            return rc;
        }
        if (block_size <= 0) {
            return failf(D41F_ERR_INVALID,
                         "load_kv_index: has_block_tables requires block_size > 0");
        }
    }
    if (kv_index_offset_len->shape[1] != 2) {
        return failf(D41F_ERR_SHAPE, "load_kv_index: kv_index_offset_len must be (n,2)");
    }
    if (index_length <= 0 || kv_index->shape[1] != index_length) {
        return failf(D41F_ERR_SHAPE,
                     "load_kv_index: index_length %d does not match the kv_index width %lld",
                     static_cast<int>(index_length), static_cast<long long>(kv_index->shape[1]));
    }
    rc = check_count(kv_index, "load_kv_index: kv_index", kv_index_offset_len->shape[0]);
    if (rc != D41F_OK) {
        return rc;
    }
    if (block_size < 0) {
        return failf(D41F_ERR_INVALID, "load_kv_index: block_size must be >= 0, got %d",
                     static_cast<int>(block_size));
    }
    const int32_t n = static_cast<int32_t>(kv_index_offset_len->shape[0]);
    int *out = static_cast<int *>(kv_index->data);
    const int *offset_len = static_cast<const int *>(kv_index_offset_len->data);
    int32_t count = n;
    void *args[] = {&out, &offset_len, &count};
    if (has_block_tables == 0 && block_size == 0 && index_length == 1024) {
        note_variant("load_kv_index_tl/contig_bs0_len1024");
        return launch(reinterpret_cast<const void *>(&_load_kv_index_kernel_contig_bs0_len1024),
                      dim3(static_cast<unsigned>(n), 1, 1), dim3(128, 1, 1), args, stream);
    }
    if (has_block_tables == 0 && block_size == 64 && index_length == 1500) {
        note_variant("load_kv_index_tl/ring_bs64_len1500");
        return launch(reinterpret_cast<const void *>(&_load_kv_index_kernel_ring_bs64_len1500),
                      dim3(static_cast<unsigned>(n), 1, 1), dim3(128, 1, 1), args, stream);
    }
    if (has_block_tables == 1 && block_size == 64 && index_length == 1024) {
        const int *table = static_cast<const int *>(flatten_block_tables->data);
        int32_t num_blocks = static_cast<int32_t>(flatten_block_tables->shape[0]);
        void *bt_args[] = {&table, &out, &offset_len, &count, &num_blocks};
        note_variant("load_kv_index_tl/bt1_bs64_len1024");
        return launch(reinterpret_cast<const void *>(&_load_kv_index_kernel_bt1_bs64_len1024),
                      dim3(static_cast<unsigned>(n), 1, 1), dim3(128, 1, 1), bt_args, stream);
    }
    return failf(D41F_ERR_UNSUPPORTED,
                 "load_kv_index: no CUDA kernel for variant (index_length=%d, block_size=%d, "
                 "has_block_tables=%d); bound variants are {(1024,0,0), (1500,64,0), "
                 "(1024,64,1)}",
                 static_cast<int>(index_length), static_cast<int>(block_size),
                 static_cast<int>(has_block_tables));
}

/* --------------------------------------------------------------------- 4.6b */
int32_t d41f_dflash_get_input(
    const d41f_tensor *slot_mapping_swa, const d41f_tensor *positions, const d41f_tensor *ftp,
    const d41f_tensor *last_valid_offset, d41f_tensor *newx_slot_mapping_out,
    d41f_tensor *positions_out, d41f_tensor *input_ids_out, d41f_tensor *valid_token_mask_out,
    d41f_tensor *gate_force_random_out, d41f_tensor *kv_index_out, int32_t swa_block_size,
    int32_t padded_kv_len, int32_t has_valid_token_mask, int32_t has_gate_force_random,
    int32_t kv_len, int32_t window_size, void *stream) {
    int32_t rc = require_i32(slot_mapping_swa, "dflash_get_input: slot_mapping_swa", 1);
    if (rc == D41F_OK) {
        rc = require_i32(positions, "dflash_get_input: positions", 1);
    }
    if (rc == D41F_OK) {
        rc = require_i32(ftp, "dflash_get_input: ftp", 1);
    }
    if (rc == D41F_OK) {
        rc = require_i32(last_valid_offset, "dflash_get_input: last_valid_offset", 1);
    }
    if (rc == D41F_OK) {
        rc = require_i32(newx_slot_mapping_out, "dflash_get_input: newx_slot_mapping_out", 2);
    }
    if (rc == D41F_OK) {
        rc = require_i32(positions_out, "dflash_get_input: positions_out", 2);
    }
    if (rc == D41F_OK) {
        rc = require_i32(input_ids_out, "dflash_get_input: input_ids_out", 2);
    }
    if (rc == D41F_OK) {
        rc = require_i32(kv_index_out, "dflash_get_input: kv_index_out", 2);
    }
    if (rc != D41F_OK) {
        return rc;
    }
    if (has_valid_token_mask != 0 && has_valid_token_mask != 1) {
        return failf(D41F_ERR_INVALID,
                     "dflash_get_input: has_valid_token_mask must be 0 or 1, got %d",
                     static_cast<int>(has_valid_token_mask));
    }
    if (has_gate_force_random != 0 && has_gate_force_random != 1) {
        return failf(D41F_ERR_INVALID,
                     "dflash_get_input: has_gate_force_random must be 0 or 1, got %d",
                     static_cast<int>(has_gate_force_random));
    }
    if (has_valid_token_mask) {
        rc = require(valid_token_mask_out, "dflash_get_input: valid_token_mask_out", 2,
                     D41F_DTYPE_U8);
        if (rc != D41F_OK) {
            return rc;
        }
    }
    if (has_gate_force_random) {
        rc = require(gate_force_random_out, "dflash_get_input: gate_force_random_out", 2,
                     D41F_DTYPE_U8);
        if (rc != D41F_OK) {
            return rc;
        }
    }
    if (positions->shape[0] != slot_mapping_swa->shape[0]) {
        return failf(D41F_ERR_SHAPE,
                     "dflash_get_input: positions rows disagree with slot_mapping_swa");
    }
    if (last_valid_offset->shape[0] != ftp->shape[0]) {
        return failf(D41F_ERR_SHAPE, "dflash_get_input: last_valid_offset rows disagree with ftp");
    }
    const int64_t real_cnt = ftp->shape[0];
    const int64_t slots = newx_slot_mapping_out->shape[1];
    if (newx_slot_mapping_out->shape[0] != real_cnt) {
        return failf(D41F_ERR_SHAPE, "dflash_get_input: newx_slot_mapping_out rows must equal "
                                     "real_cnt %lld",
                     static_cast<long long>(real_cnt));
    }
    if (positions_out->shape[0] != real_cnt || positions_out->shape[1] != slots ||
        input_ids_out->shape[0] != real_cnt || input_ids_out->shape[1] != slots) {
        return failf(D41F_ERR_SHAPE,
                     "dflash_get_input: positions_out/input_ids_out must match "
                     "newx_slot_mapping_out [%lld,%lld]",
                     static_cast<long long>(real_cnt), static_cast<long long>(slots));
    }
    if (has_valid_token_mask &&
        (valid_token_mask_out->shape[0] != real_cnt || valid_token_mask_out->shape[1] != slots)) {
        return failf(D41F_ERR_SHAPE, "dflash_get_input: valid_token_mask_out shape mismatch");
    }
    if (has_gate_force_random &&
        (gate_force_random_out->shape[0] != real_cnt || gate_force_random_out->shape[1] != slots)) {
        return failf(D41F_ERR_SHAPE, "dflash_get_input: gate_force_random_out shape mismatch");
    }
    if (kv_index_out->shape[1] != padded_kv_len
        || kv_index_out->shape[0] != real_cnt * slots) {
        return failf(D41F_ERR_SHAPE,
                     "dflash_get_input: kv_index_out must be [%lld,%d]",
                     static_cast<long long>(real_cnt * slots), static_cast<int>(padded_kv_len));
    }
    if (swa_block_size <= 0 || padded_kv_len <= 0) {
        return failf(D41F_ERR_INVALID, "dflash_get_input: swa_block_size/padded_kv_len must be > 0");
    }
    if (kv_len < 0 || kv_len > padded_kv_len) {
        return failf(D41F_ERR_INVALID, "dflash_get_input: kv_len must be in [0,%d]",
                     static_cast<int>(padded_kv_len));
    }
    if (window_size < 0) {
        return failf(D41F_ERR_INVALID, "dflash_get_input: window_size must be >= 0");
    }
    const bool wants_masks = has_valid_token_mask != 0 && has_gate_force_random != 0;
    const bool no_masks = has_valid_token_mask == 0 && has_gate_force_random == 0;
    if (!((swa_block_size == 128 && padded_kv_len == 256 && no_masks) ||
          (swa_block_size == 64 && padded_kv_len == 512 && wants_masks))) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "dflash_get_input: no CUDA kernel for variant (swa_block_size=%d, "
                     "padded_kv_len=%d, has_valid_token_mask=%d, has_gate_force_random=%d); "
                     "bound variants are {(128,256,0,0), (64,512,1,1)}",
                     static_cast<int>(swa_block_size), static_cast<int>(padded_kv_len),
                     static_cast<int>(has_valid_token_mask),
                     static_cast<int>(has_gate_force_random));
    }
    const int *ftp_data = static_cast<const int *>(ftp->data);
    int *ids_out = static_cast<int *>(input_ids_out->data);
    int *kv_out = static_cast<int *>(kv_index_out->data);
    const int *offset = static_cast<const int *>(last_valid_offset->data);
    int *newx = static_cast<int *>(newx_slot_mapping_out->data);
    const int *pos = static_cast<const int *>(positions->data);
    int *pos_out = static_cast<int *>(positions_out->data);
    const int *slot = static_cast<const int *>(slot_mapping_swa->data);
    int32_t block_size = static_cast<int32_t>(slots);
    int32_t kv_rows = static_cast<int32_t>(kv_index_out->shape[0]);
    int32_t len = kv_len;
    int32_t reqs = static_cast<int32_t>(real_cnt);
    int32_t total_q = static_cast<int32_t>(slot_mapping_swa->shape[0]);
    int32_t window = window_size;
    dim3 grid(static_cast<unsigned>(real_cnt), static_cast<unsigned>(slots), 1);
    if (swa_block_size == 128) {
        note_variant("get_fused_dflash_get_input_tl/swa128_pad256_m0_g0");
        void *args[] = {&ftp_data,   &ids_out, &kv_out,  &offset,  &newx,
                        &pos,        &pos_out, &slot,    &block_size, &kv_rows,
                        &len,        &reqs,    &total_q, &window};
        return launch(reinterpret_cast<const void *>(&_dflash_m0_g0), grid, dim3(32, 1, 1), args,
                      stream);
    }
    note_variant("get_fused_dflash_get_input_tl/swa64_pad512_m1_g1");
    signed char *gate_out = static_cast<signed char *>(gate_force_random_out->data);
    signed char *mask_out = static_cast<signed char *>(valid_token_mask_out->data);
    void *args[] = {&ftp_data, &gate_out, &ids_out,  &kv_out,     &offset, &newx,
                    &pos,      &pos_out,  &slot,     &mask_out,   &block_size,
                    &kv_rows,  &len,      &reqs,     &total_q,    &window};
    return launch(reinterpret_cast<const void *>(&_dflash_m1_g1), grid, dim3(32, 1, 1), args,
                  stream);
}

}  // extern "C"
