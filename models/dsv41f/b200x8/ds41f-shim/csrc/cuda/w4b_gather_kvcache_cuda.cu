/* w4b_gather_kvcache_cuda.cu - CUDA binding for the "gather" and "kvcache"
 * groups.
 *
 * Binds the offline TileLang exports vendored under
 * models/dsv41f/b200x8/vendor/TileLang/kernels/w4bcd/ behind the seven C ABI entries:
 *
 *   d41f_gather                  <- gather_tl/bf16_i32_d128
 *   d41f_gather_engram_tokens_zos<- gather_engram_tokens_zos_tl/q4_ng3
 *   d41f_gather_input_ids_zos    <- gather_input_ids_zos_tl/q4
 *   d41f_load_paged_kv_cache     <- load_paged_kv_cache_tl/{bf16_bs64,
 *                                                          fp8cast_ue8m0_bs64,
 *                                                          mxue8m0_nocast_bs64}
 *   d41f_store_kv_cache          <- store_kv_cache_tl/{bf16_bs64,
 *                                                      fp8_ue8m0_bs64}
 *   d41f_select_state_slice      <- select_state_slice_tl/bs64_256_l32_d128
 *   d41f_load_state_to_cache     <- load_state_to_cache_tl/bs64_256_l32_d128
 *
 * Ten of the thirteen exported variants are bound; the three that are not are
 * rejected loudly (see the tail of this comment and the DES doc).
 *
 * Three rules govern this file, copied from csrc/cuda/w4a_idx_kv_cuda.cu.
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
 * 3. Grid/block come from `host_c_authoritative`, not from the parsed grid:
 *    every variant in this group has grid_confidence "low" (several kernels
 *    carry no __launch_bounds__ anchor in the host stack), so the raw launch
 *    stack in host.c is the only authority. All ten variants use 0 dynamic
 *    shared memory.
 *
 * The *factory* scalars of these kernels are baked into the device code (a
 * row width of 128 bf16 elements, a 64-page block, a group of 32 channels, a
 * 3-gram window, ...), so the variant is selected from the ABI scalars *and*
 * from the descriptor geometry the kernel hard-codes. A descriptor that the
 * bound variant cannot address is D41F_ERR_UNSUPPORTED naming the argument
 * tuple; it is never launched with a guessed stride.
 *
 * Unbound variants and why:
 *   - gather_tl/fp32_i64_d256: int64 INDEX. The ABI has no int64 dtype code
 *     and this entry's index descriptor
 *     is int32, so the kernel would read two int32 words per index.
 *   - load_paged_kv_cache_tl/fp4cast_e4m3_bs64 and store_kv_cache_tl/
 *     fp4_e4m3_bs64: the fp4 (e2m1) path packs two 4-bit elements per byte while
 *     `d41f_tensor::stride` counts elements, and upstream freezes the fp4 page
 *     strides at JIT time. The ABI entries reject fp4 descriptors; this TU does
 *     not include those kernels.
 *
 * The CUDA runtime is resolved at first launch with dlopen/dlsym instead of a
 * link-time -lcudart: the shim archive is also linked into test binaries built
 * without any CUDA library on the link line, and a missing runtime has to be a
 * reported D41F_ERR_BACKEND, not a link failure. Launches use cudaLaunchKernel
 * (no PDL attribute): the emitted bodies call
 * cudaGridDependencySynchronize/cudaTriggerProgrammaticLaunchCompletion, which
 * are no-ops for a kernel launched without programmatic stream serialization,
 * and the byte results are unaffected.
 *
 * Validation here is descriptor-level only (rank, dtype, layout, shape
 * agreement, the geometry each variant hard-codes, and the vector alignment the
 * emitted loads/stores need). The host oracle also validates *values* held in
 * the buffers (segment ranges, slot indices, remap entries, lookup indices); a
 * CUDA launch cannot read device buffers on the host, so those checks stay with
 * d41f_<op>_ref, exactly as documented for the earlier launchers.
 */

#include <cuda_runtime.h>
#include <dlfcn.h>

#include <cstdarg>
#include <cstdint>
#include <cstdio>

#include "d41f_abi.h"
#include "d41f_abi_w4b_gather.h"
#include "d41f_abi_w4b_kvcache.h"
#include "d41f_internal.h"

/* ------------------------------------------------------------------ kernels */
/* One include per bound variant. The factory symbol is the same in every
 * variant of one factory, so each include renames it to a variant-unique name. */

/* The vendored debug.h, which every generated kernel.cu includes, defines two
 * non-inline __device__ entities with external linkage. The two w4a_* launcher TUs
 * already rename them to their own names; this TU needs a third pair or the link
 * fails with duplicate symbols. The kernels never call them. */
#define debug_print_msg tl_w4b_gk_debug_print_msg
#define debug_print_buffer_value tl_w4b_gk_debug_print_buffer_value

#define _gather_kernel _w4b_gather_kernel_bf16_i32_d128
#include "../../../vendor/TileLang/kernels/w4bcd/gather_tl/bf16_i32_d128/kernel.cu"
#undef _gather_kernel

#define _gather_engram_tokens_zos_kernel _w4b_gather_engram_kernel_q4_ng3
#include "../../../vendor/TileLang/kernels/w4bcd/gather_engram_tokens_zos_tl/q4_ng3/kernel.cu"
#undef _gather_engram_tokens_zos_kernel

#define _gather_input_ids_zos_kernel _w4b_gather_input_ids_kernel_q4
#include "../../../vendor/TileLang/kernels/w4bcd/gather_input_ids_zos_tl/q4/kernel.cu"
#undef _gather_input_ids_zos_kernel

#define _load_paged_kv_cache_kernel _w4b_load_paged_kernel_bf16_bs64
#include "../../../vendor/TileLang/kernels/w4bcd/load_paged_kv_cache_tl/bf16_bs64/kernel.cu"
#undef _load_paged_kv_cache_kernel

#define _load_paged_kv_cache_kernel _w4b_load_paged_kernel_fp8cast_ue8m0_bs64
#include "../../../vendor/TileLang/kernels/w4bcd/load_paged_kv_cache_tl/fp8cast_ue8m0_bs64/kernel.cu"
#undef _load_paged_kv_cache_kernel

#define _load_paged_kv_cache_kernel _w4b_load_paged_kernel_mxue8m0_nocast_bs64
#include "../../../vendor/TileLang/kernels/w4bcd/load_paged_kv_cache_tl/mxue8m0_nocast_bs64/kernel.cu"
#undef _load_paged_kv_cache_kernel

#define _store_kv_cache_kernel _w4b_store_kernel_bf16_bs64
#include "../../../vendor/TileLang/kernels/w4bcd/store_kv_cache_tl/bf16_bs64/kernel.cu"
#undef _store_kv_cache_kernel

#define _store_kv_cache_kernel _w4b_store_kernel_fp8_ue8m0_bs64
#include "../../../vendor/TileLang/kernels/w4bcd/store_kv_cache_tl/fp8_ue8m0_bs64/kernel.cu"
#undef _store_kv_cache_kernel

#define _select_state_slice_kernel _w4b_select_state_kernel_bs64_256_l32_d128
#include "../../../vendor/TileLang/kernels/w4bcd/select_state_slice_tl/bs64_256_l32_d128/kernel.cu"
#undef _select_state_slice_kernel

#define _load_state_to_cache_kernel _w4b_load_state_kernel_bs64_256_l32_d128
#include "../../../vendor/TileLang/kernels/w4bcd/load_state_to_cache_tl/bs64_256_l32_d128/kernel.cu"
#undef _load_state_to_cache_kernel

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

/* cudaLaunchKernel / cudaGetLastError / cudaGetErrorString, resolved once per
 * process from the same handle. */
using LaunchFn = cudaError_t (*)(const void *, dim3, dim3, void **, size_t, cudaStream_t);
using GetLastErrorFn = cudaError_t (*)();
using GetErrorStringFn = const char *(*)(cudaError_t);

struct Runtime {
    LaunchFn launch = nullptr;
    GetLastErrorFn get_last_error = nullptr;
    GetErrorStringFn get_error_string = nullptr;
};

const Runtime &runtime() {
    static Runtime rt = []() -> Runtime {
        static const char *const names[] = {"libcudart.so.13", "libcudart.so.12",
                                           "libcudart.so", nullptr};
        Runtime resolved;
        for (int i = 0; names[i] != nullptr; ++i) {
            void *handle = dlopen(names[i], RTLD_NOW | RTLD_LOCAL);
            if (handle == nullptr) {
                continue;
            }
            resolved.launch = reinterpret_cast<LaunchFn>(dlsym(handle, "cudaLaunchKernel"));
            if (resolved.launch == nullptr) {
                continue;
            }
            resolved.get_last_error =
                reinterpret_cast<GetLastErrorFn>(dlsym(handle, "cudaGetLastError"));
            resolved.get_error_string =
                reinterpret_cast<GetErrorStringFn>(dlsym(handle, "cudaGetErrorString"));
            break;
        }
        return resolved;
    }();
    return rt;
}

/* Attribution state for the sticky-error case.
 *
 * An illegal-address fault is asynchronous: the launch that caused it returns
 * cudaSuccess, and the error only surfaces at the *next* CUDA call. Recording
 * the entry and variant of every launch lets the next call name the kernel that
 * actually faulted instead of blaming whatever allocation happened to run next.
 * The pre-launch cudaGetLastError() drains any pending error, so the post-launch
 * check reflects this launch only. */
struct LastLaunch {
    const char *entry = "";
    const char *variant = "";
};

LastLaunch &last_launch() {
    static thread_local LastLaunch state;
    return state;
}

const char *error_name(cudaError_t status) {
    const GetErrorStringFn fn = runtime().get_error_string;
    const char *name = fn != nullptr ? fn(status) : nullptr;
    return name != nullptr ? name : "unknown";
}

/* Launches one kernel and folds both error channels into one attributed
 * message:
 *   - an error already pending before the call belongs to the PREVIOUS launch
 *     (asynchronous fault), so it is reported against that entry/variant and
 *     this launch is not issued into a poisoned context;
 *   - a non-success launch status, or a non-success cudaGetLastError()
 *     immediately after the launch, belongs to this entry/variant.
 * Both map to D41F_ERR_BACKEND; the message carries entry, variant and the
 * numeric cudaError so a cascaded 700 can be traced to one kernel. */
int32_t launch(const char *entry, const char *variant, const void *kernel, dim3 grid, dim3 block,
               void **args, void *stream) {
    const Runtime &rt = runtime();
    if (rt.launch == nullptr) {
        return failf(D41F_ERR_BACKEND,
                     "w4b cuda: no CUDA runtime (cudaLaunchKernel) available; set "
                     "DS41F_WITH_CUDA_OPS only on a host with libcudart");
    }
    if (rt.get_last_error != nullptr) {
        const cudaError_t pending = rt.get_last_error();
        if (pending != cudaSuccess) {
            /* A CUDA context is sticky, so this pending error belongs to some
             * earlier launch, not to this call. The last launch recorded by this
             * translation unit is reported as a hint, not as a verdict: another
             * operator group may have launched after it. */
            const LastLaunch previous = last_launch();
            return failf(D41F_ERR_BACKEND,
                         "w4b cuda: %s (%s) not issued: a pre-existing launch left cudaError %d "
                         "(%s); last launch from this TU was %s (%s)",
                         entry, variant, static_cast<int>(pending), error_name(pending),
                         previous.entry, previous.variant);
        }
    }
    LastLaunch &state = last_launch();
    state.entry = entry;
    state.variant = variant;

    cudaError_t status = rt.launch(kernel, grid, block, args, 0, static_cast<cudaStream_t>(stream));
    if (status == cudaSuccess && rt.get_last_error != nullptr) {
        status = rt.get_last_error();
    }
    if (status != cudaSuccess) {
        return failf(D41F_ERR_BACKEND, "w4b cuda: %s (%s) launch failed: cudaError %d (%s)", entry,
                     variant, static_cast<int>(status), error_name(status));
    }
    return D41F_OK;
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
        return failf(D41F_ERR_UNSUPPORTED, "%s: dtype %d is not %d", role,
                     static_cast<int>(tensor->dtype), static_cast<int>(dtype));
    }
    if (tensor->data == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: data is null", role);
    }
    return D41F_OK;
}

int32_t require_i32(const d41f_tensor *tensor, const char *role, int32_t ndim) {
    return require_tensor(tensor, role, ndim, D41F_DTYPE_I32);
}

/* 1-D, contiguous (stride[0] == 1). */
int32_t require_flat(const d41f_tensor *tensor, const char *role, int32_t dtype) {
    const int32_t rc = require_tensor(tensor, role, 1, dtype);
    if (rc != D41F_OK) {
        return rc;
    }
    if (tensor->stride[0] != 1) {
        return failf(D41F_ERR_SHAPE, "%s: 1-D tensors must be contiguous, stride[0] is %lld", role,
                     static_cast<long long>(tensor->stride[0]));
    }
    return D41F_OK;
}

/* Row-major with an optional row pad: stride[1] == 1, stride[0] >= shape[1]. */
int32_t require_matrix(const d41f_tensor *tensor, const char *role, int32_t dtype) {
    const int32_t rc = require_tensor(tensor, role, 2, dtype);
    if (rc != D41F_OK) {
        return rc;
    }
    if (tensor->stride[1] != 1 || tensor->stride[0] < tensor->shape[1]) {
        return failf(D41F_ERR_SHAPE,
                     "%s: row-major layout required, got stride (%lld,%lld) for shape[1] %lld", role,
                     static_cast<long long>(tensor->stride[0]),
                     static_cast<long long>(tensor->stride[1]),
                     static_cast<long long>(tensor->shape[1]));
    }
    return D41F_OK;
}

/* Dense row-major: the device kernel bakes the row width in, so a row pad would
 * make it address the wrong row. */
int32_t require_dense_matrix(const d41f_tensor *tensor, const char *role, int32_t dtype) {
    const int32_t rc = require_matrix(tensor, role, dtype);
    if (rc != D41F_OK) {
        return rc;
    }
    if (tensor->stride[0] != tensor->shape[1]) {
        return failf(D41F_ERR_SHAPE,
                     "%s: the bound kernel bakes a dense row of %lld, got row stride %lld", role,
                     static_cast<long long>(tensor->shape[1]),
                     static_cast<long long>(tensor->stride[0]));
    }
    return D41F_OK;
}

/* The paged cache: [dim0, dim1, dim2] with an explicit page stride (stride[1])
 * and block stride (stride[0]); innermost axis dense. */
int32_t require_paged(const d41f_tensor *tensor, const char *role, int32_t dtype) {
    const int32_t rc = require_tensor(tensor, role, 3, dtype);
    if (rc != D41F_OK) {
        return rc;
    }
    if (tensor->stride[2] != 1) {
        return failf(D41F_ERR_SHAPE, "%s: innermost stride must be 1, got %lld", role,
                     static_cast<long long>(tensor->stride[2]));
    }
    if (tensor->stride[1] < tensor->shape[2]) {
        return failf(D41F_ERR_SHAPE,
                     "%s: page stride %lld is smaller than the page width %lld", role,
                     static_cast<long long>(tensor->stride[1]),
                     static_cast<long long>(tensor->shape[2]));
    }
    if (tensor->stride[0] < tensor->shape[1] * tensor->stride[1]) {
        return failf(D41F_ERR_SHAPE,
                     "%s: block stride %lld is smaller than dim1 * page stride %lld", role,
                     static_cast<long long>(tensor->stride[0]),
                     static_cast<long long>(tensor->shape[1] * tensor->stride[1]));
    }
    return D41F_OK;
}

int32_t require_paged_i32_strides(const d41f_tensor *tensor, const char *role, int32_t dtype) {
    const int32_t rc = require_paged(tensor, role, dtype);
    if (rc != D41F_OK) {
        return rc;
    }
    if (tensor->shape[0] > INT32_MAX || tensor->shape[1] > INT32_MAX ||
        tensor->shape[2] > INT32_MAX || tensor->stride[0] > INT32_MAX ||
        tensor->stride[1] > INT32_MAX) {
        return failf(D41F_ERR_UNSUPPORTED, "%s: geometry does not fit the kernel's int parameters",
                     role);
    }
    return D41F_OK;
}

bool aligned_to(const void *ptr, uint64_t bytes) {
    return ptr != nullptr && (reinterpret_cast<uintptr_t>(ptr) % bytes) == 0;
}

/* True when `stride` elements of `element_bytes` bytes keep `bytes` alignment. */
bool stride_aligned(int64_t stride, int64_t element_bytes, uint64_t bytes) {
    return (stride * element_bytes) % static_cast<int64_t>(bytes) == 0;
}

}  // namespace

/* Variant bookkeeping for the parity harnesses. This TU owns its own accessor
 * (the meta/decode launcher owns d41f_cuda_last_variant(), and its state is a
 * static thread_local there), so the naming follows the idx/kv TU.
 * d41f_cuda_ops_active is defined weakly here so a link that only pulls this
 * object still resolves it, while the strong definition in
 * w4a_meta_decode_cuda.cu wins whenever that object is linked too. */
static thread_local const char *g_last_variant = "";

static void note_variant(const char *name) { g_last_variant = name; }

extern "C" void d41f_cuda_ops_anchor_w4b_gather_kvcache(void) {}

extern "C" {

__attribute__((weak)) uint32_t d41f_cuda_ops_active(void) { return 1u; }

int32_t d41f_cuda_w4b_gather_kvcache_variant_count(void) { return 10; }

const char *d41f_cuda_w4b_gather_kvcache_last_variant(void) { return g_last_variant; }

}  // extern "C"

extern "C" {

/* ---------------------------------------------------------------- gather --- */
int32_t d41f_gather(const d41f_tensor *x, const d41f_tensor *index, d41f_tensor *y, int32_t d,
                    int32_t threads, void *stream) {
    int32_t rc = require_matrix(x, "gather: x", D41F_DTYPE_U8);
    if (rc == D41F_OK) {
        rc = require_flat(index, "gather: index", D41F_DTYPE_I32);
    }
    if (rc == D41F_OK) {
        rc = require_matrix(y, "gather: y", D41F_DTYPE_U8);
    }
    if (rc != D41F_OK) {
        return rc;
    }
    if (d < 1) {
        return failf(D41F_ERR_INVALID, "gather: d must be >= 1, got %d", static_cast<int>(d));
    }
    if (threads < 32 || threads > 1024 || (threads % 32) != 0) {
        return failf(D41F_ERR_INVALID,
                     "gather: threads %d must be a multiple of 32 inside [32,1024]",
                     static_cast<int>(threads));
    }
    if (x->shape[1] != d || y->shape[1] != d) {
        return failf(D41F_ERR_SHAPE,
                     "gather: d %d disagrees with x->shape[1] %lld / y->shape[1] %lld",
                     static_cast<int>(d), static_cast<long long>(x->shape[1]),
                     static_cast<long long>(y->shape[1]));
    }
    const int64_t n = x->shape[0];
    const int64_t m = index->shape[0];
    if (y->shape[0] != m) {
        return failf(D41F_ERR_SHAPE, "gather: y has %lld rows, index has %lld",
                     static_cast<long long>(y->shape[0]), static_cast<long long>(m));
    }

    /* The only exported i32-index variant is gather_tl/bf16_i32_d128: 128 bf16
     * elements per row, a row stride baked at 128 elements, 16 rows per CTA and
     * a 16-byte vector copy. It moves bytes (16-byte vector loads/stores plus a
     * bf16-zero, i.e. zero-byte, fill), so it is exactly a 256-byte byte gather:
     * the element type of the payload is irrelevant. Any other d (or a padded
     * row) is not addressable by the emitted code. */
    if (d != 256 || x->stride[0] != 256 || y->stride[0] != 256) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "gather: no CUDA kernel for variant (dtype=u8, d=%d bytes, x_stride=%lld, "
                     "y_stride=%lld, index=int32, threads=%d); bound variants are "
                     "{gather_tl/bf16_i32_d128 used as a 256-byte packed row copy: d=256, "
                     "x_stride=256, y_stride=256}; gather_tl/fp32_i64_d256 is not bound (int64 "
                     "index, the ABI has no int64 dtype code)",
                     static_cast<int>(d), static_cast<long long>(x->stride[0]),
                     static_cast<long long>(y->stride[0]), static_cast<int>(threads));
    }
    if (!aligned_to(x->data, 16) || !aligned_to(y->data, 16)) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "gather: the bound kernel moves 16-byte vectors, so x and y must be "
                     "16-byte aligned");
    }
    if (n > INT32_MAX || m > INT32_MAX) {
        return failf(D41F_ERR_UNSUPPORTED, "gather: %lld rows do not fit the kernel's int",
                     static_cast<long long>(m > n ? m : n));
    }

    const int *index_data = static_cast<const int *>(index->data);
    const void *x_data = x->data;
    void *y_data = y->data;
    int32_t m32 = static_cast<int32_t>(m);
    int32_t n32 = static_cast<int32_t>(n);
    void *args[] = {&index_data, &x_data, &y_data, &m32, &n32};
    note_variant("gather_tl/bf16_i32_d128");
    return launch("d41f_gather", "gather_tl/bf16_i32_d128",
                  reinterpret_cast<const void *>(&_w4b_gather_kernel_bf16_i32_d128),
                  dim3(static_cast<unsigned>((m + 15) >> 4), 1, 1), dim3(256, 1, 1), args, stream);
}

/* ---------------------------------------------------- gather engram (ZOS) --- */
int32_t d41f_gather_engram_tokens_zos(
    const d41f_tensor *win_compressed, const d41f_tensor *curr_fresh,
    const d41f_tensor *prev_sampled_token_ids, const d41f_tensor *prev_predict_token_ids,
    const d41f_tensor *prev_num_accepted_tokens, const d41f_tensor *remap,
    const d41f_tensor *lookup_table, const d41f_tensor *seqlens_q,
    const d41f_tensor *cu_seqlens_q, d41f_tensor *out_ngram_token_ids, int32_t max_seqlen_q,
    int32_t max_ngram_size, int32_t engram_compressed_pad_token, int32_t image_sentinel,
    void *stream) {
    const char *entry = "gather_engram_tokens_zos";
    int32_t rc = require_matrix(win_compressed, "gather_engram_tokens_zos: win_compressed",
                                D41F_DTYPE_I32);
    if (rc == D41F_OK) {
        rc = require_matrix(curr_fresh, "gather_engram_tokens_zos: curr_fresh", D41F_DTYPE_I32);
    }
    if (rc == D41F_OK) {
        rc = require_tensor(prev_sampled_token_ids,
                            "gather_engram_tokens_zos: prev_sampled_token_ids", 1, D41F_DTYPE_I32);
    }
    if (rc == D41F_OK) {
        rc = require_tensor(prev_predict_token_ids,
                            "gather_engram_tokens_zos: prev_predict_token_ids", 2, D41F_DTYPE_I32);
    }
    if (rc == D41F_OK) {
        rc = require_tensor(prev_num_accepted_tokens,
                            "gather_engram_tokens_zos: prev_num_accepted_tokens", 1,
                            D41F_DTYPE_I32);
    }
    if (rc == D41F_OK) {
        rc = require_flat(remap, "gather_engram_tokens_zos: remap", D41F_DTYPE_I32);
    }
    if (rc == D41F_OK) {
        rc = require_flat(lookup_table, "gather_engram_tokens_zos: lookup_table", D41F_DTYPE_I32);
    }
    if (rc == D41F_OK) {
        rc = require_flat(seqlens_q, "gather_engram_tokens_zos: seqlens_q", D41F_DTYPE_I32);
    }
    if (rc == D41F_OK) {
        rc = require_flat(cu_seqlens_q, "gather_engram_tokens_zos: cu_seqlens_q", D41F_DTYPE_I32);
    }
    if (rc == D41F_OK) {
        rc = require_matrix(out_ngram_token_ids, "gather_engram_tokens_zos: out_ngram_token_ids",
                            D41F_DTYPE_I32);
    }
    if (rc != D41F_OK) {
        return rc;
    }

    if (max_seqlen_q < 1) {
        return failf(D41F_ERR_INVALID, "%s: max_seqlen_q must be >= 1, got %d", entry,
                     static_cast<int>(max_seqlen_q));
    }
    if (max_ngram_size < 1) {
        return failf(D41F_ERR_INVALID, "%s: max_ngram_size must be >= 1, got %d", entry,
                     static_cast<int>(max_ngram_size));
    }
    const int32_t nextn = static_cast<int32_t>(max_seqlen_q) - 1;
    const int64_t window_size = static_cast<int64_t>(nextn) + static_cast<int64_t>(max_ngram_size) -
                                1;
    if (window_size > static_cast<int64_t>(INT32_MAX)) {
        return failf(D41F_ERR_INVALID, "%s: window_size %lld does not fit in int32", entry,
                     static_cast<long long>(window_size));
    }

    const int64_t n_seq = win_compressed->shape[0];
    if (curr_fresh->shape[0] != n_seq || remap->shape[0] != n_seq ||
        seqlens_q->shape[0] != n_seq || cu_seqlens_q->shape[0] != n_seq) {
        return failf(D41F_ERR_SHAPE,
                     "%s: curr_fresh/remap/seqlens_q/cu_seqlens_q row counts %lld/%lld/%lld/%lld "
                     "disagree with win_compressed %lld",
                     entry, static_cast<long long>(curr_fresh->shape[0]),
                     static_cast<long long>(remap->shape[0]),
                     static_cast<long long>(seqlens_q->shape[0]),
                     static_cast<long long>(cu_seqlens_q->shape[0]),
                     static_cast<long long>(n_seq));
    }
    if (win_compressed->shape[1] != window_size) {
        return failf(D41F_ERR_SHAPE,
                     "%s: win_compressed is %lld wide, window_size = nextn + max_ngram_size - 1 "
                     "= %lld",
                     entry, static_cast<long long>(win_compressed->shape[1]),
                     static_cast<long long>(window_size));
    }
    if (curr_fresh->shape[1] != static_cast<int64_t>(max_seqlen_q)) {
        return failf(D41F_ERR_SHAPE, "%s: curr_fresh is %lld wide, max_seqlen_q is %d", entry,
                     static_cast<long long>(curr_fresh->shape[1]),
                     static_cast<int>(max_seqlen_q));
    }
    const int64_t n_prev_seq = prev_sampled_token_ids->shape[0];
    if (prev_num_accepted_tokens->shape[0] != n_prev_seq ||
        prev_predict_token_ids->shape[0] != n_prev_seq) {
        return failf(D41F_ERR_SHAPE,
                     "%s: prev_n_seq %lld disagrees across prev_sampled/prev_predict/"
                     "prev_num_accepted (%lld/%lld)",
                     entry, static_cast<long long>(n_prev_seq),
                     static_cast<long long>(prev_predict_token_ids->shape[0]),
                     static_cast<long long>(prev_num_accepted_tokens->shape[0]));
    }
    if (prev_predict_token_ids->shape[1] != static_cast<int64_t>(nextn)) {
        return failf(D41F_ERR_SHAPE, "%s: prev_predict_token_ids is %lld wide, nextn is %d", entry,
                     static_cast<long long>(prev_predict_token_ids->shape[1]),
                     static_cast<int>(nextn));
    }
    if (out_ngram_token_ids->shape[1] != static_cast<int64_t>(max_ngram_size)) {
        return failf(D41F_ERR_SHAPE, "%s: out_ngram_token_ids is %lld wide, max_ngram_size is %d",
                     entry, static_cast<long long>(out_ngram_token_ids->shape[1]),
                     static_cast<int>(max_ngram_size));
    }
    const int64_t total_q = out_ngram_token_ids->shape[0];
    const int64_t vocab = lookup_table->shape[0];

    /* The exported variant has max_seqlen_q=4, max_ngram_size=3, pad=128 and
     * sentinel=-100 compiled in, and bakes the resulting row widths
     * (win = 5, fresh = 4, predict = 3, out = 3) into its address arithmetic. */
    if (max_seqlen_q != 4 || max_ngram_size != 3 || engram_compressed_pad_token != 128 ||
        image_sentinel != -100 || win_compressed->stride[0] != window_size ||
        curr_fresh->stride[0] != static_cast<int64_t>(max_seqlen_q) ||
        prev_predict_token_ids->stride[0] != static_cast<int64_t>(nextn) ||
        out_ngram_token_ids->stride[0] != static_cast<int64_t>(max_ngram_size)) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "%s: no CUDA kernel for variant (max_seqlen_q=%d, max_ngram_size=%d, "
                     "pad_token=%d, image_sentinel=%d, win_stride=%lld, fresh_stride=%lld, "
                     "predict_stride=%lld, out_stride=%lld); bound variants are "
                     "{gather_engram_tokens_zos_tl/q4_ng3: max_seqlen_q=4, max_ngram_size=3, "
                     "pad_token=128, image_sentinel=-100, win_stride=5, fresh_stride=4, "
                     "predict_stride=3, out_stride=3}",
                     entry, static_cast<int>(max_seqlen_q), static_cast<int>(max_ngram_size),
                     static_cast<int>(engram_compressed_pad_token),
                     static_cast<int>(image_sentinel),
                     static_cast<long long>(win_compressed->stride[0]),
                     static_cast<long long>(curr_fresh->stride[0]),
                     static_cast<long long>(prev_predict_token_ids->stride[0]),
                     static_cast<long long>(out_ngram_token_ids->stride[0]));
    }
    if (n_seq > INT32_MAX || n_prev_seq > INT32_MAX || total_q > INT32_MAX || vocab > INT32_MAX) {
        return failf(D41F_ERR_UNSUPPORTED, "%s: geometry does not fit the kernel's int parameters",
                     entry);
    }

    const int *cu_data = static_cast<const int *>(cu_seqlens_q->data);
    const int *fresh_data = static_cast<const int *>(curr_fresh->data);
    const int *lookup_data = static_cast<const int *>(lookup_table->data);
    int *out_data = static_cast<int *>(out_ngram_token_ids->data);
    const int *nacc_data = static_cast<const int *>(prev_num_accepted_tokens->data);
    const int *predict_data = static_cast<const int *>(prev_predict_token_ids->data);
    const int *sampled_data = static_cast<const int *>(prev_sampled_token_ids->data);
    const int *remap_data = static_cast<const int *>(remap->data);
    const int *seqlens_data = static_cast<const int *>(seqlens_q->data);
    const int *win_data = static_cast<const int *>(win_compressed->data);
    int32_t n_seq32 = static_cast<int32_t>(n_seq);
    int32_t n_prev32 = static_cast<int32_t>(n_prev_seq);
    int32_t total_q32 = static_cast<int32_t>(total_q);
    int32_t vocab32 = static_cast<int32_t>(vocab);
    void *args[] = {&cu_data,     &fresh_data,  &lookup_data, &out_data,    &nacc_data,
                    &predict_data, &sampled_data, &remap_data,  &seqlens_data, &win_data,
                    &n_seq32,     &n_prev32,     &total_q32,   &vocab32};
    note_variant("gather_engram_tokens_zos_tl/q4_ng3");
    return launch("d41f_gather_engram_tokens_zos", "gather_engram_tokens_zos_tl/q4_ng3",
                  reinterpret_cast<const void *>(&_w4b_gather_engram_kernel_q4_ng3),
                  dim3(static_cast<unsigned>(n_seq), 1, 1), dim3(32, 1, 1), args, stream);
}

/* ------------------------------------------------- gather input ids (ZOS) --- */
int32_t d41f_gather_input_ids_zos(const d41f_tensor *fresh_tokens,
                                  const d41f_tensor *prev_sampled_token_ids,
                                  const d41f_tensor *prev_predict_token_ids,
                                  const d41f_tensor *remap, const d41f_tensor *seqlens_q,
                                  const d41f_tensor *cu_seqlens_q, d41f_tensor *out_input_ids,
                                  int32_t max_seqlen_q, void *stream) {
    const char *entry = "gather_input_ids_zos";
    int32_t rc = require_matrix(fresh_tokens, "gather_input_ids_zos: fresh_tokens",
                                D41F_DTYPE_I32);
    if (rc == D41F_OK) {
        rc = require_tensor(prev_sampled_token_ids,
                            "gather_input_ids_zos: prev_sampled_token_ids", 1, D41F_DTYPE_I32);
    }
    if (rc == D41F_OK) {
        rc = require_tensor(prev_predict_token_ids,
                            "gather_input_ids_zos: prev_predict_token_ids", 2, D41F_DTYPE_I32);
    }
    if (rc == D41F_OK) {
        rc = require_flat(remap, "gather_input_ids_zos: remap", D41F_DTYPE_I32);
    }
    if (rc == D41F_OK) {
        rc = require_flat(seqlens_q, "gather_input_ids_zos: seqlens_q", D41F_DTYPE_I32);
    }
    if (rc == D41F_OK) {
        rc = require_flat(cu_seqlens_q, "gather_input_ids_zos: cu_seqlens_q", D41F_DTYPE_I32);
    }
    if (rc == D41F_OK) {
        rc = require_flat(out_input_ids, "gather_input_ids_zos: out_input_ids", D41F_DTYPE_I32);
    }
    if (rc != D41F_OK) {
        return rc;
    }

    if (max_seqlen_q < 1) {
        return failf(D41F_ERR_INVALID, "%s: max_seqlen_q must be >= 1, got %d", entry,
                     static_cast<int>(max_seqlen_q));
    }
    const int32_t nextn = static_cast<int32_t>(max_seqlen_q) - 1;

    const int64_t n_seq = fresh_tokens->shape[0];
    if (remap->shape[0] != n_seq || seqlens_q->shape[0] != n_seq ||
        cu_seqlens_q->shape[0] != n_seq) {
        return failf(D41F_ERR_SHAPE,
                     "%s: remap/seqlens_q/cu_seqlens_q row counts %lld/%lld/%lld disagree with "
                     "fresh_tokens %lld",
                     entry, static_cast<long long>(remap->shape[0]),
                     static_cast<long long>(seqlens_q->shape[0]),
                     static_cast<long long>(cu_seqlens_q->shape[0]),
                     static_cast<long long>(n_seq));
    }
    if (fresh_tokens->shape[1] != static_cast<int64_t>(max_seqlen_q)) {
        return failf(D41F_ERR_SHAPE, "%s: fresh_tokens is %lld wide, max_seqlen_q is %d", entry,
                     static_cast<long long>(fresh_tokens->shape[1]),
                     static_cast<int>(max_seqlen_q));
    }
    const int64_t n_prev_seq = prev_sampled_token_ids->shape[0];
    if (prev_predict_token_ids->shape[0] != n_prev_seq) {
        return failf(D41F_ERR_SHAPE,
                     "%s: prev_n_seq %lld disagrees between prev_sampled and prev_predict (%lld)",
                     entry, static_cast<long long>(n_prev_seq),
                     static_cast<long long>(prev_predict_token_ids->shape[0]));
    }
    if (prev_predict_token_ids->shape[1] != static_cast<int64_t>(nextn)) {
        return failf(D41F_ERR_SHAPE, "%s: prev_predict_token_ids is %lld wide, nextn is %d", entry,
                     static_cast<long long>(prev_predict_token_ids->shape[1]),
                     static_cast<int>(nextn));
    }
    const int64_t total_q = out_input_ids->shape[0];

    /* The exported variant has max_seqlen_q=4 compiled in and bakes the fresh
     * row width (4) and the predict row width (nextn = 3). */
    if (max_seqlen_q != 4 || fresh_tokens->stride[0] != static_cast<int64_t>(max_seqlen_q) ||
        prev_predict_token_ids->stride[0] != static_cast<int64_t>(nextn)) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "%s: no CUDA kernel for variant (max_seqlen_q=%d, fresh_stride=%lld, "
                     "predict_stride=%lld); bound variants are {gather_input_ids_zos_tl/q4: "
                     "max_seqlen_q=4, fresh_stride=4, predict_stride=3}",
                     entry, static_cast<int>(max_seqlen_q),
                     static_cast<long long>(fresh_tokens->stride[0]),
                     static_cast<long long>(prev_predict_token_ids->stride[0]));
    }
    if (n_seq > INT32_MAX || n_prev_seq > INT32_MAX || total_q > INT32_MAX) {
        return failf(D41F_ERR_UNSUPPORTED, "%s: geometry does not fit the kernel's int parameters",
                     entry);
    }

    const int *cu_data = static_cast<const int *>(cu_seqlens_q->data);
    const int *fresh_data = static_cast<const int *>(fresh_tokens->data);
    int *out_data = static_cast<int *>(out_input_ids->data);
    const int *predict_data = static_cast<const int *>(prev_predict_token_ids->data);
    const int *sampled_data = static_cast<const int *>(prev_sampled_token_ids->data);
    const int *remap_data = static_cast<const int *>(remap->data);
    const int *seqlens_data = static_cast<const int *>(seqlens_q->data);
    int32_t n_seq32 = static_cast<int32_t>(n_seq);
    int32_t n_prev32 = static_cast<int32_t>(n_prev_seq);
    int32_t total_q32 = static_cast<int32_t>(total_q);
    void *args[] = {&cu_data,   &fresh_data,  &out_data,    &predict_data, &sampled_data,
                    &remap_data, &seqlens_data, &n_seq32,   &n_prev32,     &total_q32};
    note_variant("gather_input_ids_zos_tl/q4");
    return launch("d41f_gather_input_ids_zos", "gather_input_ids_zos_tl/q4",
                  reinterpret_cast<const void *>(&_w4b_gather_input_ids_kernel_q4),
                  dim3(static_cast<unsigned>(n_seq), 1, 1), dim3(128, 1, 1), args, stream);
}

/* ------------------------------------------------------ load paged kv cache */
int32_t d41f_load_paged_kv_cache(const d41f_tensor *load_segments, d41f_tensor *kv,
                                 d41f_tensor *kv_sf, const d41f_tensor *kv_cache_value,
                                 const d41f_tensor *kv_cache_sf, int32_t block_size,
                                 int32_t mode, int32_t sf_format, int32_t group_size,
                                 void *stream) {
    const char *entry = "load_paged_kv_cache";
    int32_t rc = D41F_OK;
    if (mode < D41F_KVCACHE_LOAD_BF16 || mode > D41F_KVCACHE_LOAD_DEQUANT) {
        return failf(D41F_ERR_INVALID, "%s: mode %d is not one of %d..%d", entry,
                     static_cast<int>(mode), static_cast<int>(D41F_KVCACHE_LOAD_BF16),
                     static_cast<int>(D41F_KVCACHE_LOAD_DEQUANT));
    }
    if (sf_format < D41F_KVCACHE_SF_UE8M0 || sf_format > D41F_KVCACHE_SF_FP32) {
        return failf(D41F_ERR_INVALID, "%s: sf_format %d is not one of %d..%d", entry,
                     static_cast<int>(sf_format), static_cast<int>(D41F_KVCACHE_SF_UE8M0),
                     static_cast<int>(D41F_KVCACHE_SF_FP32));
    }
    if (block_size <= 0) {
        return failf(D41F_ERR_INVALID, "%s: block_size must be positive, got %d", entry,
                     static_cast<int>(block_size));
    }
    if (group_size < 0) {
        return failf(D41F_ERR_INVALID, "%s: group_size %d must be non-negative", entry,
                     static_cast<int>(group_size));
    }

    rc = require_i32(load_segments, "load_paged_kv_cache: load_segments", 2);
    if (rc != D41F_OK) {
        return rc;
    }
    if (load_segments->shape[1] != 4) {
        return failf(D41F_ERR_SHAPE,
                     "%s: load_segments must be [n,4], got [%lld,%lld]", entry,
                     static_cast<long long>(load_segments->shape[0]),
                     static_cast<long long>(load_segments->shape[1]));
    }
    if (load_segments->stride[0] != 4 || load_segments->stride[1] != 1) {
        return failf(D41F_ERR_SHAPE, "%s: load_segments must be dense [n,4]", entry);
    }
    if (kv_cache_value == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: kv_cache_value is null", entry);
    }
    if (kv_cache_value->dtype == D41F_DTYPE_FP4) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "%s: fp4 (e2m1) caches pack two elements per byte and are out of scope for "
                     "this group",
                     entry);
    }

    /* The mode fixes the cache element type and the output element type, exactly
     * as d41f_load_paged_kv_cache_ref spells it out. */
    int32_t value_dtype = D41F_DTYPE_BF16;
    if (mode == D41F_KVCACHE_LOAD_DEQUANT) {
        if (kv_cache_value->dtype != D41F_DTYPE_FP8_E4M3) {
            return failf(D41F_ERR_UNSUPPORTED,
                         "%s: mode DEQUANT needs an fp8_e4m3 value cache, got dtype %d", entry,
                         static_cast<int>(kv_cache_value->dtype));
        }
        value_dtype = D41F_DTYPE_FP8_E4M3;
    } else if (mode == D41F_KVCACHE_LOAD_INDEX) {
        value_dtype = kv_cache_value->dtype;
        if (value_dtype != D41F_DTYPE_U8 && value_dtype != D41F_DTYPE_FP8_E4M3 &&
            value_dtype != D41F_DTYPE_FP8_E5M2) {
            return failf(D41F_ERR_UNSUPPORTED, "%s: mode INDEX cannot copy dtype %d caches", entry,
                         static_cast<int>(value_dtype));
        }
    }
    rc = require_paged_i32_strides(kv_cache_value, "load_paged_kv_cache: kv_cache_value",
                                   value_dtype);
    if (rc != D41F_OK) {
        return rc;
    }
    const int32_t out_dtype = mode == D41F_KVCACHE_LOAD_INDEX ? value_dtype : D41F_DTYPE_BF16;
    rc = require_dense_matrix(kv, "load_paged_kv_cache: kv", out_dtype);
    if (rc != D41F_OK) {
        return rc;
    }

    const int64_t total_k = kv->shape[0];
    const int64_t num_blocks = kv_cache_value->shape[0];
    const int64_t value_dim = kv_cache_value->shape[2];
    if (kv_cache_value->shape[1] != static_cast<int64_t>(block_size)) {
        return failf(D41F_ERR_SHAPE,
                     "%s: block_size %d does not match the page count %lld", entry,
                     static_cast<int>(block_size),
                     static_cast<long long>(kv_cache_value->shape[1]));
    }
    if (kv->shape[1] != value_dim) {
        return failf(D41F_ERR_SHAPE, "%s: kv has %lld columns, the cache page has %lld", entry,
                     static_cast<long long>(kv->shape[1]),
                     static_cast<long long>(value_dim));
    }

    /* Scale descriptors: DEQUANT interprets them, INDEX copies one page row of
     * them, BF16 never touches them. */
    int64_t sf_dim = 0;
    int64_t valid_groups = 0;
    if (mode == D41F_KVCACHE_LOAD_DEQUANT) {
        if (group_size <= 0) {
            return failf(D41F_ERR_INVALID,
                         "%s: mode DEQUANT needs a positive group_size, got %d", entry,
                         static_cast<int>(group_size));
        }
        if (value_dim % group_size != 0) {
            return failf(D41F_ERR_SHAPE,
                         "%s: value_dim %lld is not a multiple of group_size %d", entry,
                         static_cast<long long>(value_dim), static_cast<int>(group_size));
        }
        valid_groups = value_dim / group_size;
        const int32_t expected_sf_dtype = sf_format == D41F_KVCACHE_SF_UE8M0
                                              ? D41F_DTYPE_U8
                                              : sf_format == D41F_KVCACHE_SF_E4M3
                                                    ? D41F_DTYPE_FP8_E4M3
                                                    : D41F_DTYPE_F32;
        rc = require_paged_i32_strides(kv_cache_sf, "load_paged_kv_cache: kv_cache_sf",
                                       expected_sf_dtype);
        if (rc != D41F_OK) {
            return rc;
        }
        sf_dim = kv_cache_sf->shape[2];
        if (sf_dim < valid_groups) {
            return failf(D41F_ERR_SHAPE,
                         "%s: kv_cache_sf holds %lld scales per page, value_dim/group_size is %lld",
                         entry, static_cast<long long>(sf_dim),
                         static_cast<long long>(valid_groups));
        }
        if (kv_cache_sf->shape[0] != num_blocks ||
            kv_cache_sf->shape[1] != static_cast<int64_t>(block_size)) {
            return failf(D41F_ERR_SHAPE, "%s: kv_cache_sf must match the value cache block grid",
                         entry);
        }
        if (kv_sf != nullptr) {
            rc = require_tensor(kv_sf, "load_paged_kv_cache: kv_sf", 2, D41F_DTYPE_BF16);
            if (rc != D41F_OK) {
                return rc;
            }
        }
    } else if (mode == D41F_KVCACHE_LOAD_INDEX) {
        if (kv_cache_sf == nullptr) {
            return failf(D41F_ERR_INVALID, "%s: mode INDEX reads kv_cache_sf, it is null", entry);
        }
        rc = require_paged_i32_strides(kv_cache_sf, "load_paged_kv_cache: kv_cache_sf",
                                       kv_cache_sf->dtype);
        if (rc != D41F_OK) {
            return rc;
        }
        if (kv_cache_sf->shape[0] != num_blocks ||
            kv_cache_sf->shape[1] != static_cast<int64_t>(block_size)) {
            return failf(D41F_ERR_SHAPE, "%s: kv_cache_sf must match the value cache block grid",
                         entry);
        }
        sf_dim = kv_cache_sf->shape[2];
        if (kv_sf == nullptr) {
            return failf(D41F_ERR_INVALID, "%s: mode INDEX writes kv_sf, it is null", entry);
        }
        if (kv_sf->dtype != kv_cache_sf->dtype) {
            return failf(D41F_ERR_UNSUPPORTED,
                         "%s: kv_sf dtype %d does not match the cache scale dtype %d", entry,
                         static_cast<int>(kv_sf->dtype), static_cast<int>(kv_cache_sf->dtype));
        }
        if (kv_sf->ndim == 2) {
            rc = require_dense_matrix(kv_sf, "load_paged_kv_cache: kv_sf", kv_cache_sf->dtype);
            if (rc != D41F_OK) {
                return rc;
            }
            if (kv_sf->shape[0] != total_k || kv_sf->shape[1] != sf_dim) {
                return failf(D41F_ERR_SHAPE, "%s: kv_sf must be [%lld,%lld], got [%lld,%lld]",
                             entry, static_cast<long long>(total_k),
                             static_cast<long long>(sf_dim),
                             static_cast<long long>(kv_sf->shape[0]),
                             static_cast<long long>(kv_sf->shape[1]));
            }
        } else if (sf_dim == 1) {
            rc = require_flat(kv_sf, "load_paged_kv_cache: kv_sf", kv_cache_sf->dtype);
            if (rc != D41F_OK) {
                return rc;
            }
            if (kv_sf->shape[0] != total_k) {
                return failf(D41F_ERR_SHAPE, "%s: kv_sf must have %lld elements, got %lld", entry,
                             static_cast<long long>(total_k),
                             static_cast<long long>(kv_sf->shape[0]));
            }
        } else {
            return failf(D41F_ERR_SHAPE,
                         "%s: kv_sf must be 2-D [total_k,%lld] when the scale row has more than "
                         "one element, got ndim %d",
                         entry, static_cast<long long>(sf_dim), static_cast<int>(kv_sf->ndim));
        }
    } else if (kv_sf != nullptr) {
        rc = require_tensor(kv_sf, "load_paged_kv_cache: kv_sf", 2, D41F_DTYPE_BF16);
        if (rc != D41F_OK) {
            return rc;
        }
    }

    if (total_k > INT32_MAX || num_blocks > INT32_MAX) {
        return failf(D41F_ERR_UNSUPPORTED, "%s: geometry does not fit the kernel's int parameters",
                     entry);
    }

    const int *segments = static_cast<const int *>(load_segments->data);
    int32_t num_segments = static_cast<int32_t>(load_segments->shape[0]);
    const int64_t value_element = value_dtype == D41F_DTYPE_BF16 ? 2 : 1;
    const int64_t value_page_stride = kv_cache_value->stride[1];
    const int64_t value_block_stride = kv_cache_value->stride[0];
    const int64_t sf_element = mode == D41F_KVCACHE_LOAD_INDEX && kv_cache_sf != nullptr
                                   ? (kv_cache_sf->dtype == D41F_DTYPE_I32 ? 4 : 1)
                                   : 1;
    const int64_t sf_page_stride = kv_cache_sf != nullptr ? kv_cache_sf->stride[1] : 0;
    const int64_t sf_block_stride = kv_cache_sf != nullptr ? kv_cache_sf->stride[0] : 0;

    const void *kernel = nullptr;
    const char *variant = nullptr;
    unsigned grid_y = 1;
    int32_t stride_sf = 0;
    int32_t stride_sf_block = 0;
    int32_t stride_value = static_cast<int32_t>(value_page_stride);
    int32_t stride_value_block = static_cast<int32_t>(value_block_stride);

    if (mode == D41F_KVCACHE_LOAD_BF16) {
        /* grid (num_segments, 8): each CTA covers 8 of the 64 pages, 32 threads
         * per page and 4 bf16 elements per thread -> a 128-element page row. */
        if (block_size != 64 || value_dim != 128 || kv->stride[0] != 128 ||
            value_page_stride > INT32_MAX || value_block_stride > INT32_MAX ||
            !aligned_to(kv_cache_value->data, 8) || !aligned_to(kv->data, 8) ||
            !stride_aligned(value_page_stride, value_element, 8) ||
            !stride_aligned(value_block_stride, value_element, 8)) {
            return failf(D41F_ERR_UNSUPPORTED,
                         "%s: no CUDA kernel for variant (mode=BF16, block_size=%d, value_dim=%lld, "
                         "kv_width=%lld, kv_row_stride=%lld, page_stride=%lld, block_stride=%lld); "
                         "bound variants are {load_paged_kv_cache_tl/bf16_bs64: block_size=64, "
                         "value_dim=128 bf16, packed kv row 128, 8-byte-aligned page/block strides}",
                         entry, static_cast<int>(block_size), static_cast<long long>(value_dim),
                         static_cast<long long>(kv->shape[1]),
                         static_cast<long long>(kv->stride[0]),
                         static_cast<long long>(value_page_stride),
                         static_cast<long long>(value_block_stride));
        }
        kernel = reinterpret_cast<const void *>(&_w4b_load_paged_kernel_bf16_bs64);
        variant = "load_paged_kv_cache_tl/bf16_bs64";
        grid_y = 8;
    } else if (mode == D41F_KVCACHE_LOAD_DEQUANT) {
        /* grid (num_segments, 2): 32 pages per CTA, 32 threads x 16 fp8 values
         * per page -> a 512-value row, one ue8m0 scale per 32 channels. */
        if (block_size != 64 || value_dim != 512 || group_size != 32 ||
            sf_format != D41F_KVCACHE_SF_UE8M0 || valid_groups != 16 || sf_dim < 16 ||
            kv->stride[0] != 512 || !aligned_to(kv_cache_value->data, 16) ||
            !aligned_to(kv_cache_sf->data, 1) || !aligned_to(kv->data, 32) ||
            !stride_aligned(value_page_stride, 1, 16) ||
            !stride_aligned(value_block_stride, 1, 16) || sf_page_stride > INT32_MAX ||
            sf_block_stride > INT32_MAX) {
            return failf(D41F_ERR_UNSUPPORTED,
                         "%s: no CUDA kernel for variant (mode=DEQUANT, block_size=%d, "
                         "value_dim=%lld, group_size=%d, sf_format=%d, sf_dim=%lld, kv_width=%lld, "
                         "kv_row_stride=%lld); bound variants are "
                         "{load_paged_kv_cache_tl/fp8cast_ue8m0_bs64: block_size=64, "
                         "value_dim=512 fp8_e4m3, group_size=32, sf_format=UE8M0, sf_dim>=16, "
                         "packed kv row 512 bf16}",
                         entry, static_cast<int>(block_size), static_cast<long long>(value_dim),
                         static_cast<int>(group_size), static_cast<int>(sf_format),
                         static_cast<long long>(sf_dim), static_cast<long long>(kv->shape[1]),
                         static_cast<long long>(kv->stride[0]));
        }
        kernel = reinterpret_cast<const void *>(&_w4b_load_paged_kernel_fp8cast_ue8m0_bs64);
        variant = "load_paged_kv_cache_tl/fp8cast_ue8m0_bs64";
        grid_y = 2;
        stride_sf = static_cast<int32_t>(sf_page_stride);
        stride_sf_block = static_cast<int32_t>(sf_block_stride);
    } else {
        /* grid (num_segments, 1): 64 pages per CTA, 4 threads x 32 bytes per
         * page -> a 128-byte row, and one int32 scale word per page. */
        if (block_size != 64 || value_dim != 128 || kv->stride[0] != 128 || sf_dim != 1 ||
            kv_cache_sf->dtype != D41F_DTYPE_I32 || kv_sf->dtype != D41F_DTYPE_I32 ||
            !aligned_to(kv_cache_value->data, 32) || !aligned_to(kv->data, 32) ||
            !aligned_to(kv_cache_sf->data, 4) ||
            !stride_aligned(value_page_stride, 1, 32) ||
            !stride_aligned(value_block_stride, 1, 32) || sf_page_stride > INT32_MAX ||
            sf_block_stride > INT32_MAX) {
            return failf(D41F_ERR_UNSUPPORTED,
                         "%s: no CUDA kernel for variant (mode=INDEX, block_size=%d, value_dim=%lld, "
                         "value_dtype=%d, sf_dtype=%d, sf_dim=%lld, kv_width=%lld); bound variants "
                         "are {load_paged_kv_cache_tl/mxue8m0_nocast_bs64: block_size=64, "
                         "value_dim=128 one-byte values, int32 scale row of 1 word, packed kv row "
                         "128 bytes, 32-byte-aligned page/block strides}",
                         entry, static_cast<int>(block_size), static_cast<long long>(value_dim),
                         static_cast<int>(value_dtype), static_cast<int>(kv_cache_sf->dtype),
                         static_cast<long long>(sf_dim), static_cast<long long>(kv->shape[1]));
        }
        kernel = reinterpret_cast<const void *>(&_w4b_load_paged_kernel_mxue8m0_nocast_bs64);
        variant = "load_paged_kv_cache_tl/mxue8m0_nocast_bs64";
        stride_sf = static_cast<int32_t>(sf_page_stride);
        stride_sf_block = static_cast<int32_t>(sf_block_stride);
    }

    void *kv_data = kv->data;
    const void *value_data = kv_cache_value->data;
    const void *sf_data = kv_cache_sf != nullptr ? kv_cache_sf->data : nullptr;
    void *kv_sf_data = kv_sf != nullptr ? kv_sf->data : nullptr;
    note_variant(variant);
    if (mode == D41F_KVCACHE_LOAD_BF16) {
        void *args[] = {&kv_data, &value_data, &segments, &num_segments, &stride_value,
                        &stride_value_block};
        return launch("d41f_load_paged_kv_cache", variant, kernel,
                      dim3(static_cast<unsigned>(num_segments), grid_y, 1), dim3(256, 1, 1), args,
                      stream);
    }
    if (mode == D41F_KVCACHE_LOAD_DEQUANT) {
        void *args[] = {&kv_data,     &sf_data,       &value_data,        &segments,
                        &num_segments, &stride_sf,    &stride_sf_block,   &stride_value,
                        &stride_value_block};
        return launch("d41f_load_paged_kv_cache", variant, kernel,
                      dim3(static_cast<unsigned>(num_segments), grid_y, 1), dim3(256, 1, 1), args,
                      stream);
    }
    void *args[] = {&kv_data,     &sf_data,     &value_data,      &kv_sf_data,      &segments,
                    &num_segments, &stride_sf,  &stride_sf_block, &stride_value,    &stride_value_block};
    return launch("d41f_load_paged_kv_cache", variant, kernel,
                  dim3(static_cast<unsigned>(num_segments), grid_y, 1), dim3(256, 1, 1), args,
                  stream);
}

/* ---------------------------------------------------------- store kv cache -- */
int32_t d41f_store_kv_cache(const d41f_tensor *kv, d41f_tensor *kv_cache_value,
                            d41f_tensor *kv_cache_sf, const d41f_tensor *slot_mapping,
                            int32_t block_size, int32_t mode, int32_t sf_format,
                            int32_t group_size, void *stream) {
    const char *entry = "store_kv_cache";
    if (mode < D41F_KVCACHE_STORE_BF16 || mode > D41F_KVCACHE_STORE_FP8) {
        return failf(D41F_ERR_INVALID, "%s: mode %d is not one of %d..%d", entry,
                     static_cast<int>(mode), static_cast<int>(D41F_KVCACHE_STORE_BF16),
                     static_cast<int>(D41F_KVCACHE_STORE_FP8));
    }
    if (sf_format < D41F_KVCACHE_SF_UE8M0 || sf_format > D41F_KVCACHE_SF_FP32) {
        return failf(D41F_ERR_INVALID, "%s: sf_format %d is not one of %d..%d", entry,
                     static_cast<int>(sf_format), static_cast<int>(D41F_KVCACHE_SF_UE8M0),
                     static_cast<int>(D41F_KVCACHE_SF_FP32));
    }
    if (block_size <= 0) {
        return failf(D41F_ERR_INVALID, "%s: block_size must be positive, got %d", entry,
                     static_cast<int>(block_size));
    }
    if (mode == D41F_KVCACHE_STORE_FP8) {
        if (sf_format == D41F_KVCACHE_SF_E4M3) {
            return failf(D41F_ERR_UNSUPPORTED,
                         "%s: sf_format e4m3 only exists on the fp4 path upstream (store_kv_cache "
                         "asserts it), this entry never emits it",
                         entry);
        }
        if (group_size <= 0) {
            return failf(D41F_ERR_INVALID, "%s: group_size must be positive, got %d", entry,
                         static_cast<int>(group_size));
        }
    }

    int32_t rc = require_matrix(kv, "store_kv_cache: kv", D41F_DTYPE_BF16);
    if (rc != D41F_OK) {
        return rc;
    }
    const int64_t n = kv->shape[0];
    const int64_t input_dim = kv->shape[1];

    rc = require_flat(slot_mapping, "store_kv_cache: slot_mapping", D41F_DTYPE_I32);
    if (rc != D41F_OK) {
        return rc;
    }
    if (slot_mapping->shape[0] != n) {
        return failf(D41F_ERR_SHAPE,
                     "%s: slot_mapping has %lld entries, kv has %lld rows", entry,
                     static_cast<long long>(slot_mapping->shape[0]), static_cast<long long>(n));
    }

    const int32_t value_dtype = mode == D41F_KVCACHE_STORE_FP8 ? D41F_DTYPE_FP8_E4M3
                                                                : D41F_DTYPE_BF16;
    if (kv_cache_value == nullptr || kv_cache_value->dtype == D41F_DTYPE_FP4) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "%s: fp4 (e2m1) caches pack two elements per byte and are out of scope for "
                     "this group",
                     entry);
    }
    rc = require_paged_i32_strides(kv_cache_value, "store_kv_cache: kv_cache_value", value_dtype);
    if (rc != D41F_OK) {
        return rc;
    }
    const int64_t num_blocks = kv_cache_value->shape[0];
    if (kv_cache_value->shape[1] != static_cast<int64_t>(block_size)) {
        return failf(D41F_ERR_SHAPE, "%s: block_size %d does not match the page count %lld", entry,
                     static_cast<int>(block_size),
                     static_cast<long long>(kv_cache_value->shape[1]));
    }
    if (kv_cache_value->shape[2] != input_dim) {
        return failf(D41F_ERR_SHAPE,
                     "%s: the cache page holds %lld values, kv has %lld columns", entry,
                     static_cast<long long>(kv_cache_value->shape[2]),
                     static_cast<long long>(input_dim));
    }

    int64_t valid_groups = 0;
    int64_t sf_dim = 0;
    if (mode == D41F_KVCACHE_STORE_FP8) {
        if (input_dim % group_size != 0) {
            return failf(D41F_ERR_SHAPE,
                         "%s: input_dim %lld is not a multiple of group_size %d", entry,
                         static_cast<long long>(input_dim), static_cast<int>(group_size));
        }
        valid_groups = input_dim / group_size;
        const int32_t expected_sf_dtype = sf_format == D41F_KVCACHE_SF_UE8M0 ? D41F_DTYPE_U8
                                                                            : D41F_DTYPE_F32;
        if (kv_cache_sf == nullptr) {
            return failf(D41F_ERR_INVALID, "%s: mode FP8 writes kv_cache_sf, it is null", entry);
        }
        rc = require_paged_i32_strides(kv_cache_sf, "store_kv_cache: kv_cache_sf",
                                       expected_sf_dtype);
        if (rc != D41F_OK) {
            return rc;
        }
        if (kv_cache_sf->shape[0] != num_blocks ||
            kv_cache_sf->shape[1] != static_cast<int64_t>(block_size)) {
            return failf(D41F_ERR_SHAPE, "%s: kv_cache_sf must match the value cache block grid",
                         entry);
        }
        sf_dim = kv_cache_sf->shape[2];
        if (sf_dim < valid_groups) {
            return failf(D41F_ERR_SHAPE,
                         "%s: kv_cache_sf holds %lld scales per page, input_dim/group_size is %lld",
                         entry, static_cast<long long>(sf_dim),
                         static_cast<long long>(valid_groups));
        }
    } else if (kv_cache_sf != nullptr) {
        rc = require_paged(kv_cache_sf, "store_kv_cache: kv_cache_sf", D41F_DTYPE_BF16);
        if (rc != D41F_OK) {
            return rc;
        }
    }

    if (n > INT32_MAX || num_blocks > INT32_MAX) {
        return failf(D41F_ERR_UNSUPPORTED, "%s: geometry does not fit the kernel's int parameters",
                     entry);
    }

    const void *kv_data = kv->data;
    void *value_data = kv_cache_value->data;
    void *sf_data = kv_cache_sf != nullptr ? kv_cache_sf->data : nullptr;
    const int *slots = static_cast<const int *>(slot_mapping->data);
    int32_t n32 = static_cast<int32_t>(n);
    int32_t num_blocks32 = static_cast<int32_t>(num_blocks);
    const int64_t value_page_stride = kv_cache_value->stride[1];
    const int64_t value_block_stride = kv_cache_value->stride[0];
    const int64_t sf_page_stride = kv_cache_sf != nullptr ? kv_cache_sf->stride[1] : 0;
    const int64_t sf_block_stride = kv_cache_sf != nullptr ? kv_cache_sf->stride[0] : 0;
    int32_t stride_value = static_cast<int32_t>(value_page_stride);
    int32_t stride_value_block = static_cast<int32_t>(value_block_stride);

    if (mode == D41F_KVCACHE_STORE_BF16) {
        /* grid ceildiv(n,32): 32 rows per CTA, 8 threads per row and 16 bf16
         * elements per thread -> a 128-element row. */
        if (block_size != 64 || input_dim != 128 || kv->stride[0] > INT32_MAX ||
            value_page_stride > INT32_MAX || value_block_stride > INT32_MAX ||
            !aligned_to(kv->data, 32) || !aligned_to(kv_cache_value->data, 32) ||
            !stride_aligned(kv->stride[0], 2, 32) ||
            !stride_aligned(value_page_stride, 2, 32) ||
            !stride_aligned(value_block_stride, 2, 32)) {
            return failf(D41F_ERR_UNSUPPORTED,
                         "%s: no CUDA kernel for variant (mode=BF16, block_size=%d, input_dim=%lld, "
                         "kv_row_stride=%lld, page_stride=%lld, block_stride=%lld); bound variants "
                         "are {store_kv_cache_tl/bf16_bs64: block_size=64, input_dim=128 bf16, "
                         "32-byte-aligned kv row and page/block strides}",
                         entry, static_cast<int>(block_size), static_cast<long long>(input_dim),
                         static_cast<long long>(kv->stride[0]),
                         static_cast<long long>(value_page_stride),
                         static_cast<long long>(value_block_stride));
        }
        int32_t stride_kv = static_cast<int32_t>(kv->stride[0]);
        void *args[] = {&kv_data, &value_data, &slots, &n32, &stride_kv, &stride_value,
                        &stride_value_block};
        note_variant("store_kv_cache_tl/bf16_bs64");
        return launch("d41f_store_kv_cache", "store_kv_cache_tl/bf16_bs64",
                      reinterpret_cast<const void *>(&_w4b_store_kernel_bf16_bs64),
                      dim3(static_cast<unsigned>((n + 31) >> 5), 1, 1), dim3(256, 1, 1), args,
                      stream);
    }

    /* grid ceildiv(n,8): 8 rows per CTA, 16 threads per row and 32 channels per
     * thread-group -> a 512-element row, one ue8m0 scale per 32 channels. */
    if (block_size != 64 || input_dim != 512 || group_size != 32 ||
        sf_format != D41F_KVCACHE_SF_UE8M0 || valid_groups != 16 || sf_dim != 16 ||
        kv->stride[0] != 512 || value_page_stride > INT32_MAX ||
        value_block_stride > INT32_MAX || sf_page_stride > INT32_MAX ||
        sf_block_stride > INT32_MAX || !aligned_to(kv->data, 32) ||
        !aligned_to(kv_cache_value->data, 16) ||
        !aligned_to(kv_cache_sf->data, 1) ||
        !stride_aligned(value_page_stride, 1, 16) ||
        !stride_aligned(value_block_stride, 1, 16)) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "%s: no CUDA kernel for variant (mode=FP8, block_size=%d, input_dim=%lld, "
                     "group_size=%d, sf_format=%d, sf_dim=%lld, kv_row_stride=%lld); bound "
                     "variants are {store_kv_cache_tl/fp8_ue8m0_bs64: block_size=64, input_dim=512 "
                     "bf16 packed row, group_size=32, sf_format=UE8M0, sf_dim=16}",
                     entry, static_cast<int>(block_size), static_cast<long long>(input_dim),
                     static_cast<int>(group_size), static_cast<int>(sf_format),
                     static_cast<long long>(sf_dim), static_cast<long long>(kv->stride[0]));
    }
    int32_t stride_sf = static_cast<int32_t>(sf_page_stride);
    int32_t stride_sf_block = static_cast<int32_t>(sf_block_stride);
    void *args[] = {&kv_data,   &sf_data,          &value_data,        &slots,
                    &n32,       &num_blocks32,     &stride_sf,         &stride_sf_block,
                    &stride_value, &stride_value_block};
    note_variant("store_kv_cache_tl/fp8_ue8m0_bs64");
    return launch("d41f_store_kv_cache", "store_kv_cache_tl/fp8_ue8m0_bs64",
                  reinterpret_cast<const void *>(&_w4b_store_kernel_fp8_ue8m0_bs64),
                  dim3(static_cast<unsigned>((n + 7) >> 3), 1, 1), dim3(64, 1, 1), args, stream);
}

/* -------------------------------------------------------- select state slice */
/* Shared gate for the two state_cache entries: dtype 6 (raw bytes), 3-D, an
 * explicit layer and token stride, no overlap. */
static int32_t require_state_tensor(const d41f_tensor *tensor, const char *role,
                                    int64_t dim0, int64_t dim1, int64_t dim2) {
    const int32_t rc = require_tensor(tensor, role, 3, D41F_DTYPE_U8);
    if (rc != D41F_OK) {
        return rc;
    }
    if (tensor->shape[0] != dim0 || tensor->shape[1] != dim1 || tensor->shape[2] != dim2) {
        return failf(D41F_ERR_SHAPE, "%s: expected [%lld,%lld,%lld], got [%lld,%lld,%lld]", role,
                     static_cast<long long>(dim0), static_cast<long long>(dim1),
                     static_cast<long long>(dim2), static_cast<long long>(tensor->shape[0]),
                     static_cast<long long>(tensor->shape[1]),
                     static_cast<long long>(tensor->shape[2]));
    }
    if (tensor->stride[2] != 1) {
        return failf(D41F_ERR_SHAPE, "%s: innermost stride must be 1, got %lld", role,
                     static_cast<long long>(tensor->stride[2]));
    }
    if (tensor->stride[1] < dim2) {
        return failf(D41F_ERR_SHAPE,
                     "%s: token stride %lld is smaller than feature_dim %lld", role,
                     static_cast<long long>(tensor->stride[1]), static_cast<long long>(dim2));
    }
    if (tensor->stride[0] < dim1 * tensor->stride[1]) {
        return failf(D41F_ERR_SHAPE,
                     "%s: layer stride %lld is smaller than block_size * token stride %lld", role,
                     static_cast<long long>(tensor->stride[0]),
                     static_cast<long long>(dim1 * tensor->stride[1]));
    }
    return D41F_OK;
}

int32_t d41f_select_state_slice(d41f_tensor *state_tensor, const d41f_tensor *state_cache,
                                int32_t num_layers, int32_t block_size_inference,
                                int32_t block_size_kvstore, int32_t feature_dim,
                                int32_t last_hit_position, void *stream) {
    const char *entry = "select_state_slice";
    if (num_layers <= 0 || block_size_inference <= 0 || block_size_kvstore <= 0 ||
        feature_dim <= 0) {
        return failf(D41F_ERR_INVALID,
                     "%s: num_layers/block_size_inference/block_size_kvstore/feature_dim must be "
                     "positive, got %d/%d/%d/%d",
                     entry, static_cast<int>(num_layers), static_cast<int>(block_size_inference),
                     static_cast<int>(block_size_kvstore), static_cast<int>(feature_dim));
    }
    int32_t rc = require_state_tensor(state_tensor, "select_state_slice: state_tensor", num_layers,
                                     block_size_inference, feature_dim);
    if (rc == D41F_OK) {
        rc = require_state_tensor(state_cache, "select_state_slice: state_cache", num_layers,
                                  block_size_kvstore, feature_dim);
    }
    if (rc != D41F_OK) {
        return rc;
    }
    if (state_tensor->stride[0] > INT32_MAX || state_tensor->stride[1] > INT32_MAX ||
        state_cache->stride[0] > INT32_MAX || state_cache->stride[1] > INT32_MAX) {
        return failf(D41F_ERR_UNSUPPORTED, "%s: strides do not fit the kernel's int parameters",
                     entry);
    }
    /* The exported variant compiles the four factory numbers in: the ring masks
     * are 63 and 255 and one CTA is one (layer, token) pair with feature_dim
     * lanes. */
    if (num_layers != 32 || block_size_inference != 256 || block_size_kvstore != 64 ||
        feature_dim != 128) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "%s: no CUDA kernel for variant (num_layers=%d, block_size_inference=%d, "
                     "block_size_kvstore=%d, feature_dim=%d); bound variants are "
                     "{select_state_slice_tl/bs64_256_l32_d128: num_layers=32, "
                     "block_size_inference=256, block_size_kvstore=64, feature_dim=128}",
                     entry, static_cast<int>(num_layers), static_cast<int>(block_size_inference),
                     static_cast<int>(block_size_kvstore), static_cast<int>(feature_dim));
    }

    const void *cache_data = state_cache->data;
    void *tensor_data = state_tensor->data;
    int32_t cache_layer = static_cast<int32_t>(state_cache->stride[0]);
    int32_t cache_token = static_cast<int32_t>(state_cache->stride[1]);
    int32_t tensor_layer = static_cast<int32_t>(state_tensor->stride[0]);
    int32_t tensor_token = static_cast<int32_t>(state_tensor->stride[1]);
    int32_t hit = last_hit_position;
    void *args[] = {&cache_data, &tensor_data, &cache_layer, &cache_token, &hit, &tensor_layer,
                    &tensor_token};
    note_variant("select_state_slice_tl/bs64_256_l32_d128");
    return launch("d41f_select_state_slice", "select_state_slice_tl/bs64_256_l32_d128",
                  reinterpret_cast<const void *>(&_w4b_select_state_kernel_bs64_256_l32_d128),
                  dim3(static_cast<unsigned>(num_layers),
                       static_cast<unsigned>(block_size_inference), 1),
                  dim3(128, 1, 1), args, stream);
}

/* ------------------------------------------------------ load state to cache */
int32_t d41f_load_state_to_cache(const d41f_tensor *state_tensor, d41f_tensor *state_cache,
                                 int32_t num_layers, int32_t block_size_inference,
                                 int32_t block_size_kvstore, int32_t feature_dim,
                                 int32_t last_hit_position, void *stream) {
    const char *entry = "load_state_to_cache";
    if (num_layers <= 0 || block_size_inference <= 0 || block_size_kvstore <= 0 ||
        feature_dim <= 0) {
        return failf(D41F_ERR_INVALID,
                     "%s: num_layers/block_size_inference/block_size_kvstore/feature_dim must be "
                     "positive, got %d/%d/%d/%d",
                     entry, static_cast<int>(num_layers), static_cast<int>(block_size_inference),
                     static_cast<int>(block_size_kvstore), static_cast<int>(feature_dim));
    }
    int32_t rc = require_state_tensor(state_tensor, "load_state_to_cache: state_tensor", num_layers,
                                      block_size_inference, feature_dim);
    if (rc == D41F_OK) {
        rc = require_state_tensor(state_cache, "load_state_to_cache: state_cache", num_layers,
                                  block_size_kvstore, feature_dim);
    }
    if (rc != D41F_OK) {
        return rc;
    }
    if (num_layers != 32 || block_size_inference != 256 || block_size_kvstore != 64 ||
        feature_dim != 128) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "%s: no CUDA kernel for variant (num_layers=%d, block_size_inference=%d, "
                     "block_size_kvstore=%d, feature_dim=%d); bound variants are "
                     "{load_state_to_cache_tl/bs64_256_l32_d128: num_layers=32, "
                     "block_size_inference=256, block_size_kvstore=64, feature_dim=128}",
                     entry, static_cast<int>(num_layers), static_cast<int>(block_size_inference),
                     static_cast<int>(block_size_kvstore), static_cast<int>(feature_dim));
    }
    /* uint2 accesses: 16 tokens per CTA, 16 threads per token, 8 bytes each. */
    if (state_tensor->stride[0] > INT32_MAX || state_tensor->stride[1] > INT32_MAX ||
        state_cache->stride[0] > INT32_MAX || state_cache->stride[1] > INT32_MAX ||
        !aligned_to(state_tensor->data, 8) || !aligned_to(state_cache->data, 8) ||
        !stride_aligned(state_tensor->stride[0], 1, 8) ||
        !stride_aligned(state_tensor->stride[1], 1, 8) ||
        !stride_aligned(state_cache->stride[0], 1, 8) ||
        !stride_aligned(state_cache->stride[1], 1, 8)) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "%s: the bound kernel moves 8-byte vectors, so both tensors need 8-byte "
                     "aligned data and layer/token strides",
                     entry);
    }
    const int64_t total = static_cast<int64_t>(block_size_inference) * feature_dim;
    const int64_t tile = 2048; /* threads(256) * gcd(8, feature_dim=128) */
    const int64_t token_tiles = (total + tile - 1) / tile;

    void *cache_data = state_cache->data;
    const void *tensor_data = state_tensor->data;
    int32_t cache_layer = static_cast<int32_t>(state_cache->stride[0]);
    int32_t cache_token = static_cast<int32_t>(state_cache->stride[1]);
    int32_t tensor_layer = static_cast<int32_t>(state_tensor->stride[0]);
    int32_t tensor_token = static_cast<int32_t>(state_tensor->stride[1]);
    int32_t hit = last_hit_position;
    void *args[] = {&cache_data, &tensor_data, &cache_layer, &cache_token, &hit, &tensor_layer,
                    &tensor_token};
    note_variant("load_state_to_cache_tl/bs64_256_l32_d128");
    return launch("d41f_load_state_to_cache", "load_state_to_cache_tl/bs64_256_l32_d128",
                  reinterpret_cast<const void *>(&_w4b_load_state_kernel_bs64_256_l32_d128),
                  dim3(static_cast<unsigned>(num_layers), static_cast<unsigned>(token_tiles), 1),
                  dim3(256, 1, 1), args, stream);
}

}  // extern "C"
