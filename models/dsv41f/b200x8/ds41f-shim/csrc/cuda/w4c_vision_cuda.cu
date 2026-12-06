/* w4c_vision_cuda.cu - CUDA binding for the "vision" group.
 *
 * Binds six offline TileLang exports behind the C ABI entries: the four
 * variants of the first export (vendor/TileLang/kernels/w4bcd/) plus the two
 * variants the V4.1 vision tower actually calls (vendor/TileLang/kernels/w5v/):
 *
 *   d41f_vision_replace_input_embeds <- replace_input_embeds_tl/h4096
 *                                       replace_input_embeds_tl/h5120
 *   d41f_vision_rgb_pad_to_patches   <- rgb_pad_to_patches_tl/p14
 *   d41f_vision_batch_downsample     <- batch_downsample_tl/r2_d128_ds0 (concat)
 *                                       batch_downsample_tl/r2_d128_ds1 (pool)
 *                                       batch_downsample_tl/r3_d1024_ds0_bf16
 *                                         (concat, the V4.1 geometry:
 *                                          1024*3*3 -> aligner Linear(9216, 5120))
 *
 * Six variants are bound. The three rules of csrc/cuda/w4b_gather_kvcache_cuda.cu
 * are copied verbatim:
 *
 * 1. The generated kernel.cu is included as-is; only the factory symbol is
 *    renamed with a macro (the replace_input_embeds and batch_downsample
 *    variants each export one factory name, so every include needs its own).
 *
 * 2. Argument order is the variant's manifest `kernels[0].params_cu_order`
 *    (outputs first), never the order we would like.
 *
 * 3. Grid/block/smem come from the raw launch stack in host.c, never from the
 *    parsed grid (the w4bcd manifests record grid_confidence "low"). The six rows
 *    live in one table (kVisionLaunches) that the non-GPU geometry gate in
 *    src/w4c_vision.rs checks against host.c line by line.
 *
 * The factory constants of these kernels are baked into the device code:
 *
 *   - replace_input_embeds: hidden = 4096 (row stride, 2048-element half-row
 *     tiles of the 256-bit copy) or 5120 (row stride, 1024-element tiles of a
 *     128-bit copy);
 *   - rgb_pad_to_patches: patch_size = 14 (14 x 14 x 3 = 588 elements per CTA,
 *     196 per channel);
 *   - batch_downsample: (downsample_ratio, dim) = (2, 128) or (3, 1024); the
 *     d x d window is unrolled and the row stride is baked in, so the key has
 *     to match exactly.
 *
 * A descriptor those variants cannot address is D41F_ERR_UNSUPPORTED naming the
 * argument tuple; no kernel is ever launched with a guessed stride.
 *
 * NOTE on the fp32 feature dtype of `d41f_vision_batch_downsample`: the header
 * allows the sink/feature dtype to be f32 or bf16 because the host oracle does,
 * but every exported variant declares `const bfloat16_t* images_feature`, so an
 * f32 feature descriptor is rejected here with D41F_ERR_UNSUPPORTED. Likewise
 * every (ratio, dim, do_downsample) triple outside the three bound ones.
 *
 * Validation is descriptor-level only (rank, dtype, layout, the geometry each
 * variant hard-codes, and the alignment the emitted vector copies need). The
 * host oracle also validates values held in the buffers (the canonical
 * image-token prefix, the pad-id table, the per-image byte counts, the downsp
 * prefix). A CUDA launch cannot read device buffers on the host, so those checks
 * stay with d41f_<op>_ref, exactly as in the earlier launcher TUs.
 *
 * Device error attribution (the fix for an earlier unattributed sticky error):
 * every launch goes through `launch()`, which calls cudaGetLastError() right
 * after the launch and, on a non-success code, records
 * "entry=<name> variant=<name> cuda=<code>" in d41f_internal_set_error and
 * returns D41F_ERR_BACKEND. A launch that the runtime rejected is therefore
 * attributed to a specific entry and variant instead of surfacing later.
 *
 * The CUDA runtime is resolved with dlopen/dlsym instead of a link-time
 * -lcudart, matching the other launcher TUs.
 */

#include <cuda_runtime.h>
#include <dlfcn.h>

#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "d41f_abi.h"
#include "d41f_abi_w4c_vision.h"
#include "d41f_internal.h"

/* ------------------------------------------------------------------ kernels */
/* One include per bound variant, each with a variant-unique factory symbol. */

/* The vendored debug.h defines two non-inline __device__ entities with external
 * linkage; every launcher TU renames them to its own pair or the link fails with
 * duplicate symbols. These kernels never call them. */
#define debug_print_msg tl_w4c_vision_debug_print_msg
#define debug_print_buffer_value tl_w4c_vision_debug_print_buffer_value

#define _replace_input_embeds_kernel _w4c_replace_input_embeds_kernel_h4096
#include "../../../vendor/TileLang/kernels/w4bcd/replace_input_embeds_tl/h4096/kernel.cu"
#undef _replace_input_embeds_kernel

#define _rgb_pad_to_patches_kernel _w4c_rgb_pad_to_patches_kernel_p14
#include "../../../vendor/TileLang/kernels/w4bcd/rgb_pad_to_patches_tl/p14/kernel.cu"
#undef _rgb_pad_to_patches_kernel

#define _batch_downsample_kernel _w4c_batch_downsample_kernel_r2_d128_ds0
#include "../../../vendor/TileLang/kernels/w4bcd/batch_downsample_tl/r2_d128_ds0/kernel.cu"
#undef _batch_downsample_kernel

#define _batch_downsample_kernel _w4c_batch_downsample_kernel_r2_d128_ds1
#include "../../../vendor/TileLang/kernels/w4bcd/batch_downsample_tl/r2_d128_ds1/kernel.cu"
#undef _batch_downsample_kernel

/* The two w5v variants: the geometry the V4.1 vision tower actually calls.
 * They live under vendor/w5v/
 * because they were exported after the w4bcd batch; the w4bcd shapes above stay bound
 * for regression. */
#define _replace_input_embeds_kernel _w4c_replace_input_embeds_kernel_h5120
#include "../../../vendor/TileLang/kernels/w5v/replace_input_embeds_tl/h5120/kernel.cu"
#undef _replace_input_embeds_kernel

#define _batch_downsample_kernel _w4c_batch_downsample_kernel_r3_d1024_ds0
#include "../../../vendor/TileLang/kernels/w5v/batch_downsample_tl/r3_d1024_ds0_bf16/kernel.cu"
#undef _batch_downsample_kernel

#undef debug_print_msg
#undef debug_print_buffer_value

/* Variant bookkeeping for the parity harnesses. This TU owns its own accessor
 * (the meta/decode launcher owns d41f_cuda_last_variant()), so the naming
 * follows the idx/kv and gather/kvcache TUs. d41f_cuda_ops_active is defined
 * weakly here so a link that only pulls this object still resolves it, while the
 * strong definition in w4a_meta_decode_cuda.cu wins whenever that object is
 * linked too. */
static thread_local const char *g_last_variant = "";

static void note_variant(const char *name) { g_last_variant = name; }

/* ------------------------------------------------ vision launch table ----- */
/* Single source of truth for the (grid rule, threads, dynamic smem) triple of the
 * six bound kernels, read ONLY from this file: the launcher expands it into an
 * enum + table and dispatches through that table, and the non-GPU gate
 * (src/w4c_vision.rs::launcher_geometry_matches_the_exported_host_stack) parses
 * the same six lines as text and compares them with the raw launch stack in each
 * variant's host.c.
 *
 * Why host.c and not the manifest: the exporter's derived `dyn_smem` /
 * `host_c_authoritative.smem` fields under-report on earlier batches, and the
 * parsed grid of these one-dimensional kernels is documented "low". The raw
 * stack of every bound variant is, uniformly:
 *
 *   [args (n)..., grid.x, block.x, block.y, block.z, smem, (trailing 0)]
 *
 * i.e. grid.x = slot n, block = slots n+1..n+3, smem = slot n+4. All six carry
 * dynamic smem 0, so the launcher passes no shared-memory request.
 *
 * Each line: D41F_W4C_VISION_LAUNCH(<id>, "<variant name>", <threads>,
 *                                   <dynamic smem bytes>, <grid rule>,
 *                                   <renamed kernel symbol>,
 *                                   "<host.c path under vendor/TileLang/kernels>")
 * The grid rule tokens are GRID_NUM_TOKENS (num_tokens), GRID_TOTAL_PATCHES
 * (total_patches) and GRID_NUM_DOWNSP (num_downsampled_patch); the gate checks
 * that host.c's grid slot really is that variable, so changing the rule here (or
 * the export) turns the test red. */
enum { GRID_NUM_TOKENS = 0, GRID_TOTAL_PATCHES = 1, GRID_NUM_DOWNSP = 2 };

#define D41F_W4C_VISION_LAUNCH_TABLE(X)                                                    \
    X(replace_input_embeds_h4096, "replace_input_embeds_tl/h4096", 128, 0, GRID_NUM_TOKENS, \
      _w4c_replace_input_embeds_kernel_h4096,                                              \
      "w4bcd/replace_input_embeds_tl/h4096/host.c")                                        \
    X(replace_input_embeds_h5120, "replace_input_embeds_tl/h5120", 128, 0, GRID_NUM_TOKENS, \
      _w4c_replace_input_embeds_kernel_h5120,                                              \
      "w5v/replace_input_embeds_tl/h5120/host.c")                                          \
    X(rgb_pad_to_patches_p14, "rgb_pad_to_patches_tl/p14", 128, 0, GRID_TOTAL_PATCHES,      \
      _w4c_rgb_pad_to_patches_kernel_p14,                                                  \
      "w4bcd/rgb_pad_to_patches_tl/p14/host.c")                                            \
    X(batch_downsample_r2_d128_ds0, "batch_downsample_tl/r2_d128_ds0", 256, 0, GRID_NUM_DOWNSP, \
      _w4c_batch_downsample_kernel_r2_d128_ds0,                                            \
      "w4bcd/batch_downsample_tl/r2_d128_ds0/host.c")                                      \
    X(batch_downsample_r2_d128_ds1, "batch_downsample_tl/r2_d128_ds1", 256, 0, GRID_NUM_DOWNSP, \
      _w4c_batch_downsample_kernel_r2_d128_ds1,                                            \
      "w4bcd/batch_downsample_tl/r2_d128_ds1/host.c")                                      \
    X(batch_downsample_r3_d1024_ds0, "batch_downsample_tl/r3_d1024_ds0_bf16", 256, 0,      \
      GRID_NUM_DOWNSP, _w4c_batch_downsample_kernel_r3_d1024_ds0,                          \
      "w5v/batch_downsample_tl/r3_d1024_ds0_bf16/host.c")

enum VisionLaunchId {
#define D41F_W4C_VISION_ENUM_ROW(id, ...) k##id,
    D41F_W4C_VISION_LAUNCH_TABLE(D41F_W4C_VISION_ENUM_ROW)
#undef D41F_W4C_VISION_ENUM_ROW
};

struct VisionLaunch {
    const char *id;
    const char *variant;
    int32_t threads;
    int32_t smem;
    int32_t grid;
    const void *kernel;
};

static const VisionLaunch kVisionLaunches[] = {
#define D41F_W4C_VISION_TABLE_ROW(id, variant, threads, smem, grid, kernel, host) \
    {#id, variant, threads, smem, grid, reinterpret_cast<const void *>(&kernel)},
    D41F_W4C_VISION_LAUNCH_TABLE(D41F_W4C_VISION_TABLE_ROW)
#undef D41F_W4C_VISION_TABLE_ROW
};

static_assert(sizeof(kVisionLaunches) / sizeof(kVisionLaunches[0]) == 6,
              "the vision table must cover the four w4bcd variants and the two w5v ones");

namespace {

/* Reports through the shim's single thread-local slot, like every other TU. */
int32_t failf(int32_t code, const char *format, ...) {
    char message[384];
    va_list args;
    va_start(args, format);
    std::vsnprintf(message, sizeof(message), format, args);
    va_end(args);
    d41f_internal_set_error(message);
    return code;
}

/* cudaLaunchKernel, cudaGetLastError and cudaStreamSynchronize, resolved once per
 * process. */
using LaunchFn = cudaError_t (*)(const void *, dim3, dim3, void **, size_t, cudaStream_t);
using LastErrorFn = cudaError_t (*)();
using SyncFn = cudaError_t (*)(cudaStream_t);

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

LastErrorFn last_error_fn() {
    static LastErrorFn fn = []() -> LastErrorFn {
        static const char *const names[] = {"libcudart.so.13", "libcudart.so.12",
                                            "libcudart.so", nullptr};
        for (int i = 0; names[i] != nullptr; ++i) {
            void *handle = dlopen(names[i], RTLD_NOW | RTLD_LOCAL);
            if (handle == nullptr) {
                continue;
            }
            auto resolved = reinterpret_cast<LastErrorFn>(dlsym(handle, "cudaGetLastError"));
            if (resolved != nullptr) {
                return resolved;
            }
        }
        return nullptr;
    }();
    return fn;
}

/* Set by DS41F_CUDA_STRICT_SYNC=1: after every launch, synchronize the caller's
 * stream before reading the error. Without it a device-side fault surfaces at
 * whichever later API call first synchronizes (in a test binary that is the next
 * test's cudaMalloc, which is how a sticky 700 loses its owner). Off by default:
 * it serializes the stream. */
bool strict_sync() {
    static const bool enabled = std::getenv("DS41F_CUDA_STRICT_SYNC") != nullptr;
    return enabled;
}

SyncFn stream_sync_fn() {
    static SyncFn fn = []() -> SyncFn {
        static const char *const names[] = {"libcudart.so.13", "libcudart.so.12",
                                            "libcudart.so", nullptr};
        for (int i = 0; names[i] != nullptr; ++i) {
            void *handle = dlopen(names[i], RTLD_NOW | RTLD_LOCAL);
            if (handle == nullptr) {
                continue;
            }
            auto resolved = reinterpret_cast<SyncFn>(dlsym(handle, "cudaStreamSynchronize"));
            if (resolved != nullptr) {
                return resolved;
            }
        }
        return nullptr;
    }();
    return fn;
}

/* Launches one kernel and attributes any device error to entry + variant.
 *
 * cudaLaunchKernel returns the launch-time status (bad geometry, bad pointer
 * class, ...); cudaGetLastError() additionally drains a sticky error left by an
 * earlier launch. Both are reported, because the earlier device run that motivated this
 * could not tell which entry owned the sticky code. */
int32_t launch(const char *entry, const char *variant, const void *kernel, dim3 grid, dim3 block,
               void **args, void *stream) {
    LaunchFn fn = launch_fn();
    if (fn == nullptr) {
        return failf(D41F_ERR_BACKEND,
                     "w4c vision: entry=%s variant=%s no CUDA runtime (cudaLaunchKernel) available; "
                     "set DS41F_WITH_CUDA_OPS only on a host with libcudart",
                     entry, variant);
    }
    const cudaError_t status =
        fn(kernel, grid, block, args, 0, static_cast<cudaStream_t>(stream));
    if (status != cudaSuccess) {
        return failf(D41F_ERR_BACKEND, "w4c vision: entry=%s variant=%s cudaLaunchKernel=%d",
                     entry, variant, static_cast<int>(status));
    }
    if (strict_sync()) {
        SyncFn sync = stream_sync_fn();
        if (sync != nullptr) {
            const cudaError_t sync_status = sync(static_cast<cudaStream_t>(stream));
            if (sync_status != cudaSuccess) {
                LastErrorFn drain = last_error_fn();
                if (drain != nullptr) {
                    (void)drain();
                }
                return failf(D41F_ERR_BACKEND,
                             "w4c vision: entry=%s variant=%s cudaStreamSynchronize=%d", entry,
                             variant, static_cast<int>(sync_status));
            }
        }
    }
    LastErrorFn get_last_error = last_error_fn();
    if (get_last_error != nullptr) {
        const cudaError_t sticky = get_last_error();
        if (sticky != cudaSuccess) {
            return failf(D41F_ERR_BACKEND,
                         "w4c vision: entry=%s variant=%s cudaGetLastError=%d", entry, variant,
                         static_cast<int>(sticky));
        }
    }
    note_variant(variant);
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

/* Dense row-major: the device kernel bakes the row width in, so a row pad would
 * make it address the wrong row. */
int32_t require_dense_matrix(const d41f_tensor *tensor, const char *role, int32_t dtype) {
    const int32_t rc = require_tensor(tensor, role, 2, dtype);
    if (rc != D41F_OK) {
        return rc;
    }
    if (tensor->stride[1] != 1 || tensor->stride[0] != tensor->shape[1]) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "%s: the bound kernel bakes a dense row of %lld, got stride (%lld,%lld)", role,
                     static_cast<long long>(tensor->shape[1]),
                     static_cast<long long>(tensor->stride[0]),
                     static_cast<long long>(tensor->stride[1]));
    }
    return D41F_OK;
}

bool aligned_to(const void *ptr, uint64_t bytes) {
    return ptr != nullptr && (reinterpret_cast<uintptr_t>(ptr) % bytes) == 0;
}

}  // namespace

/* Variant bookkeeping for the parity harnesses (declared above the namespace). */

extern "C" void d41f_cuda_ops_anchor_w4c_vision(void) {}

extern "C" {

__attribute__((weak)) uint32_t d41f_cuda_ops_active(void) { return 1u; }

int32_t d41f_cuda_w4c_vision_variant_count(void) { return 6; }

const char *d41f_cuda_w4c_vision_last_variant(void) { return g_last_variant; }

/* ----------------------------------------------- replace_input_embeds --- */
int32_t d41f_vision_replace_input_embeds(d41f_tensor *input_embeds,
                                         const d41f_tensor *input_ids,
                                         const d41f_tensor *images_embeds,
                                         const d41f_tensor *image_token_offset,
                                         const d41f_tensor *image_pad_token_ids,
                                         const d41f_tensor *image_pad_embeds,
                                         int32_t image_token_id, int32_t hidden, void *stream) {
    const char *entry = "d41f_vision_replace_input_embeds";
    int32_t rc = require_dense_matrix(input_embeds, "replace_input_embeds: input_embeds",
                                      D41F_DTYPE_BF16);
    if (rc == D41F_OK) {
        rc = require_flat(input_ids, "replace_input_embeds: input_ids", D41F_DTYPE_I32);
    }
    if (rc == D41F_OK) {
        rc = require_dense_matrix(images_embeds, "replace_input_embeds: images_embeds",
                                  D41F_DTYPE_BF16);
    }
    if (rc == D41F_OK) {
        rc = require_flat(image_token_offset, "replace_input_embeds: image_token_offset",
                          D41F_DTYPE_I32);
    }
    if (rc != D41F_OK) {
        return rc;
    }
    if (hidden < 1) {
        return failf(D41F_ERR_INVALID, "replace_input_embeds: hidden must be >= 1, got %d",
                     static_cast<int>(hidden));
    }
    if (input_embeds->shape[1] != hidden ||
        images_embeds->shape[1] != static_cast<int64_t>(hidden)) {
        return failf(D41F_ERR_SHAPE,
                     "replace_input_embeds: hidden %d disagrees with input_embeds->shape[1] %lld / "
                     "images_embeds->shape[1] %lld",
                     static_cast<int>(hidden),
                     static_cast<long long>(input_embeds->shape[1]),
                     static_cast<long long>(images_embeds->shape[1]));
    }
    const int64_t num_tokens = input_embeds->shape[0];
    if (input_ids->shape[0] != num_tokens || image_token_offset->shape[0] != num_tokens) {
        return failf(D41F_ERR_SHAPE,
                     "replace_input_embeds: input_ids/image_token_offset hold %lld/%lld entries, "
                     "input_embeds has %lld rows",
                     static_cast<long long>(input_ids->shape[0]),
                     static_cast<long long>(image_token_offset->shape[0]),
                     static_cast<long long>(num_tokens));
    }
    const int64_t img_tokens = images_embeds->shape[0];

    /* The pad branch is optional but must be a pair (same rule as the oracle). */
    int64_t num_pad_tokens = 0;
    const void *pad_ids_data = nullptr;
    const void *pad_embeds_data = nullptr;
    if (image_pad_token_ids != nullptr || image_pad_embeds != nullptr) {
        if (image_pad_token_ids == nullptr || image_pad_embeds == nullptr) {
            return failf(D41F_ERR_INVALID,
                         "replace_input_embeds: image_pad_token_ids and image_pad_embeds must be "
                         "absent or present together");
        }
        rc = require_flat(image_pad_token_ids, "replace_input_embeds: image_pad_token_ids",
                          D41F_DTYPE_I32);
        if (rc == D41F_OK) {
            rc = require_dense_matrix(image_pad_embeds, "replace_input_embeds: image_pad_embeds",
                                      D41F_DTYPE_BF16);
        }
        if (rc != D41F_OK) {
            return rc;
        }
        num_pad_tokens = image_pad_token_ids->shape[0];
        if (image_pad_embeds->shape[0] != num_pad_tokens ||
            image_pad_embeds->shape[1] != static_cast<int64_t>(hidden)) {
            return failf(D41F_ERR_SHAPE,
                         "replace_input_embeds: image_pad_embeds is (%lld,%lld), expected "
                         "(%lld,%d)",
                         static_cast<long long>(image_pad_embeds->shape[0]),
                         static_cast<long long>(image_pad_embeds->shape[1]),
                         static_cast<long long>(num_pad_tokens), static_cast<int>(hidden));
        }
        pad_ids_data = image_pad_token_ids->data;
        pad_embeds_data = image_pad_embeds->data;
    }

    /* Two hidden shapes are bound: 4096 (the w4bcd export, 32-byte vectors) and
     * 5120 (the w5v export the V4.1 aligner actually produces, 16-byte
     * vectors). Both bake the row stride into every address. */
    const VisionLaunch *row = nullptr;
    uint64_t vector_align = 0;
    if (hidden == 4096) {
        row = &kVisionLaunches[kreplace_input_embeds_h4096];
        vector_align = 32;
    } else if (hidden == 5120) {
        row = &kVisionLaunches[kreplace_input_embeds_h5120];
        vector_align = 16;
    }
    if (row == nullptr) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "replace_input_embeds: no CUDA kernel for variant (hidden=%d); bound variants "
                     "are {replace_input_embeds_tl/h4096: hidden=4096 (32-byte vectors), "
                     "replace_input_embeds_tl/h5120: hidden=5120 (16-byte vectors)}",
                     static_cast<int>(hidden));
    }
    if (num_tokens > INT32_MAX || img_tokens > INT32_MAX || num_pad_tokens > INT32_MAX) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "replace_input_embeds: geometry does not fit the kernel's int parameters");
    }
    /* Every offset inside a row is a multiple of the emitted vector width
     * (32 bytes for h4096, 16 bytes for h5120), so only the base has to be
     * aligned. */
    if (!aligned_to(input_embeds->data, vector_align) ||
        !aligned_to(images_embeds->data, vector_align) ||
        (pad_embeds_data != nullptr && !aligned_to(pad_embeds_data, vector_align))) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "replace_input_embeds: the %d-bound kernel moves %llu-byte vectors, so the "
                     "embedding buffers must be %llu-byte aligned",
                     static_cast<int>(hidden), static_cast<unsigned long long>(vector_align),
                     static_cast<unsigned long long>(vector_align));
    }

    const void *pad_embeds = pad_embeds_data;
    const int *pad_ids = static_cast<const int *>(pad_ids_data);
    const int *offset_data = static_cast<const int *>(image_token_offset->data);
    const void *images_data = images_embeds->data;
    void *out_data = input_embeds->data;
    const int *ids_data = static_cast<const int *>(input_ids->data);
    int32_t img_tokens32 = static_cast<int32_t>(img_tokens);
    int32_t num_pad32 = static_cast<int32_t>(num_pad_tokens);
    int32_t num_tokens32 = static_cast<int32_t>(num_tokens);
    void *args[] = {&pad_embeds,   &pad_ids,      &offset_data, &images_data,
                    &out_data,     &ids_data,     &image_token_id, &img_tokens32,
                    &num_pad32,    &num_tokens32};
    if (row->grid != GRID_NUM_TOKENS) {
        return failf(D41F_ERR_BACKEND,
                     "replace_input_embeds: the launch table names a grid rule this dispatcher "
                     "does not implement");
    }
    return launch(entry, row->variant, row->kernel,
                  dim3(static_cast<unsigned>(num_tokens), 1, 1),
                  dim3(static_cast<unsigned>(row->threads), 1, 1), args, stream);
}

/* ------------------------------------------------ rgb_pad_to_patches --- */
int32_t d41f_vision_rgb_pad_to_patches(const d41f_tensor *image_raw_concat,
                                       const d41f_tensor *cu_raw_bytes,
                                       const d41f_tensor *image_real_sizes,
                                       const d41f_tensor *images_spatial_crop,
                                       const d41f_tensor *cu_seqlens_vit, d41f_tensor *output,
                                       int32_t patch_size, float mean, float std, float pad_color,
                                       void *stream) {
    const char *entry = "d41f_vision_rgb_pad_to_patches";
    int32_t rc = require_flat(image_raw_concat, "rgb_pad_to_patches: image_raw_concat",
                              D41F_DTYPE_U8);
    if (rc == D41F_OK) {
        rc = require_flat(cu_raw_bytes, "rgb_pad_to_patches: cu_raw_bytes", D41F_DTYPE_U8);
    }
    if (rc == D41F_OK) {
        rc = require_tensor(image_real_sizes, "rgb_pad_to_patches: image_real_sizes", 2,
                            D41F_DTYPE_I32);
    }
    if (rc == D41F_OK) {
        rc = require_tensor(images_spatial_crop, "rgb_pad_to_patches: images_spatial_crop", 2,
                            D41F_DTYPE_I32);
    }
    if (rc == D41F_OK) {
        rc = require_flat(cu_seqlens_vit, "rgb_pad_to_patches: cu_seqlens_vit", D41F_DTYPE_I32);
    }
    if (rc != D41F_OK) {
        return rc;
    }
    if (patch_size < 1 || patch_size > 4096) {
        return failf(D41F_ERR_INVALID, "rgb_pad_to_patches: patch_size must be in 1..4096, got %d",
                     static_cast<int>(patch_size));
    }
    if (output == nullptr) {
        return failf(D41F_ERR_INVALID, "rgb_pad_to_patches: output descriptor is null");
    }
    if (d41f_check_tensor(output) != D41F_OK) {
        return failf(D41F_ERR_INVALID, "rgb_pad_to_patches: output descriptor is malformed");
    }
    if (output->dtype != D41F_DTYPE_BF16) {
        return failf(D41F_ERR_UNSUPPORTED, "rgb_pad_to_patches: output dtype %d is not bf16",
                     static_cast<int>(output->dtype));
    }
    if (output->ndim != 4) {
        return failf(D41F_ERR_SHAPE,
                     "rgb_pad_to_patches: output must be 4-D (patches, 3, patch, patch), got "
                     "ndim %d",
                     static_cast<int>(output->ndim));
    }
    if (output->data == nullptr) {
        return failf(D41F_ERR_INVALID, "rgb_pad_to_patches: output data is null");
    }

    /* cu_raw_bytes / cu_seqlens_vit are num_imgs + 1 entries; the int64 table
     * crosses the ABI as a u8 byte view (8 bytes per element). */
    if ((cu_raw_bytes->shape[0] % 8) != 0 || cu_seqlens_vit->shape[0] < 2) {
        return failf(D41F_ERR_SHAPE,
                     "rgb_pad_to_patches: cu_raw_bytes holds %lld bytes (not a multiple of 8) / "
                     "cu_seqlens_vit holds %lld entries",
                     static_cast<long long>(cu_raw_bytes->shape[0]),
                     static_cast<long long>(cu_seqlens_vit->shape[0]));
    }
    const int64_t num_imgs = cu_seqlens_vit->shape[0] - 1;
    if (cu_raw_bytes->shape[0] != 8 * (num_imgs + 1)) {
        return failf(D41F_ERR_SHAPE,
                     "rgb_pad_to_patches: cu_raw_bytes holds %lld bytes, expected 8 * (num_imgs + "
                     "1) = %lld for num_imgs %lld",
                     static_cast<long long>(cu_raw_bytes->shape[0]),
                     static_cast<long long>(8 * (num_imgs + 1)),
                     static_cast<long long>(num_imgs));
    }
    if (image_real_sizes->shape[0] != num_imgs || images_spatial_crop->shape[0] != num_imgs ||
        image_real_sizes->shape[1] != 2 || images_spatial_crop->shape[1] != 2) {
        return failf(D41F_ERR_SHAPE,
                     "rgb_pad_to_patches: image_real_sizes is (%lld,%lld) and images_spatial_crop "
                     "is (%lld,%lld), expected (%lld,2) each",
                     static_cast<long long>(image_real_sizes->shape[0]),
                     static_cast<long long>(image_real_sizes->shape[1]),
                     static_cast<long long>(images_spatial_crop->shape[0]),
                     static_cast<long long>(images_spatial_crop->shape[1]),
                     static_cast<long long>(num_imgs));
    }
    /* Both int32 tables are read as `[img * 2]` / `[img * 2 + 1]`: the row stride
     * has to be exactly 2. */
    if (image_real_sizes->stride[0] != 2 || image_real_sizes->stride[1] != 1 ||
        images_spatial_crop->stride[0] != 2 || images_spatial_crop->stride[1] != 1) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "rgb_pad_to_patches: image_real_sizes stride (%lld,%lld) and "
                     "images_spatial_crop stride (%lld,%lld); the bound kernel bakes a dense "
                     "(num_imgs,2) int32 table",
                     static_cast<long long>(image_real_sizes->stride[0]),
                     static_cast<long long>(image_real_sizes->stride[1]),
                     static_cast<long long>(images_spatial_crop->stride[0]),
                     static_cast<long long>(images_spatial_crop->stride[1]));
    }
    const int64_t total_patches = output->shape[0];
    if (output->shape[1] != 3 || output->shape[2] != patch_size ||
        output->shape[3] != patch_size) {
        return failf(D41F_ERR_SHAPE,
                     "rgb_pad_to_patches: output is (%lld,%lld,%lld,%lld), expected (N,3,%d,%d)",
                     static_cast<long long>(output->shape[0]),
                     static_cast<long long>(output->shape[1]),
                     static_cast<long long>(output->shape[2]),
                     static_cast<long long>(output->shape[3]), static_cast<int>(patch_size),
                     static_cast<int>(patch_size));
    }
    if (output->stride[3] != 1 || output->stride[2] != patch_size ||
        output->stride[1] != static_cast<int64_t>(patch_size) * patch_size ||
        output->stride[0] != 3 * static_cast<int64_t>(patch_size) * patch_size) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "rgb_pad_to_patches: output must be dense row-major with the bound kernel's "
                     "%d-element patch, got stride (%lld,%lld,%lld,%lld)",
                     static_cast<int>(3 * patch_size * patch_size),
                     static_cast<long long>(output->stride[0]),
                     static_cast<long long>(output->stride[1]),
                     static_cast<long long>(output->stride[2]),
                     static_cast<long long>(output->stride[3]));
    }

    /* The exported variant bakes patch_size = 14 (196 elements per channel,
     * 588 per patch, five 128-thread iterations). */
    if (patch_size != 14) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "rgb_pad_to_patches: no CUDA kernel for variant (patch_size=%d); bound "
                     "variants are {rgb_pad_to_patches_tl/p14: patch_size=14}",
                     static_cast<int>(patch_size));
    }
    const int64_t total_raw_bytes = image_raw_concat->shape[0];
    if (num_imgs > INT32_MAX || total_patches > INT32_MAX) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "rgb_pad_to_patches: num_imgs / total_patches / total_raw_bytes does not fit "
                     "the kernel's int parameters");
    }
    /* The two int64 tables are read directly through int64_t pointers. */
    if (!aligned_to(cu_raw_bytes->data, 8)) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "rgb_pad_to_patches: cu_raw_bytes must be 8-byte aligned (int64 values)");
    }

    const int64_t *cu_raw_data = static_cast<const int64_t *>(cu_raw_bytes->data);
    const int *cu_vit_data = static_cast<const int *>(cu_seqlens_vit->data);
    const unsigned char *raw_data = static_cast<const unsigned char *>(image_raw_concat->data);
    const int *real_sizes_data = static_cast<const int *>(image_real_sizes->data);
    const int *crop_data = static_cast<const int *>(images_spatial_crop->data);
    void *out_data = output->data;
    int32_t num_imgs32 = static_cast<int32_t>(num_imgs);
    int32_t total_patches32 = static_cast<int32_t>(total_patches);
    int64_t total_raw64 = total_raw_bytes;
    void *args[] = {&cu_raw_data, &cu_vit_data,     &raw_data,        &real_sizes_data,
                    &crop_data,   &out_data,        &mean,            &num_imgs32,
                    &pad_color,   &std,             &total_patches32, &total_raw64};
    const VisionLaunch &row = kVisionLaunches[krgb_pad_to_patches_p14];
    if (row.grid != GRID_TOTAL_PATCHES) {
        return failf(D41F_ERR_BACKEND,
                     "rgb_pad_to_patches: the launch table names a grid rule this dispatcher does "
                     "not implement");
    }
    return launch(entry, row.variant, row.kernel,
                  dim3(static_cast<unsigned>(total_patches), 1, 1),
                  dim3(static_cast<unsigned>(row.threads), 1, 1), args, stream);
}

/* ---------------------------------------------------- batch_downsample --- */
int32_t d41f_vision_batch_downsample(const d41f_tensor *images_feature,
                                     const d41f_tensor *images_id,
                                     const d41f_tensor *images_spatial_crop,
                                     const d41f_tensor *cu_seqlen_downsp,
                                     const d41f_tensor *cu_seqlen, d41f_tensor *images_embeds,
                                     d41f_tensor *images_embeds_sum, int32_t downsample_ratio,
                                     int32_t dim, int32_t do_downsample, void *stream) {
    const char *entry = "d41f_vision_batch_downsample";
    int32_t rc = require_tensor(images_feature, "batch_downsample: images_feature", 2,
                                D41F_DTYPE_BF16);
    if (rc == D41F_OK) {
        rc = require_flat(images_id, "batch_downsample: images_id", D41F_DTYPE_U8);
    }
    if (rc == D41F_OK) {
        rc = require_tensor(images_spatial_crop, "batch_downsample: images_spatial_crop", 2,
                            D41F_DTYPE_U8);
    }
    if (rc == D41F_OK) {
        rc = require_flat(cu_seqlen_downsp, "batch_downsample: cu_seqlen_downsp", D41F_DTYPE_U8);
    }
    if (rc == D41F_OK) {
        rc = require_flat(cu_seqlen, "batch_downsample: cu_seqlen", D41F_DTYPE_U8);
    }
    if (rc != D41F_OK) {
        return rc;
    }
    if (downsample_ratio < 1) {
        return failf(D41F_ERR_INVALID, "batch_downsample: downsample_ratio must be >= 1, got %d",
                     static_cast<int>(downsample_ratio));
    }
    if (dim < 1) {
        return failf(D41F_ERR_INVALID, "batch_downsample: dim must be >= 1, got %d",
                     static_cast<int>(dim));
    }
    if (do_downsample != 0 && do_downsample != 1) {
        return failf(D41F_ERR_INVALID, "batch_downsample: do_downsample must be 0 or 1, got %d",
                     static_cast<int>(do_downsample));
    }
    if ((images_embeds == nullptr) == (images_embeds_sum == nullptr)) {
        return failf(D41F_ERR_INVALID,
                     "batch_downsample: exactly one sink must be present (images_embeds_sum for "
                     "do_downsample == 1, images_embeds for do_downsample == 0)");
    }
    if (images_feature->stride[1] != 1 ||
        images_feature->stride[0] != images_feature->shape[1]) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "batch_downsample: the bound kernel bakes a dense row of %lld, got stride "
                     "(%lld,%lld)",
                     static_cast<long long>(images_feature->shape[1]),
                     static_cast<long long>(images_feature->stride[0]),
                     static_cast<long long>(images_feature->stride[1]));
    }

    /* int64 tables cross as u8 byte views: 8 bytes per element, contiguous. */
    if ((images_id->shape[0] % 8) != 0 || (cu_seqlen->shape[0] % 8) != 0 ||
        (cu_seqlen_downsp->shape[0] % 8) != 0) {
        return failf(D41F_ERR_SHAPE,
                     "batch_downsample: int64 tables must be 8-byte views, got %lld / %lld / %lld "
                     "bytes",
                     static_cast<long long>(images_id->shape[0]),
                     static_cast<long long>(cu_seqlen->shape[0]),
                     static_cast<long long>(cu_seqlen_downsp->shape[0]));
    }
    const int64_t num_downsampled_patch = images_id->shape[0] / 8;
    if (images_spatial_crop->shape[1] != 16 || images_spatial_crop->stride[1] != 1 ||
        images_spatial_crop->stride[0] != 16) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "batch_downsample: images_spatial_crop must be the dense (num_img,16) byte "
                     "view of an int64 (num_img,2) table, got shape (%lld,%lld) stride (%lld,%lld)",
                     static_cast<long long>(images_spatial_crop->shape[0]),
                     static_cast<long long>(images_spatial_crop->shape[1]),
                     static_cast<long long>(images_spatial_crop->stride[0]),
                     static_cast<long long>(images_spatial_crop->stride[1]));
    }
    const int64_t num_img = images_spatial_crop->shape[0];
    if (cu_seqlen->shape[0] != 8 * (num_img + 1) ||
        cu_seqlen_downsp->shape[0] != 8 * (num_img + 1)) {
        return failf(D41F_ERR_SHAPE,
                     "batch_downsample: cu_seqlen / cu_seqlen_downsp hold %lld / %lld bytes, "
                     "expected 8 * (num_img + 1) = %lld for num_img %lld",
                     static_cast<long long>(cu_seqlen->shape[0]),
                     static_cast<long long>(cu_seqlen_downsp->shape[0]),
                     static_cast<long long>(8 * (num_img + 1)),
                     static_cast<long long>(num_img));
    }
    const int64_t num_patches = images_feature->shape[0];

    /* Three (ratio, dim, path) triples are bound: the two w4bcd shapes
     * (2,128,concat) and (2,128,pool), and the w5v shape the V4.1 tower calls,
     * (3,1024,concat) - the aligner's first layer is Linear(1024*3*3, 5120).
     * Every variant bakes its dim/ratio into the address arithmetic, so the key
     * has to match exactly. */
    const VisionLaunch *row = nullptr;
    if (downsample_ratio == 2 && dim == 128) {
        row = do_downsample == 1 ? &kVisionLaunches[kbatch_downsample_r2_d128_ds1]
                                 : &kVisionLaunches[kbatch_downsample_r2_d128_ds0];
    } else if (downsample_ratio == 3 && dim == 1024 && do_downsample == 0) {
        row = &kVisionLaunches[kbatch_downsample_r3_d1024_ds0];
    }
    if (row == nullptr) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "batch_downsample: no CUDA kernel for variant (downsample_ratio=%d, dim=%d, "
                     "do_downsample=%d); bound variants are {batch_downsample_tl/r2_d128_ds0: "
                     "ratio=2, dim=128, concat; batch_downsample_tl/r2_d128_ds1: ratio=2, dim=128, "
                     "mean pool; batch_downsample_tl/r3_d1024_ds0_bf16: ratio=3, dim=1024, "
                     "concat}, bf16 feature",
                     static_cast<int>(downsample_ratio), static_cast<int>(dim),
                     static_cast<int>(do_downsample));
    }
    if (images_feature->shape[1] != static_cast<int64_t>(dim)) {
        return failf(D41F_ERR_SHAPE,
                     "batch_downsample: images_feature is %lld wide, dim is %d",
                     static_cast<long long>(images_feature->shape[1]), static_cast<int>(dim));
    }
    if (num_downsampled_patch > INT32_MAX || num_img > INT32_MAX || num_patches > INT32_MAX) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "batch_downsample: geometry does not fit the kernel's int parameters");
    }
    /* Two sinks, two variants: the variant is picked by do_downsample, and the
     * other sink must be null (checked above). */
    const d41f_tensor *sink = do_downsample == 1 ? images_embeds_sum : images_embeds;
    rc = require_tensor(sink, do_downsample == 1 ? "batch_downsample: images_embeds_sum"
                                                 : "batch_downsample: images_embeds",
                        do_downsample == 1 ? 2 : 4, D41F_DTYPE_BF16);
    if (rc != D41F_OK) {
        return rc;
    }
    if (do_downsample == 1) {
        if (sink->shape[1] != static_cast<int64_t>(dim) || sink->stride[1] != 1 ||
            sink->stride[0] != static_cast<int64_t>(dim)) {
            return failf(D41F_ERR_UNSUPPORTED,
                         "batch_downsample: the pool sink must be dense (P,%d) bf16, got shape "
                         "(%lld,%lld) stride (%lld,%lld)",
                         static_cast<int>(dim), static_cast<long long>(sink->shape[0]),
                         static_cast<long long>(sink->shape[1]),
                         static_cast<long long>(sink->stride[0]),
                         static_cast<long long>(sink->stride[1]));
        }
    } else {
        if (sink->shape[1] != static_cast<int64_t>(dim) ||
            sink->shape[2] != static_cast<int64_t>(downsample_ratio) ||
            sink->shape[3] != static_cast<int64_t>(downsample_ratio)) {
            return failf(D41F_ERR_SHAPE,
                         "batch_downsample: the concat sink must be (P,%d,%d,%d), got "
                         "(%lld,%lld,%lld,%lld)",
                         static_cast<int>(dim), static_cast<int>(downsample_ratio),
                         static_cast<int>(downsample_ratio),
                         static_cast<long long>(sink->shape[0]),
                         static_cast<long long>(sink->shape[1]),
                         static_cast<long long>(sink->shape[2]),
                         static_cast<long long>(sink->shape[3]));
        }
        if (sink->stride[3] != 1 || sink->stride[2] != downsample_ratio ||
            sink->stride[1] != static_cast<int64_t>(downsample_ratio) * downsample_ratio ||
            sink->stride[0] !=
                static_cast<int64_t>(dim) * downsample_ratio * downsample_ratio) {
            return failf(D41F_ERR_UNSUPPORTED,
                         "batch_downsample: the concat sink must be dense, got stride "
                         "(%lld,%lld,%lld,%lld)",
                         static_cast<long long>(sink->stride[0]),
                         static_cast<long long>(sink->stride[1]),
                         static_cast<long long>(sink->stride[2]),
                         static_cast<long long>(sink->stride[3]));
        }
    }
    if (sink->shape[0] != num_downsampled_patch) {
        return failf(D41F_ERR_SHAPE,
                     "batch_downsample: the sink has %lld patches, images_id has %lld",
                     static_cast<long long>(sink->shape[0]),
                     static_cast<long long>(num_downsampled_patch));
    }
    if (!aligned_to(images_id->data, 8) || !aligned_to(images_spatial_crop->data, 8) ||
        !aligned_to(cu_seqlen->data, 8) || !aligned_to(cu_seqlen_downsp->data, 8)) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "batch_downsample: the int64 tables must be 8-byte aligned");
    }

    const int64_t *culen_data = static_cast<const int64_t *>(cu_seqlen->data);
    const int64_t *downsp_data = static_cast<const int64_t *>(cu_seqlen_downsp->data);
    void *sink_data = sink->data;
    const void *feature_data = images_feature->data;
    const int64_t *id_data = static_cast<const int64_t *>(images_id->data);
    const int64_t *crop_data = static_cast<const int64_t *>(images_spatial_crop->data);
    int32_t num_downsp32 = static_cast<int32_t>(num_downsampled_patch);
    int32_t num_img32 = static_cast<int32_t>(num_img);
    int32_t num_patches32 = static_cast<int32_t>(num_patches);
    void *args[] = {&culen_data, &downsp_data,  &sink_data,      &feature_data,
                    &id_data,    &crop_data,    &num_downsp32,   &num_img32,
                    &num_patches32};
    if (row->grid != GRID_NUM_DOWNSP) {
        return failf(D41F_ERR_BACKEND,
                     "batch_downsample: the launch table names a grid rule this dispatcher does "
                     "not implement");
    }
    return launch(entry, row->variant, row->kernel,
                  dim3(static_cast<unsigned>(num_downsampled_patch), 1, 1),
                  dim3(static_cast<unsigned>(row->threads), 1, 1), args, stream);
}

}  // extern "C"
