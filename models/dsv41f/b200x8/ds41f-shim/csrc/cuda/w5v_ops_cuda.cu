/* w5v_ops_cuda.cu - CUDA launchers for the vision tower's 2-D rotary and SwiGLU.
 *
 * Binds the two offline TileLang exports vendored under
 * models/dsv41f/b200x8/vendor/TileLang/kernels/w5v06 behind the C ABI entries declared
 * in csrc/d41f_abi_vision_ops.h:
 *
 *   d41f_vision_apply_rotary_2d <- apply_rotary/interleaved_false  (grid [seqlen], block 32)
 *   d41f_vision_swiglu          <- swiglu_forward/bf16_2816        (grid [148], block 1024)
 *
 * That is 2 bound variants over 2 kernels, one each. Rules copied from
 * csrc/cuda/w5g1_mhc_cuda.cu and the earlier w4* launchers:
 *
 * 1. The generated kernel.cu is included verbatim: no line of it is edited.
 * 2. Argument order is the manifest's `kernels[].params_cu_order`, never the
 *    Python wrapper's order: rotary is (cos_sin_cache, x, seqlen, seqlen_offsets,
 *    seqlen_ro) and swiglu is (out, x, num_expanded_tokens), i.e. the output
 *    first; the launcher is the only place that knows the mapping.
 * 3. Grid/block/smem come from the variant's host.c launch stack, through the
 *    single-sourced table csrc/vision_launch_table.h. The swiglu grid is not a
 *    function of the input: it is the SM count injected at export time, so the
 *    launcher passes the same constant the export did (D41F_VISION_SWIGLU_GRID)
 *    and the gate checks it against host.c.
 * 4. Every launch clears the sticky CUDA error state, launches, then attributes
 *    cudaGetLastError() to the entry and variant name. A device failure is never
 *    reported against the next launch.
 *
 * There is no host fallback: a call either reaches a compiled kernel or the
 * descriptor gate rejects it with a named error.
 */

#include <cuda_runtime.h>

#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <unordered_set>

#include <dlfcn.h>

#include "d41f_abi.h"
#include "d41f_abi_vision_ops.h"
#include "d41f_internal.h"

/* Launch geometry, single-sourced from csrc/vision_launch_table.h; the same
 * header is parsed by the non-GPU gate in src/w5v_ops.rs. */
#define D41F_VISION_LAUNCH(id, threads, smem, kernel, host) kGeom_##id,
enum : int32_t {
#include "vision_launch_table.h"
    kGeomCount
};
#undef D41F_VISION_LAUNCH

struct LaunchGeometry {
    int32_t threads;
    int64_t smem;
};

#define D41F_VISION_LAUNCH(id, threads, smem, kernel, host) {threads, smem},
static const LaunchGeometry kLaunches[] = {
#include "vision_launch_table.h"
};
#undef D41F_VISION_LAUNCH

static_assert(sizeof(kLaunches) / sizeof(kLaunches[0]) == kGeomCount,
              "launch table and geometry enum disagree");

/* ------------------------------------------------------------------ kernels */
/* The two exported symbols are distinct, so no symbol renaming macro is needed.
 * The vendored debug.h, which every generated kernel.cu includes, defines
 * __device__ entities with external linkage; this translation unit takes its own
 * set of names so a link that pulls several launcher objects cannot collide. The
 * kernels never call them. */
#define debug_print_msg tl_w5v06_debug_print_msg
#define debug_print_buffer_value tl_w5v06_debug_print_buffer_value

/* apply_rotary/interleaved_false: grid (seqlen, 1, 1), block 32, smem 0. */
#include "../../../vendor/TileLang/kernels/w5v06/apply_rotary/interleaved_false/kernel.cu"

/* swiglu_forward/bf16_2816: grid (148, 1, 1), block 1024, smem 0. */
#include "../../../vendor/TileLang/kernels/w5v06/swiglu_forward/bf16_2816/kernel.cu"

#undef debug_print_msg
#undef debug_print_buffer_value

namespace {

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

void clear_error() { (void)cudaGetLastError(); }

int32_t launch_error(const char *entry, const char *variant) {
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return failf(D41F_ERR_BACKEND, "%s[%s]: cudaGetLastError %d (%s)", entry, variant,
                     static_cast<int>(err), cudaGetErrorString(err));
    }
    return D41F_OK;
}

constexpr int64_t kRotaryDim = D41F_VISION_ROTARY_DIM;
constexpr int64_t kRotaryRow = D41F_VISION_ROTARY_ROW;
constexpr int64_t kSwigluHidden = D41F_VISION_SWIGLU_HIDDEN;
constexpr int64_t kSwigluCols = D41F_VISION_SWIGLU_COLS;

/* ------------------------------------------------------------------ gates */

/* A null or malformed descriptor is D41F_ERR_INVALID, never a shape error: the
 * difference tells the caller whether the argument or the geometry is wrong. */
int32_t require_desc(const d41f_tensor *tensor, const char *role) {
    if (tensor == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: descriptor is null", role);
    }
    if (d41f_check_tensor(tensor) != D41F_OK) {
        return failf(D41F_ERR_INVALID, "%s: malformed descriptor", role);
    }
    if (tensor->data == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: data pointer is null", role);
    }
    return D41F_OK;
}

/* Exact shape, dense row-major, expected dtype. Neither kernel has a stride
 * argument, so anything but the dense layout the export assumed is rejected. */
int32_t require_shape(const d41f_tensor *tensor, const char *role, int32_t dtype, int32_t ndim,
                      const int64_t *shape) {
    if (tensor == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: descriptor is null", role);
    }
    if (d41f_check_tensor(tensor) != D41F_OK) {
        return failf(D41F_ERR_INVALID, "%s: malformed descriptor", role);
    }
    if (tensor->data == nullptr) {
        return failf(D41F_ERR_INVALID, "%s: data pointer is null", role);
    }
    if (tensor->dtype != dtype) {
        return failf(D41F_ERR_UNSUPPORTED, "%s: dtype %d is not the entry's dtype %d", role,
                     static_cast<int>(tensor->dtype), static_cast<int>(dtype));
    }
    if (tensor->ndim != ndim) {
        return failf(D41F_ERR_SHAPE, "%s: expected %d-D, got ndim %d", role,
                     static_cast<int>(ndim), static_cast<int>(tensor->ndim));
    }
    int64_t dense = 1;
    for (int32_t axis = ndim - 1; axis >= 0; --axis) {
        if (tensor->shape[axis] != shape[axis]) {
            return failf(D41F_ERR_SHAPE, "%s: shape[%d] is %lld, expected %lld", role,
                         static_cast<int>(axis), static_cast<long long>(tensor->shape[axis]),
                         static_cast<long long>(shape[axis]));
        }
        if (tensor->stride[axis] != dense) {
            return failf(D41F_ERR_UNSUPPORTED,
                         "%s: must be dense row-major, stride[%d] is %lld, expected %lld", role,
                         static_cast<int>(axis), static_cast<long long>(tensor->stride[axis]),
                         static_cast<long long>(dense));
        }
        dense *= shape[axis];
    }
    return D41F_OK;
}

const char *memory_type_name(int32_t type) {
    switch (type) {
        case 0:
            return "unregistered host";
        case 1:
            return "host (registered/pinned)";
        case 2:
            return "device";
        case 3:
            return "managed";
        default:
            return "unknown";
    }
}

/* Device-class check: a kernel cannot dereference host memory, and a successful
 * cudaPointerGetAttributes is NOT proof (registered host memory also returns
 * cudaSuccess, carrying the answer in `attributes.type`). Only device and managed
 * memory pass; everything else is refused before the launch instead of faulting
 * asynchronously after the entry already returned D41F_OK.
 *
 * The validated set makes this free in steady state: the layer reuses the same
 * buffers every step, so after the first call each pointer is a hash lookup. */
thread_local std::unordered_set<const void *> g_validated_pointers;

int32_t require_device(const d41f_tensor *tensor, const char *role) {
    const void *pointer = tensor->data;
    if (g_validated_pointers.find(pointer) != g_validated_pointers.end()) {
        return D41F_OK;
    }
    cudaPointerAttributes attributes{};
    const cudaError_t err = cudaPointerGetAttributes(&attributes, pointer);
    if (err == cudaSuccess) {
        const int32_t type = static_cast<int32_t>(attributes.type);
        if (type != static_cast<int32_t>(cudaMemoryTypeDevice) &&
            type != static_cast<int32_t>(cudaMemoryTypeManaged)) {
            return failf(D41F_ERR_INVALID,
                         "%s: pointer %p is not device memory (cudaPointerAttributes.type = %s); "
                         "a kernel cannot access host memory, so this launch is refused",
                         role, pointer, memory_type_name(type));
        }
        g_validated_pointers.insert(pointer);
        return D41F_OK;
    }
    (void)cudaGetLastError(); /* the query's failure is not the launch's */
    if (err == cudaErrorNoDevice || err == cudaErrorInsufficientDriver) {
        return failf(D41F_ERR_BACKEND,
                     "%s: no CUDA device available on this machine (cudaPointerGetAttributes "
                     "returned %d, %s)",
                     role, static_cast<int>(err), cudaGetErrorString(err));
    }
    return failf(D41F_ERR_INVALID,
                 "%s: data pointer %p is not a CUDA device pointer (cudaPointerGetAttributes "
                 "returned %d, %s)",
                 role, pointer, static_cast<int>(err), cudaGetErrorString(err));
}

/* The emitted code uses 128-bit (16-byte) global accesses where it loads the
 * cache rows and the swiglu halves, so the base pointer must be at least that
 * aligned; a misaligned buffer would fault in the kernel instead of being
 * reported. 0 means the entry only uses scalar accesses. */
int32_t require_align(const d41f_tensor *tensor, const char *role, uintptr_t alignment) {
    if (reinterpret_cast<uintptr_t>(tensor->data) % alignment != 0u) {
        return failf(D41F_ERR_UNSUPPORTED, "%s: base pointer is not %llu-byte aligned", role,
                     static_cast<unsigned long long>(alignment));
    }
    return D41F_OK;
}

/* The device-class gate has no notion of allocation SIZE, so a descriptor can
 * claim a shape larger than the buffer it points at and the launch would still be
 * issued. The driver API can answer the size question, so the gate compares the
 * descriptor's byte requirement with the real allocation range. It is reached
 * through dlopen on purpose: a machine with the toolkit but no driver then
 * degrades to the device-class check instead of failing to link. */
using CuMemGetAddressRange = int (*)(unsigned long long *, size_t *, unsigned long long);

struct DriverRangeQuery {
    bool probed = false;
    CuMemGetAddressRange function = nullptr;
};

thread_local DriverRangeQuery g_range_query;

CuMemGetAddressRange driver_range_query() {
    if (!g_range_query.probed) {
        g_range_query.probed = true;
        void *handle = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (handle == nullptr) {
            handle = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
        }
        if (handle != nullptr) {
            g_range_query.function =
                reinterpret_cast<CuMemGetAddressRange>(dlsym(handle, "cuMemGetAddressRange"));
        }
    }
    return g_range_query.function;
}

int64_t dtype_bytes(int32_t dtype) {
    switch (dtype) {
        case D41F_DTYPE_F32:
        case D41F_DTYPE_I32:
            return 4;
        case D41F_DTYPE_BF16:
            return 2;
        case D41F_DTYPE_FP8_E4M3:
        case D41F_DTYPE_FP8_E5M2:
        case D41F_DTYPE_FP4:
        case D41F_DTYPE_U8:
            return 1;
        default:
            return 0; /* unknown width: skip rather than guess */
    }
}

int64_t descriptor_bytes(const d41f_tensor *tensor) {
    const int64_t element = dtype_bytes(tensor->dtype);
    if (element == 0) {
        return 0;
    }
    int64_t count = 1;
    for (int32_t axis = 0; axis < tensor->ndim; ++axis) {
        count *= tensor->shape[axis];
    }
    return count * element;
}

int32_t require_capacity(const d41f_tensor *tensor, const char *role) {
    const int64_t required = descriptor_bytes(tensor);
    if (required <= 0) {
        return D41F_OK;
    }
    const CuMemGetAddressRange query = driver_range_query();
    if (query == nullptr) {
        return D41F_OK; /* no driver to ask; the device-class gate still ran */
    }
    unsigned long long base = 0;
    size_t size = 0;
    const unsigned long long begin =
        static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(tensor->data));
    if (query(&base, &size, begin) != 0) {
        return D41F_OK; /* not a plain device allocation this query knows about */
    }
    const unsigned long long end = begin + static_cast<unsigned long long>(required);
    if (begin < base || end > base + size) {
        return failf(D41F_ERR_SHAPE,
                     "%s: shape needs %lld bytes at %p but the CUDA allocation is [%p, +%llu) - "
                     "the buffer is smaller than the descriptor says",
                     role, static_cast<long long>(required), tensor->data,
                     reinterpret_cast<void *>(static_cast<uintptr_t>(base)),
                     static_cast<unsigned long long>(size));
    }
    return D41F_OK;
}

struct BufferGate {
    const d41f_tensor *tensor;
    const char *role;
    uintptr_t alignment;
};

int32_t gate_buffers(const BufferGate *gates, int32_t count) {
    for (int32_t i = 0; i < count; ++i) {
        int32_t rc = require_device(gates[i].tensor, gates[i].role);
        if (rc != D41F_OK) {
            return rc;
        }
        if (gates[i].alignment != 0) {
            rc = require_align(gates[i].tensor, gates[i].role, gates[i].alignment);
            if (rc != D41F_OK) {
                return rc;
            }
        }
        rc = require_capacity(gates[i].tensor, gates[i].role);
        if (rc != D41F_OK) {
            return rc;
        }
    }
    return D41F_OK;
}

const float *f32c(const d41f_tensor *t) { return static_cast<const float *>(t->data); }
/* bfloat16_t comes from the generated kernels' includes (cuda_bf16.h). */
const bfloat16_t *bf16c(const d41f_tensor *t) {
    return static_cast<const bfloat16_t *>(t->data);
}
bfloat16_t *bf16m(d41f_tensor *t) { return static_cast<bfloat16_t *>(t->data); }
/* The swiglu kernel declares its input non-const (TileLang emits every buffer
 * parameter mutable) but only reads it. */
bfloat16_t *bf16_mutable(const d41f_tensor *t) {
    return const_cast<bfloat16_t *>(static_cast<const bfloat16_t *>(t->data));
}

constexpr int32_t kF32 = D41F_DTYPE_F32;
constexpr int32_t kBF16 = D41F_DTYPE_BF16;

}  // namespace

extern "C" {

/* Number of bound variants in this translation unit. Used by the Rust side to
 * pin the dispatch table and to keep this object linked. */
int32_t d41f_cuda_w5v_ops_variant_count(void) { return 2; }

/* Weak: w4a_meta_decode_cuda.cu and w5g1_mhc_cuda.cu carry strong definitions,
 * and a link that only pulls this object still resolves it. */
__attribute__((weak)) uint32_t d41f_cuda_ops_active(void) { return 1u; }

const char *d41f_cuda_w5v_ops_last_variant(void) { return g_last_variant; }

/* ------------------------------------------------------------------------- */
/* d41f_vision_apply_rotary_2d                                               */
/* ------------------------------------------------------------------------- */

/* apply_rotary/interleaved_false: grid (seqlen, 1, 1), block 32, smem 0.
 * Kernel order (cos_sin_cache, x, seqlen, seqlen_offsets, seqlen_ro); the cache
 * row for a position is 64 f32 wide and the kernel splits it at 32 (cos, sin).
 * One block owns the whole 1024-wide row of one position (16 heads of 64), which
 * is also the row stride the export was built with. */
int32_t d41f_vision_apply_rotary_2d(const d41f_tensor *cos_sin_cache, d41f_tensor *x,
                                    int32_t seqlen_offset, int32_t interleaved, void *stream) {
    constexpr const char *entry = "d41f_vision_apply_rotary_2d";
    constexpr const char *variant = "apply_rotary/interleaved_false";
    if (interleaved != 0) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "%s[%s]: interleaved=%d, the exported variant is interleaved_false (x[c] "
                     "pairs with x[c+32]); re-export the kernel for the interleaved layout",
                     entry, variant, static_cast<int>(interleaved));
    }
    int32_t rc = require_desc(cos_sin_cache, "cos_sin_cache");
    if (rc != D41F_OK) return rc;
    rc = require_desc(x, "x");
    if (rc != D41F_OK) return rc;
    if (cos_sin_cache->ndim != 2) {
        return failf(D41F_ERR_SHAPE, "%s: cos_sin_cache must be 2-D [seqlen_ro, 64]", entry);
    }
    if (x->ndim != 2) {
        return failf(D41F_ERR_SHAPE, "%s: x must be 2-D [rows, 1024]", entry);
    }
    if (seqlen_offset < 0) {
        return failf(D41F_ERR_INVALID, "%s: seqlen_offset %d is negative", entry,
                     static_cast<int>(seqlen_offset));
    }
    const int64_t rows = x->shape[0];
    const int64_t window = cos_sin_cache->shape[0];
    const int64_t cache_shape[2] = {window, kRotaryDim};
    const int64_t x_shape[2] = {rows, kRotaryRow};
    rc = require_shape(cos_sin_cache, "cos_sin_cache", kF32, 2, cache_shape);
    if (rc != D41F_OK) return rc;
    rc = require_shape(x, "x", kBF16, 2, x_shape);
    if (rc != D41F_OK) return rc;
    /* The cache rows are loaded as float4 (16-byte) vectors; x is moved with
     * uint2 (8-byte) copies, four bf16 lanes at a time. */
    const BufferGate gates[] = {{cos_sin_cache, "cos_sin_cache", 16}, {x, "x", 8}};
    rc = gate_buffers(gates, 2);
    if (rc != D41F_OK) return rc;
    note_variant(variant);
    clear_error();
    const LaunchGeometry &geom = kLaunches[kGeom_apply_rotary_2d];
    _rope_kernel_kernel<<<dim3(static_cast<unsigned>(rows), 1u, 1u),
                          static_cast<unsigned>(geom.threads), geom.smem,
                          static_cast<cudaStream_t>(stream)>>>(
        f32c(cos_sin_cache), bf16m(x), static_cast<int32_t>(rows), seqlen_offset,
        static_cast<int32_t>(window));
    return launch_error(entry, variant);
}

/* ------------------------------------------------------------------------- */
/* d41f_vision_swiglu                                                        */
/* ------------------------------------------------------------------------- */

/* swiglu_forward/bf16_2816: grid (148, 1, 1), block 1024, smem 0.
 * Kernel order (out, x, num_expanded_tokens). 143 of the 148 blocks work: 11
 * column chunks x 13 token groups of 32, walked with a 416-token stride, so the
 * grid is the export's SM count and not a function of n. The last five blocks
 * return immediately inside the kernel. */
int32_t d41f_vision_swiglu(const d41f_tensor *x, d41f_tensor *out, void *stream) {
    constexpr const char *entry = "d41f_vision_swiglu";
    constexpr const char *variant = "swiglu/bf16_2816";
    int32_t rc = require_desc(x, "x");
    if (rc != D41F_OK) return rc;
    if (x->ndim != 2) {
        return failf(D41F_ERR_SHAPE, "%s: x must be 2-D [n, 5632]", entry);
    }
    const int64_t n = x->shape[0];
    const int64_t x_shape[2] = {n, kSwigluCols};
    const int64_t out_shape[2] = {n, kSwigluHidden};
    rc = require_shape(x, "x", kBF16, 2, x_shape);
    if (rc != D41F_OK) return rc;
    rc = require_shape(out, "out", kBF16, 2, out_shape);
    if (rc != D41F_OK) return rc;
    /* Both sides are moved with uint4 (16-byte) copies. */
    const BufferGate gates[] = {{x, "x", 16}, {out, "out", 16}};
    rc = gate_buffers(gates, 2);
    if (rc != D41F_OK) return rc;
    note_variant(variant);
    clear_error();
    const LaunchGeometry &geom = kLaunches[kGeom_swiglu];
    static_assert(D41F_VISION_SWIGLU_GRID >=
                      D41F_VISION_SWIGLU_CHUNKS * D41F_VISION_SWIGLU_GROUPS,
                  "the persistent swiglu grid must cover 11 x 13 working blocks");
    swiglu_forward_and_per_token_cast_kernel_cuda_kernel<<<dim3(D41F_VISION_SWIGLU_GRID, 1u, 1u),
                                                          static_cast<unsigned>(geom.threads),
                                                          geom.smem,
                                                          static_cast<cudaStream_t>(stream)>>>(
        bf16m(out), bf16_mutable(x), static_cast<int32_t>(n));
    return launch_error(entry, variant);
}

}  // extern "C"
