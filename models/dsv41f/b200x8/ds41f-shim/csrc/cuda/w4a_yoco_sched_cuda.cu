/* w4a_yoco_sched_cuda.cu - CUDA binding for the "yoco", "kv index" and
 * "sched" entries.
 *
 * Binds five offline TileLang variants behind three C ABI entries:
 *
 *   d41f_yoco_cp_boundary_fused          <- yoco_cp_boundary_fused_tl/cp2
 *                                           yoco_cp_boundary_fused_tl/cp4
 *                                           (two kernels each: prefix, scatter)
 *   d41f_convert_kv_index                <- convert_kv_index_tl/s4_k8_n64_bs64
 *   d41f_seqlens_q_by_confidence_rates   <- compute_seqlens_q_by_confidence_rates_tl/nextn1
 *                                           compute_seqlens_q_by_confidence_rates_tl/nextn3
 *                                           (two kernels each: phase 1, phase 2)
 *
 * The rules of csrc/cuda/w4b_gather_kvcache_cuda.cu apply unchanged:
 *
 * 1. kernel.cu is included verbatim; each include renames the factory symbols
 *    (every variant of one factory exports the same names, and the multi-kernel
 *    entries export two).
 * 2. Argument order is the manifest `params_cu_order` (outputs first).
 * 3. Grid/block/smem come from `host_c_authoritative`:
 *      - yoco prefix:  grid (cp_size + 1, 1, 1), block 256, smem 1024
 *        (`extern __shared__ int vals[]` holds 256 ints);
 *      - yoco scatter: grid (ceil(total_q_c/256) + ceil(contrib_pad_len/256), 1, 1),
 *        block 256, smem 0;
 *      - convert_kv_index: grid (4, b, 1), block 128, smem 0;
 *      - seqlens phase 1: grid (num_seqs, 1, 1), block 128, smem 0;
 *      - seqlens phase 2: grid (num_seqs, 1, 1), block 128, smem 512
 *        (the 128-lane AllReduce workspace). The manifest's parsed grid for
 *        phase 2 is "low: host stack has an extra trailing slot"; host.c is the
 *        authority, exactly as the group header warns.
 *
 * Only the cp2 and cp4 variants are exported for the YOCO boundary, so
 * cp_size 1 / 3 / > 4 are D41F_ERR_UNSUPPORTED; convert_kv_index is bound only
 * for (s,k,n,block_size) = (4,8,64,64); the scheduling entry is bound only for
 * nextn 1 and 3 (there is no nextn2 artifact).
 *
 * The YOCO entry needs a private device scratch table (`cu_lens`, (cp_size+1) x
 * (batch_size+1) int32) exactly like the upstream Python wrapper, which
 * allocates it per call and never exposes it. This TU allocates it with
 * cudaMalloc, runs both kernels on the caller's stream, synchronises that stream
 * once and frees it: the free has to happen after the scatter kernel has read
 * the table, and a stream-ordered free is not part of the ABI we promise. The
 * sync is the price of not keeping an unsynchronised process-wide arena.
 *
 * Device error attribution (the fix for an earlier unattributed sticky error):
 * every launch goes through `launch()`, which calls cudaGetLastError() right
 * after the launch and, on a non-success code, records
 * "entry=<name> variant=<name> cuda=<code>" in d41f_internal_set_error and
 * returns D41F_ERR_BACKEND.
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
#include "d41f_abi_w4a_yoco.h"
#include "d41f_abi_w4a_sched.h"
#include "d41f_internal.h"

/* ------------------------------------------------------------------ kernels */

/* The vendored debug.h defines two non-inline __device__ entities with external
 * linkage; every launcher TU renames them to its own pair. */
#define debug_print_msg tl_w4a_yoco_sched_debug_print_msg
#define debug_print_buffer_value tl_w4a_yoco_sched_debug_print_buffer_value

#define _yoco_cp_boundary_fused_kernel _w4a_yoco_prefix_kernel_cp2
#define _yoco_cp_boundary_fused_kernel_1 _w4a_yoco_scatter_kernel_cp2
#include "../../../vendor/TileLang/kernels/w4a/yoco_cp_boundary_fused_tl/cp2/kernel.cu"
#undef _yoco_cp_boundary_fused_kernel
#undef _yoco_cp_boundary_fused_kernel_1

#define _yoco_cp_boundary_fused_kernel _w4a_yoco_prefix_kernel_cp4
#define _yoco_cp_boundary_fused_kernel_1 _w4a_yoco_scatter_kernel_cp4
#include "../../../vendor/TileLang/kernels/w4a/yoco_cp_boundary_fused_tl/cp4/kernel.cu"
#undef _yoco_cp_boundary_fused_kernel
#undef _yoco_cp_boundary_fused_kernel_1

#define _convert_kv_index_kernel _w4a_convert_kv_index_kernel_s4_k8_n64_bs64
#include "../../../vendor/TileLang/kernels/w4bcd/convert_kv_index_tl/s4_k8_n64_bs64/kernel.cu"
#undef _convert_kv_index_kernel

#define _compute_seqlens_q_by_confidence_rates_kernel _w4a_seqlens_p1_kernel_nextn1
#define _compute_seqlens_q_by_confidence_rates_kernel_1 _w4a_seqlens_p2_kernel_nextn1
#include "../../../vendor/TileLang/kernels/w4a/compute_seqlens_q_by_confidence_rates_tl/nextn1/kernel.cu"
#undef _compute_seqlens_q_by_confidence_rates_kernel
#undef _compute_seqlens_q_by_confidence_rates_kernel_1

#define _compute_seqlens_q_by_confidence_rates_kernel _w4a_seqlens_p1_kernel_nextn3
#define _compute_seqlens_q_by_confidence_rates_kernel_1 _w4a_seqlens_p2_kernel_nextn3
#include "../../../vendor/TileLang/kernels/w4a/compute_seqlens_q_by_confidence_rates_tl/nextn3/kernel.cu"
#undef _compute_seqlens_q_by_confidence_rates_kernel
#undef _compute_seqlens_q_by_confidence_rates_kernel_1

#undef debug_print_msg
#undef debug_print_buffer_value

/* Variant bookkeeping for the parity harnesses (declared before the helpers so
 * launch() can record the selected variant). This TU owns its own accessor; the
 * naming follows the idx/kv and gather/kvcache TUs. d41f_cuda_ops_active is
 * defined weakly here so a link that only pulls this object still resolves it,
 * while the strong definition in w4a_meta_decode_cuda.cu wins whenever that
 * object is linked too. */
static thread_local const char *g_last_variant = "";

static void note_variant(const char *name) { g_last_variant = name; }

/* ------------------------------------------------ scheduling launch table --- */
/* Single source of truth for the (grid rule, threads, dynamic smem) triple of the
 * two scheduling phases, read ONLY from this file: the launcher expands it into
 * an enum + table and dispatches through that table, and the non-GPU gate
 * (src/w4a_sched.rs::launcher_geometry_matches_the_exported_host_stack) parses
 * the same four lines as text and compares them with the raw launch stack in
 * each variant's host.c.
 *
 * Why host.c and not the manifest: the exporter's derived `dyn_smem` /
 * `host_c_authoritative.smem` fields are known to under-report, and the parsed
 * `grid` of phase 2 is documented "low" (`[num_seqs,128,1]`). The raw stack of
 * nextn1/nextn3 is, for both phases:
 *
 *   [args (n)..., grid.x, block.x, block.y, block.z, smem, trailing 0]
 *
 * i.e. grid.x = slot n, block = slots n+1..n+3, smem = slot n+4. Phase 1 carries
 * smem 0 and phase 2 carries 512 (the 128-lane AllReduce workspace of
 * `extern __shared__ int workspace[]`).
 *
 * Each line: D41F_W4A_SCHED_LAUNCH(<id>, <threads>, <dynamic smem bytes>,
 *                                 <grid rule>, <renamed kernel symbol>,
 *                                 "<host.c path under vendor/TileLang/kernels>")
 * The grid rule token is GRID_NUM_SEQS (grid.x = num_seqs); the gate checks that
 * host.c's grid slot really is `num_seqs`, so changing the rule here (or the
 * export) turns the test red. */
enum { GRID_NUM_SEQS = 0 };

#define D41F_W4A_SCHED_LAUNCH_TABLE(X)                                             \
    X(nextn1_phase1, 128, 0, GRID_NUM_SEQS, _w4a_seqlens_p1_kernel_nextn1,          \
      "w4a/compute_seqlens_q_by_confidence_rates_tl/nextn1/host.c")                \
    X(nextn1_phase2, 128, 512, GRID_NUM_SEQS, _w4a_seqlens_p2_kernel_nextn1,        \
      "w4a/compute_seqlens_q_by_confidence_rates_tl/nextn1/host.c")                \
    X(nextn3_phase1, 128, 0, GRID_NUM_SEQS, _w4a_seqlens_p1_kernel_nextn3,          \
      "w4a/compute_seqlens_q_by_confidence_rates_tl/nextn3/host.c")                \
    X(nextn3_phase2, 128, 512, GRID_NUM_SEQS, _w4a_seqlens_p2_kernel_nextn3,        \
      "w4a/compute_seqlens_q_by_confidence_rates_tl/nextn3/host.c")

enum SchedLaunchId {
#define D41F_W4A_SCHED_ENUM_ROW(id, ...) k##id,
    D41F_W4A_SCHED_LAUNCH_TABLE(D41F_W4A_SCHED_ENUM_ROW)
#undef D41F_W4A_SCHED_ENUM_ROW
};

struct SchedLaunch {
    const char *id;
    int32_t threads;
    int32_t smem;
    int32_t grid;
    const void *kernel;
};

static const SchedLaunch kSchedLaunches[] = {
#define D41F_W4A_SCHED_TABLE_ROW(id, threads, smem, grid, kernel, host) \
    {#id, threads, smem, grid, reinterpret_cast<const void *>(&kernel)},
    D41F_W4A_SCHED_LAUNCH_TABLE(D41F_W4A_SCHED_TABLE_ROW)
#undef D41F_W4A_SCHED_TABLE_ROW
};

static_assert(sizeof(kSchedLaunches) / sizeof(kSchedLaunches[0]) == 4,
              "the scheduling table must cover both phases of nextn1 and nextn3");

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

/* The CUDA runtime entry points this TU needs, resolved once per process. */
struct Runtime {
    cudaError_t (*launch_kernel)(const void *, dim3, dim3, void **, size_t, cudaStream_t);
    cudaError_t (*last_error)();
    cudaError_t (*malloc)(void **, size_t);
    cudaError_t (*free)(void *);
    cudaError_t (*stream_synchronize)(cudaStream_t);
};

const Runtime &runtime() {
    static Runtime rt = []() -> Runtime {
        Runtime table{};
        static const char *const names[] = {"libcudart.so.13", "libcudart.so.12",
                                           "libcudart.so", nullptr};
        void *handle = nullptr;
        for (int i = 0; names[i] != nullptr && handle == nullptr; ++i) {
            handle = dlopen(names[i], RTLD_NOW | RTLD_LOCAL);
        }
        if (handle == nullptr) {
            return table;
        }
        table.launch_kernel =
            reinterpret_cast<decltype(table.launch_kernel)>(dlsym(handle, "cudaLaunchKernel"));
        table.last_error =
            reinterpret_cast<decltype(table.last_error)>(dlsym(handle, "cudaGetLastError"));
        table.malloc = reinterpret_cast<decltype(table.malloc)>(dlsym(handle, "cudaMalloc"));
        table.free = reinterpret_cast<decltype(table.free)>(dlsym(handle, "cudaFree"));
        table.stream_synchronize = reinterpret_cast<decltype(table.stream_synchronize)>(
            dlsym(handle, "cudaStreamSynchronize"));
        return table;
    }();
    return rt;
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

/* Launches one kernel on `stream` and attributes any device error to entry +
 * variant. cudaLaunchKernel returns the launch-time status; cudaGetLastError()
 * additionally drains a sticky error left by an earlier launch. */
int32_t launch(const char *entry, const char *variant, const void *kernel, dim3 grid, dim3 block,
               void **args, size_t smem, void *stream) {
    const Runtime &rt = runtime();
    if (rt.launch_kernel == nullptr) {
        return failf(D41F_ERR_BACKEND,
                     "w4a yoco/sched: entry=%s variant=%s no CUDA runtime (cudaLaunchKernel) "
                     "available; set DS41F_WITH_CUDA_OPS only on a host with libcudart",
                     entry, variant);
    }
    const cudaError_t status = rt.launch_kernel(kernel, grid, block, args, smem,
                                                static_cast<cudaStream_t>(stream));
    if (status != cudaSuccess) {
        return failf(D41F_ERR_BACKEND,
                     "w4a yoco/sched: entry=%s variant=%s cudaLaunchKernel=%d", entry, variant,
                     static_cast<int>(status));
    }
    if (strict_sync() && rt.stream_synchronize != nullptr) {
        const cudaError_t sync_status = rt.stream_synchronize(static_cast<cudaStream_t>(stream));
        if (sync_status != cudaSuccess) {
            if (rt.last_error != nullptr) {
                (void)rt.last_error();
            }
            return failf(D41F_ERR_BACKEND,
                         "w4a yoco/sched: entry=%s variant=%s cudaStreamSynchronize=%d", entry,
                         variant, static_cast<int>(sync_status));
        }
    }
    if (rt.last_error != nullptr) {
        const cudaError_t sticky = rt.last_error();
        if (sticky != cudaSuccess) {
            return failf(D41F_ERR_BACKEND,
                         "w4a yoco/sched: entry=%s variant=%s cudaGetLastError=%d", entry,
                         variant, static_cast<int>(sticky));
        }
    }
    note_variant(variant);
    return D41F_OK;
}

/* Descriptor gates, same conventions as the other launcher TUs. */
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

/* Dense row-major: the emitted code bakes the row width in as a flat offset. */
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

/* Ceiling division for a non-negative extent. */
int64_t ceil_div(int64_t value, int64_t divisor) { return (value + divisor - 1) / divisor; }

}  // namespace

extern "C" void d41f_cuda_ops_anchor_w4a_yoco_sched(void) {}

extern "C" {

__attribute__((weak)) uint32_t d41f_cuda_ops_active(void) { return 1u; }

int32_t d41f_cuda_w4a_yoco_sched_variant_count(void) { return 5; }

const char *d41f_cuda_w4a_yoco_sched_last_variant(void) { return g_last_variant; }

/* ------------------------------------------------- yoco cp boundary --- */
int32_t d41f_yoco_cp_boundary_fused(const d41f_tensor *cu_seqlens_q,
                                    const d41f_tensor *cu_seqlens_q_c,
                                    d41f_tensor *yoco_contrib_index,
                                    d41f_tensor *yoco_gathered_reverse_index, int32_t cp_size,
                                    int32_t cp_rank, void *stream) {
    const char *entry = "d41f_yoco_cp_boundary_fused";
    int32_t rc = require_flat(cu_seqlens_q, "yoco_cp_boundary_fused: cu_seqlens_q", D41F_DTYPE_I32);
    if (rc == D41F_OK) {
        rc = require_flat(cu_seqlens_q_c, "yoco_cp_boundary_fused: cu_seqlens_q_c",
                          D41F_DTYPE_I32);
    }
    if (rc == D41F_OK) {
        rc = require_flat(yoco_contrib_index, "yoco_cp_boundary_fused: yoco_contrib_index",
                          D41F_DTYPE_I32);
    }
    if (rc == D41F_OK) {
        rc = require_flat(yoco_gathered_reverse_index,
                          "yoco_cp_boundary_fused: yoco_gathered_reverse_index", D41F_DTYPE_I32);
    }
    if (rc != D41F_OK) {
        return rc;
    }
    if (cp_size < 1) {
        return failf(D41F_ERR_INVALID, "yoco_cp_boundary_fused: cp_size must be >= 1, got %d",
                     static_cast<int>(cp_size));
    }
    if (cp_rank < 0 || cp_rank >= cp_size) {
        return failf(D41F_ERR_INVALID, "yoco_cp_boundary_fused: cp_rank %d is outside [0,%d)",
                     static_cast<int>(cp_rank), static_cast<int>(cp_size));
    }
    if (cu_seqlens_q->shape[0] != cu_seqlens_q_c->shape[0] || cu_seqlens_q->shape[0] < 2) {
        return failf(D41F_ERR_SHAPE,
                     "yoco_cp_boundary_fused: cu_seqlens_q / cu_seqlens_q_c hold %lld / %lld "
                     "entries; both must be batch_size + 1 >= 2",
                     static_cast<long long>(cu_seqlens_q->shape[0]),
                     static_cast<long long>(cu_seqlens_q_c->shape[0]));
    }
    const int64_t batch_size = cu_seqlens_q->shape[0] - 1;
    const int64_t total_q_c = yoco_gathered_reverse_index->shape[0];
    const int64_t contrib_pad_len = yoco_contrib_index->shape[0];

    /* Only the cp2 and cp4 artifacts exist. */
    if (cp_size != 2 && cp_size != 4) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "yoco_cp_boundary_fused: no CUDA kernel for variant (cp_size=%d); bound "
                     "variants are {yoco_cp_boundary_fused_tl/cp2, "
                     "yoco_cp_boundary_fused_tl/cp4}",
                     static_cast<int>(cp_size));
    }
    if (batch_size > INT32_MAX || total_q_c > INT32_MAX || contrib_pad_len > INT32_MAX) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "yoco_cp_boundary_fused: geometry does not fit the kernel's int parameters");
    }
    /* The scatter kernel flattens (rank, ordinal) as rank * contrib_pad_len +
     * ordinal, so the product has to fit int32 (the group header states it too). */
    if (static_cast<int64_t>(cp_size) * contrib_pad_len > INT32_MAX) {
        return failf(D41F_ERR_INVALID,
                     "yoco_cp_boundary_fused: cp_size * contrib_pad_len = %lld does not fit int32",
                     static_cast<long long>(static_cast<int64_t>(cp_size) * contrib_pad_len));
    }

    const int64_t scratch_ints = (static_cast<int64_t>(cp_size) + 1) * (batch_size + 1);
    const size_t scratch_bytes = static_cast<size_t>(scratch_ints) * sizeof(int32_t);
    const Runtime &rt = runtime();
    if (rt.malloc == nullptr || rt.free == nullptr || rt.stream_synchronize == nullptr) {
        return failf(D41F_ERR_BACKEND,
                     "yoco_cp_boundary_fused: the CUDA runtime is missing cudaMalloc/cudaFree/"
                     "cudaStreamSynchronize; the private cu_lens table cannot be allocated");
    }
    void *scratch = nullptr;
    const cudaError_t alloc = rt.malloc(&scratch, scratch_bytes);
    if (alloc != cudaSuccess || scratch == nullptr) {
        return failf(D41F_ERR_BACKEND,
                     "yoco_cp_boundary_fused: cudaMalloc(%zu bytes for cu_lens) failed with %d",
                     scratch_bytes, static_cast<int>(alloc));
    }

    const char *variant = cp_size == 2 ? "yoco_cp_boundary_fused_tl/cp2"
                                       : "yoco_cp_boundary_fused_tl/cp4";
    const void *prefix_kernel =
        cp_size == 2 ? reinterpret_cast<const void *>(&_w4a_yoco_prefix_kernel_cp2)
                     : reinterpret_cast<const void *>(&_w4a_yoco_prefix_kernel_cp4);
    const void *scatter_kernel =
        cp_size == 2 ? reinterpret_cast<const void *>(&_w4a_yoco_scatter_kernel_cp2)
                     : reinterpret_cast<const void *>(&_w4a_yoco_scatter_kernel_cp4);

    int *scratch_data = static_cast<int *>(scratch);
    const int *cu_q = static_cast<const int *>(cu_seqlens_q->data);
    const int *cu_qc = static_cast<const int *>(cu_seqlens_q_c->data);
    int32_t batch32 = static_cast<int32_t>(batch_size);

    /* Phase 1: the private per-rank prefix table (cp_size + 1 rows). */
    void *prefix_args[] = {&scratch_data, &cu_q, &cu_qc, &batch32};
    rc = launch(entry, variant, prefix_kernel,
                dim3(static_cast<unsigned>(cp_size + 1), 1, 1), dim3(256, 1, 1), prefix_args, 1024,
                stream);
    if (rc != D41F_OK) {
        rt.free(scratch);
        return rc;
    }

    /* Phase 2: the two output tables, one grid covering the compact tokens and
     * the padded contribution slots (host.c's grid). */
    int *contrib_data = static_cast<int *>(yoco_contrib_index->data);
    int *reverse_data = static_cast<int *>(yoco_gathered_reverse_index->data);
    int32_t contrib32 = static_cast<int32_t>(contrib_pad_len);
    int32_t total_q_c32 = static_cast<int32_t>(total_q_c);
    void *scatter_args[] = {&scratch_data, &cu_q,         &cu_qc,       &contrib_data,
                            &reverse_data, &batch32,      &contrib32,   &cp_rank,
                            &total_q_c32};
    const int64_t scatter_blocks =
        ceil_div(total_q_c, 256) + ceil_div(contrib_pad_len, 256);
    rc = launch(entry, variant, scatter_kernel,
                dim3(static_cast<unsigned>(scatter_blocks), 1, 1), dim3(256, 1, 1), scatter_args, 0,
                stream);
    if (rc != D41F_OK) {
        rt.free(scratch);
        return rc;
    }

    /* The table has to outlive the scatter kernel, so drain the caller's stream
     * before freeing it. A launch failure above already freed it. */
    const cudaError_t sync = rt.stream_synchronize(static_cast<cudaStream_t>(stream));
    const cudaError_t freed = rt.free(scratch);
    if (sync != cudaSuccess) {
        return failf(D41F_ERR_BACKEND,
                     "yoco_cp_boundary_fused: cudaStreamSynchronize before freeing cu_lens "
                     "failed with %d (variant=%s)",
                     static_cast<int>(sync), variant);
    }
    if (freed != cudaSuccess) {
        return failf(D41F_ERR_BACKEND,
                     "yoco_cp_boundary_fused: cudaFree(cu_lens) failed with %d (variant=%s)",
                     static_cast<int>(freed), variant);
    }
    return D41F_OK;
}

/* ----------------------------------------------------- convert_kv_index --- */
int32_t d41f_convert_kv_index(const d41f_tensor *context_lens, const d41f_tensor *block_tables,
                              d41f_tensor *topk_idxs, int32_t s, int32_t k, int32_t n,
                              int32_t block_size, void *stream) {
    const char *entry = "d41f_convert_kv_index";
    int32_t rc = require_dense_matrix(context_lens, "convert_kv_index: context_lens", D41F_DTYPE_I32);
    if (rc == D41F_OK) {
        rc = require_dense_matrix(block_tables, "convert_kv_index: block_tables", D41F_DTYPE_I32);
    }
    if (rc == D41F_OK) {
        rc = require_tensor(topk_idxs, "convert_kv_index: topk_idxs", 3, D41F_DTYPE_I32);
    }
    if (rc != D41F_OK) {
        return rc;
    }
    if (s < 1 || k < 1 || n < 1 || block_size < 1) {
        return failf(D41F_ERR_INVALID,
                     "convert_kv_index: s/k/n/block_size must be >= 1, got %d/%d/%d/%d",
                     static_cast<int>(s), static_cast<int>(k), static_cast<int>(n),
                     static_cast<int>(block_size));
    }
    if (context_lens->shape[0] != block_tables->shape[0] ||
        topk_idxs->shape[0] != context_lens->shape[0] || context_lens->shape[1] != s ||
        block_tables->shape[1] != n || topk_idxs->shape[1] != s || topk_idxs->shape[2] != k) {
        return failf(D41F_ERR_SHAPE,
                     "convert_kv_index: descriptors are context_lens (%lld,%lld), block_tables "
                     "(%lld,%lld), topk_idxs (%lld,%lld,%lld); expected b rows and "
                     "(b,%d), (b,%d), (b,%d,%d)",
                     static_cast<long long>(context_lens->shape[0]),
                     static_cast<long long>(context_lens->shape[1]),
                     static_cast<long long>(block_tables->shape[0]),
                     static_cast<long long>(block_tables->shape[1]),
                     static_cast<long long>(topk_idxs->shape[0]),
                     static_cast<long long>(topk_idxs->shape[1]),
                     static_cast<long long>(topk_idxs->shape[2]), static_cast<int>(s),
                     static_cast<int>(n), static_cast<int>(s), static_cast<int>(k));
    }
    /* The emitted code indexes the (b, s, k) tensor as a flat
     * b*s*k + s_i*k + k_i offset, so the inner strides are baked in. */
    if (topk_idxs->stride[2] != 1 || topk_idxs->stride[1] != k ||
        topk_idxs->stride[0] != static_cast<int64_t>(s) * k) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "convert_kv_index: the bound kernel bakes a dense (b,%d,%d) topk_idxs, got "
                     "stride (%lld,%lld,%lld)",
                     static_cast<int>(s), static_cast<int>(k),
                     static_cast<long long>(topk_idxs->stride[0]),
                     static_cast<long long>(topk_idxs->stride[1]),
                     static_cast<long long>(topk_idxs->stride[2]));
    }
    const int64_t b = topk_idxs->shape[0];

    /* Only the s=4, k=8, n=64, block_size=64 artifact exists. */
    if (s != 4 || k != 8 || n != 64 || block_size != 64) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "convert_kv_index: no CUDA kernel for variant (s=%d, k=%d, n=%d, "
                     "block_size=%d); bound variants are "
                     "{convert_kv_index_tl/s4_k8_n64_bs64: s=4, k=8, n=64, block_size=64}",
                     static_cast<int>(s), static_cast<int>(k), static_cast<int>(n),
                     static_cast<int>(block_size));
    }
    if (b > INT32_MAX) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "convert_kv_index: %lld rows do not fit the kernel's int parameter",
                     static_cast<long long>(b));
    }
    if (!aligned_to(context_lens->data, 4) || !aligned_to(block_tables->data, 4) ||
        !aligned_to(topk_idxs->data, 4)) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "convert_kv_index: the int32 tables must be 4-byte aligned");
    }

    const int *bt_data = static_cast<const int *>(block_tables->data);
    const int *cl_data = static_cast<const int *>(context_lens->data);
    int *topk_data = static_cast<int *>(topk_idxs->data);
    int32_t b32 = static_cast<int32_t>(b);
    void *args[] = {&bt_data, &cl_data, &topk_data, &b32};
    /* host.c: grid (s, b, 1), block 128, smem 0. */
    return launch(entry, "convert_kv_index_tl/s4_k8_n64_bs64",
                  reinterpret_cast<const void *>(&_w4a_convert_kv_index_kernel_s4_k8_n64_bs64),
                  dim3(static_cast<unsigned>(s), static_cast<unsigned>(b), 1), dim3(128, 1, 1),
                  args, 0, stream);
}

/* ------------------------------------------- seqlens by confidence rates --- */
int32_t d41f_seqlens_q_by_confidence_rates(const d41f_tensor *remap,
                                           const d41f_tensor *prev_confidence_rates,
                                           d41f_tensor *cum_rates, d41f_tensor *seqlens_q,
                                           int32_t nextn, int32_t total_q, void *stream) {
    const char *entry = "d41f_seqlens_q_by_confidence_rates";
    int32_t rc = require_flat(remap, "seqlens_q_by_confidence_rates: remap", D41F_DTYPE_I32);
    if (rc == D41F_OK) {
        rc = require_dense_matrix(prev_confidence_rates,
                                  "seqlens_q_by_confidence_rates: prev_confidence_rates",
                                  D41F_DTYPE_F32);
    }
    if (rc == D41F_OK) {
        rc = require_dense_matrix(cum_rates, "seqlens_q_by_confidence_rates: cum_rates",
                                  D41F_DTYPE_F32);
    }
    if (rc == D41F_OK) {
        rc = require_flat(seqlens_q, "seqlens_q_by_confidence_rates: seqlens_q", D41F_DTYPE_I32);
    }
    if (rc != D41F_OK) {
        return rc;
    }
    if (nextn < 1) {
        return failf(D41F_ERR_INVALID, "seqlens_q_by_confidence_rates: nextn must be >= 1, got %d",
                     static_cast<int>(nextn));
    }
    const int64_t num_seqs = remap->shape[0];
    const int64_t n_prev_seq = prev_confidence_rates->shape[0];
    if (num_seqs < 1 || cum_rates->shape[0] != num_seqs || seqlens_q->shape[0] != num_seqs ||
        prev_confidence_rates->shape[1] != static_cast<int64_t>(nextn) ||
        cum_rates->shape[1] != static_cast<int64_t>(nextn)) {
        return failf(D41F_ERR_SHAPE,
                     "seqlens_q_by_confidence_rates: remap/cum_rates/seqlens_q hold %lld/%lld/%lld "
                     "rows and prev_confidence_rates is (%lld,%lld); expected num_seqs rows and a "
                     "nextn = %d wide rate table",
                     static_cast<long long>(num_seqs), static_cast<long long>(cum_rates->shape[0]),
                     static_cast<long long>(seqlens_q->shape[0]),
                     static_cast<long long>(n_prev_seq),
                     static_cast<long long>(prev_confidence_rates->shape[1]),
                     static_cast<int>(nextn));
    }
    if (num_seqs > INT32_MAX || n_prev_seq > INT32_MAX) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "seqlens_q_by_confidence_rates: geometry does not fit the kernel's int "
                     "parameters");
    }
    /* The ranking kernel carries the flat position `seq * nextn + pos` and the
     * rank counter in int32 (the export has no 64-bit variant). */
    if (num_seqs * static_cast<int64_t>(nextn) > INT32_MAX) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "seqlens_q_by_confidence_rates: num_seqs * nextn = %lld does not fit int32",
                     static_cast<long long>(num_seqs * static_cast<int64_t>(nextn)));
    }
    /* Only nextn 1 and 3 are exported (there is no nextn2 artifact). */
    if (nextn != 1 && nextn != 3) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "seqlens_q_by_confidence_rates: no CUDA kernel for variant (nextn=%d); bound "
                     "variants are {compute_seqlens_q_by_confidence_rates_tl/nextn1, "
                     "compute_seqlens_q_by_confidence_rates_tl/nextn3}",
                     static_cast<int>(nextn));
    }
    if (!aligned_to(remap->data, 4) || !aligned_to(seqlens_q->data, 4)) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "seqlens_q_by_confidence_rates: the int32 tables must be 4-byte aligned");
    }

    /* Dispatch through the single-sourced table: (grid rule, threads, smem) come
     * from kSchedLaunches, which the non-GPU geometry gate checks against the
     * exported host.c stack line by line. */
    const bool nextn1 = nextn == 1;
    const SchedLaunch &row1 = kSchedLaunches[nextn1 ? knextn1_phase1 : knextn3_phase1];
    const SchedLaunch &row2 = kSchedLaunches[nextn1 ? knextn1_phase2 : knextn3_phase2];
    const char *variant = nextn1 ? "compute_seqlens_q_by_confidence_rates_tl/nextn1"
                                 : "compute_seqlens_q_by_confidence_rates_tl/nextn3";
    float *cum_data = static_cast<float *>(cum_rates->data);
    const float *prev_data = static_cast<const float *>(prev_confidence_rates->data);
    const int *remap_data = static_cast<const int *>(remap->data);
    int *seqlens_data = static_cast<int *>(seqlens_q->data);
    int32_t n_prev32 = static_cast<int32_t>(n_prev_seq);
    int32_t num_seqs32 = static_cast<int32_t>(num_seqs);
    if (row1.grid != GRID_NUM_SEQS || row2.grid != GRID_NUM_SEQS) {
        return failf(D41F_ERR_BACKEND,
                     "seqlens_q_by_confidence_rates: the launch table names a grid rule this "
                     "dispatcher does not implement");
    }
    const dim3 grid(static_cast<unsigned>(num_seqs), 1, 1);

    /* Phase 1 on the caller's stream, then phase 2 on the same stream: plain
     * stream order supplies the dependency (no PDL attribute is used). */
    void *phase1_args[] = {&cum_data, &prev_data, &remap_data, &n_prev32, &num_seqs32};
    rc = launch(entry, variant, row1.kernel, grid, dim3(static_cast<unsigned>(row1.threads), 1, 1),
                phase1_args, static_cast<size_t>(row1.smem), stream);
    if (rc != D41F_OK) {
        return rc;
    }
    void *phase2_args[] = {&cum_data, &seqlens_data, &num_seqs32, &total_q};
    return launch(entry, variant, row2.kernel, grid, dim3(static_cast<unsigned>(row2.threads), 1, 1),
                  phase2_args, static_cast<size_t>(row2.smem), stream);
}

}  // extern "C"
