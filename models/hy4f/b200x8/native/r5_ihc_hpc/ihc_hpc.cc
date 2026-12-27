// SPDX-License-Identifier: Apache-2.0
// Hy4f iHC candidate 3: the extern "C" host shell over hpc-ops' iHC (ihc_hpc.h). Host code only:
// it is compiled by the host C++ compiler (g++), never by nvcc, so it cannot hold device code.
// hpc-ops' iHC.cu is compiled unchanged next to it (by an internal build script).
//
// What the shell adds around hpc::iHC::fuse_ihc_*_async (which return void, silently skip
// unsupported shapes and never check their launches):
//   * named refusals before any CUDA call that launches: rows, null or misaligned pointers,
//     overlapping operands, the implicit default streams, non-finite scalars, use_pdl not 0/1, and
//     a CUDA error already pending on the thread (so the error read after the launch is the
//     launch's own);
//   * the fixed shapes (hc_mult 4, hidden 3072, no fused RMSNorm) and an explicit use_pdl;
//   * one fixed post_pre path: scratch is always passed (two-stage) for every T;
//   * cudaGetLastError after the launch, returned as the status.
//
// hpc::get_sm_count: hpc-ops defines it in src/utils/utils.cc, which includes torch and queries
// device 0 once for the process. The shell defines it here instead: the multiprocessor count of
// the calling thread's current device (cudaDeviceGetAttribute), cached per device. iHC.cu calls it
// only in launch_post (the post kernel's column split, block_per_row = ceil(SMs / T) capped at 6);
// that split does not change any element's arithmetic (one thread computes each output element
// as post * output + residual). The shell is compiled with hidden visibility and linked into the
// same shared library as iHC.o, so the reference binds to this definition at link time and cannot
// be interposed (the build checks that the symbol is neither exported nor imported).
//
// English-only code (gate: scripts/check-code-english.sh).
#include "ihc_hpc.h"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <atomic>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>

#include "src/iHC/iHC.h"

namespace {

constexpr int kHcMult = HY4F_IHC_HPC_HC_MULT;
constexpr int kHidden = HY4F_IHC_HPC_HIDDEN;
constexpr size_t kBf16 = 2;
constexpr size_t kF32 = 4;
constexpr size_t kStreamRow = static_cast<size_t>(kHcMult) * kHidden * kBf16;  // [4, 3072] BF16
constexpr size_t kHiddenRow = static_cast<size_t>(kHidden) * kBf16;            // [3072] BF16
constexpr size_t kGateRow = static_cast<size_t>(kHcMult) * kF32;                // [4] F32
constexpr size_t kScratchRow = static_cast<size_t>(HY4F_IHC_HPC_SCRATCH_ROW_FLOATS) * kF32;
constexpr size_t kFnBytes = static_cast<size_t>(2 * kHcMult) * kHcMult * kHidden * kF32;    // [8, 24576]
constexpr size_t kHeadFnBytes = static_cast<size_t>(kHcMult) * kHcMult * kHidden * kF32;    // [4, 24576]

// iHC.cu's launch constants: 256 threads x 8 elements per thread over the hidden size.
static_assert(kHidden % (256 * 8) == 0 && kHidden / (256 * 8) == HY4F_IHC_HPC_POST_PRE_CHUNKS,
              "post_pre stage 1 chunks");
static_assert(HY4F_IHC_HPC_SCRATCH_ROW_FLOATS == HY4F_IHC_HPC_POST_PRE_CHUNKS * (2 * kHcMult + 1),
              "scratch row");

thread_local char last_error[512];

__attribute__((format(printf, 2, 3))) int fail(int code, const char *format, ...) {
    va_list args;
    va_start(args, format);
    std::vsnprintf(last_error, sizeof(last_error), format, args);
    va_end(args);
    return code;
}

const char *error_name(cudaError_t rc) {
    const char *name = cudaGetErrorName(rc);
    return name ? name : "an unknown cudaError_t";
}

// The multiprocessor count of the current device, cached per device (0: not yet queried).
constexpr int kMaxDevices = 64;
std::atomic<int> sm_counts[kMaxDevices];

cudaError_t current_sm_count(int *out) {
    int device = -1;
    cudaError_t rc = cudaGetDevice(&device);
    if (rc != cudaSuccess) return rc;
    const bool cached = device >= 0 && device < kMaxDevices;
    if (cached) {
        const int count = sm_counts[device].load(std::memory_order_relaxed);
        if (count > 0) {
            *out = count;
            return cudaSuccess;
        }
    }
    int count = 0;
    rc = cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device);
    if (rc != cudaSuccess) return rc;
    if (count <= 0) return cudaErrorInvalidValue;
    if (cached) sm_counts[device].store(count, std::memory_order_relaxed);
    *out = count;
    return cudaSuccess;
}

struct operand {
    const char *name;
    uintptr_t address;
    size_t bytes;
    size_t align;
};

bool overlap(const operand &a, const operand &b) {
    return a.address >= b.address ? a.address - b.address < b.bytes : b.address - a.address < a.bytes;
}

// An output may share its span with exactly one input when the kernels allow it in place.
struct inplace {
    int output;
    int input;
};

// Non-null and aligned; every output (the operands from first_output on) disjoint from every
// other operand, except an allowed in-place pair naming the same span.
int check_operands(const operand *ops, int count, int first_output, const inplace *allowed, int allowed_count) {
    for (int i = 0; i < count; ++i) {
        if (!ops[i].address) return fail(HY4F_IHC_HPC_E_NULL, "%s is null", ops[i].name);
        if (ops[i].address % ops[i].align)
            return fail(HY4F_IHC_HPC_E_ALIGN, "%s is not %zu-byte aligned", ops[i].name, ops[i].align);
    }
    for (int o = first_output; o < count; ++o) {
        for (int j = 0; j < count; ++j) {
            if (j == o || !overlap(ops[o], ops[j])) continue;
            bool ok = false;
            for (int k = 0; k < allowed_count; ++k) {
                if (allowed[k].output == o && allowed[k].input == j && ops[o].address == ops[j].address &&
                    ops[o].bytes == ops[j].bytes)
                    ok = true;
            }
            if (!ok) return fail(HY4F_IHC_HPC_E_OVERLAP, "%s overlaps %s", ops[o].name, ops[j].name);
        }
    }
    return HY4F_IHC_HPC_OK;
}

int check_call(const void *stream, int rows, int use_pdl) {
    last_error[0] = '\0';
    if (!stream) return fail(HY4F_IHC_HPC_E_STREAM, "a null stream (the legacy default stream)");
    if (stream == static_cast<const void *>(cudaStreamLegacy) ||
        stream == static_cast<const void *>(cudaStreamPerThread))
        return fail(HY4F_IHC_HPC_E_STREAM, "an implicit default stream (cudaStreamLegacy or cudaStreamPerThread)");
    if (rows < 1 || rows > HY4F_IHC_HPC_MAX_ROWS)
        return fail(HY4F_IHC_HPC_E_ROWS, "rows %d outside 1..%d", rows, HY4F_IHC_HPC_MAX_ROWS);
    if (use_pdl != 0 && use_pdl != 1) return fail(HY4F_IHC_HPC_E_ARGUMENT, "use_pdl %d is not 0 or 1", use_pdl);
    return HY4F_IHC_HPC_OK;
}

int check_scalars(float norm_eps, float hc_eps, float magnitude) {
    if (!std::isfinite(norm_eps) || !std::isfinite(hc_eps) || !std::isfinite(magnitude))
        return fail(HY4F_IHC_HPC_E_ARGUMENT, "a non-finite scalar (norm_eps %g, hc_eps %g, magnitude %g)",
                    static_cast<double>(norm_eps), static_cast<double>(hc_eps), static_cast<double>(magnitude));
    return HY4F_IHC_HPC_OK;
}

// Refuses when an error is already pending on this thread, so that the error read after the
// launch belongs to the launch. The pending error is left for its owner.
int check_pending() {
    const cudaError_t rc = cudaPeekAtLastError();
    if (rc != cudaSuccess)
        return fail(HY4F_IHC_HPC_E_PENDING, "a CUDA error is already pending on this thread: %d (%s)",
                    static_cast<int>(rc), error_name(rc));
    return HY4F_IHC_HPC_OK;
}

int launched(const char *what) {
    const cudaError_t rc = cudaGetLastError();
    if (rc != cudaSuccess)
        return fail(static_cast<int>(rc), "%s: cudaGetLastError returned %d (%s)", what, static_cast<int>(rc),
                    error_name(rc));
    return HY4F_IHC_HPC_OK;
}

#define HY4F_COUNT(a) static_cast<int>(sizeof(a) / sizeof((a)[0]))

}  // namespace

namespace hpc {

// The definition iHC.cu's launch_post links against (declared in src/utils/utils.h). A failed
// query returns 1 (one block per row: the same results, only slower); hy4f_ihc_hpc_post queries
// first and returns the error instead of launching, so the kernel path sees the cached count.
int get_sm_count() {
    int count = 0;
    return current_sm_count(&count) == cudaSuccess ? count : 1;
}

}  // namespace hpc

extern "C" {

int hy4f_ihc_hpc_abi(void) { return HY4F_IHC_HPC_ABI; }

int hy4f_ihc_hpc_max_rows(void) { return HY4F_IHC_HPC_MAX_ROWS; }

const char *hy4f_ihc_hpc_last_error(void) { return last_error; }

size_t hy4f_ihc_hpc_post_pre_scratch_bytes(int rows) {
    if (rows < 1 || rows > HY4F_IHC_HPC_MAX_ROWS) return 0;
    return static_cast<size_t>(rows) * kScratchRow;
}

int hy4f_ihc_hpc_pre(void *stream, const void *x, const void *hc_fn, const void *hc_scale, const void *hc_base,
                    void *y, void *post, int rows, float norm_eps, float hc_eps, float magnitude, int use_pdl) {
    int rc = check_call(stream, rows, use_pdl);
    if (rc == HY4F_IHC_HPC_OK) rc = check_scalars(norm_eps, hc_eps, magnitude);
    if (rc != HY4F_IHC_HPC_OK) return rc;
    const size_t n = static_cast<size_t>(rows);
    const operand ops[] = {
        {"x", reinterpret_cast<uintptr_t>(x), n * kStreamRow, 16},
        {"hc_fn", reinterpret_cast<uintptr_t>(hc_fn), kFnBytes, 16},
        {"hc_scale", reinterpret_cast<uintptr_t>(hc_scale), 2 * kF32, 4},
        {"hc_base", reinterpret_cast<uintptr_t>(hc_base), 2 * kHcMult * kF32, 4},
        {"y", reinterpret_cast<uintptr_t>(y), n * kHiddenRow, 16},
        {"post", reinterpret_cast<uintptr_t>(post), n * kGateRow, 4},
    };
    rc = check_operands(ops, HY4F_COUNT(ops), 4, nullptr, 0);
    if (rc == HY4F_IHC_HPC_OK) rc = check_pending();
    if (rc != HY4F_IHC_HPC_OK) return rc;
    hpc::iHC::fuse_ihc_pre_async(static_cast<__nv_bfloat16 *>(y), static_cast<float *>(post),
                                 static_cast<const __nv_bfloat16 *>(x), static_cast<const float *>(hc_fn),
                                 static_cast<const float *>(hc_scale), static_cast<const float *>(hc_base), rows,
                                 kHcMult, kHidden, norm_eps, hc_eps, magnitude, static_cast<cudaStream_t>(stream),
                                 /*rms_weight_ptr=*/nullptr, /*rms_eps=*/0.f, /*cast_bfloat_for_norm=*/false,
                                 use_pdl != 0);
    return launched("fuse_ihc_pre_async");
}

int hy4f_ihc_hpc_post(void *stream, const void *output, const void *residual, const void *post, void *y, int rows,
                     int use_pdl) {
    int rc = check_call(stream, rows, use_pdl);
    if (rc != HY4F_IHC_HPC_OK) return rc;
    const size_t n = static_cast<size_t>(rows);
    const operand ops[] = {
        {"output", reinterpret_cast<uintptr_t>(output), n * kHiddenRow, 16},
        {"residual", reinterpret_cast<uintptr_t>(residual), n * kStreamRow, 16},
        {"post", reinterpret_cast<uintptr_t>(post), n * kGateRow, 16},
        {"y", reinterpret_cast<uintptr_t>(y), n * kStreamRow, 16},
    };
    const inplace allowed[] = {{3, 1}};  // y is residual
    rc = check_operands(ops, HY4F_COUNT(ops), 3, allowed, HY4F_COUNT(allowed));
    if (rc == HY4F_IHC_HPC_OK) rc = check_pending();
    if (rc != HY4F_IHC_HPC_OK) return rc;
    // launch_post asks hpc::get_sm_count for its column split; query (and cache) it here so that a
    // failure is returned before the launch instead of degrading the split.
    int sm_count = 0;
    const cudaError_t query = current_sm_count(&sm_count);
    if (query != cudaSuccess) {
        cudaGetLastError();  // the query's own error, returned below
        return fail(static_cast<int>(query), "the SM count query returned %d (%s); nothing launched",
                    static_cast<int>(query), error_name(query));
    }
    hpc::iHC::fuse_ihc_post_async(static_cast<__nv_bfloat16 *>(y), static_cast<const __nv_bfloat16 *>(output),
                                  static_cast<const __nv_bfloat16 *>(residual), static_cast<const float *>(post),
                                  rows, kHcMult, kHidden, static_cast<cudaStream_t>(stream), use_pdl != 0);
    return launched("fuse_ihc_post_async");
}

int hy4f_ihc_hpc_post_pre(void *stream, const void *xa, const void *residual, const void *post_in, const void *hc_fn,
                         const void *hc_scale, const void *hc_base, void *scratch, void *y, void *z, void *post_out,
                         int rows, float norm_eps, float hc_eps, float magnitude, int use_pdl) {
    int rc = check_call(stream, rows, use_pdl);
    if (rc == HY4F_IHC_HPC_OK) rc = check_scalars(norm_eps, hc_eps, magnitude);
    if (rc != HY4F_IHC_HPC_OK) return rc;
    const size_t n = static_cast<size_t>(rows);
    const operand ops[] = {
        {"xa", reinterpret_cast<uintptr_t>(xa), n * kHiddenRow, 16},
        {"residual", reinterpret_cast<uintptr_t>(residual), n * kStreamRow, 16},
        {"post_in", reinterpret_cast<uintptr_t>(post_in), n * kGateRow, 16},
        {"hc_fn", reinterpret_cast<uintptr_t>(hc_fn), kFnBytes, 16},
        {"hc_scale", reinterpret_cast<uintptr_t>(hc_scale), 2 * kF32, 4},
        {"hc_base", reinterpret_cast<uintptr_t>(hc_base), 2 * kHcMult * kF32, 4},
        {"scratch", reinterpret_cast<uintptr_t>(scratch), n * kScratchRow, 4},
        {"y", reinterpret_cast<uintptr_t>(y), n * kStreamRow, 16},
        {"z", reinterpret_cast<uintptr_t>(z), n * kHiddenRow, 16},
        {"post_out", reinterpret_cast<uintptr_t>(post_out), n * kGateRow, 4},
    };
    const inplace allowed[] = {{7, 1}, {9, 2}};  // y is residual, post_out is post_in
    rc = check_operands(ops, HY4F_COUNT(ops), 6, allowed, HY4F_COUNT(allowed));
    if (rc == HY4F_IHC_HPC_OK) rc = check_pending();
    if (rc != HY4F_IHC_HPC_OK) return rc;
    // The fixed path: a non-null scratch selects the two-stage launch (iHC.cu launch_post_pre,
    // use_twostage = kClusterSize >= 2 && scratch_ptr != nullptr; kClusterSize is 3 for 3072).
    hpc::iHC::fuse_ihc_post_pre_async(
        static_cast<__nv_bfloat16 *>(y), static_cast<__nv_bfloat16 *>(z), static_cast<float *>(post_out),
        static_cast<const __nv_bfloat16 *>(xa), static_cast<const __nv_bfloat16 *>(residual),
        static_cast<const float *>(post_in), static_cast<const float *>(hc_fn), static_cast<const float *>(hc_scale),
        static_cast<const float *>(hc_base), rows, kHcMult, kHidden, norm_eps, hc_eps, magnitude,
        static_cast<float *>(scratch), static_cast<cudaStream_t>(stream), /*rms_weight_ptr=*/nullptr,
        /*rms_eps=*/0.f, /*cast_bfloat_for_norm=*/false, use_pdl != 0);
    return launched("fuse_ihc_post_pre_async");
}

int hy4f_ihc_hpc_head(void *stream, const void *x, const void *hc_fn, const void *hc_scale, const void *hc_base,
                     void *out, int rows, float norm_eps, float hc_eps, int use_pdl) {
    int rc = check_call(stream, rows, use_pdl);
    if (rc == HY4F_IHC_HPC_OK) rc = check_scalars(norm_eps, hc_eps, 0.f);
    if (rc != HY4F_IHC_HPC_OK) return rc;
    const size_t n = static_cast<size_t>(rows);
    const operand ops[] = {
        {"x", reinterpret_cast<uintptr_t>(x), n * kStreamRow, 16},
        {"hc_fn", reinterpret_cast<uintptr_t>(hc_fn), kHeadFnBytes, 16},
        {"hc_scale", reinterpret_cast<uintptr_t>(hc_scale), kF32, 4},
        {"hc_base", reinterpret_cast<uintptr_t>(hc_base), kHcMult * kF32, 4},
        {"out", reinterpret_cast<uintptr_t>(out), n * kHiddenRow, 16},
    };
    rc = check_operands(ops, HY4F_COUNT(ops), 4, nullptr, 0);
    if (rc == HY4F_IHC_HPC_OK) rc = check_pending();
    if (rc != HY4F_IHC_HPC_OK) return rc;
    hpc::iHC::fuse_ihc_head_async(static_cast<__nv_bfloat16 *>(out), static_cast<const __nv_bfloat16 *>(x),
                                  static_cast<const float *>(hc_fn), static_cast<const float *>(hc_scale),
                                  static_cast<const float *>(hc_base), rows, kHcMult, kHidden, norm_eps, hc_eps,
                                  static_cast<cudaStream_t>(stream), /*rms_weight_ptr=*/nullptr, /*rms_eps=*/0.f,
                                  /*cast_bfloat_for_norm=*/false, use_pdl != 0);
    return launched("fuse_ihc_head_async");
}

}  // extern "C"
