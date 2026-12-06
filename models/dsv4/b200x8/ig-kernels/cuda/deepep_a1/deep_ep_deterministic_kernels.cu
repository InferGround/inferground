/* deep_ep_deterministic_kernels.cu -- device kernels of the N4-b deterministic
 * carrier (default off, IG_DETERMINISTIC=1). See deep_ep_deterministic.h for
 * the port record and the pass-through contract. These kernels never run when
 * the carrier is unarmed, so the default path launches nothing extra. */
#include "deep_ep_deterministic.h"

namespace deep_ep_a1 {
namespace det {

namespace {

constexpr int kThreads = 256;
constexpr int kScanThreads = 1024;

__global__ void hist_kernel(const int32_t* __restrict__ src_idx, int32_t num_recv,
                            int32_t num_tokens, int32_t* __restrict__ hist) {
    const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_recv) return;
    const int32_t s = src_idx[i];
    if (s >= 0 && s < num_tokens) {
        atomicAdd(hist + s, 1);
    } else {
        atomicAdd(hist + num_tokens, 1);
    }
}

/* Single-block exclusive prefix sum in place, grid-strided over n elements.
 *
 * Fixed-budget register usage: the first commit kept a 64-element per-thread
 * array, which ptxas promoted to registers (139 regs/thread at 1024 threads
 * = 142K regs demanded vs the 64K register file), so the <<<1, 1024>>>
 * launch failed with cudaErrorLaunchOutOfResources on the real machine
 * (symptom: "deterministic sort launch failed" at the first prefill
 * dispatch). This form keeps one accumulator per thread and the
 * __launch_bounds__(1024, 1) clause makes ptxas guarantee <= 64 registers
 * for the 1024-thread block: either it fits or the BUILD fails, never the
 * launch. deepep-a1-build.sh additionally asserts the register count. */
__global__ void __launch_bounds__(kScanThreads, 1)
scan_kernel(int32_t* __restrict__ arr, int32_t n) {
    __shared__ int32_t warp_sums[32];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    /* Pass 1: this thread's element sum (one accumulator register). */
    int32_t total = 0;
    for (int idx = tid; idx < n; idx += kScanThreads) {
        total += arr[idx];
    }
    const int32_t lane_total = total;
    /* Inclusive scan across lanes; inclusive - lane_total is the exclusive
     * value for this lane. */
    for (int off = 1; off < 32; off <<= 1) {
        const int32_t up = __shfl_up_sync(0xffffffffu, total, off);
        if (lane >= off) total += up;
    }
    if (lane == 31) warp_sums[warp] = total; /* warp inclusive total */
    __syncthreads();
    if (tid == 0) {
        int32_t running = 0;
        for (int w = 0; w < 32; ++w) {
            const int32_t v = warp_sums[w];
            warp_sums[w] = running;
            running += v;
        }
    }
    __syncthreads();
    const int32_t prefix = warp_sums[warp] + (total - lane_total);
    /* Pass 2: exclusive prefix per element (in-thread running sum). Pass 1
     * never wrote arr, so the reads here still see the original values. */
    int32_t run = 0;
    for (int idx = tid; idx < n; idx += kScanThreads) {
        const int32_t v = arr[idx];
        arr[idx] = prefix + run;
        run += v;
    }
}

__global__ void mask_kernel(const int32_t* __restrict__ src_idx, int32_t num_recv,
                            int32_t num_tokens, int32_t* __restrict__ perm) {
    const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_recv) return;
    const int32_t s = src_idx[i];
    perm[i] = (s >= 0 && s < num_tokens) ? 0 : 1;
}

__global__ void finalize_kernel(const int32_t* __restrict__ src_idx, int32_t num_recv,
                                int32_t num_tokens, const int32_t* __restrict__ hist,
                                int32_t* __restrict__ perm) {
    const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_recv) return;
    const int32_t s = src_idx[i];
    if (s >= 0 && s < num_tokens) {
        perm[i] = hist[s];
    } else {
        /* Trailing rows keep their original relative order after every real
         * row: num_valid + trailing prefix. perm[i] currently holds the
         * exclusive trailing prefix (see mask_launch + scan_launch). */
        perm[i] = num_recv - hist[num_tokens] + perm[i];
    }
}

__global__ void gather_kernel(const uint16_t* __restrict__ src_x, const int64_t* __restrict__ src_topk,
                              const float* __restrict__ src_weights, const int32_t* __restrict__ src_idx,
                              int32_t num_recv, int32_t hidden, int32_t num_topk,
                              const int32_t* __restrict__ perm, uint16_t* __restrict__ dst_x,
                              int64_t* __restrict__ dst_topk, float* __restrict__ dst_weights,
                              int32_t* __restrict__ dst_idx) {
    const int32_t r = blockIdx.x;
    if (r >= num_recv) return;
    const int32_t pos = perm[r];
    const int64_t src_base = static_cast<int64_t>(r) * hidden;
    const int64_t dst_base = static_cast<int64_t>(pos) * hidden;
    for (int32_t e = threadIdx.x; e < hidden; e += blockDim.x) {
        dst_x[dst_base + e] = src_x[src_base + e];
    }
    const int64_t src_tk = static_cast<int64_t>(r) * num_topk;
    const int64_t dst_tk = static_cast<int64_t>(pos) * num_topk;
    for (int32_t k = threadIdx.x; k < num_topk; k += blockDim.x) {
        dst_topk[dst_tk + k] = src_topk[src_tk + k];
        dst_weights[dst_tk + k] = src_weights[src_tk + k];
    }
    if (threadIdx.x == 0) dst_idx[pos] = src_idx[r];
}

__global__ void unsort_kernel(const uint16_t* __restrict__ sorted_x, int32_t num_recv,
                              int32_t hidden, const int32_t* __restrict__ perm,
                              uint16_t* __restrict__ orig_x) {
    const int32_t r = blockIdx.x;
    if (r >= num_recv) return;
    const int32_t pos = perm[r];
    const int64_t src_base = static_cast<int64_t>(pos) * hidden;
    const int64_t dst_base = static_cast<int64_t>(r) * hidden;
    for (int32_t e = threadIdx.x; e < hidden; e += blockDim.x) {
        orig_x[dst_base + e] = sorted_x[src_base + e];
    }
}

} // namespace

/* Every launcher below no-ops on the zero case (num_recv == 0 / n == 0): a
 * <<<0, ...>>> launch is cudaErrorInvalidConfiguration, and a rank that
 * received no rows for a dispatch chunk must skip the sort silently exactly
 * like the default path (the engine masks the empty call). The kernels also
 * bound-check their own indices, so the zero case can never become a launch.
 * The zero paths are exercised CPU-side by the A1 test (deep_ep_a1_cpu_test,
 * test_det_zero_case): they must return success without any CUDA work. */
bool hist_launch(const int32_t* src_idx, int32_t num_recv, int32_t num_tokens, int32_t* hist,
                 cudaStream_t stream) {
    if (num_recv <= 0) return true;
    const int blocks = (num_recv + kThreads - 1) / kThreads;
    hist_kernel<<<blocks, kThreads, 0, stream>>>(src_idx, num_recv, num_tokens, hist);
    return cudaGetLastError() == cudaSuccess;
}

bool scan_launch(int32_t* arr, int32_t n, cudaStream_t stream) {
    if (n <= 0) return true;
    scan_kernel<<<1, kScanThreads, 0, stream>>>(arr, n);
    return cudaGetLastError() == cudaSuccess;
}

bool mask_launch(const int32_t* src_idx, int32_t num_recv, int32_t num_tokens, int32_t* perm,
                 cudaStream_t stream) {
    if (num_recv <= 0) return true;
    const int blocks = (num_recv + kThreads - 1) / kThreads;
    mask_kernel<<<blocks, kThreads, 0, stream>>>(src_idx, num_recv, num_tokens, perm);
    return cudaGetLastError() == cudaSuccess;
}

bool finalize_launch(const int32_t* src_idx, int32_t num_recv, int32_t num_tokens,
                     const int32_t* hist, int32_t* perm, cudaStream_t stream) {
    if (num_recv <= 0) return true;
    const int blocks = (num_recv + kThreads - 1) / kThreads;
    finalize_kernel<<<blocks, kThreads, 0, stream>>>(src_idx, num_recv, num_tokens, hist, perm);
    return cudaGetLastError() == cudaSuccess;
}

bool gather_launch(const uint16_t* src_x, const int64_t* src_topk, const float* src_weights,
                   const int32_t* src_idx, int32_t num_recv, int32_t hidden, int32_t num_topk,
                   const int32_t* perm, uint16_t* dst_x, int64_t* dst_topk, float* dst_weights,
                   int32_t* dst_idx, cudaStream_t stream) {
    if (num_recv <= 0) return true;
    gather_kernel<<<num_recv, kThreads, 0, stream>>>(src_x, src_topk, src_weights, src_idx,
                                                     num_recv, hidden, num_topk, perm, dst_x,
                                                     dst_topk, dst_weights, dst_idx);
    return cudaGetLastError() == cudaSuccess;
}

bool unsort_launch(const uint16_t* sorted_x, int32_t num_recv, int32_t hidden, const int32_t* perm,
                   uint16_t* orig_x, cudaStream_t stream) {
    if (num_recv <= 0) return true;
    unsort_kernel<<<num_recv, kThreads, 0, stream>>>(sorted_x, num_recv, hidden, perm, orig_x);
    return cudaGetLastError() == cudaSuccess;
}

} // namespace det
} // namespace deep_ep_a1
