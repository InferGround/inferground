/* w6_engram_fetch_cuda.cu - the device body of the resident Engram row fetch.
 *
 * Contract and reference mapping: csrc/d41f_abi_engram_table.h.
 *
 * One launch fills every layer's receive region, which is the reference's
 * shape: `EngramBuffer.fetch` starts one `engram_fetch_impl`
 * (vendor/DeepEP/csrc/buffers/engram.hpp:213) for all layers and the layers
 * wait on that launch's per-layer hook. The difference is the link, not the
 * loop: the reference's rows arrive through `gin.get` from each owner's CPU
 * RDMA window (engram_fetch.cuh:124-129); here the owner window is a pinned
 * host mapping that the kernel reads directly over PCIe.
 *
 * The addressing is the reference's, and deliberately not `row * 256`:
 *   owner = master / rows_per_rank            (engram_fetch.cuh:118-120)
 *   local = master - owner * rows_per_rank
 *   src   = weight_window[owner] + local * 256
 * A monolithic address would give the same bytes for a correct table and would
 * hide an owner-resolution defect until a row crossed a partition; the tests
 * cross that boundary on purpose.
 *
 * One warp covers four rows: eight lanes per row, 32 bytes per lane (two
 * 16-byte vectors). Lane 0 of each row also reads the eight ue8m0 scale bytes
 * and writes them as eight f32 powers of two, which is the conversion the CPU
 * path used to do per forward (`Weights::gemm_weight`). The scale layout is the
 * reference's packed 8-byte row (`engram_parameters.py:56-61`, `_pack_ue8m0_to_int`),
 * widened to f32 because this port's block GEMM takes f32 scales.
 *
 * Error policy: the C++ entry validates every shape before this launch, and the
 * host body also validates every index. The device body must not walk the index
 * buffer on the CPU (in a device run it is device memory, and a host load of a
 * device address is a SIGSEGV with no CUDA error), so this kernel bounds every
 * read itself: a row outside `master_rows` is skipped, an owner slot outside the
 * window array or a window that is not present is skipped. The caller's
 * validation is what turns a bad index into a refusal; these guards keep a
 * corrupted index buffer from walking off the table or following a null window.
 *
 * English-only code (gate: scripts/check-code-english.sh).
 */
#include <cuda_runtime.h>

#include "d41f_abi.h"
#include "d41f_abi_engram_table.h"
#include "d41f_internal.h"

#include <cstdarg>
#include <cstdio>

namespace {

__device__ __forceinline__ float ue8m0_to_f32_device(unsigned char byte) {
    if (byte == 0xff) {
        return __int_as_float(0x7fc00000);  // quiet NaN, the CPU path's value
    }
    return exp2f(static_cast<float>(byte) - 127.0f);
}

__global__ void engram_fetch_kernel(const d41f_engram_fetch_args args,
                                    const int64_t entries_per_layer) {
    const int layer = blockIdx.y;
    const int64_t slot = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 3;
    const int lane = (int)threadIdx.x & 7;
    if (slot >= entries_per_layer) {
        return;
    }
    const d41f_engram_layer spec = args.layers[layer];
    const int32_t row = __ldg(args.indices + (int64_t)layer * entries_per_layer + slot);
    if (row < 0 || (int64_t)row >= spec.master_rows) {
        return;
    }
    const int64_t owner = (int64_t)row / spec.rows_per_rank;
    if (owner >= D41F_ENGRAM_MAX_RANKS || spec.weight_window[owner] == nullptr ||
        spec.scale_window[owner] == nullptr) {
        return;
    }
    const int64_t local = (int64_t)row - owner * spec.rows_per_rank;
    const char *src = (const char *)spec.weight_window[owner] + (size_t)local * 256;
    char *dst = (char *)spec.fetched + (size_t)slot * 256;
    const uint4 *src4 = reinterpret_cast<const uint4 *>(src) + lane * 2;
    uint4 *dst4 = reinterpret_cast<uint4 *>(dst) + lane * 2;
    dst4[0] = src4[0];
    dst4[1] = src4[1];
    if (lane == 0) {
        const unsigned char *scales =
            (const unsigned char *)spec.scale_window[owner] + (size_t)local * 8;
        float *out = spec.fetched_sf + (size_t)slot * 8;
        for (int column = 0; column < 8; ++column) {
            out[column] = ue8m0_to_f32_device(scales[column]);
        }
    }
}

void set_error(const char *format, ...) {
    char message[512];
    va_list args;
    va_start(args, format);
    std::vsnprintf(message, sizeof(message), format, args);
    va_end(args);
    d41f_internal_set_error(message);
}

int32_t cuda_fail(const char *what, cudaError_t error) {
    set_error("engram fetch: %s: %s", what, cudaGetErrorString(error));
    return D41F_ERR_BACKEND;
}

}  // namespace

extern "C" int32_t d41f_engram_fetch_launch(const d41f_engram_fetch_args *args, void *stream) {
    const int64_t entries = (int64_t)args->num_tokens * args->entries_per_token;
    const int threads_per_row = 8;
    const int threads = 256;
    const int64_t total_threads = entries * threads_per_row;
    const dim3 grid((unsigned)((total_threads + threads - 1) / threads),
                    (unsigned)args->num_layers, 1);
    engram_fetch_kernel<<<grid, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        *args, entries);
    const cudaError_t launched = cudaGetLastError();
    if (launched != cudaSuccess) {
        return cuda_fail("engram_fetch_kernel launch", launched);
    }
    return D41F_OK;
}
