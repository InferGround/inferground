/* w6_engram_cuda.cu - device path for d41f_engram_gate (Engram S-E3).
 *
 * What this file is
 * -----------------
 * The two variants were exported offline for the Engram gate with
 * tilelang==0.1.15 on a B200 host and checked into
 *   vendor/TileLang/kernels/w6engram/mask1_inplace/{kernel.cu,host.c,manifest.json}
 *   vendor/TileLang/kernels/w6engram/mask0_inplace/{kernel.cu,host.c,manifest.json}
 * (index.json: batch dsv41f-W6-engram-gate; sha256 of the two kernel.cu files
 * 00774bd6... and b2fc9a18...; arch sm_100a; selfcheck PASS). This TU includes
 * both kernel.cu bodies verbatim and dispatches on the presence of the image
 * token mask. It does not re-derive the arithmetic: the written definition is
 * the host oracle in csrc/engram_ops.cpp, and the device body is the wheel's
 * own lowering of tile_kernels/engram/engram_gate_fwd_cuda.py:13-193.
 *
 * Baked constants (manifest factory_args; host.c stack tail confirms them)
 * ----------------------------------------------------------------------
 *   hidden_size = 5120, hc_mult = 4, eps = 1e-20, scalar = 5120^-0.5,
 *   clamp_value = 1e-6, save_for_backward = False, inplace = True,
 *   use_pdl = False, num_sms = 148
 *   grid = (4, 592, 1)   <- grid.y is 4 * num_sms, baked by the trace
 *   block = (32, 1, 1)
 *   dyn_smem = 14336 = hidden*2 + blk_d*4 with blk_d = 1024
 *
 * grid.y is the one dependency that cannot be checked from the kernel: the
 * persistent-block count is a literal in the exported code, so a device with a
 * different SM count needs a RE-EXPORT, not a runtime adjustment. The launcher
 * reads the device's SM count and refuses with that sentence instead of
 * launching a grid that would silently process the tail twice or not at all.
 * For the token count the launcher has nothing to add: the export partitions
 * `num_tokens` over the 592 blocks itself (block y handles
 * `[y*ceil(n/592), (y+1)*ceil(n/592))` clamped to n), so 16 tokens are handled
 * by 16 blocks of one token each and the remaining 576 blocks execute an empty
 * range. Nothing in the launcher may reshape that.
 *
 * How this file becomes the entry
 * -------------------------------
 * This TU is the ONLY definition of `d41f_engram_gate` in a build that compiles
 * it. build.rs passes `-DD41F_ENGRAM_DEVICE=1` to the C++ translation units when
 * `csrc/cuda/w6_engram_cuda.cu` is one of the compiled sources, and
 * csrc/engram_ops.cpp then defines only the oracle and the shared descriptor
 * gate. That is deliberate: the earlier arrangement gave the same archive a
 * weak host-oracle body and this strong launcher, and GNU ld resolves an archive
 * member by the first member that defines the symbol, so which one won depended
 * on object order. It lost once in the whole-model driver: e5_engram_gate ran
 * the oracle on device buffers and the process died with SIGSEGV on the first
 * load, with no CUDA error and no return code. `d41f_engram_gate_dispatch_kind`
 * exists so a test can assert which body a build actually linked.
 *
 * The generated kernel.cu includes tl_templates/cuda/debug.h, which defines two
 * non-inline __device__ entities with external linkage; they are renamed per TU
 * like the factory symbol (same treatment as w4a_idx_kv_cuda.cu:70-76). The two
 * kernel bodies share one symbol name, so each include is renamed too.
 */

#define debug_print_msg tl_w6_engram_debug_print_msg
#define debug_print_buffer_value tl_w6_engram_debug_print_buffer_value

#define engram_gate_fwd_kernel_cuda_kernel engram_gate_fwd_kernel_cuda_mask1
#include "../../../vendor/TileLang/kernels/w6engram/mask1_inplace/kernel.cu"
#undef engram_gate_fwd_kernel_cuda_kernel

#define engram_gate_fwd_kernel_cuda_kernel engram_gate_fwd_kernel_cuda_mask0
#include "../../../vendor/TileLang/kernels/w6engram/mask0_inplace/kernel.cu"
#undef engram_gate_fwd_kernel_cuda_kernel

#undef debug_print_msg
#undef debug_print_buffer_value

#include <cuda_runtime.h>

#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "d41f_abi.h"
#include "d41f_abi_engram.h"
#include "d41f_internal.h"

namespace {

/* Baked geometry of the two exports (manifest grid/block/dyn_smem). The three
 * static assertions are the geometry gate: a mistyped constant here would launch
 * a grid or a shared-memory request the export never had. */
constexpr int kBakedHidden = 5120;
constexpr int kBakedHc = 4;
constexpr int kBakedSms = 148;
constexpr int kBakedGridY = 4 * kBakedSms; /* 592 */
constexpr int kBakedThreads = 32;
constexpr int kBakedBlkD = 1024;
constexpr int kBakedSmem = 14336;
static_assert(kBakedGridY == kBakedHc * kBakedSms, "grid.y is hc_mult * num_sms");
static_assert(kBakedSmem == kBakedHidden * 2 + kBakedBlkD * 4,
              "dyn_smem is hidden*2 + blk_d*4 (bf16 x staging + kv double buffer)");
static_assert(kBakedThreads == 32, "one warp per (token, head)");

int32_t failf(int32_t code, const char *format, ...) {
    char message[320];
    va_list args;
    va_start(args, format);
    std::vsnprintf(message, sizeof(message), format, args);
    va_end(args);
    d41f_internal_set_error(message);
    return code;
}

/* Diagnostics, off by default so the call has its upstream cost. They exist to
 * attribute a fault to this entry instead of to whatever synchronises next.
 *   DS41F_ENGRAM_GATE_TRACE=1  print one line: entry, variant, tokens, geometry
 *   DS41F_ENGRAM_GATE_SYNC=1   synchronise after the launch and report the
 *                              device status against this entry */
bool flag(const char *name) {
    const char *value = std::getenv(name);
    return value != nullptr && value[0] != '\0' && value[0] != '0';
}

const char *variant_name(bool masked) { return masked ? "mask1_inplace" : "mask0_inplace"; }

} // namespace

/* Which body this build linked: 0 = host oracle, 1 = the compiled kernel. A
 * device build must answer 1; the host-only build answers 0. */
extern "C" int32_t d41f_engram_gate_dispatch_kind(void) { return 1; }

extern "C" int32_t d41f_engram_gate(const d41f_engram_gate_args *args, void *stream) {
    int64_t tokens = 0;
    const int32_t status = d41f_int_engram_gate_validate(args, &tokens);
    if (status != D41F_OK) {
        return status;
    }
    if (args->hc_mult != kBakedHc || args->hidden_size != kBakedHidden) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "d41f_engram_gate: the compiled variants are hc_mult=%d hidden_size=%d, "
                     "got %d/%d; a different shape needs a re-export",
                     kBakedHc, kBakedHidden, args->hc_mult, args->hidden_size);
    }
    if (args->out != nullptr) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "d41f_engram_gate: the compiled variants write in place "
                     "(inplace=True); out must be NULL");
    }
    if (tokens > INT32_MAX) {
        return failf(D41F_ERR_SHAPE, "d41f_engram_gate: tokens=%lld exceeds int32",
                     static_cast<long long>(tokens));
    }

    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        return failf(D41F_ERR_BACKEND, "d41f_engram_gate: cudaGetDevice failed: %s",
                     cudaGetErrorString(cudaGetLastError()));
    }
    int sms = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess) {
        return failf(D41F_ERR_BACKEND,
                     "d41f_engram_gate: cannot read the SM count: %s",
                     cudaGetErrorString(cudaGetLastError()));
    }
    if (sms != kBakedSms) {
        return failf(D41F_ERR_UNSUPPORTED,
                     "d41f_engram_gate: kernel baked for %d SMs (grid.y=%d), device has %d; "
                     "re-export required for a device with a different SM count",
                     kBakedSms, kBakedGridY, sms);
    }

    const dim3 grid(kBakedHc, kBakedGridY, 1);
    const dim3 block(kBakedThreads, 1, 1);
    const auto *kv = static_cast<const bfloat16_t *>(args->kv->data);
    auto *out = static_cast<bfloat16_t *>(args->hidden->data);
    const auto *weight = static_cast<const float *>(args->weight_fused->data);
    const int count = static_cast<int>(tokens);
    cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    const bool masked = args->image_mask != nullptr;
    const bool trace = flag("DS41F_ENGRAM_GATE_TRACE");
    const bool sync = flag("DS41F_ENGRAM_GATE_SYNC");

    if (trace) {
        std::fprintf(stderr,
                     "D41F-ENGRAM variant=%s tokens=%d grid=(%d,%d) block=%d smem=%d sms=%d "
                     "hc_mult=%d hidden=%d stream=%s\n",
                     variant_name(masked), count, kBakedHc, kBakedGridY, kBakedThreads,
                     kBakedSmem, sms, kBakedHc, kBakedHidden,
                     stream == nullptr ? "default" : "explicit");
    }

    /* Clear the sticky error first: otherwise a failure of an earlier entry is
     * reported against this launch, which is the opposite of attribution. */
    (void)cudaGetLastError();

    if (masked) {
        const auto *mask = static_cast<const signed char *>(args->image_mask->data);
        engram_gate_fwd_kernel_cuda_mask1<<<grid, block, kBakedSmem, cuda_stream>>>(
            mask, kv, out, weight, count);
    } else {
        engram_gate_fwd_kernel_cuda_mask0<<<grid, block, kBakedSmem, cuda_stream>>>(
            kv, out, weight, count);
    }
    /* A launch that cannot even start (bad smem, bad device function, invalid
     * grid) is reported here, by variant and geometry. */
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        return failf(D41F_ERR_BACKEND,
                     "d41f_engram_gate: variant=%s tokens=%d grid=(%d,%d) block=%d smem=%d "
                     "launch failed: %s (%d)",
                     variant_name(masked), count, kBakedHc, kBakedGridY, kBakedThreads, kBakedSmem,
                     cudaGetErrorString(error), static_cast<int>(error));
    }
    if (sync) {
        /* A fault raised by the running kernel is asynchronous; without this the
         * process dies or errors at some later API call. */
        error = cuda_stream == nullptr ? cudaDeviceSynchronize() : cudaStreamSynchronize(cuda_stream);
        if (error != cudaSuccess) {
            return failf(D41F_ERR_BACKEND,
                         "d41f_engram_gate: variant=%s tokens=%d grid=(%d,%d) block=%d smem=%d "
                         "device fault after synchronise: %s (%d)",
                         variant_name(masked), count, kBakedHc, kBakedGridY, kBakedThreads,
                         kBakedSmem, cudaGetErrorString(error), static_cast<int>(error));
        }
        if (trace) {
            std::fprintf(stderr, "D41F-ENGRAM variant=%s tokens=%d status=ok\n",
                         variant_name(masked), count);
        }
    }
    return D41F_OK;
}
