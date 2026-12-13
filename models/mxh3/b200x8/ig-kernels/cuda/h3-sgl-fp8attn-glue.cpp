// Host launcher for SGLang 0.5.23's per-tensor FP8 quantizer (R2 FP8 step 2: q/k/v in front of cuDNN's FP8
// SDPA). Off unless the caller opens it (IG_MXH3_FP8_ATTN, default off).
//
// Kernel: _per_tensor_quant_fp8_kernel (Triton), sglang/multimodal_gen/runtime/layers/attention/backends/
// aiter.py:49-118, launched the way its wrapper _per_tensor_quant_fp8 (aiter.py:131-174) launches it:
//   grid      min(256, SM count) persistent programs (148 on the B200; NUM_PROGRAMS is a constexpr of the cubin)
//   scratch   int32[3], zeroed once: [0] grid-barrier counter, [1]/[2] amax bits (ping-pong by generation)
//   gen       the launch counter of this scratch, incremented per launch
//   result    scale[0] = amax(|x|) * (1/448) (the descale), y = x / scale cast to float8_e4m3fn
// The cubins are compiled from SGLang's source with SGLang's Triton (vendor/sglang-0.5.23/triton/
// AOT-REPORT-ptfp8.json). Triton specializes `gen` (==1 constant, div16, any), so the launcher picks the cubin
// by gen's key exactly as Triton would.
//
// Two launch decisions are this file's own and are stated here:
//   - The barrier counter grows by NUM_PROGRAMS per launch in int32 (aiter.py computes target = (gen + 1) *
//     NUM_PROGRAMS), which would wrap after ~14.5 M launches. Every kResetEvery launches the launcher
//     zeroes the scratch on the stream and restarts gen at 0, which is the state the wrapper starts from.
//   - The persistent grid needs every program co-resident. All launches of one context go to the stream they
//     were first issued on (refused otherwise), so nothing of ours runs beside it.
// R2 FP8 step 3 adds mxh3_fa8_gather: q, k or v out of the interleaved all-to-all layout into a contiguous
// tensor with cudaMemcpy2DAsync (a CUDA runtime copy, not a kernel of ours), the `x.contiguous()` that SGLang's
// wrapper does before it quantizes each of q, k and v (aiter.py:140, 301-303).
// Nothing in this TU computes. English-only code.

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <string>

namespace {

void set_info(char* info, int len, const std::string& text) {
    if (info && len > 0) std::snprintf(info, static_cast<size_t>(len), "%s", text.c_str());
}

std::string cu_error(CUresult r) {
    const char* name = nullptr;
    const char* text = nullptr;
    cuGetErrorName(r, &name);
    cuGetErrorString(r, &text);
    return std::string(name ? name : "CUDA_ERROR_?") + ": " + (text ? text : "");
}

// gen's Triton key, in the image order mxh3_fa8_open takes (src/sgl.rs FA8_IMAGES).
enum GenKey : int { kGenOne = 0, kGenDiv16 = 1, kGenAny = 2 };
const char* const kEntry[] = {"X45C2D74A4", "X4EE5C5507", "X551F49EC2"};
constexpr int kImages = 3;
constexpr int kNumPrograms = 148;  // NUM_PROGRAMS constexpr of the cubins = min(256, B200 SM count)
constexpr unsigned kWarps = 4;
constexpr unsigned kShared = 16;   // compile metadata "shared"
constexpr int64_t kResetEvery = int64_t(1) << 20;
const char* const kSymbol = "_per_tensor_quant_fp8_kernel";

GenKey key_of(int64_t gen) { return gen == 1 ? kGenOne : (gen % 16 == 0 ? kGenDiv16 : kGenAny); }

struct Ctx {
    CUmodule module[kImages] = {};
    CUfunction fn[kImages] = {};
    int32_t* scratch = nullptr;
    int64_t gen = 0;
    void* stream = nullptr;
    bool stream_set = false;
};

bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }

}  // namespace

extern "C" {

int mxh3_fa8_open(int device, const void* const* images, int n_images, void** out_ctx, char* info, int len) {
    if (n_images != kImages) {
        set_info(info, len, "mxh3_fa8_open: expected " + std::to_string(kImages) + " kernel images");
        return 1;
    }
    Ctx* c = new Ctx();
    auto fail = [&](const std::string& what) {
        set_info(info, len, "mxh3_fa8_open: " + what);
        for (CUmodule m : c->module)
            if (m) cuModuleUnload(m);
        if (c->scratch) cudaFree(c->scratch);
        delete c;
        return 1;
    };
    if (cudaSetDevice(device) != cudaSuccess || cudaFree(nullptr) != cudaSuccess) return fail("cudaSetDevice failed");
    int sms = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess)
        return fail("SM count query failed");
    const int grid = sms < 256 ? sms : 256;
    if (grid != kNumPrograms)
        return fail("the cubins are compiled for NUM_PROGRAMS " + std::to_string(kNumPrograms) + ", the wrapper would use " +
                    std::to_string(grid) + " on this device");
    for (int v = 0; v < kImages; ++v) {
        CUresult r = cuModuleLoadData(&c->module[v], images[v]);
        if (r != CUDA_SUCCESS) return fail(std::string("cuModuleLoadData ") + kEntry[v] + ": " + cu_error(r));
        r = cuModuleGetFunction(&c->fn[v], c->module[v], kSymbol);
        if (r != CUDA_SUCCESS) return fail(std::string("cuModuleGetFunction ") + kEntry[v] + ": " + cu_error(r));
    }
    if (cudaMalloc(&c->scratch, 3 * sizeof(int32_t)) != cudaSuccess) return fail("cudaMalloc scratch");
    if (cudaMemset(c->scratch, 0, 3 * sizeof(int32_t)) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess)
        return fail("zero scratch");
    *out_ctx = c;
    return 0;
}

void mxh3_fa8_close(void* ctx) {
    Ctx* c = static_cast<Ctx*>(ctx);
    if (!c) return;
    for (CUmodule m : c->module)
        if (m) cuModuleUnload(m);
    if (c->scratch) cudaFree(c->scratch);
    delete c;
}

// _per_tensor_quant_fp8(x): x [n] bf16 contiguous -> y [n] float8_e4m3fn, scale[0] = amax * (1/448).
int mxh3_fa8_quant(void* ctx, void* stream, const void* x, void* y, void* scale, int64_t n, char* info, int len) {
    Ctx* c = static_cast<Ctx*>(ctx);
    if (!c) {
        set_info(info, len, "fa8_quant: not open");
        return 1;
    }
    if (n <= 0 || n % 16 != 0 || n > INT32_MAX) {
        set_info(info, len, "fa8_quant: n_elements " + std::to_string(n) + " outside the vendored key (div16, i32)");
        return 1;
    }
    if (!aligned16(x) || !aligned16(y) || !aligned16(scale)) {
        set_info(info, len, "fa8_quant: pointers must be 16-byte aligned (the vendored specialization)");
        return 1;
    }
    if (!c->stream_set) {
        c->stream = stream;
        c->stream_set = true;
    } else if (c->stream != stream) {
        set_info(info, len, "fa8_quant: one context serves one stream (persistent grid co-residency)");
        return 1;
    }
    if (c->gen >= kResetEvery) {
        if (cudaMemsetAsync(c->scratch, 0, 3 * sizeof(int32_t), static_cast<cudaStream_t>(stream)) != cudaSuccess) {
            set_info(info, len, "fa8_quant: scratch reset failed");
            return 1;
        }
        c->gen = 0;
    }
    const int64_t gen = c->gen;
    const GenKey k = key_of(gen);
    void* px = const_cast<void*>(x);
    void* py = y;
    void* ps = scale;
    void* pscr = c->scratch;
    int32_t n32 = static_cast<int32_t>(n);
    int32_t g32 = static_cast<int32_t>(gen);
    void* gscratch = nullptr;
    void* pscratch = nullptr;
    void* params[8];
    int p = 0;
    params[p++] = &px;
    params[p++] = &py;
    params[p++] = &ps;
    params[p++] = &pscr;
    params[p++] = &n32;
    if (k != kGenOne) params[p++] = &g32;  // gen == 1 is folded into its cubin
    params[p++] = &gscratch;
    params[p++] = &pscratch;
    CUlaunchConfig cfg{};
    cfg.gridDimX = kNumPrograms;
    cfg.gridDimY = 1;
    cfg.gridDimZ = 1;
    cfg.blockDimX = kWarps * 32;
    cfg.blockDimY = 1;
    cfg.blockDimZ = 1;
    cfg.sharedMemBytes = kShared;
    cfg.hStream = static_cast<CUstream>(stream);
    CUresult r = cuLaunchKernelEx(&cfg, c->fn[k], params, nullptr);
    if (r != CUDA_SUCCESS) {
        set_info(info, len, std::string("launch ") + kSymbol + "." + kEntry[k] + ": " + cu_error(r));
        return 1;
    }
    c->gen = gen + 1;
    return 0;
}

// dst[r, :width] = src[r * src_pitch, :width] for r < rows (bytes; device to device on `stream`).
int mxh3_fa8_gather(void* stream, const void* src, int64_t src_pitch, void* dst, int64_t width, int64_t rows,
                    char* info, int len) {
    if (width <= 0 || rows <= 0 || src_pitch < width) {
        set_info(info, len, "fa8_gather: bad shape (width " + std::to_string(width) + ", pitch " +
                            std::to_string(src_pitch) + ", rows " + std::to_string(rows) + ")");
        return 1;
    }
    cudaError_t e = cudaMemcpy2DAsync(dst, static_cast<size_t>(width), src, static_cast<size_t>(src_pitch),
                                      static_cast<size_t>(width), static_cast<size_t>(rows), cudaMemcpyDeviceToDevice,
                                      static_cast<cudaStream_t>(stream));
    if (e != cudaSuccess) {
        set_info(info, len, std::string("fa8_gather: cudaMemcpy2DAsync: ") + cudaGetErrorString(e));
        return 1;
    }
    return 0;
}

}  // extern "C"
