// Launcher for torch's NNC-generated snakebeta kernel (R1 S3b; vendor/torch-2.14.1-nnc/PROVENANCE.md).
// The CUBIN is the one NVRTC builds from NNC's source with torch's options; this file only loads it
// (cuModuleLoadData, per device) and launches it the way CudaCodeGen::call_raw does: block 512,
// grid ceil(N*C*L / 512), arguments in the kernel's order. English-only code.

#include <cuda.h>

#include <cstdint>
#include <cstdio>
#include <map>
#include <mutex>
#include <string>

namespace {

void set_info(char* info, int len, const std::string& text) {
    if (info && len > 0) std::snprintf(info, static_cast<size_t>(len), "%s", text.c_str());
}

std::string cu_error(CUresult r) {
    const char* s = nullptr;
    cuGetErrorString(r, &s);
    return s ? s : "unknown CUDA driver error";
}

std::mutex g_mutex;
std::map<CUcontext, CUfunction> g_fn;
std::map<CUcontext, CUfunction> g_bmm_outer_fn;

}  // namespace

extern "C" {

// out[n, c, l] = snakebeta(x[n, c, l]) over [batch, channels, len]; x is a view with channel stride
// x_stride elements and batch stride channels * x_stride (the upsample slice), out is contiguous.
int mxh3_nnc_snakebeta(const void* image, void* stream, const void* x, const void* alpha, const void* beta, void* out,
                       long long batch, long long channels, long long len_, long long x_stride, char* info, int len) {
    CUcontext ctx = nullptr;
    CUresult r = cuCtxGetCurrent(&ctx);
    if (r != CUDA_SUCCESS || !ctx) {
        set_info(info, len, "snakebeta: no current CUDA context");
        return 1;
    }
    CUfunction fn = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        auto it = g_fn.find(ctx);
        if (it == g_fn.end()) {
            CUmodule module = nullptr;
            r = cuModuleLoadData(&module, image);
            if (r != CUDA_SUCCESS) {
                set_info(info, len, "snakebeta: cuModuleLoadData: " + cu_error(r));
                return 1;
            }
            r = cuModuleGetFunction(&fn, module, "fused_add_reciprocal_mul_sin_pow_mul_add");
            if (r != CUDA_SUCCESS) {
                set_info(info, len, "snakebeta: cuModuleGetFunction: " + cu_error(r));
                return 1;
            }
            g_fn[ctx] = fn;
        } else {
            fn = it->second;
        }
    }
    const long long total = batch * channels * len_;
    const unsigned blocks = static_cast<unsigned>((total + 511) / 512);
    // fused_add_reciprocal_mul_sin_pow_mul_add(float* tx_7, float* talpha_1, float* tbeta_1,
    //     long long vSS_4 (len), long long vSS_3 (channels), long long vSS_2 (batch), long long vx_7 (stride),
    //     float* aten_add_1)
    const void* px = x;
    const void* pa = alpha;
    const void* pb = beta;
    void* po = out;
    long long l = len_, c = channels, n = batch, s = x_stride;
    void* params[] = {&px, &pa, &pb, &l, &c, &n, &s, &po};
    r = cuLaunchKernel(fn, blocks, 1, 1, 512, 1, 1, 0, static_cast<CUstream>(stream), params, nullptr);
    if (r != CUDA_SUCCESS) {
        set_info(info, len, "snakebeta: cuLaunchKernel: " + cu_error(r));
        return 1;
    }
    return 0;
}

// R3 G8a A2: torch 2.14's Triton `_bmm_outer_product_kernel` (vendor/torch-2.14.1-triton/PROVENANCE.md), the
// aten::bmm override for batched outer products, AOT-compiled for the one shape the audio encoder gives it (T = 1:
// a [16, 1, 1], b [16, 1, 256]). Launch as Triton's launcher does: grid B * ceil(M / BLOCK_M 1) * ceil(N / BLOCK_N
// 128), 4 warps, shared 0; the non-constexpr arguments A_ptr, B_ptr, OUT_ptr, B_dim, N, stride_bb, stride_ob,
// stride_om (int32), then the global and profile scratch pointers (size 0, NULL). Any other shape is refused.
int mxh3_triton_bmm_outer_f32(const void* image, void* stream, const void* a, const void* b, void* out, long long batch,
                              long long m, long long n, long long stride_ab, long long stride_bb, long long stride_ob,
                              long long stride_om, char* info, int len) {
    const bool shape_ok = batch == 16 && m == 1 && n == 256 && stride_ab == 1 && stride_bb == 256 &&
                          stride_ob == 256 && stride_om == 256;
    const bool align_ok = (reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b) |
                           reinterpret_cast<uintptr_t>(out)) % 16 == 0;
    if (!shape_ok || !align_ok) {
        set_info(info, len, "bmm_outer: shape / strides / alignment outside the AOT specialization (T = 1 only)");
        return 1;
    }
    CUcontext ctx = nullptr;
    CUresult r = cuCtxGetCurrent(&ctx);
    if (r != CUDA_SUCCESS || !ctx) {
        set_info(info, len, "bmm_outer: no current CUDA context");
        return 1;
    }
    CUfunction fn = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        auto it = g_bmm_outer_fn.find(ctx);
        if (it == g_bmm_outer_fn.end()) {
            CUmodule module = nullptr;
            r = cuModuleLoadData(&module, image);
            if (r != CUDA_SUCCESS) {
                set_info(info, len, "bmm_outer: cuModuleLoadData: " + cu_error(r));
                return 1;
            }
            r = cuModuleGetFunction(&fn, module, "_bmm_outer_product_kernel");
            if (r != CUDA_SUCCESS) {
                set_info(info, len, "bmm_outer: cuModuleGetFunction: " + cu_error(r));
                return 1;
            }
            g_bmm_outer_fn[ctx] = fn;
        } else {
            fn = it->second;
        }
    }
    const unsigned grid = static_cast<unsigned>(batch * m * ((n + 127) / 128));
    const void* pa = a;
    const void* pb = b;
    void* po = out;
    int b_dim = static_cast<int>(batch), n32 = static_cast<int>(n), sbb = static_cast<int>(stride_bb),
        sob = static_cast<int>(stride_ob), som = static_cast<int>(stride_om);
    void* scratch0 = nullptr;
    void* scratch1 = nullptr;
    void* params[] = {&pa, &pb, &po, &b_dim, &n32, &sbb, &sob, &som, &scratch0, &scratch1};
    r = cuLaunchKernel(fn, grid, 1, 1, 128, 1, 1, 0, static_cast<CUstream>(stream), params, nullptr);
    if (r != CUDA_SUCCESS) {
        set_info(info, len, "bmm_outer: cuLaunchKernel: " + cu_error(r));
        return 1;
    }
    return 0;
}

}  // extern "C"
