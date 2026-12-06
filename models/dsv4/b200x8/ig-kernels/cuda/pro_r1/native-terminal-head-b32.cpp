// SPDX-License-Identifier: Apache-2.0
#include <cuda.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <thread>

namespace {
constexpr unsigned threads = 128;
constexpr unsigned mhc_shared = 2048;
constexpr unsigned rms_shared = 14352;
constexpr char rms_symbol[] =
    "kernel_cutlass_kernel_flashinfernormkernelsrmsnormRMSNormKernel_object_at__"
    "tensorptrbf16gmemalign128oi64716871681_tensorptrbf16gmemalign16o71681_"
    "tensorptrbf16gmemalign128oi64716871681___T_0";

struct Kernel {
    CUmodule module{};
    CUfunction function{};
    ~Kernel() { if (module) cuModuleUnload(module); }
};
struct Terminal {
    Kernel mhc, rms;
    CUcontext context{};
    CUstream stream{};
    unsigned rows{};
    std::thread::id thread = std::this_thread::get_id();
};
constexpr auto invalid = CUDA_ERROR_INVALID_VALUE;

template <size_t N>
CUresult load(Kernel& kernel, const void* image, const char* name,
              const std::array<size_t, N>& offsets, const std::array<size_t, N>& widths) {
    if (auto status = cuModuleLoadData(&kernel.module, image); status != CUDA_SUCCESS) return status;
    if (auto status = cuModuleGetFunction(&kernel.function, kernel.module, name); status != CUDA_SUCCESS)
        return status;
    if (auto status = cuFuncLoad(kernel.function); status != CUDA_SUCCESS) return status;
    for (size_t i = 0; i < N; ++i) {
        size_t offset = 0, width = 0;
        if (cuFuncGetParamInfo(kernel.function, i, &offset, &width) != CUDA_SUCCESS
            || offset != offsets[i] || width != widths[i]) return invalid;
    }
    size_t offset = 0, width = 0;
    return cuFuncGetParamInfo(kernel.function, N, &offset, &width) == invalid ? CUDA_SUCCESS : invalid;
}

bool current(const Terminal& plan) {
    CUcontext context{};
    return plan.thread == std::this_thread::get_id() && cuCtxGetCurrent(&context) == CUDA_SUCCESS
        && context == plan.context;
}

bool aligned(const void* address, uintptr_t alignment) {
    return address && reinterpret_cast<uintptr_t>(address) % alignment == 0;
}

CUresult run_rms(const Terminal& plan, void** args) {
    std::array<CUlaunchAttribute, 2> attributes{};
    attributes[0].id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
    attributes[0].value.programmaticStreamSerializationAllowed = 1;
    attributes[1].id = CU_LAUNCH_ATTRIBUTE_COOPERATIVE;
    attributes[1].value.cooperative = 0;
    CUlaunchConfig config{};
    config.gridDimX = plan.rows;
    config.blockDimX = threads;
    config.gridDimY = config.gridDimZ = config.blockDimY = config.blockDimZ = 1;
    config.sharedMemBytes = rms_shared;
    config.hStream = plan.stream;
    config.attrs = attributes.data();
    config.numAttrs = attributes.size();
    return cuLaunchKernelEx(&config, plan.rms.function, args, nullptr);
}
}  // namespace

extern "C" int ds_pro_terminal_open_rows(void** out, const void* mhc, const void* rms,
                                         unsigned rows, int device, void* stream) noexcept {
    switch (rows) {
        case 1: case 2: case 4: case 8: case 12: case 16: case 24: case 32: break;
        case 64: break;  // R2 E-21: both MTP verify lanes in one terminal pass.
        case 128: break;  // R3 9.38: the four-lane verify graph.
        default: return invalid;
    }
    if (!out || *out || !mhc || !rms || reinterpret_cast<uintptr_t>(stream) <= 2) return invalid;
    try {
        auto plan = std::make_unique<Terminal>();
        plan->stream = static_cast<CUstream>(stream);
        plan->rows = rows;
        CUdevice owner = -1;
        CUcontext stream_context{};
        CUstreamCaptureStatus capture{};
        auto status = invalid;
        if (cuCtxGetCurrent(&plan->context) == CUDA_SUCCESS && plan->context
            && cuCtxGetDevice(&owner) == CUDA_SUCCESS && owner == device
            && cuStreamGetCtx(plan->stream, &stream_context) == CUDA_SUCCESS
            && stream_context == plan->context
            && cuStreamIsCapturing(plan->stream, &capture) == CUDA_SUCCESS
            && capture == CU_STREAM_CAPTURE_STATUS_NONE) {
            status = load(plan->mhc, mhc, "_hc_head_kernel",
                std::array<size_t, 7>{0, 8, 16, 24, 32, 40, 48},
                std::array<size_t, 7>{8, 8, 8, 8, 8, 8, 8});
            if (status == CUDA_SUCCESS)
                status = load(plan->rms, rms, rms_symbol,
                    std::array<size_t, 5>{0, 16, 24, 40, 48},
                    std::array<size_t, 5>{16, 8, 16, 8, 4});
            if (status == CUDA_SUCCESS)
                status = cuFuncSetAttribute(plan->rms.function,
                    CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, rms_shared);
        }
        if (status != CUDA_SUCCESS) return status;
        *out = plan.release();
        return CUDA_SUCCESS;
    } catch (...) {
        return CUDA_ERROR_UNKNOWN;
    }
}

extern "C" int ds_pro_b32_terminal_open(void** out, const void* mhc, const void* rms,
                                        int device, void* stream) noexcept {
    return ds_pro_terminal_open_rows(out, mhc, rms, 32, device, stream);
}

extern "C" int ds_pro_b32_terminal_enqueue(void* handle, const void* residual,
    const void* fn, const void* scale, const void* base, const void* norm,
    void* mixed, void* normalized, void* stream) noexcept {
    const auto* plan = static_cast<const Terminal*>(handle);
    if (!plan || stream != plan->stream || !current(*plan) || !aligned(residual, 16)
        || !aligned(fn, 16) || !aligned(scale, 16) || !aligned(base, 16)
        || !aligned(norm, 16) || !aligned(mixed, 128) || !aligned(normalized, 128)) return invalid;

    void* global_scratch = nullptr;
    void* profile_scratch = nullptr;
    void* mhc_args[]{&residual, &fn, &scale, &base, &mixed, &global_scratch, &profile_scratch};
    const auto status = cuLaunchKernel(plan->mhc.function, plan->rows, 1, 1, threads, 1, 1,
        mhc_shared, plan->stream, mhc_args, nullptr);
    if (status != CUDA_SUCCESS) return status;

    struct TensorArg { void* pointer; int64_t rows; };
    static_assert(sizeof(TensorArg) == 16 && offsetof(TensorArg, rows) == 8);
    TensorArg x{mixed, plan->rows}, y{normalized, plan->rows};
    int64_t count = plan->rows;
    float epsilon = 1e-6f;
    void* rms_args[]{&x, &norm, &y, &count, &epsilon};
    return run_rms(*plan, rms_args);
}

extern "C" int ds_pro_b32_terminal_close(void* handle) noexcept {
    auto* plan = static_cast<Terminal*>(handle);
    if (!plan || !current(*plan)) return invalid;
    delete plan;
    return CUDA_SUCCESS;
}
