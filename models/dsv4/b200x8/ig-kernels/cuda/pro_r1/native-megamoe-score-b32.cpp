#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <thread>

namespace {
constexpr int experts = 384, topk = 6;
constexpr std::array physical_rows{1, 2, 4, 8, 12, 16, 24, 32};
constexpr CUresult invalid = CUDA_ERROR_INVALID_VALUE;
struct Score {
    CUmodule module{};
    CUfunction function{};
    CUcontext context{};
    CUdevice device{};
    int rows{};
    std::thread::id thread{std::this_thread::get_id()};
};
bool owner(const Score& score) {
    CUcontext context{};
    return score.thread == std::this_thread::get_id()
        && cuCtxGetCurrent(&context) == CUDA_SUCCESS && context == score.context;
}
bool param_abi(CUfunction function, int rows) {
    // M=1 is specialized out by the frozen Triton binder. Pointers to
    // global/profile scratch retain their eight-byte aligned offsets.
    const size_t scalar_end = rows == 1 ? 15 : 16;
    for (size_t i = 0; i < scalar_end + 2; ++i) {
        size_t offset = 0, bytes = 0;
        const size_t expected_offset =
            i < 6 ? i * 8 : i < scalar_end ? 48 + (i - 6) * 4 : 88 + (i - scalar_end) * 8;
        const size_t expected_width = i < 6 || i >= scalar_end ? 8 : 4;
        if (cuFuncGetParamInfo(function, i, &offset, &bytes) != CUDA_SUCCESS
            || offset != expected_offset || bytes != expected_width) return false;
    }
    size_t offset = 0, bytes = 0;
    return cuFuncGetParamInfo(function, scalar_end + 2, &offset, &bytes) == invalid;
}
bool aligned(const void* address) {
    return address && reinterpret_cast<uintptr_t>(address) % 16 == 0;
}
}

extern "C" int ds_pro_moe_score_open_rows(
    void** out, const void* cubin, size_t bytes, int device, int rows) noexcept {
    if (std::find(physical_rows.begin(), physical_rows.end(), rows) == physical_rows.end())
        return invalid;
    if (!out || *out || !cubin || bytes < 64 || bytes > (2 << 20)
        || std::memcmp(cubin, "\x7f" "ELF", 4) != 0) return invalid;
    try {
        auto score = std::make_unique<Score>();
        score->rows = rows;
        if (cuCtxGetCurrent(&score->context) != CUDA_SUCCESS || !score->context
            || cuCtxGetDevice(&score->device) != CUDA_SUCCESS || device != score->device) return invalid;
        const auto load = cuModuleLoadData(&score->module, cubin);
        if (load != CUDA_SUCCESS) return load;
        const auto symbol = cuModuleGetFunction(&score->function, score->module, "_router_triton_kernel");
        if (symbol != CUDA_SUCCESS || !param_abi(score->function, rows)) {
            cuModuleUnload(score->module);
            return symbol != CUDA_SUCCESS ? symbol : invalid;
        }
        *out = score.release();
        return CUDA_SUCCESS;
    } catch (...) {
        return CUDA_ERROR_UNKNOWN;
    }
}

extern "C" int ds_pro_b32_moe_score_open(void** out, const void* cubin, size_t bytes, int device) noexcept {
    return ds_pro_moe_score_open_rows(out, cubin, bytes, device, 32);
}

extern "C" int ds_pro_b32_moe_score_enqueue(
    void* handle, const void* scores, const void* bias, const void* bound_and_dummy,
    void* weights, void* ids, float scale, void* raw_stream) noexcept {
    const auto* score = static_cast<const Score*>(handle);
    if (!score || !owner(*score) || !aligned(scores) || !aligned(bias) || !aligned(bound_and_dummy)
        || !aligned(weights) || !aligned(ids) || !std::isfinite(scale) || scale <= 0
        || reinterpret_cast<uintptr_t>(raw_stream) <= 2) return invalid;
    const auto stream = static_cast<CUstream>(raw_stream);
    CUcontext stream_context{};
    if (cuStreamGetCtx(stream, &stream_context) != CUDA_SUCCESS || stream_context != score->context)
        return invalid;
    try {
        const c10::cuda::CUDAStreamGuard guard(c10::cuda::getStreamFromExternal(
            static_cast<cudaStream_t>(raw_stream), static_cast<c10::DeviceIndex>(score->device)));
        // The Triton wrapper provides separate aligned unused operand storage.
        const auto* dummy = static_cast<const uint8_t*>(bound_and_dummy) + 16;
        int32_t count = score->rows, stride_scores = experts, stride_routes = topk, zero = 0;
        float softcapping = 0.0f;
        void* global_scratch = nullptr;
        void* profile_scratch = nullptr;
        std::array<void*, 18> args{
            &scores, &bias, &bound_and_dummy, &weights, &ids, &dummy,
            &count, &scale, &softcapping, &zero, &zero, &stride_scores,
            &stride_routes, &stride_routes, &zero, &zero, &global_scratch, &profile_scratch,
        };
        if (count == 1) std::copy(args.begin() + 7, args.end(), args.begin() + 6);
        CUlaunchAttribute attribute{};
        attribute.id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
        attribute.value.programmaticStreamSerializationAllowed = 1;
        CUlaunchConfig config{};
        config.gridDimX = static_cast<unsigned>(count);
        config.gridDimY = config.gridDimZ = config.blockDimY = config.blockDimZ = 1;
        config.blockDimX = 32;
        config.sharedMemBytes = 32;
        config.hStream = stream;
        config.attrs = &attribute;
        config.numAttrs = 1;
        const auto launch = cuLaunchKernelEx(&config, score->function, args.data(), nullptr);
        if (launch != CUDA_SUCCESS) return launch;
        // SGLang applies scaling after TopK at the MegaMoE call boundary.
        at::from_blob(weights, {count, topk}, at::TensorOptions()
            .device(at::kCUDA, score->device).dtype(at::kFloat)).mul_(scale);
        return CUDA_SUCCESS;
    } catch (...) {
        return CUDA_ERROR_UNKNOWN;
    }
}

extern "C" int ds_pro_b32_moe_score_close(void* handle) noexcept {
    auto* score = static_cast<Score*>(handle);
    if (!score || !owner(*score)) return invalid;
    const auto status = cuModuleUnload(score->module);
    if (status == CUDA_SUCCESS) delete score;
    return status;
}
