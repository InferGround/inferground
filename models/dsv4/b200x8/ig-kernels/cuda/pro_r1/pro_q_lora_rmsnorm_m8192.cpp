// SPDX-License-Identifier: Apache-2.0
#include "pro_q_lora_rmsnorm_m8192.h"

#include <cuda.h>
#include <dlfcn.h>
#include <tvm/ffi/c_api.h>
#include <tvm/ffi/extra/c_env_api.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <stdexcept>
#include <thread>

namespace {
constexpr int64_t rows = 8192;
constexpr int64_t width = 1536;
constexpr int64_t qkv_stride = 2048;
constexpr uint64_t bf16_bytes = 2;
constexpr DLDataType bf16{kDLBfloat, 16, 1};
constexpr char symbol[] = "__tvm_ffi_dsv4_q_lora_rmsnorm_bf16_strided";
thread_local char diagnostic[1024];

void check(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}

template <typename F>
int guarded(F operation) noexcept {
    try {
        operation();
        diagnostic[0] = 0;
        return 0;
    } catch (const std::exception& error) {
        std::snprintf(diagnostic, sizeof(diagnostic), "%s", error.what());
    } catch (...) {
        std::snprintf(diagnostic, sizeof(diagnostic), "Unknown Q LoRA RMSNorm M8192 failure");
    }
    return 1;
}

using Library = std::unique_ptr<void, int (*)(void*)>;

Library load(const char* path) {
    check(path && path[0] == '/', "Q LoRA RMSNorm ELF paths must be absolute and verified");
    // CuTe's generated DSO has process-lifetime CUDA module storage. Keep it
    // and its exact dependency pair mapped through worker teardown.
    Library library(dlopen(path, RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE), dlclose);
    if (!library) throw std::runtime_error(dlerror());
    return library;
}

void* resolve(void* library, const char* name) {
    dlerror();
    void* address = dlsym(library, name);
    if (const char* error = dlerror()) throw std::runtime_error(error);
    check(address, "Missing Q LoRA RMSNorm dynamic symbol");
    return address;
}

void check_dependency(void* kernel, void* runtime, const char* name) {
    void* expected = resolve(runtime, name);
    check(resolve(kernel, name) == expected, "Q LoRA RMSNorm runtime dependency differs");
    void* existing = dlsym(RTLD_DEFAULT, name);
    check(!existing || existing == expected, "Conflicting Q LoRA RMSNorm runtime already loaded");
}

struct Span {
    const void* data;
    uint64_t bytes;
};

bool valid_span(Span span, uint64_t exact, CUcontext context) {
    const auto pointer = reinterpret_cast<CUdeviceptr>(span.data);
    if (!pointer || pointer % 16 != 0 || span.bytes != exact
        || pointer > std::numeric_limits<CUdeviceptr>::max() - span.bytes) return false;

    std::array attributes{CU_POINTER_ATTRIBUTE_CONTEXT, CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
        CU_POINTER_ATTRIBUTE_RANGE_START_ADDR, CU_POINTER_ATTRIBUTE_RANGE_SIZE};
    CUcontext owner{};
    unsigned int type = 0;
    CUdeviceptr base = 0;
    size_t capacity = 0;
    void* values[] = {&owner, &type, &base, &capacity};
    return cuPointerGetAttributes(attributes.size(), attributes.data(), values, pointer) == CUDA_SUCCESS
        && owner == context && type == CU_MEMORYTYPE_DEVICE && pointer >= base
        && pointer - base <= capacity && span.bytes <= capacity - (pointer - base);
}

bool disjoint(Span a, Span b) {
    const auto x = reinterpret_cast<CUdeviceptr>(a.data);
    const auto y = reinterpret_cast<CUdeviceptr>(b.data);
    return x + a.bytes <= y || y + b.bytes <= x;
}

TVMFFIAny tensor(DLTensor* tensor) {
    TVMFFIAny arg{};
    arg.type_index = kTVMFFIDLTensorPtr;
    arg.v_ptr = tensor;
    return arg;
}
}  // namespace

struct ig_pro_q_lora_rmsnorm_m8192_plan {
    std::thread::id thread = std::this_thread::get_id();
    CUcontext context{};
    int device = -1;
    CUstream stream{};
    Library ffi{nullptr, dlclose};
    Library cute{nullptr, dlclose};
    Library kernel{nullptr, dlclose};
    decltype(&TVMFFIEnvSetStream) set_stream{};
    decltype(&TVMFFIErrorMoveFromRaised) take_error{};
    decltype(&TVMFFIObjectDecRef) dec_ref{};
    TVMFFISafeCallType call{};
};

namespace {
bool owns_context(const ig_pro_q_lora_rmsnorm_m8192_plan& plan) {
    CUcontext active{};
    CUdevice device = -1;
    return plan.thread == std::this_thread::get_id()
        && cuCtxGetCurrent(&active) == CUDA_SUCCESS && active == plan.context
        && cuCtxGetDevice(&device) == CUDA_SUCCESS && device == plan.device;
}

[[noreturn]] void raise_tvm(ig_pro_q_lora_rmsnorm_m8192_plan& plan, const char* operation) {
    TVMFFIObjectHandle error{};
    plan.take_error(&error);
    char message[896] = {};
    if (error) {
        const auto text = TVMFFIErrorGetCellPtr(error)->message;
        std::snprintf(message, sizeof(message), "%.*s",
                      static_cast<int>(std::min(text.size, sizeof(message) - 1)),
                      text.data ? text.data : "");
        plan.dec_ref(error);
    }
    char combined[1024];
    std::snprintf(combined, sizeof(combined), "%s%s%s", operation,
                  message[0] ? ": " : "", message);
    throw std::runtime_error(combined);
}
}  // namespace

extern "C" const char* ig_pro_q_lora_rmsnorm_m8192_last_error(void) { return diagnostic; }

extern "C" int ig_pro_q_lora_rmsnorm_m8192_open(ig_pro_q_lora_rmsnorm_m8192_plan** output,
                                                int device, const char* tvm_ffi,
                                                const char* cute_runtime, const char* kernel) {
    return guarded([&] {
        check(output, "Missing Q LoRA RMSNorm plan output");
        *output = nullptr;
        auto plan = std::make_unique<ig_pro_q_lora_rmsnorm_m8192_plan>();
        plan->device = device;
        check(cuCtxGetCurrent(&plan->context) == CUDA_SUCCESS && plan->context && owns_context(*plan),
              "Q LoRA RMSNorm requires its current CUDA device");
        CUcontext primary{};
        check(cuDevicePrimaryCtxRetain(&primary, device) == CUDA_SUCCESS,
              "Q LoRA RMSNorm could not verify the CUDA primary context");
        const auto release = cuDevicePrimaryCtxRelease(device);
        check(release == CUDA_SUCCESS && primary == plan->context,
              "Q LoRA RMSNorm requires the current primary CUDA context");
        int major = 0, minor = -1, sms = 0;
        check(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device) == CUDA_SUCCESS
            && cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device) == CUDA_SUCCESS
            && cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device) == CUDA_SUCCESS
            && major == 10 && minor == 0 && sms == 148, "Q LoRA RMSNorm requires an owning B200");

        plan->ffi = load(tvm_ffi);
        plan->cute = load(cute_runtime);
        plan->kernel = load(kernel);
        check_dependency(plan->kernel.get(), plan->ffi.get(), "TVMFFIEnvGetStream");
        check_dependency(plan->kernel.get(), plan->cute.get(), "cuda_dialect_init_library_once");
        plan->set_stream = reinterpret_cast<decltype(plan->set_stream)>(
            resolve(plan->ffi.get(), "TVMFFIEnvSetStream"));
        plan->take_error = reinterpret_cast<decltype(plan->take_error)>(
            resolve(plan->ffi.get(), "TVMFFIErrorMoveFromRaised"));
        plan->dec_ref = reinterpret_cast<decltype(plan->dec_ref)>(
            resolve(plan->ffi.get(), "TVMFFIObjectDecRef"));
        plan->call = reinterpret_cast<TVMFFISafeCallType>(resolve(plan->kernel.get(), symbol));
        *output = plan.release();
    });
}

extern "C" int ig_pro_q_lora_rmsnorm_m8192_enqueue(ig_pro_q_lora_rmsnorm_m8192_plan* plan,
                                                   const void* qkv, uint64_t qkv_bytes,
                                                   const void* weight, uint64_t weight_bytes,
                                                   void* output, uint64_t output_bytes,
                                                   void* stream) {
    return guarded([&] {
        check(plan && owns_context(*plan), "Q LoRA RMSNorm requires its owning CUDA thread");
        const auto owner_stream = static_cast<CUstream>(stream);
        check(reinterpret_cast<uintptr_t>(stream) >= 2
            && (!plan->stream || plan->stream == owner_stream), "Q LoRA RMSNorm stream owner differs");
        if (owner_stream != CU_STREAM_PER_THREAD) {
            CUcontext context{};
            check(cuStreamGetCtx(owner_stream, &context) == CUDA_SUCCESS && context == plan->context,
                  "Q LoRA RMSNorm stream belongs to another CUDA context");
        }
        CUstreamCaptureStatus capture{};
        check(cuStreamIsCapturing(owner_stream, &capture) == CUDA_SUCCESS
            && capture == CU_STREAM_CAPTURE_STATUS_NONE, "Q LoRA RMSNorm M8192 requires eager prefill");

        const Span x{qkv, qkv_bytes}, w{weight, weight_bytes}, y{output, output_bytes};
        check(valid_span(x, rows * qkv_stride * bf16_bytes, plan->context)
            && valid_span(w, width * bf16_bytes, plan->context)
            && valid_span(y, rows * width * bf16_bytes, plan->context)
            && disjoint(x, w) && disjoint(x, y) && disjoint(w, y),
            "Q LoRA RMSNorm requires its exact non-overlapping resident BF16 spans");

        int64_t x_shape[] = {rows, width}, x_strides[] = {qkv_stride, 1};
        int64_t w_shape[] = {width}, w_strides[] = {1};
        int64_t y_shape[] = {rows, width}, y_strides[] = {width, 1};
        const DLDevice device{kDLCUDA, plan->device};
        DLTensor source{const_cast<void*>(qkv), device, 2, bf16, x_shape, x_strides, 0};
        DLTensor learned{const_cast<void*>(weight), device, 1, bf16, w_shape, w_strides, 0};
        DLTensor destination{output, device, 2, bf16, y_shape, y_strides, 0};
        std::array<TVMFFIAny, 5> args{tensor(&source), tensor(&learned), tensor(&destination)};
        args[3].type_index = kTVMFFIInt;
        args[3].v_int64 = rows;
        args[4].type_index = kTVMFFIFloat;
        args[4].v_float64 = 1e-6;
        TVMFFIAny result{};
        TVMFFIStreamHandle prior{};
        if (plan->set_stream(kDLCUDA, plan->device, stream, &prior) != 0)
            raise_tvm(*plan, "Q LoRA RMSNorm could not bind TVM FFI stream");
        plan->stream = owner_stream;
        const int status = plan->call(nullptr, args.data(), args.size(), &result);
        if (plan->set_stream(kDLCUDA, plan->device, prior, nullptr) != 0) std::abort();
        if (status != 0) raise_tvm(*plan, "CuTe Q LoRA RMSNorm call failed");
        if (result.type_index >= kTVMFFIStaticObjectBegin && result.v_obj) plan->dec_ref(result.v_obj);
        check(result.type_index == kTVMFFINone, "CuTe Q LoRA RMSNorm returned an unexpected value");
    });
}

extern "C" void ig_pro_q_lora_rmsnorm_m8192_close(ig_pro_q_lora_rmsnorm_m8192_plan* plan) {
    if (!plan) return;
    if (!owns_context(*plan)) std::abort();
    delete plan;
}
