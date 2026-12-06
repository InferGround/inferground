// SPDX-License-Identifier: Apache-2.0
#include "pro_mhc_m8192.h"
#include <cuda.h>
#include <dlfcn.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/extra/module.h>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <stdexcept>
#include <thread>

namespace {
constexpr uint32_t hidden = 7168, hc = 4, mixes = 24, k = hc * hidden;
constexpr uint32_t dg_shared = 12 * (64 * 64 * 2 + 32 * 64 * 4) + 64 * 128 + (12 * 4 + 1) * 8 + 4;
// One plan serves one row count. SGLang's mhc_pre picks n_splits = max(1, min(SMs /
// ceil(rows / 64), k / 64 / 4)) and compiles one prenorm cubin per split count: 1 at the
// official 8192 rows, and 37 / 18 / 9 / 4 / 2 at the varlen prefill buckets 256 .. 4096.
struct Geometry {
    uint32_t rows, splits, dg_cubin_bytes;
    uint64_t residual_bytes() const { return uint64_t{rows} * k * 2; }
    uint64_t hidden_bytes() const { return uint64_t{rows} * hidden * 2; }
    uint64_t post_bytes() const { return uint64_t{rows} * hc * 4; }
    uint64_t comb_bytes() const { return post_bytes() * hc; }
    uint64_t mix_bytes() const { return uint64_t{splits} * rows * mixes * 4; }
    uint64_t square_bytes() const { return uint64_t{splits} * rows * 4; }
};
constexpr Geometry official{8192, 1, 56664};
constexpr Geometry varlen[] = {
    {256, 37, 53696}, {512, 18, 77672}, {1024, 9, 62864}, {2048, 4, 57672}, {4096, 2, 57672},
};
constexpr DLDataType bf16{kDLBfloat, 16, 1}, f32{kDLFloat, 32, 1};
using Span = ig_pro_mhc_m8192_span;
using Weights = ig_pro_mhc_m8192_weights;
using Destinations = ig_pro_mhc_m8192_destinations;
using PostInputs = ig_pro_mhc_m8192_post_inputs;
thread_local char diagnostic[768];

void check(bool ok, const char* error) {
    if (!ok) throw std::runtime_error(error);
}

void cuda(CUresult status, const char* operation) {
    if (status != CUDA_SUCCESS) {
        const char* name = nullptr;
        cuGetErrorName(status, &name);
        char message[512];
        std::snprintf(message, sizeof(message), "%s: %s", operation, name ? name : "CUDA error");
        throw std::runtime_error(message);
    }
}

template <class F>
int guarded(F fn) noexcept {
    try {
        fn();
        diagnostic[0] = 0;
        return 0;
    } catch (const std::exception& e) {
        std::snprintf(diagnostic, sizeof(diagnostic), "%s", e.what());
    } catch (...) {
        std::snprintf(diagnostic, sizeof(diagnostic), "Unknown M8192 mHC bridge failure");
    }
    return 1;
}

void validate(Span span, uint64_t bytes, CUcontext context) {
    const auto ptr = reinterpret_cast<CUdeviceptr>(span.data);
    check(ptr && ptr % 16 == 0 && span.bytes == bytes
          && ptr <= std::numeric_limits<CUdeviceptr>::max() - bytes,
          "Invalid M8192 mHC span, alignment or byte extent");
    std::array attrs{CU_POINTER_ATTRIBUTE_CONTEXT, CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
                     CU_POINTER_ATTRIBUTE_RANGE_START_ADDR, CU_POINTER_ATTRIBUTE_RANGE_SIZE};
    CUcontext owner{};
    unsigned type{};
    CUdeviceptr base{};
    size_t capacity{};
    void* values[] = {&owner, &type, &base, &capacity};
    cuda(cuPointerGetAttributes(attrs.size(), attrs.data(), values, ptr), "mHC span residency");
    check(owner == context && type == CU_MEMORYTYPE_DEVICE && ptr >= base
          && ptr - base <= capacity && bytes <= capacity - (ptr - base),
          "M8192 mHC span does not belong to the current CUDA context");
}

template <size_t N>
void disjoint(const std::array<Span, N>& args) {
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = i + 1; j < N; ++j) {
            const auto a = reinterpret_cast<CUdeviceptr>(args[i].data);
            const auto b = reinterpret_cast<CUdeviceptr>(args[j].data);
            check(a + args[i].bytes <= b || b + args[j].bytes <= a, "Overlapping M8192 mHC spans");
        }
    }
}

struct Tensor {
    std::array<int64_t, 3> shape, strides;
    DLTensor desc;
    Tensor(Span span, DLDevice device, DLDataType dtype, int ndim,
           std::array<int64_t, 3> sizes, std::array<int64_t, 3> steps)
        : shape(sizes), strides(steps), desc{span.data, device, ndim, dtype, shape.data(), strides.data(), 0} {}
    Tensor(const Tensor&) = delete;
    Tensor& operator=(const Tensor&) = delete;
};

template <size_t N>
void call(const tvm::ffi::Function& fn, const std::array<Tensor*, N>& tensors) {
    std::array<tvm::ffi::AnyView, N> args;
    for (size_t i = 0; i < N; ++i) {
        TVMFFIAny arg{};
        arg.type_index = kTVMFFIDLTensorPtr;
        arg.v_ptr = &tensors[i]->desc;
        args[i] = tvm::ffi::AnyView::CopyFromTVMFFIAny(arg);
    }
    tvm::ffi::Any result;
    fn.CallPacked(args.data(), args.size(), &result);
    check(result == nullptr, "Unexpected M8192 TileLang return value");
}

struct TlsStream {
    int device;
    TVMFFIStreamHandle prior{};
    TlsStream(int device, CUstream stream) : device(device) {
        check(TVMFFIEnvSetStream(kDLCUDA, device, stream, &prior) == 0, "Failed to bind mHC TVM stream");
    }
    ~TlsStream() {
        if (TVMFFIEnvSetStream(kDLCUDA, device, prior, nullptr) != 0) std::abort();
    }
};

void tensor_map(CUtensorMap& map, CUtensorMapDataType type, Span span,
                std::array<cuuint64_t, 2> dims, cuuint64_t byte_stride,
                std::array<cuuint32_t, 2> box) {
    constexpr cuuint32_t elements[] = {1, 1};
    cuda(cuTensorMapEncodeTiled(&map, type, 2, span.data, dims.data(), &byte_stride,
                               box.data(), elements, CU_TENSOR_MAP_INTERLEAVE_NONE,
                               CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE), "M8192 DeepGEMM TMA descriptor");
}

// DeepGEMM make_tma_3d_desc for the split-K partials [splits, rows, mixes]:
// inner box = 128B swizzle / 4B = 32, then BLOCK_M rows, one split.
void tensor_map_3d(CUtensorMap& map, Span span, const Geometry& g) {
    const cuuint64_t dims[] = {mixes, g.rows, g.splits};
    const cuuint64_t strides[] = {uint64_t{mixes} * 4, uint64_t{g.rows} * mixes * 4};
    constexpr cuuint32_t box[] = {32, 64, 1};
    constexpr cuuint32_t elements[] = {1, 1, 1};
    cuda(cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 3, span.data, dims, strides,
                               box, elements, CU_TENSOR_MAP_INTERLEAVE_NONE,
                               CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE), "mHC DeepGEMM split TMA descriptor");
}

struct Maps {
    CUtensorMap a{}, b{}, d{};
    Maps(Span residual, Span weights, Span partial, const Geometry& g) {
        tensor_map(a, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, residual, {k, g.rows}, k * 2, {64, 64});
        tensor_map(b, CU_TENSOR_MAP_DATA_TYPE_TFLOAT32, weights, {k, mixes}, k * 4, {32, 32});
        // The official split-one plan keeps its 2-D partial descriptor.
        if (g.splits == 1) {
            tensor_map(d, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, partial, {mixes, g.rows}, mixes * 4, {32, 64});
        } else {
            tensor_map_3d(d, partial, g);
        }
    }
};
}  // namespace

struct ig_pro_mhc_m8192_plan {
    std::thread::id thread = std::this_thread::get_id();
    CUcontext context{};
    int device = -1;
    CUstream stream{};
    std::unique_ptr<void, int (*)(void*)> tvm{nullptr, dlclose};
    tvm::ffi::Optional<tvm::ffi::Module> post_module, pre_module;
    tvm::ffi::Optional<tvm::ffi::Function> post, pre;
    CUmodule dg_module{};
    CUfunction dg_kernel{};
    Geometry geometry = official;

    ~ig_pro_mhc_m8192_plan() {
        if (dg_module && cuModuleUnload(dg_module) != CUDA_SUCCESS) std::abort();
    }
};

namespace {
using Plan = ig_pro_mhc_m8192_plan;

bool current(const Plan& plan) {
    CUcontext context{};
    CUdevice device{};
    return plan.thread == std::this_thread::get_id()
        && cuCtxGetCurrent(&context) == CUDA_SUCCESS && context == plan.context
        && cuCtxGetDevice(&device) == CUDA_SUCCESS && device == plan.device;
}

CUstream eager_stream(Plan& plan, void* raw) {
    check(current(plan), "M8192 mHC requires its owning CUDA thread and context");
    auto stream = static_cast<CUstream>(raw);
    check(reinterpret_cast<uintptr_t>(raw) >= 2 && (!plan.stream || plan.stream == stream),
          "M8192 mHC requires its single owner stream");
    if (stream != CU_STREAM_PER_THREAD) {
        CUcontext owner{};
        cuda(cuStreamGetCtx(stream, &owner), "mHC stream context");
        check(owner == plan.context, "M8192 mHC stream context differs");
    }
    CUstreamCaptureStatus capture{};
    cuda(cuStreamIsCapturing(stream, &capture), "mHC capture status");
    check(capture == CU_STREAM_CAPTURE_STATUS_NONE, "M8192 mHC prefill requires eager execution");
    return stream;
}

std::array<Span, 4> previous_spans(const Plan& plan, const PostInputs& post) {
    std::array args{post.previous_comb_f32, post.previous_residual_bf16,
                    post.previous_post_f32, post.branch_bf16};
    const auto& g = plan.geometry;
    const std::array extents{g.comb_bytes(), g.residual_bytes(), g.post_bytes(), g.hidden_bytes()};
    for (size_t i = 0; i < args.size(); ++i) validate(args[i], extents[i], plan.context);
    return args;
}

void enqueue_post(const Plan& plan, const PostInputs& post, Tensor& updated) {
    DLDevice device{kDLCUDA, plan.device};
    const int64_t rows = plan.geometry.rows;
    Tensor old_comb(post.previous_comb_f32, device, f32, 3, {rows, hc, hc}, {hc * hc, hc, 1});
    Tensor old_residual(post.previous_residual_bf16, device, bf16, 3, {rows, hc, hidden}, {k, hidden, 1});
    Tensor old_post(post.previous_post_f32, device, f32, 2, {rows, hc}, {hc, 1});
    Tensor branch(post.branch_bf16, device, bf16, 2, {rows, hidden}, {hidden, 1});
    call(plan.post.value(), std::array{&old_comb, &old_residual, &old_post, &branch, &updated});
}

void validate_binding(const Plan& plan, const Weights& w, Span residual, const Destinations& d,
                      const PostInputs* post) {
    std::array core{w.function_f32, w.scale_f32, w.base_f32, w.learned_norm_bf16,
                    residual, d.partial_mix_f32, d.partial_squares_f32, d.next_post_f32,
                    d.next_comb_f32, d.hidden_bf16};
    const auto& g = plan.geometry;
    const std::array<uint64_t, 10> sizes{
        mixes * k * 4, 3 * 4, mixes * 4, hidden * 2, g.residual_bytes(),
        g.mix_bytes(), g.square_bytes(), g.post_bytes(), g.comb_bytes(), g.hidden_bytes(),
    };
    for (size_t i = 0; i < core.size(); ++i) validate(core[i], sizes[i], plan.context);
    if (!post) {
        disjoint(core);
        return;
    }
    const auto previous = previous_spans(plan, *post);
    std::array<Span, 14> all{};
    for (size_t i = 0; i < core.size(); ++i) all[i] = core[i];
    for (size_t i = 0; i < previous.size(); ++i) all[core.size() + i] = previous[i];
    disjoint(all);
}

void enqueue(Plan* plan, const Weights* weights, const Span* residual, const Destinations* destinations,
             const PostInputs* post, void* raw_stream) {
    check(plan && weights && residual && destinations, "Missing M8192 mHC bindings");
    const auto stream = eager_stream(*plan, raw_stream);
    const auto& w = *weights;
    const auto& d = *destinations;
    validate_binding(*plan, w, *residual, d, post);
    const auto& g = plan->geometry;
    const int64_t rows = g.rows, splits = g.splits;
    Maps maps(*residual, w.function_f32, d.partial_mix_f32, g);
    TlsStream tls(plan->device, stream);
    plan->stream = stream;
    DLDevice device{kDLCUDA, plan->device};
    Tensor updated(*residual, device, bf16, 3, {rows, hc, hidden}, {k, hidden, 1});
    if (post) enqueue_post(*plan, *post, updated);

    unsigned m = g.rows;
    auto* squares = static_cast<float*>(d.partial_squares_f32.data);
    void* args[] = {&m, &maps.a, &maps.b, &maps.d, &squares, nullptr};
    CUlaunchConfig config{};
    config.gridDimX = g.splits * ((g.rows + 63) / 64);
    config.gridDimY = config.gridDimZ = 1;
    config.blockDimX = 256;
    config.blockDimY = config.blockDimZ = 1;
    config.sharedMemBytes = dg_shared;
    config.hStream = stream;
    // The pinned DeepGEMM host wrapper leaves enable_pdl at its false default.
    cuda(cuLaunchKernelEx(&config, plan->dg_kernel, args, nullptr), "mHC DeepGEMM prenorm");

    Tensor partial(d.partial_mix_f32, device, f32, 3, {splits, rows, mixes}, {rows * mixes, mixes, 1});
    Tensor sum(d.partial_squares_f32, device, f32, 2, {splits, rows}, {rows, 1});
    Tensor scale(w.scale_f32, device, f32, 1, {3}, {1});
    Tensor base(w.base_f32, device, f32, 1, {mixes}, {1});
    Tensor next_post(d.next_post_f32, device, f32, 2, {rows, hc}, {hc, 1});
    Tensor next_comb(d.next_comb_f32, device, f32, 2, {rows, hc * hc}, {hc * hc, 1});
    Tensor output(d.hidden_bf16, device, bf16, 2, {rows, hidden}, {hidden, 1});
    Tensor norm(w.learned_norm_bf16, device, bf16, 1, {hidden}, {1});
    call(plan->pre.value(), std::array{&partial, &sum, &scale, &base, &updated,
                                      &next_post, &next_comb, &output, &norm});
}
}  // namespace

extern "C" const char* ds_pro_mhc_m8192_last_error(void) { return diagnostic; }

extern "C" int ds_pro_mhc_m8192_open(Plan** output, int device, const char* tvm_runtime,
                                     const char* post_dso, const char* pre_dso,
                                     const void* cubin, uint64_t bytes) {
    return ds_pro_mhc_m8192_open_rows(output, official.rows, device, tvm_runtime, post_dso, pre_dso, cubin, bytes);
}

extern "C" int ds_pro_mhc_m8192_open_rows(Plan** output, uint32_t rows, int device, const char* tvm_runtime,
                                          const char* post_dso, const char* pre_dso,
                                          const void* cubin, uint64_t bytes) {
    return guarded([&] {
        check(output, "Missing M8192 mHC plan output");
        *output = nullptr;
        const Geometry* geometry = rows == official.rows ? &official : nullptr;
        for (const auto& bucket : varlen) {
            if (bucket.rows == rows) geometry = &bucket;
        }
        check(geometry != nullptr, "mHC plans serve 8192 rows or a varlen bucket (256 .. 4096)");
        check(tvm_runtime && tvm_runtime[0] == '/' && post_dso && post_dso[0] == '/'
              && pre_dso && pre_dso[0] == '/' && cubin && bytes == geometry->dg_cubin_bytes,
              "Missing pinned M8192 mHC artifacts");
        auto plan = std::make_unique<Plan>();
        plan->geometry = *geometry;
        plan->device = device;
        cuda(cuCtxGetCurrent(&plan->context), "mHC get context");
        check(plan->context && current(*plan), "M8192 mHC requires its current CUDA device");
        CUcontext primary{};
        cuda(cuDevicePrimaryCtxRetain(&primary, device), "mHC primary context");
        cuda(cuDevicePrimaryCtxRelease(device), "mHC verify primary context");
        check(primary == plan->context, "M8192 mHC requires the CUDA primary context");
        int major{}, minor{}, sms{}, shared{};
        cuda(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device), "mHC capability");
        cuda(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device), "mHC capability");
        cuda(cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device), "mHC SM count");
        cuda(cuDeviceGetAttribute(&shared, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, device), "mHC shared memory");
        check(major == 10 && minor == 0 && sms == 148 && shared == 232448, "M8192 mHC requires its B200 geometry");
        plan->tvm.reset(dlopen(tvm_runtime, RTLD_NOW | RTLD_GLOBAL | RTLD_NODELETE));
        if (!plan->tvm) throw std::runtime_error(dlerror());
        plan->post_module = tvm::ffi::Module::LoadFromFile(post_dso);
        plan->pre_module = tvm::ffi::Module::LoadFromFile(pre_dso);
        plan->post = plan->post_module.value()->GetFunction("mhc_post_tilelang");
        plan->pre = plan->pre_module.value()->GetFunction("mhc_pre_big_fuse_with_norm_tilelang");
        check(plan->post.has_value() && plan->pre.has_value(), "M8192 mHC TileLang entry points differ");
        cuda(cuModuleLoadData(&plan->dg_module, cubin), "M8192 DeepGEMM cubin");
        char dg_symbol[192];
        std::snprintf(dg_symbol, sizeof(dg_symbol),
                      "_ZN9deep_gemm31sm100_tf32_hc_prenorm_gemm_implILj24ELj28672ELj64ELj32ELj64ELj%uELj128ELj12ELj128ELj128EEEvj14CUtensorMap_stS1_S1_Pf",
                      geometry->splits);
        cuda(cuModuleGetFunction(&plan->dg_kernel, plan->dg_module, dg_symbol), "M8192 DeepGEMM function");
        cuda(cuFuncSetAttribute(plan->dg_kernel, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                dg_shared), "M8192 DeepGEMM shared memory");
        *output = plan.release();
    });
}

extern "C" int ds_pro_mhc_m8192_pre(Plan* p, const Weights* w, const Span* residual,
                                     const Destinations* d, void* stream) {
    return guarded([&] { enqueue(p, w, residual, d, nullptr, stream); });
}

extern "C" int ds_pro_mhc_m8192_post_pre(Plan* p, const Weights* w, const PostInputs* post,
                                          const Span* updated, const Destinations* d, void* stream) {
    return guarded([&] {
        check(post, "Missing M8192 mHC post bindings");
        enqueue(p, w, updated, d, post, stream);
    });
}

extern "C" int ds_pro_mhc_m8192_post(Plan* p, const PostInputs* post, const Span* updated,
                                      void* raw_stream) {
    return guarded([&] {
        check(p && post && updated, "Missing terminal M8192 mHC post bindings");
        const auto stream = eager_stream(*p, raw_stream);
        validate(*updated, p->geometry.residual_bytes(), p->context);
        const auto previous = previous_spans(*p, *post);
        disjoint(std::array{previous[0], previous[1], previous[2], previous[3], *updated});
        TlsStream tls(p->device, stream);
        p->stream = stream;
        const int64_t rows = p->geometry.rows;
        Tensor output(*updated, {kDLCUDA, p->device}, bf16, 3, {rows, hc, hidden}, {k, hidden, 1});
        enqueue_post(*p, *post, output);
    });
}

extern "C" void ds_pro_mhc_m8192_close(Plan* p) {
    if (!p) return;
    if (!current(*p) || (p->stream && cuStreamSynchronize(p->stream) != CUDA_SUCCESS)) std::abort();
    delete p;
}
