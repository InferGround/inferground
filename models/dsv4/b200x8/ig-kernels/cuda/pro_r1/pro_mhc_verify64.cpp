// SPDX-License-Identifier: Apache-2.0
#include "pro_mhc_verify64.h"
#include <cuda.h>
#include <dlfcn.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/extra/module.h>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <thread>

namespace {
constexpr uint32_t hidden = 7168, hc = 4, mixes = 24, k = hc * hidden;
constexpr uint32_t dg_shared = 12 * (64 * 64 * 2 + 32 * 64 * 4) + 64 * 128 + (12 * 4 + 1) * 8 + 4;
// SGLang selects n_splits = min(SMs / ceil(rows / 64), k / 64 / 4): 112 at 64 rows, 74 at 128
// (R3 9.38: the four-lane verify graph). Each split count is its own pinned DeepGEMM cubin.
struct Geometry {
    uint32_t rows, splits, dg_cubin_bytes;
    uint64_t residual_bytes() const { return uint64_t{rows} * k * 2; }
    uint64_t hidden_bytes() const { return uint64_t{rows} * hidden * 2; }
    uint64_t post_bytes() const { return uint64_t{rows} * hc * 4; }
    uint64_t comb_bytes() const { return post_bytes() * hc; }
    uint64_t mix_bytes() const { return uint64_t{splits} * rows * mixes * 4; }
    uint64_t square_bytes() const { return uint64_t{splits} * rows * 4; }
};
constexpr Geometry rows64{64, 112, 41624}, rows128{128, 74, 29448};
constexpr DLDataType bf16{kDLBfloat, 16, 1}, f32{kDLFloat, 32, 1};
using Span = ig_pro_mhc_v64_span;
using Weights = ig_pro_mhc_v64_weights;
using Destinations = ig_pro_mhc_v64_destinations;
using PostInputs = ig_pro_mhc_v64_post_inputs;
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
        std::snprintf(diagnostic, sizeof(diagnostic), "Unknown verify64 mHC bridge failure");
    }
    return 1;
}

void validate(Span span, uint64_t bytes, CUcontext context) {
    const auto ptr = reinterpret_cast<CUdeviceptr>(span.data);
    check(ptr && ptr % 16 == 0 && span.bytes == bytes
          && ptr <= std::numeric_limits<CUdeviceptr>::max() - bytes,
          "Invalid verify64 mHC span, alignment or byte extent");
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
          "verify64 mHC span does not belong to the current CUDA context");
}

template <size_t N>
void disjoint(const std::array<Span, N>& args) {
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = i + 1; j < N; ++j) {
            const auto a = reinterpret_cast<CUdeviceptr>(args[i].data);
            const auto b = reinterpret_cast<CUdeviceptr>(args[j].data);
            check(a + args[i].bytes <= b || b + args[j].bytes <= a, "Overlapping verify64 mHC spans");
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
    check(result == nullptr, "Unexpected verify64 TileLang return value");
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
                               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE), "verify64 DeepGEMM TMA descriptor");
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
                               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE), "verify64 DeepGEMM split TMA descriptor");
}

struct Maps {
    CUtensorMap a{}, b{}, d{};
    Maps(Span residual, Span weights, Span partial, const Geometry& g) {
        tensor_map(a, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, residual, {k, g.rows}, k * 2, {64, 64});
        tensor_map(b, CU_TENSOR_MAP_DATA_TYPE_TFLOAT32, weights, {k, mixes}, k * 4, {32, 32});
        tensor_map_3d(d, partial, g);
    }
};
}  // namespace

struct ig_pro_mhc_v64_plan {
    std::thread::id thread = std::this_thread::get_id();
    CUcontext context{};
    int device = -1;
    CUstream stream{};
    std::unique_ptr<void, int (*)(void*)> tvm{nullptr, dlclose};
    tvm::ffi::Optional<tvm::ffi::Module> post_module, pre_module;
    tvm::ffi::Optional<tvm::ffi::Function> post, pre;
    CUmodule dg_module{};
    CUfunction dg_kernel{};
    Geometry geometry = rows64;

    ~ig_pro_mhc_v64_plan() {
        if (dg_module && cuModuleUnload(dg_module) != CUDA_SUCCESS) std::abort();
    }
};

namespace {
using Plan = ig_pro_mhc_v64_plan;

bool current(const Plan& plan) {
    CUcontext context{};
    CUdevice device{};
    return plan.thread == std::this_thread::get_id()
        && cuCtxGetCurrent(&context) == CUDA_SUCCESS && context == plan.context
        && cuCtxGetDevice(&device) == CUDA_SUCCESS && device == plan.device;
}

// One owner stream; eager or capturing (the verify graph records these launches).
CUstream bound_stream(Plan& plan, void* raw) {
    check(current(plan), "verify64 mHC requires its owning CUDA thread and context");
    auto stream = static_cast<CUstream>(raw);
    check(reinterpret_cast<uintptr_t>(raw) >= 2 && (!plan.stream || plan.stream == stream),
          "verify64 mHC requires its single owner stream");
    if (stream != CU_STREAM_PER_THREAD) {
        CUcontext owner{};
        cuda(cuStreamGetCtx(stream, &owner), "mHC stream context");
        check(owner == plan.context, "verify64 mHC stream context differs");
    }
    CUstreamCaptureStatus capture{};
    cuda(cuStreamIsCapturing(stream, &capture), "mHC capture status");
    check(capture != CU_STREAM_CAPTURE_STATUS_INVALIDATED, "verify64 mHC capture was invalidated");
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
    check(plan && weights && residual && destinations, "Missing verify64 mHC bindings");
    const auto stream = bound_stream(*plan, raw_stream);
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
    // The pinned DeepGEMM host wrapper leaves enable_pdl at its false default;
    // SGLang turns it on at startup (SGLANG_DEEPGEMM_PDL, deep_gemm.set_pdl).
    // R2 E-7 (IG_PRO_MHC_V64_PDL=1): launch it programmatically dependent on
    // mhc_post, as SGLang does; the kernel waits on its predecessor grid.
    CUlaunchAttribute pdl{};
    pdl.id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
    pdl.value.programmaticStreamSerializationAllowed = 1;
    static const bool use_pdl = [] {
        const char* value = std::getenv("IG_PRO_MHC_V64_PDL");
        return value != nullptr && std::strcmp(value, "1") == 0;
    }();
    if (use_pdl) {
        config.attrs = &pdl;
        config.numAttrs = 1;
    }
    cuda(cuLaunchKernelEx(&config, plan->dg_kernel, args, nullptr), "verify64 DeepGEMM split prenorm");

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

extern "C" const char* ds_pro_mhc_v64_last_error(void) { return diagnostic; }

extern "C" int ds_pro_mhc_v64_open(Plan** output, int device, const char* tvm_runtime,
                                     const char* post_dso, const char* pre_dso,
                                     const void* cubin, uint64_t bytes) {
    return ig_pro_mhc_v64_open_rows(output, 64, device, tvm_runtime, post_dso, pre_dso, cubin, bytes);
}

extern "C" int ig_pro_mhc_v64_open_rows(Plan** output, uint32_t rows, int device, const char* tvm_runtime,
                                          const char* post_dso, const char* pre_dso,
                                          const void* cubin, uint64_t bytes) {
    return guarded([&] {
        check(output, "Missing verify64 mHC plan output");
        *output = nullptr;
        check(rows == 64 || rows == 128, "verify mHC serves 64 or 128 rows");
        const Geometry geometry = rows == 64 ? rows64 : rows128;
        check(tvm_runtime && tvm_runtime[0] == '/' && post_dso && post_dso[0] == '/'
              && pre_dso && pre_dso[0] == '/' && cubin && bytes == geometry.dg_cubin_bytes,
              "Missing pinned verify64 mHC artifacts");
        auto plan = std::make_unique<Plan>();
        plan->geometry = geometry;
        plan->device = device;
        cuda(cuCtxGetCurrent(&plan->context), "mHC get context");
        check(plan->context && current(*plan), "verify64 mHC requires its current CUDA device");
        CUcontext primary{};
        cuda(cuDevicePrimaryCtxRetain(&primary, device), "mHC primary context");
        cuda(cuDevicePrimaryCtxRelease(device), "mHC verify primary context");
        check(primary == plan->context, "verify64 mHC requires the CUDA primary context");
        int major{}, minor{}, sms{}, shared{};
        cuda(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device), "mHC capability");
        cuda(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device), "mHC capability");
        cuda(cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device), "mHC SM count");
        cuda(cuDeviceGetAttribute(&shared, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, device), "mHC shared memory");
        check(major == 10 && minor == 0 && sms == 148 && shared == 232448, "verify64 mHC requires its B200 geometry");
        plan->tvm.reset(dlopen(tvm_runtime, RTLD_NOW | RTLD_GLOBAL | RTLD_NODELETE));
        if (!plan->tvm) throw std::runtime_error(dlerror());
        plan->post_module = tvm::ffi::Module::LoadFromFile(post_dso);
        plan->pre_module = tvm::ffi::Module::LoadFromFile(pre_dso);
        plan->post = plan->post_module.value()->GetFunction("mhc_post_tilelang");
        plan->pre = plan->pre_module.value()->GetFunction("mhc_pre_big_fuse_with_norm_tilelang");
        check(plan->post.has_value() && plan->pre.has_value(), "verify64 mHC TileLang entry points differ");
        cuda(cuModuleLoadData(&plan->dg_module, cubin), "verify64 DeepGEMM cubin");
        char dg_symbol[192];
        std::snprintf(dg_symbol, sizeof(dg_symbol),
                      "_ZN9deep_gemm31sm100_tf32_hc_prenorm_gemm_implILj24ELj28672ELj64ELj32ELj64ELj%uELj128ELj12ELj128ELj128EEEvj14CUtensorMap_stS1_S1_Pf",
                      geometry.splits);
        cuda(cuModuleGetFunction(&plan->dg_kernel, plan->dg_module, dg_symbol), "verify64 DeepGEMM function");
        cuda(cuFuncSetAttribute(plan->dg_kernel, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                dg_shared), "verify64 DeepGEMM shared memory");
        *output = plan.release();
    });
}

extern "C" int ds_pro_mhc_v64_pre(Plan* p, const Weights* w, const Span* residual,
                                     const Destinations* d, void* stream) {
    return guarded([&] { enqueue(p, w, residual, d, nullptr, stream); });
}

extern "C" int ds_pro_mhc_v64_post_pre(Plan* p, const Weights* w, const PostInputs* post,
                                          const Span* updated, const Destinations* d, void* stream) {
    return guarded([&] {
        check(post, "Missing verify64 mHC post bindings");
        enqueue(p, w, updated, d, post, stream);
    });
}

extern "C" int ds_pro_mhc_v64_post(Plan* p, const PostInputs* post, const Span* updated,
                                      void* raw_stream) {
    return guarded([&] {
        check(p && post && updated, "Missing terminal verify64 mHC post bindings");
        const auto stream = bound_stream(*p, raw_stream);
        validate(*updated, p->geometry.residual_bytes(), p->context);
        const auto previous = previous_spans(*p, *post);
        disjoint(std::array{previous[0], previous[1], previous[2], previous[3], *updated});
        TlsStream tls(p->device, stream);
        p->stream = stream;
        Tensor output(*updated, {kDLCUDA, p->device}, bf16, 3, {int64_t{p->geometry.rows}, hc, hidden}, {k, hidden, 1});
        enqueue_post(*p, *post, output);
    });
}

extern "C" void ds_pro_mhc_v64_close(Plan* p) {
    if (!p) return;
    if (!current(*p) || (p->stream && cuStreamSynchronize(p->stream) != CUDA_SUCCESS)) std::abort();
    delete p;
}
