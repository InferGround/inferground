// SPDX-License-Identifier: Apache-2.0
#include "pro_c4_nonpaged_8192.h"

#include <cstdlib>
#include <ATen/core/dispatch/Dispatcher.h>
#include <ATen/ops/from_blob.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <cuda_runtime_api.h>

#include <array>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

extern "C" int ds_pro_c4_np_topk(const ig_c4_np_buffers*, const float*, void*);
extern "C" int ds_pro_c4_np_topk_dual(const ig_c4_np_buffers*, const float*, int32_t*, void*);
extern "C" int ds_pro_c4_np_launch_bf16_indices(const ig_c4_np_span*, const ig_c4_np_span*,
                                                const ig_c4_np_span*, void*);

struct ig_c4_np_plan {
    CUcontext context{};
    int device = -1;
    CUmodule cubin{};
    CUfunction gather{};
    uint32_t warps = 0;
    uint32_t shared_bytes = 0;
    int64_t full_sms = 0;
    const std::thread::id thread = std::this_thread::get_id();
};

namespace {
thread_local char diagnostic[256];

void check(bool passed, const char* message) {
    if (!passed) throw std::runtime_error(message);
}

template <typename F>
int guarded(F operation) noexcept {
    try {
        operation();
        return 0;
    } catch (const std::exception& failure) {
        std::snprintf(diagnostic, sizeof(diagnostic), "%s", failure.what());
    } catch (...) {
        std::snprintf(diagnostic, sizeof(diagnostic), "Unknown C4 nonpaged bridge exception");
    }
    return 1;
}

void current(const ig_c4_np_plan& plan) {
    CUcontext context{};
    check(plan.thread == std::this_thread::get_id()
          && cuCtxGetCurrent(&context) == CUDA_SUCCESS && context == plan.context,
          "C4 nonpaged requires its owning CUDA context and thread");
}

bool resident(ig_c4_np_span span, CUcontext context) {
    std::array attributes{CU_POINTER_ATTRIBUTE_CONTEXT, CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
        CU_POINTER_ATTRIBUTE_RANGE_START_ADDR, CU_POINTER_ATTRIBUTE_RANGE_SIZE};
    CUcontext owner{};
    unsigned int memory_type{};
    CUdeviceptr base{};
    size_t extent{};
    void* values[] = {&owner, &memory_type, &base, &extent};
    const auto ptr = reinterpret_cast<CUdeviceptr>(span.data);
    return cuPointerGetAttributes(attributes.size(), attributes.data(), values, ptr) == CUDA_SUCCESS
           && owner == context && memory_type == CU_MEMORYTYPE_DEVICE
           && ptr >= base && ptr - base <= extent && span.bytes <= extent - (ptr - base);
}

at::Tensor borrow(ig_c4_np_span span, int device, at::ScalarType dtype,
                  std::initializer_list<int64_t> shape) {
    return at::from_blob(span.data, shape, at::TensorOptions().device(at::kCUDA, device).dtype(dtype));
}

void run_pipeline(ig_c4_np_plan& plan, const ig_c4_np_buffers& b, int32_t* logical, void* stream) {
    constexpr int64_t q = DS_C4_NP_QUERIES, k = DS_C4_NP_KEYS;
    constexpr int64_t h = DS_C4_NP_HEADS, d = DS_C4_NP_HEAD_DIM;
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    const c10::cuda::CUDAStreamGuard guard(c10::cuda::getStreamFromExternal(
        cuda_stream, static_cast<c10::DeviceIndex>(plan.device)));

    // Artifact exported from the original SGLang Triton JIT function. The
    // six constexpr parameters are absent from its kernel launch signature.
    void* cache = b.cache.data;
    void* pages = b.request_table.data;
    void* keys = b.key.data;
    void* scales = b.scale.data;
    void* length = b.gather_length.data;
    int32_t page_table_stride = DS_C4_NP_TABLE;
    void* unused_global_scratch = nullptr;
    void* unused_profile_scratch = nullptr;
    void* args[] = {&cache, &pages, &keys, &scales, &length, &page_table_stride,
                    &unused_global_scratch, &unused_profile_scratch};
    check(cuLaunchKernel(plan.gather, 1, k / 256, 1, plan.warps * 32, 1, 1, plan.shared_bytes,
                         static_cast<CUstream>(stream), args, nullptr) == CUDA_SUCCESS,
          "C4 Triton gather launch failed");

    static const auto score = c10::Dispatcher::singleton().findSchemaOrThrow(
        "deep_gemm::fp8_mqa_logits", "");
    const auto device = plan.device;
    std::vector<c10::IValue> values{borrow(b.query, device, at::kFloat8_e4m3fn, {q,h,d}),
        borrow(b.key, device, at::kFloat8_e4m3fn, {k,d}), borrow(b.scale, device, at::kFloat, {k}),
        borrow(b.weights, device, at::kFloat, {q,h}), borrow(b.ks, device, at::kInt, {q}),
        borrow(b.ke, device, at::kInt, {q}), false, k};
    // SGLang reserves SMs only around routed MegaMoE. Its attention scorer
    // sees the physical count; the existing Rust worker applies a global cap.
    static const auto get_sms = c10::Dispatcher::singleton().findSchemaOrThrow("deep_gemm::get_num_sms", "");
    static const auto set_sms = c10::Dispatcher::singleton().findSchemaOrThrow("deep_gemm::set_num_sms", "");
    std::vector<c10::IValue> count;
    get_sms.callBoxed(&count);
    const auto previous_sms = count.at(0).toInt();
    if (previous_sms == plan.full_sms) {
        score.callBoxed(&values);
    } else {
        std::vector<c10::IValue> dense{plan.full_sms}, restore{previous_sms};
        set_sms.callBoxed(&dense);
        try {
            score.callBoxed(&values);
        } catch (...) {
            set_sms.callBoxed(&restore);
            throw;
        }
        set_sms.callBoxed(&restore);
    }
    const auto logits = values.at(0).toTensor();
    check(values.size() == 1 && logits.is_cuda() && logits.get_device() == device
          && logits.scalar_type() == at::kFloat && logits.dim() == 2
          && logits.size(0) == q && logits.size(1) == k && logits.is_contiguous(),
          "DeepGEMM nonpaged FP32 logits view differs");
    const auto* scores = logits.const_data_ptr<float>();
    const int topk = logical ? ds_pro_c4_np_topk_dual(&b, scores, logical, stream)
                             : ds_pro_c4_np_topk(&b, scores, stream);
    check(topk == cudaSuccess, "Pinned TopK V2 launch failed");
    // Until the eventual graph integration, retain the Torch owner until the
    // complete compact output is visible and no view refers to temporary bytes.
    // R3 9.33, DS_PRO_R3_PREFILL_NO_DRAIN=1 (default off): the logits are a Torch temporary
    // allocated under the stream guard above, and Torch's caching allocator gives a freed block
    // only to a later allocation on the same stream, whose kernels run after the TopK launch.
    static const bool no_drain = [] {
        const char* value = std::getenv("DS_PRO_R3_PREFILL_NO_DRAIN");
        return value && value[0] == '1' && value[1] == 0;
    }();
    if (!no_drain && cudaStreamSynchronize(cuda_stream) != cudaSuccess) std::terminate();
}
}  // namespace

extern "C" const char* ds_pro_c4_np_last_error() { return diagnostic; }

extern "C" int ds_pro_c4_np_open(ig_c4_np_plan** output, int device, const void* cubin,
                                 size_t bytes, const char* kernel_name, uint32_t warps) {
    return ds_pro_c4_np_open_with_shared(output, device, cubin, bytes, kernel_name, warps, 0);
}

extern "C" int ds_pro_c4_np_open_with_shared(ig_c4_np_plan** output, int device, const void* cubin,
                                             size_t bytes, const char* kernel_name, uint32_t warps,
                                             uint32_t shared_bytes) {
    return guarded([&] {
        check(output, "Missing C4 nonpaged plan output");
        *output = nullptr;
        check(cubin && bytes >= 64 && std::memcmp(cubin, "\x7f" "ELF", 4) == 0
              && kernel_name && std::strncmp(kernel_name, "_get_k_and_s_triton_kernel", 26) == 0
              && warps == 4 && shared_bytes <= DS_C4_NP_GATHER_MAX_SHARED,
              "Unexpected pinned C4 Triton gather artifact or dynamic shared extent");
        auto plan = std::make_unique<ig_c4_np_plan>();
        CUdevice current_device{};
        int major = 0, minor = -1, sms = 0;
        check(cuCtxGetCurrent(&plan->context) == CUDA_SUCCESS && plan->context
              && cuCtxGetDevice(&current_device) == CUDA_SUCCESS && current_device == device
              && cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, current_device) == CUDA_SUCCESS
              && cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, current_device) == CUDA_SUCCESS
              && cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, current_device) == CUDA_SUCCESS
              && major == 10 && minor == 0 && sms == 148,
              "C4 nonpaged requires the current B200 CUDA device");
        plan->full_sms = sms;
        plan->device = device;
        plan->warps = warps;
        plan->shared_bytes = shared_bytes;
        check(cuModuleLoadData(&plan->cubin, cubin) == CUDA_SUCCESS, "Load pinned C4 Triton gather cubin");
        if (cuModuleGetFunction(&plan->gather, plan->cubin, kernel_name) != CUDA_SUCCESS) {
            cuModuleUnload(plan->cubin);
            throw std::runtime_error("Pinned C4 Triton gather symbol differs");
        }
        const std::array<size_t, 6> argument_bytes{8, 8, 8, 8, 8, 4};
        size_t offset = 0, size = 0;
        bool abi_ok = true;
        for (size_t i = 0; i < argument_bytes.size(); ++i) {
            abi_ok = abi_ok && cuFuncGetParamInfo(plan->gather, i, &offset, &size) == CUDA_SUCCESS
                     && offset == i * 8 && size == argument_bytes[i];
        }
        for (size_t i = 6; i < 8 && abi_ok; ++i) {
            const auto status = cuFuncGetParamInfo(plan->gather, i, &offset, &size);
            if (status == CUDA_ERROR_INVALID_VALUE) break;
            abi_ok = status == CUDA_SUCCESS && offset == i * 8 && size == 8;
        }
        abi_ok = abi_ok && cuFuncGetParamInfo(plan->gather, 8, &offset, &size) == CUDA_ERROR_INVALID_VALUE;
        if (!abi_ok) {
            cuModuleUnload(plan->cubin);
            throw std::runtime_error("Pinned C4 Triton gather launch parameter ABI differs");
        }
        *output = plan.release();
    });
}

namespace {
int run(ig_c4_np_plan* plan, uint32_t arena_pages, const ig_c4_np_buffers* b,
        const ig_c4_np_span* logical, void* stream) {
    return guarded([&] {
        const int status = logical ? ds_pro_c4_np_validate_dual(arena_pages, b, logical)
                                   : ds_pro_c4_np_validate(arena_pages, b);
        check(plan && reinterpret_cast<uintptr_t>(stream) > 1 && status == 0,
              "C4 nonpaged buffer geometry or stream differs");
        current(*plan);
        const std::array spans{b->cache, b->query, b->weights, b->gather_length, b->request_table,
            b->row_table, b->live, b->ks, b->ke, b->key, b->scale, b->physical};
        for (const auto span : spans)
            check(resident(span, plan->context), "C4 nonpaged buffer belongs to another context");
        if (logical)
            check(resident(*logical, plan->context), "C4 nonpaged logical output belongs to another context");
        const auto cuda_stream = static_cast<cudaStream_t>(stream);
        cudaStreamCaptureStatus capture{};
        check(cudaStreamIsCapturing(cuda_stream, &capture) == cudaSuccess
              && capture == cudaStreamCaptureStatusNone, "C4 nonpaged prefill requires an eager stream");
        try {
            run_pipeline(*plan, *b, logical ? static_cast<int32_t*>(logical->data) : nullptr, stream);
        } catch (...) {
            // Earlier kernels may already borrow Rust allocations.
            if (cudaStreamSynchronize(cuda_stream) != cudaSuccess) std::terminate();
            throw;
        }
    });
}

}  // namespace

extern "C" int ds_pro_c4_np_run(ig_c4_np_plan* plan, uint32_t arena_pages,
                                const ig_c4_np_buffers* b, void* stream) {
    return run(plan, arena_pages, b, nullptr, stream);
}

extern "C" int ds_pro_c4_np_run_dual(ig_c4_np_plan* plan, uint32_t arena_pages,
                                     const ig_c4_np_buffers* b, const ig_c4_np_span* logical, void* stream) {
    return logical ? run(plan, arena_pages, b, logical, stream) : guarded([] {
        throw std::runtime_error("Missing C4 nonpaged logical output");
    });
}

extern "C" int ds_pro_c4_np_combine_bf16_indices(ig_c4_np_plan* plan,
                                                 const ig_c4_np_span* logical,
                                                 const ig_c4_np_span* indices,
                                                 const ig_c4_np_span* lengths,
                                                 void* stream) {
    return guarded([&] {
        check(plan && reinterpret_cast<uintptr_t>(stream) > 1
              && ds_pro_c4_np_validate_bf16_indices(logical, indices, lengths) == 0,
              "C4 BF16 prefill index extent or stream differs");
        current(*plan);
        for (const auto span : {*logical, *indices, *lengths})
            check(resident(span, plan->context), "C4 BF16 prefill indices belong to another context");
        cudaStreamCaptureStatus capture{};
        check(cudaStreamIsCapturing(static_cast<cudaStream_t>(stream), &capture) == cudaSuccess
              && capture == cudaStreamCaptureStatusNone, "C4 BF16 prefill indices require an eager stream");
        check(ds_pro_c4_np_launch_bf16_indices(logical, indices, lengths, stream) == cudaSuccess,
              "Launch C4 BF16 prefill index combine");
    });
}

extern "C" int ds_pro_c4_np_close(ig_c4_np_plan* plan) {
    return guarded([&] {
        check(plan, "Missing C4 nonpaged plan");
        current(*plan);
        check(cuModuleUnload(plan->cubin) == CUDA_SUCCESS, "Unload C4 gather cubin failed");
        delete plan;
    });
}
