// SPDX-License-Identifier: Apache-2.0
#include "pro_c4_nonpaged_long.h"

#include <ATen/core/dispatch/Dispatcher.h>
#include <ATen/ops/from_blob.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

extern "C" int ds_pro_c4_npl_topk_prepare();
extern "C" int ds_pro_c4_npl_topk(const float*, int64_t, const int32_t*, int32_t*, int32_t*, uint32_t,
                                  uint32_t, void*);

struct ig_c4_npl_plan {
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
        std::snprintf(diagnostic, sizeof(diagnostic), "Unknown long C4 nonpaged bridge exception");
    }
    return 1;
}

void current(const ig_c4_npl_plan& plan) {
    CUcontext context{};
    check(plan.thread == std::this_thread::get_id()
          && cuCtxGetCurrent(&context) == CUDA_SUCCESS && context == plan.context,
          "Long C4 nonpaged requires its owning CUDA context and thread");
}

bool resident(ig_c4_npl_span span, CUcontext context) {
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

template <typename T>
T* element(ig_c4_npl_span span, uint64_t elements) {
    return static_cast<T*>(span.data) + elements;
}

at::Tensor borrow(void* data, int device, at::ScalarType dtype, std::initializer_list<int64_t> shape) {
    return at::from_blob(data, shape, at::TensorOptions().device(at::kCUDA, device).dtype(dtype));
}

uint32_t round_up(uint32_t value, uint32_t step) {
    return (value + step - 1) / step * step;
}

// deep_gemm::fp8_mqa_logits with the physical SM count, as SGLang's attention scorer sees it
// (it reserves SMs only around routed MegaMoE); the Rust worker may hold a global cap.
at::Tensor score_block(const ig_c4_npl_plan& plan, std::vector<c10::IValue> values) {
    static const auto score = c10::Dispatcher::singleton().findSchemaOrThrow("deep_gemm::fp8_mqa_logits", "");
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
    check(values.size() == 1, "DeepGEMM nonpaged logits call returned another arity");
    return values.at(0).toTensor();
}

void run_pipeline(const ig_c4_npl_plan& plan, const ig_c4_npl_shape& s, const ig_c4_npl_buffers& b, void* stream) {
    constexpr int64_t h = DS_C4_NPL_HEADS, d = DS_C4_NPL_HEAD_DIM;
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    const auto cu_stream = static_cast<CUstream>(stream);
    const c10::cuda::CUDAStreamGuard guard(c10::cuda::getStreamFromExternal(
        cuda_stream, static_cast<c10::DeviceIndex>(plan.device)));
    // Causal prefix rows: every key range starts at 0 and ends at the row's live count.
    check(cuMemsetD32Async(reinterpret_cast<CUdeviceptr>(b.ks.data), 0, s.rows, cu_stream) == CUDA_SUCCESS,
          "Long C4 nonpaged key starts could not be cleared");
    // SGLang pads max_seqlen_k to the compressed page (64 entries); TopK reads only each row's
    // live prefix of it. The logits themselves are sized for the whole key capacity on every
    // call: DeepGEMM computes only each row's [ks, ke), and one constant shape lets the Torch
    // caching allocator hand the same block back each time instead of caching a new, slightly
    // larger one for every chunk of a growing prompt.
    const uint32_t max_seqlen_k = round_up(s.keys, DS_C4_NPL_PAGE);
    constexpr int64_t logits_cols = DS_C4_NPL_MAX_KEYS;
    const int64_t stride = round_up(logits_cols, DS_C4_NPL_LOGITS_ALIGN);
    // Up to 1024 keys every row is trivial for TopK (0..live, then -1) and reads no logits.
    const bool scored = s.keys > DS_C4_NPL_TOPK;
    if (scored) {
        check(cuMemsetD32Async(reinterpret_cast<CUdeviceptr>(b.gather_length.data), s.keys, 1, cu_stream)
              == CUDA_SUCCESS, "Long C4 nonpaged gather length could not be staged");
        // Artifact exported from the original SGLang Triton JIT function. Its constexpr
        // parameters are absent from the launch signature; the table stride and the length are
        // runtime values, so one cubin serves every length.
        void* cache = b.cache.data;
        void* pages = b.request_table.data;
        void* keys = b.key.data;
        void* scales = b.scale.data;
        void* length = b.gather_length.data;
        int32_t page_table_stride = DS_C4_NPL_TABLE;
        void* unused_global_scratch = nullptr;
        void* unused_profile_scratch = nullptr;
        void* args[] = {&cache, &pages, &keys, &scales, &length, &page_table_stride,
                        &unused_global_scratch, &unused_profile_scratch};
        check(cuLaunchKernel(plan.gather, 1, (s.keys + 255) / 256, 1, plan.warps * 32, 1, 1, plan.shared_bytes,
                             cu_stream, args, nullptr) == CUDA_SUCCESS,
              "Long C4 Triton gather launch failed");
    }
    const auto device = plan.device;
    for (uint32_t first = 0; first < s.rows; first += s.rows_per_block) {
        const uint32_t rows = std::min(s.rows_per_block, s.rows - first);
        const int64_t n = rows;
        at::Tensor logits;
        const float* scores = static_cast<const float*>(b.scale.data);
        // Trivial calls read no logits, but TopK still checks the stride against max_seqlen_k.
        int64_t score_stride = 0;
        check(ds_pro_c4_npl_score_stride(s.keys, &score_stride) == 0, "Long C4 nonpaged key count differs");
        if (scored) {
            std::vector<c10::IValue> values{
                borrow(element<uint8_t>(b.query, uint64_t{first} * h * d), device, at::kFloat8_e4m3fn, {n, h, d}),
                borrow(b.key.data, device, at::kFloat8_e4m3fn, {logits_cols, d}),
                borrow(b.scale.data, device, at::kFloat, {logits_cols}),
                borrow(element<float>(b.weights, uint64_t{first} * h), device, at::kFloat, {n, h}),
                borrow(element<int32_t>(b.ks, first), device, at::kInt, {n}),
                borrow(element<int32_t>(b.live, first), device, at::kInt, {n}),
                false, logits_cols};
            logits = score_block(plan, std::move(values));
            check(logits.is_cuda() && logits.get_device() == device && logits.scalar_type() == at::kFloat
                  && logits.dim() == 2 && logits.size(0) == n && logits.size(1) == logits_cols
                  && logits.stride(1) == 1 && logits.stride(0) == stride,
                  "DeepGEMM nonpaged FP32 logits view differs");
            scores = logits.const_data_ptr<float>();
            check(score_stride == logits.stride(0), "DeepGEMM nonpaged logits stride differs");
        }
        // Without scores the pointer is never read: every row takes the trivial path.
        check(ds_pro_c4_npl_topk(scores, score_stride, element<int32_t>(b.live, first),
                                 element<int32_t>(b.ids, uint64_t{first} * DS_C4_NPL_TOPK),
                                 static_cast<int32_t*>(b.topk_plan.data), rows, max_seqlen_k, stream)
              == cudaSuccess, "Pinned TopK V2 launch failed");
        // The logits go back to the stream's caching allocator here: a later allocation on
        // this stream reuses them only after the TopK above in stream order, so nothing drains.
    }
}
}  // namespace

extern "C" const char* ds_pro_c4_npl_last_error() { return diagnostic; }

extern "C" int ds_pro_c4_npl_open(ig_c4_npl_plan** output, int device, const void* cubin, size_t bytes,
                                  const char* kernel_name, uint32_t warps, uint32_t shared_bytes) {
    return guarded([&] {
        check(output, "Missing long C4 nonpaged plan output");
        *output = nullptr;
        check(cubin && bytes >= 64 && std::memcmp(cubin, "\x7f" "ELF", 4) == 0
              && kernel_name && std::strncmp(kernel_name, "_get_k_and_s_triton_kernel", 26) == 0
              && warps == 4 && shared_bytes <= DS_C4_NPL_GATHER_MAX_SHARED,
              "Unexpected pinned C4 Triton gather artifact or dynamic shared extent");
        auto plan = std::make_unique<ig_c4_npl_plan>();
        CUdevice current_device{};
        int major = 0, minor = -1, sms = 0;
        check(cuCtxGetCurrent(&plan->context) == CUDA_SUCCESS && plan->context
              && cuCtxGetDevice(&current_device) == CUDA_SUCCESS && current_device == device
              && cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, current_device) == CUDA_SUCCESS
              && cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, current_device) == CUDA_SUCCESS
              && cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, current_device) == CUDA_SUCCESS
              && major == 10 && minor == 0 && sms == 148,
              "Long C4 nonpaged requires the current B200 CUDA device");
        check(ds_pro_c4_npl_topk_prepare() == cudaSuccess,
              "TopK V2 cluster kernels or the device's cluster capacity differ");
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

extern "C" int ds_pro_c4_npl_run(ig_c4_npl_plan* plan, const ig_c4_npl_shape* shape,
                                 const ig_c4_npl_buffers* b, void* stream) {
    return guarded([&] {
        check(plan && reinterpret_cast<uintptr_t>(stream) > 1 && ds_pro_c4_npl_validate(shape, b) == 0,
              "Long C4 nonpaged shape, buffer geometry or stream differs");
        current(*plan);
        const std::array spans{b->cache, b->request_table, b->gather_length, b->query, b->weights, b->live,
            b->ks, b->key, b->scale, b->topk_plan, b->ids};
        for (const auto span : spans)
            check(resident(span, plan->context), "Long C4 nonpaged buffer belongs to another context");
        const auto cuda_stream = static_cast<cudaStream_t>(stream);
        cudaStreamCaptureStatus capture{};
        check(cudaStreamIsCapturing(cuda_stream, &capture) == cudaSuccess
              && capture == cudaStreamCaptureStatusNone, "Long C4 nonpaged prefill requires an eager stream");
        try {
            run_pipeline(*plan, *shape, *b, stream);
        } catch (...) {
            // Earlier kernels may already borrow Rust allocations.
            if (cudaStreamSynchronize(cuda_stream) != cudaSuccess) std::terminate();
            throw;
        }
    });
}

extern "C" int ds_pro_c4_npl_close(ig_c4_npl_plan* plan) {
    return guarded([&] {
        check(plan, "Missing long C4 nonpaged plan");
        current(*plan);
        check(cuModuleUnload(plan->cubin) == CUDA_SUCCESS, "Unload long C4 gather cubin failed");
        delete plan;
    });
}
