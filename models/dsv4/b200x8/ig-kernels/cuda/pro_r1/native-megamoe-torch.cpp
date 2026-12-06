/* Borrowed CUDA tensors and exact TORCH_LIBRARY calls from sgl-deep-gemm 0.2.3.post2. */
#include "native-megamoe-abi.h"

#include <ATen/core/dispatch/Dispatcher.h>
#include <ATen/ops/from_blob.h>
#include <ATen/ops/mm.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
#include <cuda.h>
#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int64_t experts = 384, hidden = 7168, intermediate = 3072, topk = 6;
using Stack = std::vector<c10::IValue>;
thread_local char error[512];
thread_local int32_t shared_device = -1;
thread_local int64_t shared_full_sms = 0;
std::mutex boot_mutex;
bool opened = false;

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template <typename Function> int run(Function function) noexcept {
    try {
        function();
        return 0;
    } catch (const std::exception& exception) {
        std::snprintf(error, sizeof(error), "%s", exception.what());
        return 1;
    } catch (...) {
        std::snprintf(error, sizeof(error), "Unknown MegaMoE C++ exception");
        return 1;
    }
}

c10::OperatorHandle op(const char* qualified) {
    return c10::Dispatcher::singleton().findSchemaOrThrow(qualified, "");
}

const char* mma(int32_t mode) { return mode == DS_MM_W4A8 ? "fp8xfp4" : "mxf4xmxf4"; }

at::ScalarType dtype(int32_t code) {
    switch (code) {
        case DS_MM_I8: return at::kChar;
        case DS_MM_U8: return at::kByte;
        case DS_MM_I32: return at::kInt;
        case DS_MM_I64: return at::kLong;
        case DS_MM_BF16: return at::kBFloat16;
        case DS_MM_F32: return at::kFloat;
        case DS_MM_FP8_E4M3: return at::kFloat8_e4m3fn;
    }
    throw std::runtime_error("Invalid MegaMoE tensor dtype");
}

int32_t dtype_code(at::ScalarType type) {
    for (int32_t code = DS_MM_I8; code <= DS_MM_FP8_E4M3; ++code)
        if (dtype(code) == type) return code;
    throw std::runtime_error("Unexpected DeepGEMM view dtype");
}

at::Tensor view(const ds_mm_tensor& tensor, int32_t device) {
    check(tensor.data && tensor.ndim >= 1 && tensor.ndim <= 3, "Missing MegaMoE tensor view");
    const auto type = dtype(tensor.dtype);
    uint64_t max_index = 0;
    bool empty = false;
    for (int index = 0; index < tensor.ndim; ++index) {
        const auto size = tensor.sizes[index];
        const auto stride = tensor.strides[index];
        check(size >= 0 && stride > 0, "Invalid MegaMoE tensor sizes or strides");
        if (size == 0) {
            empty = true;
            continue;
        }
        check(static_cast<uint64_t>(size - 1) <=
              (std::numeric_limits<uint64_t>::max() - max_index) / stride,
              "MegaMoE tensor view extent overflow");
        max_index += static_cast<uint64_t>(size - 1) * stride;
    }
    check(empty || max_index < tensor.bytes / c10::elementSize(type),
          "MegaMoE tensor view exceeds its device owner");
    auto options = at::TensorOptions().dtype(type).device(at::kCUDA, device);
    return at::from_blob(tensor.data, {tensor.sizes, static_cast<size_t>(tensor.ndim)},
                         {tensor.strides, static_cast<size_t>(tensor.ndim)}, options);
}

ds_mm_tensor describe(const at::Tensor& tensor) {
    ds_mm_tensor result{};
    if (!tensor.defined() || tensor.numel() == 0) return result;
    result.data = tensor.data_ptr();
    result.ndim = static_cast<int32_t>(tensor.dim());
    check(result.ndim >= 1 && result.ndim <= 3, "Unexpected DeepGEMM input view rank");
    result.dtype = dtype_code(tensor.scalar_type());
    uint64_t span = 1;
    for (int index = 0; index < result.ndim; ++index) {
        result.sizes[index] = tensor.size(index);
        result.strides[index] = tensor.stride(index);
        span += static_cast<uint64_t>(result.sizes[index] - 1) * result.strides[index];
    }
    result.bytes = span * tensor.element_size();
    return result;
}

Stack shape_args(const ds_mm_plan& plan) {
    return {int64_t{DS_MM_EP_RANKS}, experts, int64_t{plan.aligned_tokens}, topk,
            hidden, intermediate, std::string(mma(plan.mode)), std::string("swiglu"),
            int64_t{plan.num_shared}};
}

void check_rows(const ds_mm_tensor& value, int32_t rows, int64_t columns, int32_t type) {
    check(value.ndim == 2 && value.dtype == type && value.sizes[0] == rows
          && value.sizes[1] == columns && value.strides[0] == columns && value.strides[1] == 1,
          "MegaMoE input requires the pinned compact row layout");
}
}  // namespace

struct ds_mm_session {
    ds_mm_plan plan{};
    ds_mm_peer_map peers{};
    at::Tensor buffer;
    CUmodule score_cubin = nullptr;
    CUfunction score_kernel = nullptr;
    std::vector<at::Tensor> slices;
    int32_t hint_rows = -1;
    int64_t hint_tokens = 0;
    c10::OperatorHandle predispatch = op("deep_gemm::mega_moe_pre_dispatch");
    c10::OperatorHandle forward = op("deep_gemm::fp8_fp4_mega_moe");
};

extern "C" const char* ds_mm_last_error(void) { return error; }

extern "C" int ds_mm_open(const char* plugin, const char* root, const char* cuda_home,
                           int32_t device, int32_t mode, int32_t requested,
                           ds_mm_session** session, ds_mm_plan* plan) {
    return run([&] {
        check(plugin && root && cuda_home && session && plan && device >= 0 && requested > 0
              && requested <= 8320 && (mode == DS_MM_W4A8 || mode == DS_MM_W4A4),
              "Invalid pinned MegaMoE configuration");
        *session = nullptr;
        std::lock_guard<std::mutex> lock(boot_mutex);
        check(!opened, "Use one MegaMoE mode per worker process");
        c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
        cudaDeviceProp props{};
        check(cudaGetDeviceProperties(&props, device) == cudaSuccess && props.major == 10
              && props.minor == 0 && props.multiProcessorCount > 2, "Require an SM100 device");
        // Loading the exact _C.so executes its TORCH_LIBRARY registration.
        if (!dlopen(plugin, RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE))
            throw std::runtime_error(dlerror());
        opened = true;
        Stack init{std::string(root), std::string(cuda_home)};
        op("deep_gemm::init").callBoxed(&init);
        const int32_t sms = props.multiProcessorCount - 2;
        Stack sms_args{int64_t{sms}};
        op("deep_gemm::set_num_sms").callBoxed(&sms_args);
        Stack alignment;
        op("deep_gemm::get_token_alignment_for_mega_moe").callBoxed(&alignment);
        const int64_t step = alignment.at(0).toInt();
        check(step > 0 && step <= 8320, "Unexpected DeepGEMM token alignment");
        const int32_t aligned = static_cast<int32_t>((requested + step - 1) / step * step);
        auto worker = std::make_unique<ds_mm_session>();
        worker->plan = {0, requested, aligned, device, mode, sms, mode == DS_MM_W4A8 ? 1 : 0};
        Stack allocation = shape_args(worker->plan);
        op("deep_gemm::get_symm_buffer_size_for_mega_moe").callBoxed(&allocation);
        const int64_t bytes = allocation.at(0).toInt();
        check(bytes > 0, "DeepGEMM returned an empty workspace");
        worker->plan.workspace_bytes = static_cast<uint64_t>(bytes);
        *plan = worker->plan;
        *session = worker.release();
    });
}

extern "C" int ds_mm_open_secondary(ds_mm_session* primary, int32_t mode, ds_mm_session** session,
                                    ds_mm_plan* plan) {
    return run([&] {
        check(primary && session && plan && (mode == DS_MM_W4A8 || mode == DS_MM_W4A4)
              && mode != primary->plan.mode && primary->plan.workspace_bytes > 0,
              "Invalid secondary MegaMoE mode");
        *session = nullptr;
        {
            std::lock_guard<std::mutex> lock(boot_mutex);
            check(opened, "Open the primary MegaMoE session first");
        }
        c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(primary->plan.device));
        auto worker = std::make_unique<ds_mm_session>();
        worker->plan = primary->plan;
        worker->plan.mode = mode;
        worker->plan.num_shared = mode == DS_MM_W4A8 ? 1 : 0;
        Stack allocation = shape_args(worker->plan);
        op("deep_gemm::get_symm_buffer_size_for_mega_moe").callBoxed(&allocation);
        const int64_t bytes = allocation.at(0).toInt();
        check(bytes > 0 && static_cast<uint64_t>(bytes) <= primary->plan.workspace_bytes,
              "Secondary MegaMoE workspace must fit in the primary");
        worker->plan.workspace_bytes = static_cast<uint64_t>(bytes);
        *plan = worker->plan;
        *session = worker.release();
    });
}

extern "C" int ds_mm_bind(ds_mm_session* worker, const ds_mm_peer_map* peers) {
    return run([&] {
        check(worker && peers && !worker->buffer.defined() && peers->device == worker->plan.device
              && peers->mapped_bytes >= worker->plan.workspace_bytes && peers->ep_rank >= 0
              && peers->ep_rank < DS_MM_EP_RANKS, "Wrong MegaMoE EP allocation or rank");
        c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(worker->plan.device));
        for (int index = 0; index < DS_MM_EP_RANKS; ++index) {
            check(peers->addresses[index] != 0 &&
                  std::find(peers->addresses, peers->addresses + index, peers->addresses[index])
                      == peers->addresses + index, "Missing or duplicate mapped EP address");
        }
        worker->peers = *peers;
        ds_mm_tensor buffer{reinterpret_cast<void*>(peers->addresses[peers->ep_rank]),
                            peers->mapped_bytes, {static_cast<int64_t>(worker->plan.workspace_bytes)},
                            {1}, 1, DS_MM_I8};
        worker->buffer = view(buffer, worker->plan.device);
        Stack slice = shape_args(worker->plan);
        slice.insert(slice.begin(), worker->buffer);
        op("deep_gemm::slice_symm_buffer_for_mega_moe").callBoxed(&slice);
        worker->slices = slice.at(0).toTensorVector();
        check(worker->slices.size() == 13, "DeepGEMM workspace view ABI changed");
    });
}

extern "C" int ds_mm_input_views(ds_mm_session* worker, ds_mm_tensor* views) {
    return run([&] {
        check(worker && views && worker->slices.size() == 13, "Bind MegaMoE workspace first");
        const int offsets[] = {0, 1, 2, 3, 5};
        for (int index = 0; index < DS_MM_INPUT_VIEWS; ++index)
            views[index] = describe(worker->slices[offsets[index]]);
    });
}

// DeepGEMM's optional global_num_tokens: it only feeds the block (tile) heuristic.
static c10::IValue token_hint(const ds_mm_session& worker, int32_t rows) {
    return rows <= worker.hint_rows ? c10::IValue(worker.hint_tokens) : c10::IValue{};
}

extern "C" int ds_mm_set_token_hint(ds_mm_session* worker, int32_t max_rows, int64_t global_tokens) {
    return run([&] {
        check(worker && max_rows >= -1 && max_rows <= worker->plan.requested_tokens
              && global_tokens >= 0
              && global_tokens <= int64_t{worker->plan.aligned_tokens} * DS_MM_EP_RANKS,
              "Invalid MegaMoE token hint");
        worker->hint_rows = max_rows;
        worker->hint_tokens = global_tokens;
    });
}

extern "C" int ds_mm_block_m(ds_mm_session* worker, int32_t rows, int32_t* result) {
    return run([&] {
        check(worker && result && rows >= 0 && rows <= worker->plan.requested_tokens,
              "Invalid MegaMoE row extent");
        c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(worker->plan.device));
        Stack args{int64_t{DS_MM_EP_RANKS}, experts, int64_t{worker->plan.aligned_tokens},
                   int64_t{std::max(rows, 1)}, topk, std::string(mma(worker->plan.mode)),
                   token_hint(*worker, rows)};
        op("deep_gemm::get_block_m_for_mega_moe").callBoxed(&args);
        *result = static_cast<int32_t>(args.at(0).toInt());
    });
}

extern "C" int ds_mm_predispatch_w4a4(ds_mm_session* worker, const ds_mm_tensor* input,
                                     const ds_mm_tensor* ids, const ds_mm_tensor* route,
                                     int32_t rows, void* stream) {
    return run([&] {
        check(worker && worker->plan.mode == DS_MM_W4A4 && worker->slices.size() == 13
              && input && ids && route && stream && rows >= 0 && rows <= worker->plan.requested_tokens,
              "Invalid W4A4 dispatch inputs");
        check_rows(*input, rows, hidden, DS_MM_BF16);
        check_rows(*ids, rows, topk, DS_MM_I32);
        check_rows(*route, rows, topk, DS_MM_F32);
        const auto device = worker->plan.device;
        c10::cuda::CUDAStreamGuard guard(c10::cuda::getStreamFromExternal(
            static_cast<cudaStream_t>(stream), static_cast<c10::DeviceIndex>(device)));
        Stack args{view(*input, device), view(*ids, device), view(*route, device),
                   worker->slices[0], worker->slices[1], worker->slices[2], worker->slices[3],
                   int64_t{rows}, int64_t{32}, std::string(mma(worker->plan.mode)),
                   c10::IValue{}, c10::IValue{}};
        worker->predispatch.callBoxed(&args);
    });
}

extern "C" int ds_mm_launch_prepared(ds_mm_session* worker, const ds_mm_weights* weights,
                                     const ds_mm_tensor* output, int32_t rows, void* stream) {
    return run([&] {
        check(worker && weights && output && stream && worker->slices.size() == 13
              && rows >= 0 && rows <= worker->plan.requested_tokens, "Invalid MegaMoE launch inputs");
        check_rows(*output, std::max(rows, 1), hidden, DS_MM_BF16);
        const auto device = worker->plan.device;
        c10::cuda::CUDAStreamGuard guard(c10::cuda::getStreamFromExternal(
            static_cast<cudaStream_t>(stream), static_cast<c10::DeviceIndex>(device)));
        auto optional = [&](const ds_mm_tensor& value) -> c10::IValue {
            check(bool(value.data) == bool(worker->plan.num_shared),
                  "Shared weights must match the frozen MegaMoE mode");
            return value.data ? c10::IValue(view(value, device)) : c10::IValue{};
        };
        c10::List<int64_t> peers;
        for (auto address : worker->peers.addresses) peers.push_back(static_cast<int64_t>(address));
        c10::List<int64_t> recipe{1, 1, 32};
        Stack args{
            view(*output, device), view(weights->l1, device), view(weights->l1_scale, device),
            view(weights->l2, device), view(weights->l2_scale, device),
            optional(weights->shared_l1), optional(weights->shared_l1_scale),
            optional(weights->shared_l2), optional(weights->shared_l2_scale), c10::IValue{},
            worker->buffer, peers, int64_t{worker->peers.ep_rank}, int64_t{worker->plan.aligned_tokens},
            experts, topk, recipe, std::string(mma(worker->plan.mode)), std::string("swiglu"),
            10.0, true, false, c10::IValue{}, c10::IValue{}, c10::IValue{}, false,
            c10::IValue{}, 1e-6, false, false, token_hint(*worker, rows)};
        worker->forward.callBoxed(&args);
    });
}

extern "C" int ds_mm_shared_configure(int32_t device) {
    return run([&] {
        check(device >= 0, "Missing pinned shared FP8 device");
        const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
        int physical_sms = 0;
        check(cudaDeviceGetAttribute(&physical_sms, cudaDevAttrMultiProcessorCount, device) == cudaSuccess
              && physical_sms > 2, "Missing pinned shared FP8 physical SM count");
        // SGLang calls update_deep_gemm_config after assigning the worker GPU.
        Stack pdl{true};
        op("deep_gemm::set_pdl").callBoxed(&pdl);
        shared_device = device;
        shared_full_sms = physical_sms;
    });
}

// R3 hybrid prefill: bind the pinned shared FP8 branch to this worker without touching the
// process-wide DeepGEMM PDL default, which the W4A8 decode path keeps at false.
extern "C" int ds_mm_shared_configure_keep_pdl(int32_t device) {
    return run([&] {
        check(device >= 0, "Missing pinned shared FP8 device");
        int physical_sms = 0;
        check(cudaDeviceGetAttribute(&physical_sms, cudaDevAttrMultiProcessorCount, device) == cudaSuccess
              && physical_sms > 2, "Missing pinned shared FP8 physical SM count");
        shared_device = device;
        shared_full_sms = physical_sms;
    });
}

extern "C" int ds_mm_shared_gemm(int32_t device, const ds_mm_tensor* operands, void* stream) {
    return run([&] {
        check(device == shared_device && shared_full_sms > 2 && operands && stream,
              "Missing pinned shared FP8 operands or worker configuration");
        const auto m = operands[0].sizes[0], k = operands[0].sizes[1], n = operands[2].sizes[0];
        const auto rows = {1, 2, 4, 8, 12, 16, 24, 32, 64, 128, 1024, 8192};
        check(k == operands[2].sizes[1] && ((n == 6144 && k == hidden) || (n == hidden && k == intermediate))
              && std::find(rows.begin(), rows.end(), m) != rows.end(),
              "Pinned shared FP8 GEMM shape differs");
        check_rows(operands[0], m, k, DS_MM_FP8_E4M3);
        check_rows(operands[2], n, k, DS_MM_FP8_E4M3);
        check_rows(operands[4], m, n, DS_MM_BF16);
        const int64_t m_aligned = (m + 3) / 4 * 4;
        for (const auto i : {1, 3}) {
            const auto& scale = operands[i];
            const auto rows = i == 1 ? m : n;
            const auto pitch = i == 1 ? m_aligned : n;
            check(scale.ndim == 2 && scale.dtype == DS_MM_I32 && scale.sizes[0] == rows
                  && scale.sizes[1] == k / 512 && scale.strides[0] == 1 && scale.strides[1] == pitch,
                  "Pinned shared FP8 GEMM scale layout differs");
        }
        const c10::cuda::CUDAStreamGuard guard(c10::cuda::getStreamFromExternal(
            static_cast<cudaStream_t>(stream), static_cast<c10::DeviceIndex>(device)));
        static const auto operation = op("deep_gemm::fp8_fp4_gemm_nt");
        // sgl-deep-gemm 0.2.3.post2's fp8_gemm_nt defaults, used by SGLang
        // block 128x128 FP8 linears. Do not substitute the legacy dense C ABI.
        Stack args{
            view(operands[0], device), view(operands[1], device),
            view(operands[2], device), view(operands[3], device), view(operands[4], device),
            c10::IValue{}, c10::IValue{}, c10::IValue{}, c10::IValue{}, std::string(""), false, c10::IValue{},
        };
        // The rank-local worker reserves two SMs for its routed MegaMoE.
        // SGLang scopes that reservation to routed work, so the replicated
        // dense linear sees the physical count at either decode or prefill.
        static const auto get_num_sms = op("deep_gemm::get_num_sms");
        static const auto set_num_sms = op("deep_gemm::set_num_sms");
        Stack count;
        get_num_sms.callBoxed(&count);
        const auto previous_sms = count.at(0).toInt();
        if (previous_sms == shared_full_sms) {
            operation.callBoxed(&args);
            return;
        }
        Stack restore{previous_sms};
        Stack dense{shared_full_sms};
        set_num_sms.callBoxed(&dense);
        try {
            operation.callBoxed(&args);
        } catch (...) {
            set_num_sms.callBoxed(&restore);
            throw;
        }
        set_num_sms.callBoxed(&restore);
    });
}

// R3 9.25: full prefill WoA from the FlashMLA fused attention output: per-32 UE8M0 FP8
// activations [M, 16, 4096] (columns interleaved per group) against the WoA weights in the
// same column order with per-32 scales, SGLang's mega `_fp8_wo_a_einsum` recipe (1,1,32).
// Operands: a, a_sf, b, b_sf, d. Requires ds_mm_shared_configure_keep_pdl on this device.
extern "C" int ds_mm_woa32_einsum(int32_t device, const ds_mm_tensor* operands, void* stream) {
    return run([&] {
        check(device == shared_device && shared_full_sms > 2 && operands && stream,
              "Missing WoA per-32 operands or worker configuration");
        constexpr int64_t groups = 16, rank = 1024, width = 4096;
        const auto& a = operands[0];
        const auto& a_sf = operands[1];
        const auto& b = operands[2];
        const auto& b_sf = operands[3];
        const auto& d = operands[4];
        const auto m = a.sizes[0];
        const int64_t m_aligned = (m + 3) / 4 * 4;
        check(m == 8192 && a.ndim == 3 && a.dtype == DS_MM_FP8_E4M3 && a.sizes[1] == groups
              && a.sizes[2] == width && a.strides[0] == groups * width && a.strides[1] == width
              && a.strides[2] == 1, "WoA per-32 activation layout differs");
        check(a_sf.ndim == 3 && a_sf.dtype == DS_MM_I32 && a_sf.sizes[0] == m && a_sf.sizes[1] == groups
              && a_sf.sizes[2] == width / 128 && a_sf.strides[0] == 1
              && a_sf.strides[1] == width / 128 * m_aligned && a_sf.strides[2] == m_aligned,
              "WoA per-32 activation scale layout differs");
        check(b.ndim == 3 && b.dtype == DS_MM_FP8_E4M3 && b.sizes[0] == groups && b.sizes[1] == rank
              && b.sizes[2] == width && b.strides[0] == rank * width && b.strides[1] == width
              && b.strides[2] == 1, "WoA per-32 weight layout differs");
        check(b_sf.ndim == 3 && b_sf.dtype == DS_MM_I32 && b_sf.sizes[0] == groups && b_sf.sizes[1] == rank
              && b_sf.sizes[2] == width / 128 && b_sf.strides[0] == width / 128 * rank
              && b_sf.strides[1] == 1 && b_sf.strides[2] == rank, "WoA per-32 weight scale layout differs");
        check(d.ndim == 3 && d.dtype == DS_MM_BF16 && d.sizes[0] == m && d.sizes[1] == groups
              && d.sizes[2] == rank && d.strides[0] == groups * rank && d.strides[1] == rank
              && d.strides[2] == 1, "WoA per-32 output layout differs");
        const c10::cuda::CUDAStreamGuard guard(c10::cuda::getStreamFromExternal(
            static_cast<cudaStream_t>(stream), static_cast<c10::DeviceIndex>(device)));
        static const auto operation = op("deep_gemm::fp8_einsum");
        Stack args{
            std::string("bhr,hdr->bhd"), view(a, device), view(a_sf, device), view(b, device),
            view(b_sf, device), view(d, device), c10::IValue{}, c10::IValue{},
            c10::IValue(std::vector<int64_t>{1, 1, 32}),
        };
        static const auto get_num_sms = op("deep_gemm::get_num_sms");
        static const auto set_num_sms = op("deep_gemm::set_num_sms");
        Stack count;
        get_num_sms.callBoxed(&count);
        const auto previous_sms = count.at(0).toInt();
        if (previous_sms == shared_full_sms) {
            operation.callBoxed(&args);
            return;
        }
        Stack restore{previous_sms};
        Stack dense{shared_full_sms};
        set_num_sms.callBoxed(&dense);
        try {
            operation.callBoxed(&args);
        } catch (...) {
            set_num_sms.callBoxed(&restore);
            throw;
        }
        set_num_sms.callBoxed(&restore);
    });
}

extern "C" int ds_mm_full_prefill_gate(ds_mm_session* worker, const ds_mm_tensor* input,
                                       const ds_mm_tensor* weight, const ds_mm_tensor* logits,
                                       void* stream) {
    return run([&] {
        check(worker && worker->plan.requested_tokens == 8320 && worker->slices.size() == 13
              && input && weight && logits && reinterpret_cast<uintptr_t>(stream) > 1,
              "Require the bound eager full-prefill MegaMoE session");
        check_rows(*input, 8192, hidden, DS_MM_BF16);
        check_rows(*weight, experts, hidden, DS_MM_BF16);
        check_rows(*logits, 8192, experts, DS_MM_F32);
        const auto device = worker->plan.device;
        const c10::cuda::CUDAStreamGuard guard(c10::cuda::getStreamFromExternal(
            static_cast<cudaStream_t>(stream), static_cast<c10::DeviceIndex>(device)));
        const auto output = view(*logits, device);
        // SGLang's default linear_bf16_fp32 with BF16 operands on SM100.
        const auto result = at::mm(view(*input, device), view(*weight, device).transpose(0, 1),
                                   at::kFloat);
        output.copy_(result, true);
    });
}

#ifdef DS_MM_FULL_PREFILL_HASH
// Implemented with the pinned TVM-FFI SGLang CUDA HashTopK source.
void ds_mm_run_full_prefill_hash(const ds_mm_tensor& logits, const ds_mm_tensor& tokens,
                                const ds_mm_tensor& table, const ds_mm_tensor& weights,
                                const ds_mm_tensor& ids, float scale, int32_t device,
                                void* stream);

extern "C" int ds_mm_full_prefill_hash(ds_mm_session* worker, const ds_mm_tensor* logits,
                                       const ds_mm_tensor* tokens, const ds_mm_tensor* table,
                                       const ds_mm_tensor* weights, const ds_mm_tensor* ids,
                                       float scale, void* stream) {
    return run([&] {
        constexpr auto rows = 8192;
        constexpr auto vocab = 129280;
        check(worker && worker->plan.requested_tokens == 8320 && worker->slices.size() == 13
              && logits && tokens && table && weights && ids && std::isfinite(scale) && scale > 0
              && reinterpret_cast<uintptr_t>(stream) > 1,
              "Require the bound eager full-prefill HashTopK session");
        check_rows(*logits, rows, experts, DS_MM_F32);
        check(tokens->ndim == 1 && tokens->dtype == DS_MM_I64 && tokens->sizes[0] == rows
              && tokens->strides[0] == 1, "Require compact I64 HashTopK prompt IDs");
        check_rows(*table, vocab, topk, DS_MM_I32);
        check_rows(*weights, rows, topk, DS_MM_F32);
        check_rows(*ids, rows, topk, DS_MM_I32);
        const auto device = worker->plan.device;
        const c10::cuda::CUDAStreamGuard guard(c10::cuda::getStreamFromExternal(
            static_cast<cudaStream_t>(stream), static_cast<c10::DeviceIndex>(device)));
        // Validate every owner span before the direct TVM device dispatch.
        for (const auto* tensor : {logits, tokens, table, weights, ids}) view(*tensor, device);
        auto scaled = view(*weights, device);
        ds_mm_run_full_prefill_hash(*logits, *tokens, *table, *weights, *ids, scale, device, stream);
        // Pinned HashTopK emits normalized weights. The eager MegaMoE caller
        // folds this F32 multiply before its predispatch in either mode.
        scaled.mul_(scale);
    });
}

#endif

extern "C" int ds_mm_full_prefill_shared_add(ds_mm_session* worker, const ds_mm_tensor* routed,
                                             const ds_mm_tensor* shared, void* stream) {
    return run([&] {
        check(worker && worker->plan.mode == DS_MM_W4A4 && worker->plan.requested_tokens == 8320
              && worker->slices.size() == 13 && routed && shared
              && reinterpret_cast<uintptr_t>(stream) > 1,
              "Require the bound W4A4 full-prefill MegaMoE session");
        check_rows(*routed, 8192, hidden, DS_MM_BF16);
        check_rows(*shared, 8192, hidden, DS_MM_BF16);
        const auto device = worker->plan.device;
        const c10::cuda::CUDAStreamGuard guard(c10::cuda::getStreamFromExternal(
            static_cast<cudaStream_t>(stream), static_cast<c10::DeviceIndex>(device)));
        view(*routed, device).add_(view(*shared, device));
    });
}

extern "C" int ds_mm_full_prefill_score_load(ds_mm_session* worker, const void* cubin,
                                             size_t bytes) {
    return run([&] {
        check(worker && worker->plan.requested_tokens == 8320 && worker->slices.size() == 13
              && !worker->score_cubin && cubin && bytes >= 64 && bytes <= (2 << 20)
              && std::memcmp(cubin, "\x7f" "ELF", 4) == 0,
              "Require a pinned unbound eager score cubin");
        const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(worker->plan.device));
        CUmodule module{};
        check(cuModuleLoadData(&module, cubin) == CUDA_SUCCESS, "Load pinned score cubin");
        try {
            CUfunction function{};
            check(cuModuleGetFunction(&function, module, "_router_triton_kernel") == CUDA_SUCCESS,
                  "Pinned score router symbol differs");
            constexpr std::array<size_t, 18> offsets{
                0, 8, 16, 24, 32, 40, 48, 52, 56, 60, 64, 68, 72, 76, 80, 84, 88, 96,
            };
            constexpr std::array<size_t, 18> widths{
                8, 8, 8, 8, 8, 8, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 8, 8,
            };
            for (size_t i = 0; i < offsets.size(); ++i) {
                size_t offset = 0, width = 0;
                check(cuFuncGetParamInfo(function, i, &offset, &width) == CUDA_SUCCESS
                      && offset == offsets[i] && width == widths[i], "Pinned score cubin ABI differs");
            }
            size_t offset = 0, width = 0;
            check(cuFuncGetParamInfo(function, offsets.size(), &offset, &width) == CUDA_ERROR_INVALID_VALUE,
                  "Pinned score cubin has trailing parameters");
            worker->score_kernel = function;
            worker->score_cubin = module;
        } catch (...) {
            cuModuleUnload(module);
            throw;
        }
    });
}

extern "C" int ds_mm_full_prefill_score(ds_mm_session* worker, const ds_mm_tensor* logits,
                                        const ds_mm_tensor* bias, const ds_mm_tensor* bound,
                                        const ds_mm_tensor* weights, const ds_mm_tensor* ids,
                                        float scale, void* stream) {
    return run([&] {
        constexpr auto rows = 8192;
        check(worker && worker->score_kernel && logits && bias && bound && weights && ids
              && std::isfinite(scale) && scale > 0 && reinterpret_cast<uintptr_t>(stream) > 1,
              "Require the bound eager full-prefill score session");
        check_rows(*logits, rows, experts, DS_MM_F32);
        check_rows(*bias, 1, experts, DS_MM_F32);
        check_rows(*bound, 1, 8, DS_MM_I32);
        check_rows(*weights, rows, topk, DS_MM_F32);
        check_rows(*ids, rows, topk, DS_MM_I32);
        const auto device = worker->plan.device;
        const auto cuda_stream = static_cast<cudaStream_t>(stream);
        const c10::cuda::CUDAStreamGuard guard(c10::cuda::getStreamFromExternal(
            cuda_stream, static_cast<c10::DeviceIndex>(device)));
        cudaStreamCaptureStatus capture{};
        check(cudaStreamIsCapturing(cuda_stream, &capture) == cudaSuccess
              && capture == cudaStreamCaptureStatusNone, "Pinned score routing requires an eager stream");
        for (const auto* tensor : {logits, bias, bound, weights, ids}) view(*tensor, device);
        auto scaled = view(*weights, device);
        // The inactive packed-output operand needs only an aligned placeholder.
        // Keep it distinct from both output tensors, like the Triton wrapper.
        auto scores_ptr = logits->data;
        auto bias_ptr = bias->data;
        auto bound_ptr = bound->data;
        auto weights_ptr = weights->data;
        auto ids_ptr = ids->data;
        auto unused_i32 = static_cast<uint8_t*>(bound->data) + 16;
        int32_t token_count = rows, stride_scores = experts, stride_routes = topk, zero = 0;
        float softcapping = 0.0f;
        void* global_scratch = nullptr;
        void* profile_scratch = nullptr;
        void* parameters[] = {
            &scores_ptr, &bias_ptr, &bound_ptr, &weights_ptr, &ids_ptr, &unused_i32,
            &token_count, &scale, &softcapping, &zero, &zero, &stride_scores,
            &stride_routes, &stride_routes, &zero, &zero, &global_scratch, &profile_scratch,
        };
        CUlaunchAttribute attribute{};
        attribute.id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
        attribute.value.programmaticStreamSerializationAllowed = 1;
        CUlaunchConfig config{};
        config.gridDimX = rows;
        config.gridDimY = config.gridDimZ = config.blockDimY = config.blockDimZ = 1;
        config.blockDimX = 32;
        config.sharedMemBytes = 32;
        config.hStream = cuda_stream;
        config.attrs = &attribute;
        config.numAttrs = 1;
        check(cuLaunchKernelEx(&config, worker->score_kernel, parameters, nullptr) == CUDA_SUCCESS,
              "Launch pinned M8192 score router");
        scaled.mul_(scale);
    });
}

extern "C" int ds_mm_shared_bf16_add_b32(int32_t device, const ds_mm_tensor* routed,
                                       const ds_mm_tensor* shared, void* stream) {
    return run([&] {
        check(device == shared_device && routed && shared && stream && routed->data != shared->data,
              "Invalid pinned B32 routed and shared addition");
        const auto rows = routed->sizes[0];
        const auto buckets = {1, 2, 4, 8, 12, 16, 24, 32};
        check(std::find(buckets.begin(), buckets.end(), rows) != buckets.end(),
              "Shared addition requires a physical decode bucket");
        check_rows(*routed, rows, hidden, DS_MM_BF16);
        check_rows(*shared, rows, hidden, DS_MM_BF16);
        const c10::cuda::CUDAStreamGuard guard(c10::cuda::getStreamFromExternal(
            static_cast<cudaStream_t>(stream), static_cast<c10::DeviceIndex>(device)));
        // SGLang forward_mega_moe combines its independent W4A4 FP8 shared
        // result with y.add_(shared_output). Keep the same BF16 rounding.
        static const auto add = c10::Dispatcher::singleton().findSchemaOrThrow("aten::add_", "Tensor");
        Stack args{view(*routed, device), view(*shared, device), c10::Scalar(1)};
        add.callBoxed(&args);
    });
}

extern "C" void ds_mm_close(ds_mm_session* worker) {
    // Shutdown has already drained the published workspace before releasing
    // its CUDA module, the same ordering as the native expert weights.
    if (worker && worker->score_cubin) cuModuleUnload(worker->score_cubin);
    delete worker;
}
