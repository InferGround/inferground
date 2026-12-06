#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "pro_flashmla_v4_bridge.h"

#include <ATen/core/dispatch/Dispatcher.h>
#include <ATen/cuda/CUDAGraph.h>
#include <ATen/ops/from_blob.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/csrc/jit/frontend/function_schema_parser.h>
#include <cuda_runtime_api.h>

#include <dlfcn.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <array>
#include <cstdio>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr char kOperator[] = "flash_mla_legacy::sparse_decode_fwd";
constexpr char kSchema[] =
    "flash_mla_legacy::sparse_decode_fwd(Tensor q, Tensor kv, Tensor indices, "
    "Tensor? topk_length, Tensor? attn_sink, Tensor(a!)? tile_scheduler_metadata, "
    "Tensor(b!)? num_splits, Tensor? extra_kv, Tensor? extra_indices, "
    "Tensor? extra_topk_length, int d_v, float sm_scale, str? kv_format=None) -> "
    "(Tensor, Tensor, Tensor(a)?, Tensor(b)?)";
constexpr off_t kLegacyBytes = 13974808;
constexpr int kRequiredSeals = F_SEAL_SEAL | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE;

std::mutex operator_mutex;
std::optional<c10::OperatorHandle> legacy_operator;

// The dispatcher owns process-wide registrations. Keep the dlopen reference
// and its proc-fd identity alive for the process lifetime.
void *legacy_library = nullptr;
int legacy_fd = -1;

int report(int status, char *error, size_t bytes, const char *message) {
    if (error && bytes) {
        std::snprintf(error, bytes, "%s", message);
    }
    return status;
}

void cuda_check(cudaError_t code, const char *operation) {
    if (code != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(code));
    }
}

c10::OperatorHandle get_operator() {
    const std::lock_guard<std::mutex> lock(operator_mutex);
    if (!legacy_operator) {
        throw std::runtime_error("The verified FlashMLA legacy dispatcher is not loaded");
    }
    return *legacy_operator;
}

void check_device_span(DsProFlashMlaV4DeviceSpan span, int device) {
    if (!span.ptr) {
        return;
    }
    cudaPointerAttributes attributes{};
    cuda_check(cudaPointerGetAttributes(&attributes, span.ptr), "cudaPointerGetAttributes");
    if (attributes.type != cudaMemoryTypeDevice || attributes.device != device) {
        throw std::runtime_error("FlashMLA span is not resident on the stream owner");
    }
}

at::Tensor view(DsProFlashMlaV4DeviceSpan span, at::IntArrayRef shape, at::IntArrayRef strides,
                at::ScalarType dtype, c10::Device device) {
    return at::from_blob(span.ptr, shape, strides, at::TensorOptions().device(device).dtype(dtype));
}

at::Tensor pool_view(DsProFlashMlaV4DeviceSpan span, const DsProFlashMlaV4PoolLayout &pool,
                     c10::Device device) {
    const int64_t token = pool.view_token_bytes;
    return view(span, {pool.pages, pool.page_tokens, 1, token},
                {pool.page_stride_bytes, token, token, 1}, at::kByte, device);
}

void check_tensor(const at::Tensor &tensor, at::ScalarType dtype,
                  at::IntArrayRef sizes, int device, const char *what) {
    if (!tensor.defined() || !tensor.is_cuda() || tensor.get_device() != device ||
        tensor.scalar_type() != dtype || !tensor.sizes().equals(sizes) || !tensor.is_contiguous()) {
        throw std::runtime_error(std::string("FlashMLA ") + what + " extent, dtype or device differs");
    }
}

std::vector<c10::IValue> make_stack(const DsProFlashMlaV4DecodeLayout &l,
                                  const DsProFlashMlaV4Buffers &b,
                                  c10::DeviceIndex index) {
    std::vector<c10::IValue> stack;
    const c10::Device owner(c10::DeviceType::CUDA, index);
    const int64_t batch = l.batch;
    const int64_t main_width = l.swa_width;
    const int64_t extra_width = l.extra_width;
    stack.reserve(13);
    stack.emplace_back(view(b.q_bf16, {batch, 1, 128, 512}, {65536, 65536, 512, 1},
                            at::kBFloat16, owner));
    stack.emplace_back(pool_view(b.swa_u8, l.swa, owner));
    stack.emplace_back(view(b.swa_indices_i32, {batch, 1, main_width},
                            {main_width, main_width, 1}, at::kInt, owner));
    stack.emplace_back(view(b.swa_lengths_i32, {batch}, {1}, at::kInt, owner));
    stack.emplace_back(view(b.attn_sink_f32, {128}, {1}, at::kFloat, owner));
    // Fresh schedule for this shape and its actual per-sequence lengths.
    stack.emplace_back();
    stack.emplace_back();
    if (extra_width) {
        stack.emplace_back(pool_view(b.extra_u8, l.extra, owner));
        stack.emplace_back(view(b.extra_indices_i32, {batch, 1, extra_width},
                                {extra_width, extra_width, 1}, at::kInt, owner));
        stack.emplace_back(view(b.extra_lengths_i32, {batch}, {1}, at::kInt, owner));
    } else {
        stack.emplace_back();
        stack.emplace_back();
        stack.emplace_back();
    }
    stack.emplace_back(int64_t{512});
    stack.emplace_back(l.softmax_scale);
    // The pinned op detects V4 from the 584-byte token view, as SGLang does.
    stack.emplace_back();

    return stack;
}

// R2 E-16: with `borrowed`, the caller reads the op's own output tensor (retained by
// the capturing graph's boxed stack) instead of a D2D copy into output_bf16.
void submit_decode(const c10::OperatorHandle &op, std::vector<c10::IValue> &stack,
                   const DsProFlashMlaV4DecodeLayout &l,
                   const DsProFlashMlaV4Buffers &b, int32_t device, cudaStream_t stream,
                   const void **borrowed = nullptr) {
    const int64_t batch = l.batch;
    op.callBoxed(&stack);
    if (stack.size() != 4 || !stack[0].isTensor() || !stack[1].isTensor() ||
        stack[2].isNone() != stack[3].isNone()) {
        throw std::runtime_error("FlashMLA legacy dispatcher returned the wrong boxed outputs");
    }
    const auto &output = stack[0].toTensor();
    const auto &lse = stack[1].toTensor();
    check_tensor(output, at::kBFloat16, {batch, 1, 128, 512}, device, "output");
    check_tensor(lse, at::kFloat, {batch, 128, 1}, device, "LSE");
    if (!stack[2].isNone()) {
        const auto &schedule = stack[2].toTensor();
        const auto &splits = stack[3].toTensor();
        if (schedule.dim() != 2 || schedule.size(0) < 1 || schedule.size(1) < 1) {
            throw std::runtime_error("FlashMLA legacy split scheduler shape differs");
        }
        check_tensor(schedule, at::kInt, {schedule.size(0), schedule.size(1)}, device,
                     "split scheduler");
        check_tensor(splits, at::kInt, {batch + 1}, device, "split counts");
    }
    if (borrowed) {
        if (static_cast<size_t>(output.nbytes()) != b.output_bf16.bytes || !output.is_contiguous()) {
            throw std::runtime_error("FlashMLA borrowed output differs from its registered extent");
        }
        *borrowed = output.const_data_ptr();
    } else {
        cuda_check(cudaMemcpyAsync(b.output_bf16.ptr, output.const_data_ptr(), b.output_bf16.bytes,
                                   cudaMemcpyDeviceToDevice, stream), "FlashMLA output D2D");
    }
    if (b.output_lse_f32.ptr) {
        cuda_check(cudaMemcpyAsync(b.output_lse_f32.ptr, lse.const_data_ptr(),
                                   b.output_lse_f32.bytes, cudaMemcpyDeviceToDevice, stream),
                   "FlashMLA LSE D2D");
    }
}

void verify_stream_owner(int32_t device, cudaStream_t stream) {
    int current_device = -1;
    int stream_device = -1;
    cuda_check(cudaGetDevice(&current_device), "cudaGetDevice");
    cuda_check(cudaStreamGetDevice(stream, &stream_device), "cudaStreamGetDevice");
    if (device != current_device || device != stream_device) {
        throw std::invalid_argument("FlashMLA stream and current device must match the owner");
    }
}

bool outside_capture(cudaStream_t stream) {
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    cuda_check(cudaStreamIsCapturing(stream, &capture), "cudaStreamIsCapturing");
    return capture == cudaStreamCaptureStatusNone;
}

void verify_device_buffers(const DsProFlashMlaV4Buffers &b, int32_t device) {
    const std::array<DsProFlashMlaV4DeviceSpan, 10> spans{{
        b.q_bf16, b.swa_u8, b.swa_indices_i32, b.swa_lengths_i32, b.attn_sink_f32,
        b.extra_u8, b.extra_indices_i32, b.extra_lengths_i32, b.output_bf16, b.output_lse_f32,
    }};
    for (const auto span : spans) {
        check_device_span(span, device);
    }
}

void verify_sm100(int32_t device) {
    cudaDeviceProp properties{};
    cuda_check(cudaGetDeviceProperties(&properties, device), "cudaGetDeviceProperties");
    if (properties.major != 10 || properties.minor != 0) {
        throw std::invalid_argument("FlashMLA V4 bridge requires the B200 SM100 path");
    }
}

void verify_torch_stream(c10::DeviceIndex device, cudaStream_t stream) {
    if (c10::cuda::getCurrentCUDAStream(device).stream() != stream) {
        throw std::runtime_error("Torch did not retain the borrowed FlashMLA stream");
    }
}

bool valid_stream_handle(int32_t device, void *stream) {
    return device >= 0 && device <= 7 && stream &&
           !(reinterpret_cast<uintptr_t>(stream) & 1);
}

}  // namespace

extern "C" int ds_pro_flashmla_v4_open(int verified_legacy_fd, char *error, size_t error_bytes) {
    try {
        const std::lock_guard<std::mutex> lock(operator_mutex);
        struct stat st{};
        const int seals = fcntl(verified_legacy_fd, F_GET_SEALS);
        if (seals < 0 || (seals & kRequiredSeals) != kRequiredSeals ||
            fstat(verified_legacy_fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size != kLegacyBytes) {
            return report(DS_PRO_FLASHMLA_V4_INVALID, error, error_bytes,
                          "FlashMLA requires the sealed verified legacy ELF extent");
        }
        if (legacy_operator) {
            return report(DS_PRO_FLASHMLA_V4_OK, error, error_bytes, "");
        }
        auto &dispatcher = c10::Dispatcher::singleton();
#ifdef IG_PRO_FLASHMLA_V4_LONG
        // The long bridge serves beside the short (release) bridge in one worker. The short
        // bridge opens first and registers the verified legacy operator from this same sealed
        // ELF; the dispatcher holds one registration per process, so adopt it (same schema,
        // same CUDA kernel) instead of loading the ELF a second time.
        if (!legacy_library) {
            if (const auto existing = dispatcher.findSchema({kOperator, ""})) {
                if (existing->schema() != torch::jit::parseSchema(kSchema) ||
                    !existing->hasKernelForDispatchKey(c10::DispatchKey::CUDA)) {
                    return report(DS_PRO_FLASHMLA_V4_RUNTIME, error, error_bytes,
                                  "Registered FlashMLA legacy schema or CUDA dispatch differs");
                }
                legacy_operator = *existing;
                return report(DS_PRO_FLASHMLA_V4_OK, error, error_bytes, "");
            }
        }
#endif
        if (legacy_library || dispatcher.findSchema({kOperator, ""})) {
            return report(DS_PRO_FLASHMLA_V4_RUNTIME, error, error_bytes,
                          "FlashMLA legacy operator was registered outside this verified load");
        }

        // This path identifies the sealed fd rather than reopening the source.
        const int owned_fd = fcntl(verified_legacy_fd, F_DUPFD_CLOEXEC, 3);
        if (owned_fd < 0) {
            return report(DS_PRO_FLASHMLA_V4_RUNTIME, error, error_bytes,
                          "Could not retain verified FlashMLA ELF");
        }
        const std::string path = "/proc/self/fd/" + std::to_string(owned_fd);
        void *library = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
        if (!library) {
            const char *reason = dlerror();
            const int status = report(DS_PRO_FLASHMLA_V4_RUNTIME, error, error_bytes,
                                      reason ? reason : "FlashMLA legacy dlopen failed");
            close(owned_fd);
            return status;
        }
        legacy_library = library;
        legacy_fd = owned_fd;
        auto op = dispatcher.findSchemaOrThrow(kOperator, "");
        if (op.schema() != torch::jit::parseSchema(kSchema) ||
            !op.hasKernelForDispatchKey(c10::DispatchKey::CUDA)) {
            return report(DS_PRO_FLASHMLA_V4_RUNTIME, error, error_bytes,
                          "FlashMLA legacy schema or CUDA dispatch registration differs");
        }
        legacy_operator = std::move(op);
        return report(DS_PRO_FLASHMLA_V4_OK, error, error_bytes, "");
    } catch (const std::exception &exc) {
        return report(DS_PRO_FLASHMLA_V4_RUNTIME, error, error_bytes, exc.what());
    } catch (...) {
        return report(DS_PRO_FLASHMLA_V4_RUNTIME, error, error_bytes, "Unknown FlashMLA load error");
    }
}

extern "C" int ds_pro_flashmla_v4_decode(
    const DsProFlashMlaV4DecodeLayout *layout, const DsProFlashMlaV4Buffers *buffers,
    uint32_t profile, int32_t device, void *raw_stream, char *error, size_t error_bytes) {
    const int valid = ds_pro_flashmla_v4_validate(layout, buffers, profile, error, error_bytes);
    if (valid != DS_PRO_FLASHMLA_V4_OK) {
        return valid;
    }
    // Torch's CUDAStream external id is the raw non-null, even CUDA pointer.
    // This includes the per-thread sentinel and excludes the legacy sentinel.
    if (!valid_stream_handle(device, raw_stream)) {
        return report(DS_PRO_FLASHMLA_V4_INVALID, error, error_bytes,
                      "FlashMLA requires an explicit borrowed owner stream");
    }
    const auto stream = static_cast<cudaStream_t>(raw_stream);
    const auto &l = *layout;
    const auto &b = *buffers;
    bool submitted = false;
    std::vector<c10::IValue> stack;
    try {
        const auto op = get_operator();
        verify_stream_owner(device, stream);
        verify_sm100(device);
        if (!outside_capture(stream)) {
            return report(DS_PRO_FLASHMLA_V4_INVALID, error, error_bytes,
                          "FlashMLA eager bridge requires a stream outside graph capture");
        }
        verify_device_buffers(b, device);
        const auto index = static_cast<c10::DeviceIndex>(device);
        const c10::cuda::CUDAStreamGuard guard(c10::cuda::getStreamFromExternal(stream, index));
        verify_torch_stream(index, stream);
        stack = make_stack(l, b, index);
        submitted = true;
        submit_decode(op, stack, l, b, device, stream);
        const auto drain = cudaStreamSynchronize(stream);
        if (drain != cudaSuccess) {
            return report(DS_PRO_FLASHMLA_V4_WORK_UNCERTAIN, error, error_bytes,
                          cudaGetErrorString(drain));
        }
        return report(DS_PRO_FLASHMLA_V4_OK, error, error_bytes, "");
    } catch (const std::invalid_argument &exc) {
        if (submitted) {
            const auto drain = cudaStreamSynchronize(stream);
            return report(drain == cudaSuccess ? DS_PRO_FLASHMLA_V4_RUNTIME
                                               : DS_PRO_FLASHMLA_V4_WORK_UNCERTAIN,
                          error, error_bytes, exc.what());
        }
        return report(DS_PRO_FLASHMLA_V4_INVALID, error, error_bytes, exc.what());
    } catch (const std::exception &exc) {
        if (submitted && cudaStreamSynchronize(stream) != cudaSuccess) {
            return report(DS_PRO_FLASHMLA_V4_WORK_UNCERTAIN, error, error_bytes, exc.what());
        }
        return report(DS_PRO_FLASHMLA_V4_RUNTIME, error, error_bytes, exc.what());
    } catch (...) {
        const int status = submitted && cudaStreamSynchronize(stream) != cudaSuccess
                               ? DS_PRO_FLASHMLA_V4_WORK_UNCERTAIN
                               : DS_PRO_FLASHMLA_V4_RUNTIME;
        return report(status, error, error_bytes, "Unknown FlashMLA decode error");
    }
}

struct BlockDecodeWork {
    DsProFlashMlaV4BlockDecode binding;
    std::vector<c10::IValue> stack;
    uint32_t schedule_group = 0;
};

struct DsProFlashMlaV4Graph {
    DsProFlashMlaV4Graph(int32_t device_, cudaStream_t stream_, c10::cuda::CUDAStream wrapped_,
                        std::vector<c10::IValue> capture_stack_)
        : owner(std::this_thread::get_id()), device(device_), stream(stream_), wrapped(wrapped_),
          capture_stack(std::move(capture_stack_)), graph(false) {}

    const std::thread::id owner;
    const int32_t device;
    const cudaStream_t stream;
    const c10::cuda::CUDAStream wrapped;
    bool poisoned = false;
    // The boxed output, LSE and optional schedule remain live until after the
    // graph destructor releases its exec and private pool.
    std::vector<c10::IValue> capture_stack;
    std::vector<c10::IValue> warmup_stack;
    std::vector<BlockDecodeWork> block_decode;
    at::cuda::CUDAGraph graph;
};

// Exists only during the synchronous callback. Graph resources are owned
// by the caller-visible parent handle, not by this borrowed capability.
struct DsProFlashMlaV4BlockCapture {
    DsProFlashMlaV4Graph &graph;
    const c10::OperatorHandle &op;
    size_t next = 0;
    bool failed = false;
    // Schedule tensors per group; the group's first boxed stack keeps them alive.
    std::vector<std::pair<uint32_t, std::pair<at::Tensor, at::Tensor>>> schedules;
};

namespace {

enum class CreateStage { Preflight, Warmup, Capture };

int fail_create(CreateStage stage, std::unique_ptr<DsProFlashMlaV4Graph> &graph,
                cudaStream_t stream, char *error, size_t error_bytes, const char *message) {
    if (stage == CreateStage::Warmup && cudaStreamSynchronize(stream) != cudaSuccess) {
        // Keep Torch-owned warmup outputs live until the failed worker exits.
        (void)graph.release();
        return report(DS_PRO_FLASHMLA_V4_WORK_UNCERTAIN, error, error_bytes, message);
    }
    if (stage == CreateStage::Capture) {
        cudaStreamCaptureStatus status = cudaStreamCaptureStatusInvalidated;
        auto queried = cudaStreamIsCapturing(stream, &status);
        bool torch_ended = false;
        if (queried == cudaSuccess && status != cudaStreamCaptureStatusNone) {
            // Let Torch finish its allocator/capture bookkeeping, even when
            // cudaStreamEndCapture reports an invalidated graph.
            try {
                const c10::cuda::CUDAStreamGuard guard(graph->wrapped);
                graph->graph.capture_end();
                torch_ended = true;
            } catch (...) {
                // CUDA may have ended while Torch allocator state is uncertain.
            }
            queried = cudaStreamIsCapturing(stream, &status);
        }
        if (!torch_ended || queried != cudaSuccess || status != cudaStreamCaptureStatusNone) {
            // The rank must exit before the caller releases the borrowed spans.
            (void)graph.release();
            return report(DS_PRO_FLASHMLA_V4_WORK_UNCERTAIN, error, error_bytes, message);
        }
    }
    return report(DS_PRO_FLASHMLA_V4_RUNTIME, error, error_bytes, message);
}

bool graph_thread(const DsProFlashMlaV4Graph *graph) {
    return graph && graph->owner == std::this_thread::get_id();
}

}  // namespace

namespace {

int create_graph(const DsProFlashMlaV4DecodeLayout *layout,
                 const DsProFlashMlaV4Buffers *buffers, uint32_t profile, int32_t device,
                 void *raw_stream, DsProFlashMlaV4Prelude prelude, void *context,
                 DsProFlashMlaV4Graph **out, char *error, size_t error_bytes) {
    if (!out || *out ||
        (profile != DS_PRO_FLASHMLA_V4_PAGED_NATIVE && profile != DS_PRO_FLASHMLA_V4_PAGED_WIDE) ||
        !valid_stream_handle(device, raw_stream) || raw_stream == cudaStreamPerThread) {
        return report(DS_PRO_FLASHMLA_V4_INVALID, error, error_bytes,
                      "FlashMLA graph requires paged profile 4/5, a real side stream and a fresh output");
    }
    const int valid = ds_pro_flashmla_v4_validate(layout, buffers, profile, error, error_bytes);
    if (valid != DS_PRO_FLASHMLA_V4_OK) {
        return valid;
    }
    const auto stream = static_cast<cudaStream_t>(raw_stream);
    std::unique_ptr<DsProFlashMlaV4Graph> graph;
    CreateStage stage = CreateStage::Preflight;
    try {
        if (!outside_capture(stream)) {
            return report(DS_PRO_FLASHMLA_V4_INVALID, error, error_bytes,
                          "FlashMLA graph creation cannot nest under another capture");
        }
        verify_stream_owner(device, stream);
        verify_sm100(device);
        verify_device_buffers(*buffers, device);
        const auto index = static_cast<c10::DeviceIndex>(device);
        const auto wrapped = c10::cuda::getStreamFromExternal(stream, index);
        const c10::cuda::CUDAStreamGuard guard(wrapped);
        verify_torch_stream(index, stream);

        const auto op = get_operator();
        graph = std::make_unique<DsProFlashMlaV4Graph>(
            device, stream, wrapped, make_stack(*layout, *buffers, index));
        graph->warmup_stack = graph->capture_stack;
        stage = CreateStage::Warmup;
        if (prelude && prelude(context, stream) != 0) {
            throw std::runtime_error("FlashMLA resident prelude failed");
        }
        submit_decode(op, graph->warmup_stack, *layout, *buffers, device, stream);
        const auto drain = cudaStreamSynchronize(stream);
        if (drain != cudaSuccess) {
            (void)graph.release();
            return report(DS_PRO_FLASHMLA_V4_WORK_UNCERTAIN, error, error_bytes,
                          cudaGetErrorString(drain));
        }
        graph->warmup_stack.clear();

        stage = CreateStage::Capture;
        // No shared memory-pool handle. Torch owns each capture's allocation
        // pool, including intermediates created by the exact boxed op.
        graph->graph.capture_begin();
        if (prelude && prelude(context, stream) != 0) {
            throw std::runtime_error("FlashMLA resident prelude failed");
        }
        submit_decode(op, graph->capture_stack, *layout, *buffers, device, stream);
        graph->graph.capture_end();
        stage = CreateStage::Preflight;
        if (!graph->graph.has_graph_exec()) {
            throw std::runtime_error("FlashMLA graph capture did not instantiate");
        }
        *out = graph.release();
        return report(DS_PRO_FLASHMLA_V4_OK, error, error_bytes, "");
    } catch (const std::invalid_argument &exc) {
        if (stage == CreateStage::Preflight) {
            return report(DS_PRO_FLASHMLA_V4_INVALID, error, error_bytes, exc.what());
        }
        return fail_create(stage, graph, stream, error, error_bytes, exc.what());
    } catch (const std::exception &exc) {
        return fail_create(stage, graph, stream, error, error_bytes, exc.what());
    } catch (...) {
        return fail_create(stage, graph, stream, error, error_bytes, "Unknown FlashMLA graph creation error");
    }
}

}  // namespace

extern "C" int ds_pro_flashmla_v4_graph_create(
    const DsProFlashMlaV4DecodeLayout *layout, const DsProFlashMlaV4Buffers *buffers,
    uint32_t profile, int32_t device, void *stream,
    DsProFlashMlaV4Graph **out, char *error, size_t error_bytes) {
    return create_graph(layout, buffers, profile, device, stream, nullptr, nullptr, out,
                        error, error_bytes);
}

extern "C" int ds_pro_flashmla_v4_graph_create_with_prelude(
    const DsProFlashMlaV4DecodeLayout *layout, const DsProFlashMlaV4Buffers *buffers,
    uint32_t profile, int32_t device, void *stream,
    DsProFlashMlaV4Prelude prelude, void *context, DsProFlashMlaV4Graph **out,
    char *error, size_t error_bytes) {
    if (!prelude || !context) {
        return report(DS_PRO_FLASHMLA_V4_INVALID, error, error_bytes,
                      "FlashMLA resident graph requires a prelude and context");
    }
    return create_graph(layout, buffers, profile, device, stream, prelude, context, out,
                        error, error_bytes);
}

namespace {

template <typename Prepare, typename Submit>
int create_block_graph(int32_t device, void *raw_stream, Prepare prepare, Submit submit,
                       DsProFlashMlaV4Graph **out, char *error, size_t error_bytes) {
    if (!out || *out ||
        !valid_stream_handle(device, raw_stream) || raw_stream == cudaStreamPerThread) {
        return report(DS_PRO_FLASHMLA_V4_INVALID, error, error_bytes,
                      "Block graph requires an explicit side stream and fresh output");
    }
    const auto stream = static_cast<cudaStream_t>(raw_stream);
    std::unique_ptr<DsProFlashMlaV4Graph> graph;
    CreateStage stage = CreateStage::Preflight;
    try {
        if (!outside_capture(stream)) {
            return report(DS_PRO_FLASHMLA_V4_INVALID, error, error_bytes,
                          "Block graph creation cannot nest under another capture");
        }
        verify_stream_owner(device, stream);
        verify_sm100(device);
        const auto index = static_cast<c10::DeviceIndex>(device);
        const auto wrapped = c10::cuda::getStreamFromExternal(stream, index);
        const c10::cuda::CUDAStreamGuard guard(wrapped);
        verify_torch_stream(index, stream);
        graph = std::make_unique<DsProFlashMlaV4Graph>(
            device, stream, wrapped, std::vector<c10::IValue>{});
        prepare(*graph, index);
        stage = CreateStage::Capture;
        graph->graph.capture_begin();
        if (!submit(*graph)) {
            throw std::runtime_error("Resident block graph callback failed");
        }
        graph->graph.capture_end();
        stage = CreateStage::Preflight;
        if (!graph->graph.has_graph_exec()) {
            throw std::runtime_error("Resident block graph did not instantiate");
        }
        *out = graph.release();
        return report(DS_PRO_FLASHMLA_V4_OK, error, error_bytes, "");
    } catch (const std::exception &exc) {
        return fail_create(stage, graph, stream, error, error_bytes, exc.what());
    } catch (...) {
        return fail_create(stage, graph, stream, error, error_bytes, "Unknown block graph creation error");
    }
}

}  // namespace

extern "C" int ds_pro_flashmla_v4_graph_create_block(
    int32_t device, void *stream, DsProFlashMlaV4Prelude enqueue, void *context,
    DsProFlashMlaV4Graph **out, char *error, size_t error_bytes) {
    if (!enqueue || !context) {
        return report(DS_PRO_FLASHMLA_V4_INVALID, error, error_bytes,
                      "Block graph requires an enqueue callback");
    }
    return create_block_graph(device, stream,
        [](DsProFlashMlaV4Graph &, c10::DeviceIndex) {},
        [&](DsProFlashMlaV4Graph &) { return enqueue(context, stream) == 0; },
        out, error, error_bytes);
}

namespace {

int create_block_with_decode(
    int32_t device, void *stream, const DsProFlashMlaV4BlockDecode *decode,
    const uint32_t *groups, size_t count, DsProFlashMlaV4BlockEnqueue enqueue, void *context,
    DsProFlashMlaV4Graph **out, char *error, size_t error_bytes) {
    if (!decode || count == 0 || !enqueue || !context) {
        return report(DS_PRO_FLASHMLA_V4_INVALID, error, error_bytes,
                      "Block graph requires registered decode views and an enqueue callback");
    }
    for (size_t i = 0; i < count; ++i) {
        const auto &binding = decode[i];
        if (binding.profile != DS_PRO_FLASHMLA_V4_PAGED_NATIVE
            && binding.profile != DS_PRO_FLASHMLA_V4_PAGED_WIDE) {
            return report(DS_PRO_FLASHMLA_V4_INVALID, error, error_bytes,
                          "Block FlashMLA decode requires a paged layout");
        }
        const int valid = ds_pro_flashmla_v4_validate(
            &binding.layout, &binding.buffers, binding.profile, error, error_bytes);
        if (valid != DS_PRO_FLASHMLA_V4_OK) {
            return valid;
        }
    }
    std::optional<c10::OperatorHandle> op;
    return create_block_graph(device, stream,
        [&](DsProFlashMlaV4Graph &graph, c10::DeviceIndex index) {
            op.emplace(get_operator());
            graph.block_decode.reserve(count);
            for (size_t i = 0; i < count; ++i) {
                const auto &binding = decode[i];
                verify_device_buffers(binding.buffers, device);
                graph.block_decode.push_back(
                    {binding, make_stack(binding.layout, binding.buffers, index),
                     groups ? groups[i] : 0u});
            }
        },
        [&](DsProFlashMlaV4Graph &graph) {
            DsProFlashMlaV4BlockCapture capture{graph, *op, 0, false, {}};
            return enqueue(context, stream, &capture) == 0 &&
                   !capture.failed && capture.next == graph.block_decode.size();
        },
        out, error, error_bytes);
}

}  // namespace

extern "C" int ds_pro_flashmla_v4_graph_create_block_with_decode(
    int32_t device, void *stream, const DsProFlashMlaV4BlockDecode *decode,
    size_t count, DsProFlashMlaV4BlockEnqueue enqueue, void *context,
    DsProFlashMlaV4Graph **out, char *error, size_t error_bytes) {
    return create_block_with_decode(device, stream, decode, nullptr, count, enqueue, context,
                                    out, error, error_bytes);
}

extern "C" int ds_pro_flashmla_v4_graph_create_block_with_decode_v2(
    int32_t device, void *stream, const DsProFlashMlaV4BlockDecodeV2 *decode,
    size_t count, DsProFlashMlaV4BlockEnqueue enqueue, void *context,
    DsProFlashMlaV4Graph **out, char *error, size_t error_bytes) {
    if (!decode || count == 0) {
        return report(DS_PRO_FLASHMLA_V4_INVALID, error, error_bytes,
                      "Block graph requires registered decode views and an enqueue callback");
    }
    std::vector<DsProFlashMlaV4BlockDecode> bindings;
    std::vector<uint32_t> groups;
    bindings.reserve(count);
    groups.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        bindings.push_back(decode[i].decode);
        groups.push_back(decode[i].schedule_group);
    }
    return create_block_with_decode(device, stream, bindings.data(), groups.data(), count,
                                    enqueue, context, out, error, error_bytes);
}

namespace {
int block_enqueue_decode(DsProFlashMlaV4BlockCapture *capture, size_t index, void *stream,
                         const void **borrowed, char *error, size_t error_bytes) {
    if (!capture) {
        return report(DS_PRO_FLASHMLA_V4_INVALID, error, error_bytes,
                      "FlashMLA enqueue requires an active block capture");
    }
    auto &graph = capture->graph;
    if (!graph_thread(&graph) || graph.stream != stream || capture->failed ||
        index != capture->next || index >= graph.block_decode.size()) {
        capture->failed = true;
        return report(DS_PRO_FLASHMLA_V4_INVALID, error, error_bytes,
                      "FlashMLA block decode must use its registered order and capture stream");
    }
    try {
        verify_torch_stream(static_cast<c10::DeviceIndex>(graph.device), graph.stream);
        auto &work = graph.block_decode[index];
        const std::pair<at::Tensor, at::Tensor> *shared = nullptr;
        for (const auto &entry : capture->schedules) {
            if (work.schedule_group != 0 && entry.first == work.schedule_group) {
                shared = &entry.second;
            }
        }
        if (shared) {
            work.stack[5] = shared->first;
            work.stack[6] = shared->second;
        }
        submit_decode(capture->op, work.stack, work.binding.layout, work.binding.buffers,
                      graph.device, graph.stream, borrowed);
        if (work.schedule_group != 0 && !shared && !work.stack[2].isNone()) {
            capture->schedules.push_back(
                {work.schedule_group, {work.stack[2].toTensor(), work.stack[3].toTensor()}});
        }
        ++capture->next;
        return report(DS_PRO_FLASHMLA_V4_OK, error, error_bytes, "");
    } catch (const std::exception &exc) {
        capture->failed = true;
        return report(DS_PRO_FLASHMLA_V4_RUNTIME, error, error_bytes, exc.what());
    } catch (...) {
        capture->failed = true;
        return report(DS_PRO_FLASHMLA_V4_RUNTIME, error, error_bytes, "Unknown block FlashMLA decode error");
    }
}
}  // namespace

extern "C" int ds_pro_flashmla_v4_block_enqueue_decode(
    DsProFlashMlaV4BlockCapture *capture, size_t index, void *stream,
    char *error, size_t error_bytes) {
    return block_enqueue_decode(capture, index, stream, nullptr, error, error_bytes);
}

extern "C" int ds_pro_flashmla_v4_block_enqueue_decode_borrowed(
    DsProFlashMlaV4BlockCapture *capture, size_t index, void *stream, const void **output,
    char *error, size_t error_bytes) {
    if (!output) {
        return report(DS_PRO_FLASHMLA_V4_INVALID, error, error_bytes,
                      "Borrowed FlashMLA decode requires an output slot");
    }
    *output = nullptr;
    return block_enqueue_decode(capture, index, stream, output, error, error_bytes);
}

extern "C" int ds_pro_flashmla_v4_graph_replay(
    DsProFlashMlaV4Graph *graph, char *error, size_t error_bytes) {
    if (!graph_thread(graph)) {
        return report(DS_PRO_FLASHMLA_V4_INVALID, error, error_bytes,
                      "FlashMLA graph replay requires its original owner thread");
    }
    if (graph->poisoned) {
        return report(DS_PRO_FLASHMLA_V4_WORK_UNCERTAIN, error, error_bytes,
                      "FlashMLA graph is poisoned after a failed replay");
    }
    try {
        int device = -1;
        cuda_check(cudaGetDevice(&device), "cudaGetDevice");
        if (device != graph->device || !outside_capture(graph->stream)) {
            return report(DS_PRO_FLASHMLA_V4_INVALID, error, error_bytes,
                          "FlashMLA graph replay requires its owner device outside capture");
        }
        const c10::cuda::CUDAStreamGuard guard(graph->wrapped);
        verify_torch_stream(static_cast<c10::DeviceIndex>(device), graph->stream);
        graph->graph.replay();
        return report(DS_PRO_FLASHMLA_V4_OK, error, error_bytes, "");
    } catch (const std::exception &exc) {
        graph->poisoned = true;
        return report(DS_PRO_FLASHMLA_V4_WORK_UNCERTAIN, error, error_bytes, exc.what());
    } catch (...) {
        graph->poisoned = true;
        return report(DS_PRO_FLASHMLA_V4_WORK_UNCERTAIN, error, error_bytes, "Unknown FlashMLA graph replay error");
    }
}

extern "C" int ds_pro_flashmla_v4_graph_destroy(
    DsProFlashMlaV4Graph *graph, char *error, size_t error_bytes) {
    if (!graph_thread(graph)) {
        return report(DS_PRO_FLASHMLA_V4_INVALID, error, error_bytes,
                      "FlashMLA graph destruction requires its original owner thread");
    }
    try {
        int device = -1;
        cuda_check(cudaGetDevice(&device), "cudaGetDevice");
        if (device != graph->device || !outside_capture(graph->stream)) {
            return report(DS_PRO_FLASHMLA_V4_INVALID, error, error_bytes,
                          "FlashMLA graph destruction requires its owner device outside capture");
        }
        const c10::cuda::CUDAStreamGuard guard(graph->wrapped);
        const auto drain = cudaStreamSynchronize(graph->stream);
        if (drain != cudaSuccess) {
            graph->poisoned = true;
            return report(DS_PRO_FLASHMLA_V4_WORK_UNCERTAIN, error, error_bytes,
                          cudaGetErrorString(drain));
        }
        delete graph;
        return report(DS_PRO_FLASHMLA_V4_OK, error, error_bytes, "");
    } catch (const std::exception &exc) {
        return report(DS_PRO_FLASHMLA_V4_WORK_UNCERTAIN, error, error_bytes, exc.what());
    } catch (...) {
        return report(DS_PRO_FLASHMLA_V4_WORK_UNCERTAIN, error, error_bytes, "Unknown FlashMLA graph destruction error");
    }
}
