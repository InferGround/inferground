
#include "pro_flashmla_v4_prefill_bridge.h"

#include <ATen/core/dispatch/Dispatcher.h>
#include <ATen/ops/from_blob.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/csrc/jit/frontend/function_schema_parser.h>
#include <cuda_runtime_api.h>

#include <array>
#include <cstdio>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr char kOperator[] = "flash_mla_legacy::sparse_prefill_fwd";
constexpr char kSchema[] =
    "flash_mla_legacy::sparse_prefill_fwd(Tensor q, Tensor kv, Tensor indices, "
    "float sm_scale, int d_v, Tensor? attn_sink=None, Tensor? topk_length=None, "
    "bool return_log2_stats=False, bool return_stats=True) -> Tensor?[]";

// R3 9.25: the fused Q norm + RoPE + attention + inverse RoPE + FP8 cast of
// the same verified legacy library (per-32 UE8M0 output for WoA recipe (1,1,32)).
constexpr char kMegaOperator[] = "flash_mla_legacy::fused_norm_rope_attn_rope_cast_fwd";
constexpr char kMegaSchema[] =
    "flash_mla_legacy::fused_norm_rope_attn_rope_cast_fwd(Tensor q, Tensor kv, Tensor indices, "
    "float sm_scale, int d_v, Tensor? attn_sink, Tensor? topk_length, bool enable_q_norm, "
    "float rms_norm_eps, Tensor token_positions, bool is_rope_neox_style, int rope_dim, "
    "Tensor cos_sin_cache, int n_wv_group, int num_per_channels, bool use_tma_aligned_col_major_sf, "
    "bool round_sf, bool use_packed_ue8m0) -> Tensor[]";

std::mutex prefill_mutex;
std::optional<c10::OperatorHandle> prefill_operator;
std::optional<c10::OperatorHandle> mega_operator;

struct BorrowedWork {
    std::vector<c10::IValue> stack;
    std::array<at::Tensor, 3> outputs;
};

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
    const std::lock_guard<std::mutex> lock(prefill_mutex);
    if (!prefill_operator) {
        throw std::runtime_error("The verified FlashMLA sparse prefill dispatcher is not loaded");
    }
    return *prefill_operator;
}

void check_span(DsProFlashMlaV4DeviceSpan span, int device) {
    if (!span.ptr) {
        return;
    }
    cudaPointerAttributes attr{};
    cuda_check(cudaPointerGetAttributes(&attr, span.ptr), "cudaPointerGetAttributes");
    if (attr.type != cudaMemoryTypeDevice || attr.device != device) {
        throw std::runtime_error("FlashMLA sparse prefill span has another CUDA owner");
    }
}

at::Tensor view(DsProFlashMlaV4DeviceSpan span, at::IntArrayRef shape,
                at::ScalarType dtype, c10::Device owner) {
    return at::from_blob(span.ptr, shape, at::TensorOptions().device(owner).dtype(dtype));
}

at::Tensor contiguous_output(const c10::IValue &value, at::ScalarType dtype,
                             at::IntArrayRef shape, int device) {
    if (!value.isTensor()) {
        throw std::runtime_error("FlashMLA sparse prefill returned a missing tensor");
    }
    const auto tensor = value.toTensor();
    if (!tensor.defined() || !tensor.is_cuda() || tensor.get_device() != device ||
        tensor.scalar_type() != dtype || !tensor.sizes().equals(shape)) {
        throw std::runtime_error("FlashMLA sparse prefill output extent, dtype or device differs");
    }
    return tensor.contiguous();
}

void copy_output(DsProFlashMlaV4DeviceSpan span, const at::Tensor &tensor, cudaStream_t stream) {
    cuda_check(cudaMemcpyAsync(span.ptr, tensor.const_data_ptr(), span.bytes,
                               cudaMemcpyDeviceToDevice, stream), "FlashMLA sparse prefill D2D");
}

}  // namespace

extern "C" int ds_pro_flashmla_v4_prefill_open(
    int verified_legacy_fd, char *error, size_t error_bytes) {
    try {
        const std::lock_guard<std::mutex> lock(prefill_mutex);
        const int status = ds_pro_flashmla_v4_open(verified_legacy_fd, error, error_bytes);
        if (status != DS_PRO_FLASHMLA_V4_OK || prefill_operator) {
            return status;
        }
        auto op = c10::Dispatcher::singleton().findSchemaOrThrow(kOperator, "");
        if (op.schema() != torch::jit::parseSchema(kSchema) ||
            !op.hasKernelForDispatchKey(c10::DispatchKey::CUDA)) {
            return report(DS_PRO_FLASHMLA_V4_RUNTIME, error, error_bytes,
                          "FlashMLA legacy sparse prefill schema or CUDA registration differs");
        }
        prefill_operator = std::move(op);
        // Optional: absent or different, the mega entry refuses at launch.
        if (const auto mega = c10::Dispatcher::singleton().findSchema({kMegaOperator, ""})) {
            if (mega->schema() == torch::jit::parseSchema(kMegaSchema) &&
                mega->hasKernelForDispatchKey(c10::DispatchKey::CUDA)) {
                mega_operator = *mega;
            }
        }
        return report(DS_PRO_FLASHMLA_V4_OK, error, error_bytes, "");
    } catch (const std::exception &exc) {
        return report(DS_PRO_FLASHMLA_V4_RUNTIME, error, error_bytes, exc.what());
    } catch (...) {
        return report(DS_PRO_FLASHMLA_V4_RUNTIME, error, error_bytes,
                      "Unknown FlashMLA sparse prefill load error");
    }
}

namespace {

int sparse_prefill(
    const DsProFlashMlaV4PrefillLayout *layout, const DsProFlashMlaV4PrefillBuffers *buffers,
    int32_t device, void *raw_stream, void **borrowed_output, void **retained,
    char *error, size_t error_bytes
#ifdef IG_PRO_FLASHMLA_V4_LONG
    // False: the operator returns no statistics (the caller passes no statistics spans).
    , bool return_stats = true
#endif
    ) {
    const int valid = ds_pro_flashmla_v4_prefill_validate(layout, buffers, error, error_bytes);
    if (valid != DS_PRO_FLASHMLA_V4_OK) {
        return valid;
    }
    if (device < 0 || device > 7 || !raw_stream || (reinterpret_cast<uintptr_t>(raw_stream) & 1)) {
        return report(DS_PRO_FLASHMLA_V4_INVALID, error, error_bytes,
                      "FlashMLA sparse prefill requires an explicit borrowed owner stream");
    }
    const auto stream = static_cast<cudaStream_t>(raw_stream);
    const auto &l = *layout;
    const auto &b = *buffers;
    std::unique_ptr<BorrowedWork> work;
    bool submitted = false;
    const auto fail = [&](const char *message) {
        if (submitted && cudaStreamSynchronize(stream) != cudaSuccess) {
            // Keep the boxed outputs and staging live until the owning
            // worker exits. A poisoned stream must not recycle these bytes.
            work.release();
            return report(DS_PRO_FLASHMLA_V4_WORK_UNCERTAIN, error, error_bytes, message);
        }
        return report(DS_PRO_FLASHMLA_V4_RUNTIME, error, error_bytes, message);
    };
    try {
        const auto op = get_operator();
        int current = -1;
        int stream_device = -1;
        cuda_check(cudaGetDevice(&current), "cudaGetDevice");
        cuda_check(cudaStreamGetDevice(stream, &stream_device), "cudaStreamGetDevice");
        if (current != device || stream_device != device) {
            return report(DS_PRO_FLASHMLA_V4_INVALID, error, error_bytes,
                          "FlashMLA sparse prefill stream and current device differ");
        }
        // R2 E-3: the SM100 check once per device (cudaGetDeviceProperties is slow).
        static std::array<int, 64> checked_major{};
        static std::array<int, 64> checked_minor{};
        if (device < 0 || device >= 64) {
            return report(DS_PRO_FLASHMLA_V4_INVALID, error, error_bytes, "FlashMLA sparse prefill device is out of range");
        }
        if (checked_major[device] == 0) {
            cudaDeviceProp props{};
            cuda_check(cudaGetDeviceProperties(&props, device), "cudaGetDeviceProperties");
            checked_minor[device] = props.minor;
            checked_major[device] = props.major;
        }
        if (checked_major[device] != 10 || checked_minor[device] != 0) {
            return report(DS_PRO_FLASHMLA_V4_INVALID, error, error_bytes,
                          "FlashMLA sparse prefill requires the B200 SM100 path");
        }
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        cuda_check(cudaStreamIsCapturing(stream, &capture), "cudaStreamIsCapturing");
        if (capture != cudaStreamCaptureStatusNone) {
            return report(DS_PRO_FLASHMLA_V4_INVALID, error, error_bytes,
                          "FlashMLA sparse prefill requires a stream outside graph capture");
        }
        const std::array<DsProFlashMlaV4DeviceSpan, 8> spans{{
            b.q_bf16, b.kv_bf16, b.indices_i32, b.lengths_i32, b.attn_sink_f32,
            b.output_bf16, b.max_logits_f32, b.lse_f32,
        }};
        for (const auto span : spans) {
            check_span(span, device);
        }
        const auto index = static_cast<c10::DeviceIndex>(device);
        const c10::cuda::CUDAStreamGuard guard(c10::cuda::getStreamFromExternal(stream, index));
        if (c10::cuda::getCurrentCUDAStream(index).stream() != stream) {
            throw std::runtime_error("Torch did not retain the borrowed sparse prefill stream");
        }
        const c10::Device owner(c10::DeviceType::CUDA, index);
        const int64_t queries = l.query_rows;
        const bool stats = b.max_logits_f32.ptr != nullptr;
        work = std::make_unique<BorrowedWork>();
        auto &stack = work->stack;
        stack.reserve(9);
        stack.emplace_back(view(b.q_bf16, {queries, 128, 512}, at::kBFloat16, owner));
        stack.emplace_back(view(b.kv_bf16, {l.kv_rows, 1, 512}, at::kBFloat16, owner));
        stack.emplace_back(view(b.indices_i32, {queries, 1, l.index_width}, at::kInt, owner));
        stack.emplace_back(l.softmax_scale);
        stack.emplace_back(int64_t{512});
        stack.emplace_back(view(b.attn_sink_f32, {128}, at::kFloat, owner));
        stack.emplace_back(view(b.lengths_i32, {queries}, at::kInt, owner));
        stack.emplace_back(true);  // pinned SGLang legacy statistics use base 2
#ifdef IG_PRO_FLASHMLA_V4_LONG
        const bool with_stats = return_stats || stats;
        stack.emplace_back(with_stats);
#else
        stack.emplace_back(true);
#endif
        submitted = true;
        op.callBoxed(&stack);
        if (stack.size() != 1 || !stack[0].isList()) {
            throw std::runtime_error("FlashMLA sparse prefill returned the wrong boxed result");
        }
        const auto result = stack[0].toList();
#ifdef IG_PRO_FLASHMLA_V4_LONG
        // Without statistics the operator returns None in their places.
        if (result.size() != 3 ||
            (with_stats && (!result.get(1).isTensor() || !result.get(2).isTensor()))) {
            throw std::runtime_error("FlashMLA sparse prefill returned the wrong optional outputs");
        }
#else
        if (result.size() != 3 || !result.get(1).isTensor() || !result.get(2).isTensor()) {
            throw std::runtime_error("FlashMLA sparse prefill returned the wrong optional outputs");
        }
#endif
        auto &output = work->outputs;
        output[0] = contiguous_output(result.get(0), at::kBFloat16, {queries, 128, 512}, device);
        if (stats) {
            output[1] = contiguous_output(result.get(1), at::kFloat, {queries, 128}, device);
            output[2] = contiguous_output(result.get(2), at::kFloat, {queries, 128}, device);
        }
        if (borrowed_output) {
            *borrowed_output = output[0].data_ptr();
        } else {
            copy_output(b.output_bf16, output[0], stream);
        }
        if (stats) {
            copy_output(b.max_logits_f32, output[1], stream);
            copy_output(b.lse_f32, output[2], stream);
        }
        // R2 E-3 (`DS_PRO_FLASHMLA_ASYNC=1`): stay stream ordered. The retained
        // work keeps the outputs alive; torch frees its temporaries in stream
        // order; launch errors surface here and execution errors at the
        // caller's next drain.
        const auto drained = ig_pro_flashmla_v4_async()
            ? cudaPeekAtLastError() : cudaStreamSynchronize(stream);
        if (drained != cudaSuccess) {
            work.release();
            return report(DS_PRO_FLASHMLA_V4_WORK_UNCERTAIN, error, error_bytes,
                          cudaGetErrorString(drained));
        }
        if (retained) {
            *retained = work.release();
        }
        return report(DS_PRO_FLASHMLA_V4_OK, error, error_bytes, "");
    } catch (const std::exception &exc) {
        return fail(exc.what());
    } catch (...) {
        return fail("Unknown FlashMLA sparse prefill launch error");
    }
}

}  // namespace

extern "C" int ds_pro_flashmla_v4_sparse_prefill(
    const DsProFlashMlaV4PrefillLayout *layout, const DsProFlashMlaV4PrefillBuffers *buffers,
    int32_t device, void *raw_stream, char *error, size_t error_bytes) {
    return sparse_prefill(layout, buffers, device, raw_stream, nullptr, nullptr, error, error_bytes);
}

extern "C" int ds_pro_flashmla_v4_sparse_prefill_borrowed(
    const DsProFlashMlaV4PrefillLayout *layout, const DsProFlashMlaV4PrefillBuffers *buffers,
    int32_t device, void *raw_stream, void **output, void **retained,
    char *error, size_t error_bytes) {
    if (!output || !retained) {
        return report(DS_PRO_FLASHMLA_V4_INVALID, error, error_bytes,
                      "Borrowed FlashMLA sparse prefill requires output and retention slots");
    }
    *output = nullptr;
    *retained = nullptr;
    return sparse_prefill(layout, buffers, device, raw_stream, output, retained, error, error_bytes);
}

extern "C" void ds_pro_flashmla_v4_sparse_prefill_release(void *retained) {
    delete static_cast<BorrowedWork *>(retained);
}

#ifdef IG_PRO_FLASHMLA_V4_LONG
extern "C" int ds_pro_flashmla_v4_long_sparse_prefill(
    const DsProFlashMlaV4PrefillLayout *layout, const DsProFlashMlaV4PrefillBuffers *buffers,
    int32_t device, void *raw_stream, void **output, void **retained,
    char *error, size_t error_bytes) {
    if ((output == nullptr) != (retained == nullptr)) {
        return report(DS_PRO_FLASHMLA_V4_INVALID, error, error_bytes,
                      "Long FlashMLA sparse prefill takes both output slots or neither");
    }
    if (buffers && (buffers->max_logits_f32.ptr || buffers->max_logits_f32.bytes ||
                    buffers->lse_f32.ptr || buffers->lse_f32.bytes)) {
        return report(DS_PRO_FLASHMLA_V4_INVALID, error, error_bytes,
                      "Long FlashMLA sparse prefill without statistics takes no statistics spans");
    }
    if (output) {
        *output = nullptr;
        *retained = nullptr;
    }
    return sparse_prefill(layout, buffers, device, raw_stream, output, retained, error, error_bytes,
                          false);
}
#endif

namespace {

struct MegaWork {
    std::vector<c10::IValue> stack;
    std::array<at::Tensor, 2> outputs;
};

}  // namespace

extern "C" int ds_pro_flashmla_v4_mega_available(void) {
    const std::lock_guard<std::mutex> lock(prefill_mutex);
    return mega_operator.has_value() ? 1 : 0;
}

// R3 9.25: q in the permuted layout ([token][32 segments][128 heads][16]),
// positions int32 [Q], cos_sin FP32 [cos_sin_rows, 64] (32 cos then 32 sin).
// On success *fp8 points at [Q, groups, 4096] E4M3 and *sf at the packed
// UE8M0 scales [groups][32][align4(Q)] int32 (DeepGEMM's TMA-aligned
// MN-major layout); *retained keeps both alive until
// ds_pro_flashmla_v4_mega_prefill_release.
extern "C" int ds_pro_flashmla_v4_mega_prefill_borrowed(
    const DsProFlashMlaV4PrefillLayout *layout, const DsProFlashMlaV4PrefillBuffers *buffers,
    const DsProFlashMlaV4MegaInputs *mega, int32_t device, void *raw_stream,
    void **fp8, void **sf, void **retained, char *error, size_t error_bytes) {
    if (!fp8 || !sf || !retained || !mega) {
        return report(DS_PRO_FLASHMLA_V4_INVALID, error, error_bytes,
                      "FlashMLA mega prefill requires inputs and output slots");
    }
    *fp8 = *sf = *retained = nullptr;
    const int valid = ds_pro_flashmla_v4_prefill_validate(layout, buffers, error, error_bytes);
    if (valid != DS_PRO_FLASHMLA_V4_OK) {
        return valid;
    }
    const auto &l = *layout;
    const auto &b = *buffers;
    const auto &m = *mega;
    if (m.abi_version != 1 || m.struct_bytes != sizeof(m) || m.groups != 16 ||
        m.cos_sin_rows == 0 || !m.positions_i32.ptr || m.positions_i32.bytes < uint64_t{l.query_rows} * 4 ||
        !m.cos_sin_f32.ptr || m.cos_sin_f32.bytes < uint64_t{m.cos_sin_rows} * 64 * 4 ||
        b.max_logits_f32.ptr || b.lse_f32.ptr) {
        return report(DS_PRO_FLASHMLA_V4_INVALID, error, error_bytes,
                      "FlashMLA mega prefill inputs differ");
    }
    if (device < 0 || device > 7 || !raw_stream || (reinterpret_cast<uintptr_t>(raw_stream) & 1)) {
        return report(DS_PRO_FLASHMLA_V4_INVALID, error, error_bytes,
                      "FlashMLA mega prefill requires an explicit borrowed owner stream");
    }
    const auto stream = static_cast<cudaStream_t>(raw_stream);
    std::unique_ptr<MegaWork> work;
    bool submitted = false;
    const auto fail = [&](const char *message) {
        if (submitted && cudaStreamSynchronize(stream) != cudaSuccess) {
            work.release();
            return report(DS_PRO_FLASHMLA_V4_WORK_UNCERTAIN, error, error_bytes, message);
        }
        return report(DS_PRO_FLASHMLA_V4_RUNTIME, error, error_bytes, message);
    };
    try {
        std::optional<c10::OperatorHandle> op;
        {
            const std::lock_guard<std::mutex> lock(prefill_mutex);
            op = mega_operator;
        }
        if (!op) {
            return report(DS_PRO_FLASHMLA_V4_RUNTIME, error, error_bytes,
                          "The verified FlashMLA legacy library has no matching mega prefill operator");
        }
        int current = -1;
        int stream_device = -1;
        cuda_check(cudaGetDevice(&current), "cudaGetDevice");
        cuda_check(cudaStreamGetDevice(stream, &stream_device), "cudaStreamGetDevice");
        if (current != device || stream_device != device) {
            return report(DS_PRO_FLASHMLA_V4_INVALID, error, error_bytes,
                          "FlashMLA mega prefill stream and current device differ");
        }
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        cuda_check(cudaStreamIsCapturing(stream, &capture), "cudaStreamIsCapturing");
        if (capture != cudaStreamCaptureStatusNone) {
            return report(DS_PRO_FLASHMLA_V4_INVALID, error, error_bytes,
                          "FlashMLA mega prefill requires a stream outside graph capture");
        }
        const std::array<DsProFlashMlaV4DeviceSpan, 7> spans{{
            b.q_bf16, b.kv_bf16, b.indices_i32, b.lengths_i32, b.attn_sink_f32,
            m.positions_i32, m.cos_sin_f32,
        }};
        for (const auto span : spans) {
            check_span(span, device);
        }
        const auto index = static_cast<c10::DeviceIndex>(device);
        const c10::cuda::CUDAStreamGuard guard(c10::cuda::getStreamFromExternal(stream, index));
        if (c10::cuda::getCurrentCUDAStream(index).stream() != stream) {
            throw std::runtime_error("Torch did not retain the borrowed mega prefill stream");
        }
        const c10::Device owner(c10::DeviceType::CUDA, index);
        const int64_t queries = l.query_rows;
        const int64_t groups = m.groups;
        work = std::make_unique<MegaWork>();
        auto &stack = work->stack;
        stack.reserve(18);
        stack.emplace_back(view(b.q_bf16, {queries, 128, 512}, at::kBFloat16, owner));
        stack.emplace_back(view(b.kv_bf16, {l.kv_rows, 1, 512}, at::kBFloat16, owner));
        stack.emplace_back(view(b.indices_i32, {queries, 1, l.index_width}, at::kInt, owner));
        stack.emplace_back(l.softmax_scale);
        stack.emplace_back(int64_t{512});
        stack.emplace_back(view(b.attn_sink_f32, {128}, at::kFloat, owner));
        stack.emplace_back(view(b.lengths_i32, {queries}, at::kInt, owner));
        stack.emplace_back(true);  // enable_q_norm: V4-Pro head RMSNorm without weight
        stack.emplace_back(static_cast<double>(m.rms_norm_eps));
        stack.emplace_back(view(m.positions_i32, {queries}, at::kInt, owner));
        stack.emplace_back(false);  // is_rope_neox_style
        stack.emplace_back(int64_t{64});
        stack.emplace_back(view(m.cos_sin_f32, {int64_t{m.cos_sin_rows}, 64}, at::kFloat, owner));
        stack.emplace_back(groups);
        stack.emplace_back(int64_t{32});
        stack.emplace_back(true);
        stack.emplace_back(true);
        stack.emplace_back(true);
        submitted = true;
        op->callBoxed(&stack);
        if (stack.size() != 1 || !stack[0].isTensorList()) {
            throw std::runtime_error("FlashMLA mega prefill returned the wrong boxed result");
        }
        const auto result = stack[0].toTensorList();
        if (result.size() != 4) {
            throw std::runtime_error("FlashMLA mega prefill returned the wrong output count");
        }
        const at::Tensor out = result.get(0);
        const at::Tensor scale = result.get(1);
        const int64_t aligned = (queries + 3) / 4 * 4;
        if (!out.is_cuda() || out.get_device() != device || out.scalar_type() != c10::ScalarType::Float8_e4m3fn ||
            !out.sizes().equals({queries, groups, 4096}) || !out.is_contiguous()) {
            throw std::runtime_error("FlashMLA mega prefill FP8 output differs");
        }
        if (!scale.is_cuda() || scale.get_device() != device || scale.scalar_type() != at::kInt ||
            !scale.sizes().equals({queries, groups, 32}) ||
            !scale.strides().equals({1, 32 * aligned, aligned})) {
            throw std::runtime_error("FlashMLA mega prefill scale layout differs");
        }
        work->outputs = {out, scale};
        const auto drained = ig_pro_flashmla_v4_async()
            ? cudaPeekAtLastError() : cudaStreamSynchronize(stream);
        if (drained != cudaSuccess) {
            work.release();
            return report(DS_PRO_FLASHMLA_V4_WORK_UNCERTAIN, error, error_bytes,
                          cudaGetErrorString(drained));
        }
        *fp8 = out.data_ptr();
        *sf = scale.data_ptr();
        *retained = work.release();
        return report(DS_PRO_FLASHMLA_V4_OK, error, error_bytes, "");
    } catch (const std::exception &exc) {
        return fail(exc.what());
    } catch (...) {
        return fail("Unknown FlashMLA mega prefill launch error");
    }
}

extern "C" void ds_pro_flashmla_v4_mega_prefill_release(void *retained) {
    delete static_cast<MegaWork *>(retained);
}
