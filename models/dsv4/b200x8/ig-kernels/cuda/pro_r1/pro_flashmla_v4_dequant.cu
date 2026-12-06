
#include "pro_flashmla_v4_dequant.h"
#include "pro_flashmla_v4_long.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime_api.h>

#include <cstdio>
#include <initializer_list>
#include <limits>

namespace {

constexpr int kNope = 448;
constexpr int kHead = 512;
constexpr int kDataBytes = 576;
constexpr int kScaleBytes = 8;
#ifdef IG_PRO_FLASHMLA_V4_LONG
// Long geometry: one gather of the step's rows, bounded by what the long arena can hold.
constexpr uint32_t kMaxRows = ig_pro_flashmla_v4_long::kWorkspaceRows;
constexpr uint32_t kMaxExtraPages = ig_pro_flashmla_v4_long::kExtraPageCap;
#else
constexpr uint32_t kMaxRows = 32 * (16384 / 4 + 128);
#endif

int report(int status, char *error, size_t bytes, const char *message) {
    if (error && bytes) {
        std::snprintf(error, bytes, "%s", message);
    }
    return status;
}

bool span_ok(DsProFlashMlaV4DeviceSpan span, uint64_t bytes, uintptr_t alignment) {
    const auto address = reinterpret_cast<uintptr_t>(span.ptr);
    return address != 0 && span.bytes == bytes && address % alignment == 0 &&
           bytes <= std::numeric_limits<uintptr_t>::max() - address;
}

bool overlap(DsProFlashMlaV4DeviceSpan a, DsProFlashMlaV4DeviceSpan b) {
    const auto a0 = reinterpret_cast<uintptr_t>(a.ptr);
    const auto b0 = reinterpret_cast<uintptr_t>(b.ptr);
    return a0 < b0 + b.bytes && b0 < a0 + a.bytes;
}

// Source: SGLang 297e54fd105e974cdf401e5b4d20253a22c16f90
// python/sglang/kernels/ops/attention/dsv4/dequant_k_cache.py,
// _dequantize_k_cache_paged_kernel, SHA256 493d43e162c581986c79612562941d7c2001895fce4ddff7a4e709a57098876a.
// Triton 3.8 lowers V4 tl.exp2 to ex2.approx.ftz.f32. Use the same
// instruction so code 0 flushes to zero and code 255 produces infinity.
__device__ __forceinline__ float v4_scale(uint8_t code) {
    const float exponent = static_cast<float>(static_cast<int>(code) - 127);
    float scale;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(scale) : "f"(exponent));
    return scale;
}

// RoPE BF16 storage is copied verbatim.
template <int PageTokens, int PageStride>
__global__ void dequant(const uint8_t *arena, const int32_t *ids, uint16_t *output,
                        uint32_t pages, uint32_t rows, int32_t *bad_id) {
    constexpr int Threads = 128;
    constexpr int RowsPerBlock = 4;
    const uint32_t row = blockIdx.x * RowsPerBlock + threadIdx.x / 32;
    if (row >= rows) {
        return;
    }
    const int32_t id = ids[row];
    const bool valid = id >= 0 && static_cast<uint32_t>(id) < pages * PageTokens;
    if (!valid) {
        if ((threadIdx.x & 31) == 0) {
            atomicExch(bad_id, 1);
        }
        return;
    }
    const uint32_t loc = static_cast<uint32_t>(id);
    const size_t page_base = size_t{loc / PageTokens} * PageStride;
    const uint32_t token = loc % PageTokens;
    const uint8_t *data = arena + page_base + token * kDataBytes;
    const uint8_t *scales = arena + page_base + PageTokens * kDataBytes + token * kScaleBytes;
    const int lane = threadIdx.x % (Threads / RowsPerBlock);
    for (int col = lane; col < kHead; col += Threads / RowsPerBlock) {
        uint16_t bits = 0;
        if (col < kNope) {
            __nv_fp8_e4m3 value;
            value.__x = data[col];
            const float scale = v4_scale(scales[col / 64]);
            bits = __bfloat16_as_ushort(__float2bfloat16_rn(static_cast<float>(value) * scale));
        } else {
            bits = reinterpret_cast<const uint16_t *>(data + kNope)[col - kNope];
        }
        output[size_t{row} * kHead + col] = bits;
    }
}

}  // namespace

extern "C" int ds_pro_flashmla_v4_dequant(
    const DsProFlashMlaV4DequantLayout *layout,
    const DsProFlashMlaV4DequantBuffers *buffers, int32_t device, void *stream,
    char *error, size_t error_bytes) {
    if (!layout || !buffers || device < 0 || device > 7 ||
        !stream || (reinterpret_cast<uintptr_t>(stream) & 1)) {
        return report(DS_PRO_FLASHMLA_V4_INVALID, error, error_bytes, "Invalid packed V4 gather call");
    }
    const auto &l = *layout;
    const auto &b = *buffers;
    const bool sw = l.page_tokens == 256 && l.page_stride_bytes == 149760 && l.pages <= 160;
#ifdef IG_PRO_FLASHMLA_V4_LONG
    const bool c4 = l.page_tokens == 64 && l.page_stride_bytes == 37440 && l.pages <= kMaxExtraPages;
    const bool c128 = l.page_tokens == 2 && l.page_stride_bytes == 1728 && l.pages <= kMaxExtraPages;
#else
    const bool c4 = l.page_tokens == 64 && l.page_stride_bytes == 37440 && l.pages <= 2048;
    const bool c128 = l.page_tokens == 2 && l.page_stride_bytes == 1728 && l.pages <= 2048;
#endif
    if (l.abi_version != 1 || l.struct_bytes != sizeof(l) || l.rows == 0 || l.rows > kMaxRows ||
        l.pages == 0 || (!sw && !c4 && !c128) ||
        !span_ok(b.packed_u8, uint64_t{l.pages} * l.page_stride_bytes, 16) ||
        !span_ok(b.ids_i32, uint64_t{l.rows} * sizeof(int32_t), 4) ||
        !span_ok(b.output_bf16, uint64_t{l.rows} * kHead * sizeof(uint16_t), 16) ||
        !span_ok(b.status_i32, sizeof(int32_t), 4) ||
        overlap(b.status_i32, b.packed_u8) || overlap(b.status_i32, b.ids_i32) ||
        overlap(b.status_i32, b.output_bf16) || overlap(b.packed_u8, b.ids_i32) || overlap(b.packed_u8, b.output_bf16) ||
        overlap(b.ids_i32, b.output_bf16)) {
        return report(DS_PRO_FLASHMLA_V4_INVALID, error, error_bytes,
                      "Packed V4 gather spans or page geometry differ");
    }
    int current = -1;
    int stream_device = -1;
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    cudaError_t status = cudaGetDevice(&current);
    if (status == cudaSuccess) {
        status = cudaStreamGetDevice(cuda_stream, &stream_device);
    }
    if (status != cudaSuccess) {
        return report(DS_PRO_FLASHMLA_V4_RUNTIME, error, error_bytes, cudaGetErrorString(status));
    }
    if (current != device || stream_device != device) {
        return report(DS_PRO_FLASHMLA_V4_INVALID, error, error_bytes,
                      "Packed V4 gather stream and selected device differ");
    }
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    status = cudaStreamIsCapturing(cuda_stream, &capture);
    if (status != cudaSuccess || capture != cudaStreamCaptureStatusNone) {
        return report(DS_PRO_FLASHMLA_V4_INVALID, error, error_bytes,
                      "Packed V4 gather requires an eager stream");
    }
    for (const auto span : {b.packed_u8, b.ids_i32, b.output_bf16, b.status_i32}) {
        cudaPointerAttributes attr{};
        status = cudaPointerGetAttributes(&attr, span.ptr);
        if (status != cudaSuccess || attr.type != cudaMemoryTypeDevice || attr.device != device) {
            return report(DS_PRO_FLASHMLA_V4_INVALID, error, error_bytes,
                          "Packed V4 gather buffer has another CUDA owner");
        }
    }
    auto *bad_id = static_cast<int32_t *>(b.status_i32.ptr);
    // R2 E-3 (`DS_PRO_FLASHMLA_ASYNC=1`): the caller clears the status once per
    // step and reads it after its own drain; gathers then accumulate into it.
    const bool async = ig_pro_flashmla_v4_async();
    if (!async) {
        status = cudaMemsetAsync(bad_id, 0, sizeof(int32_t), cuda_stream);
        if (status != cudaSuccess) {
            return report(DS_PRO_FLASHMLA_V4_RUNTIME, error, error_bytes, cudaGetErrorString(status));
        }
    }
    const auto *arena = static_cast<const uint8_t *>(b.packed_u8.ptr);
    const auto *ids = static_cast<const int32_t *>(b.ids_i32.ptr);
    auto *out = static_cast<uint16_t *>(b.output_bf16.ptr);
    const auto blocks = (l.rows + 3) / 4;
    if (sw) {
        dequant<256, 149760><<<blocks, 128, 0, cuda_stream>>>(arena, ids, out, l.pages, l.rows, bad_id);
    } else if (c4) {
        dequant<64, 37440><<<blocks, 128, 0, cuda_stream>>>(arena, ids, out, l.pages, l.rows, bad_id);
    } else {
        dequant<2, 1728><<<blocks, 128, 0, cuda_stream>>>(arena, ids, out, l.pages, l.rows, bad_id);
    }
    status = cudaPeekAtLastError();
    if (async) {
        return status == cudaSuccess
            ? report(DS_PRO_FLASHMLA_V4_OK, error, error_bytes, "")
            : report(DS_PRO_FLASHMLA_V4_RUNTIME, error, error_bytes, cudaGetErrorString(status));
    }
    const auto drained = cudaStreamSynchronize(cuda_stream);
    if (drained != cudaSuccess) {
        return report(DS_PRO_FLASHMLA_V4_WORK_UNCERTAIN, error, error_bytes, cudaGetErrorString(drained));
    }
    if (status != cudaSuccess) {
        return report(DS_PRO_FLASHMLA_V4_RUNTIME, error, error_bytes, cudaGetErrorString(status));
    }
    int32_t invalid = 0;
    status = cudaMemcpy(&invalid, bad_id, sizeof(invalid), cudaMemcpyDeviceToHost);
    if (status != cudaSuccess) {
        return report(DS_PRO_FLASHMLA_V4_RUNTIME, error, error_bytes, cudaGetErrorString(status));
    }
    return invalid
        ? report(DS_PRO_FLASHMLA_V4_INVALID, error, error_bytes, "Packed V4 gather physical row differs")
        : report(DS_PRO_FLASHMLA_V4_OK, error, error_bytes, "");
}
