// DFly2 draft glue: two small kernels of the speculative drafter, nothing else (no GEMM, no
// attention). Both are elementwise or pure assembly; their CPU references are
// `hy4f::dfly_glue::{gated_add_bf16_reference, index_rows_reference}` (bit for bit).
//
// 1. Slot-0 fusion's gated add: out = e + gate * f on BF16 tensors with a per-channel gate,
//    the reference model's `anchors + self.gate * fused` (vLLM hy_v4 dfly.py, HYV4DFlyFusion):
//    PyTorch computes each BF16 op in F32 and rounds to BF16, so the product is rounded before
//    the add.
// 2. Draft index rows: per draft row and draft layer, the sparse attention index row the FP8
//    sparse MLA reads: the snapshot of the target layer's top-k slots (its first `hist`
//    entries), then the physical slots of the row's causal block, then -1. The reference
//    (vLLM dfly_inputs.py, _build_dfly_reuse_indices_kernel) builds the same row from
//    logical positions; here the slots are already physical and the valid entries are
//    packed to the front, the layout the trtllm-gen sparse kernel reads (its first
//    `seq_len` entries).
//
// Built without --use_fast_math (build.rs FASTMATH_OFF_TUS): no denormal flushing, so the
// gated add matches its CPU reference bit for bit.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace {
constexpr uint32_t kSnapshotWidth = 2048;
constexpr int32_t kMaxBlock = 8;

__global__ void hy4f_dfly_gated_add_kernel(const __nv_bfloat16* e, const __nv_bfloat16* gate,
    const __nv_bfloat16* f, __nv_bfloat16* out, uint32_t rows, uint32_t width) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    for (uint32_t c = threadIdx.x; c < width; c += blockDim.x) {
        const size_t i = size_t(row) * width + c;
        const __nv_bfloat16 product =
            __float2bfloat16_rn(__fmul_rn(__bfloat162float(gate[c]), __bfloat162float(f[i])));
        out[i] = __float2bfloat16_rn(__fadd_rn(__bfloat162float(e[i]), __bfloat162float(product)));
    }
}

// meta[row] = {snapshot row, history entries, block entries, unused}; slots[row] holds the
// block's physical slots (kMaxBlock per row). A row whose metadata is out of range is all -1.
__global__ void hy4f_dfly_index_rows_kernel(const int32_t* snapshot, uint32_t snapshot_rows,
    const int4* meta, const int32_t* slots, int32_t* out, uint32_t rows, uint32_t width) {
    const uint32_t row = blockIdx.x, layer = blockIdx.y;
    if (row >= rows) return;
    const int4 m = meta[row];
    const int32_t src = m.x, hist = m.y, block = m.z;
    const bool valid = src >= 0 && uint32_t(src) < snapshot_rows && hist >= 0
        && uint32_t(hist) <= kSnapshotWidth && block >= 0 && block <= kMaxBlock
        && uint32_t(hist + block) <= width;
    const int32_t* history = snapshot + (size_t(layer) * snapshot_rows + (valid ? uint32_t(src) : 0u))
        * kSnapshotWidth;
    int32_t* target = out + (size_t(layer) * rows + row) * width;
    for (uint32_t c = threadIdx.x; c < width; c += blockDim.x) {
        int32_t value = -1;
        if (valid) {
            if (int32_t(c) < hist) {
                value = history[c];
            } else if (int32_t(c) - hist < block) {
                value = slots[size_t(row) * kMaxBlock + (c - uint32_t(hist))];
            }
        }
        target[c] = value;
    }
}
}  // namespace

extern "C" int hy4f_dfly_gated_add_bf16(void* raw_stream, const void* e, const void* gate,
    const void* f, void* out, uint32_t rows, uint32_t width) {
    auto stream = static_cast<cudaStream_t>(raw_stream);
    if (!stream || !e || !gate || !f || !out || !rows || rows > 8192 || !width || width > 65536) {
        return 0;
    }
    hy4f_dfly_gated_add_kernel<<<rows, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(e), static_cast<const __nv_bfloat16*>(gate),
        static_cast<const __nv_bfloat16*>(f), static_cast<__nv_bfloat16*>(out), rows, width);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int hy4f_dfly_index_rows(void* raw_stream, const void* snapshot, uint32_t snapshot_rows,
    uint32_t layers, const void* meta, const void* slots, void* out, uint32_t rows, uint32_t width) {
    auto stream = static_cast<cudaStream_t>(raw_stream);
    if (!stream || !snapshot || !meta || !slots || !out || !snapshot_rows || !layers || layers > 64
        || !rows || rows > 8192 || width < uint32_t(kMaxBlock) || width > 16384 || width % 4) {
        return 0;
    }
    hy4f_dfly_index_rows_kernel<<<dim3(rows, layers), 256, 0, stream>>>(
        static_cast<const int32_t*>(snapshot), snapshot_rows, static_cast<const int4*>(meta),
        static_cast<const int32_t*>(slots), static_cast<int32_t*>(out), rows, width);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}
