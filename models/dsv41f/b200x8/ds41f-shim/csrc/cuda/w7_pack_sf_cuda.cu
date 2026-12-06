/* w7_pack_sf_cuda.cu - the device body of the row-major ue8m0 -> packed-word
 * scale-table pack (ABI entry d41f_pack_sf_ue8m0, contract in d41f_abi_lib.h).
 *
 * Why it exists: the fused normalisation (`d41f_norm`) emits its block
 * scales as one ue8m0 byte per 32-value K block, row-major. The block GEMM's
 * packed entry (`d41f_gemm_fp8_block_packed`) takes the vendor's TMA-aligned
 * MN-major int32 word table instead: word w of token t holds the four bytes of
 * K blocks 4w..4w+3, little group first, at element `w * align_up(rows, 4) + t`.
 * This file performs that layout change on the device, so the table never
 * crosses the bus.
 *
 * The arithmetic is a copy, not a conversion: four adjacent ue8m0 bytes are one
 * little-endian word, and the words are placed at the vendor's stride. The host
 * reference in d41f_lib_ops.cpp builds the same words with the same shift order,
 * so the two paths are byte-equal by construction and the shim's tests compare
 * bytes. The equivalence with the f32 path (expand, then let DeepGEMM pack) is
 * `pack(expand(b)) == b` for every byte the vendor accepts; the header states
 * the relation.
 *
 * One launch per call, on the caller's stream, so the pack is ordered between
 * the norm that wrote the bytes and the GEMM that reads the words.
 */

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>

#include "d41f_abi.h"
#include "d41f_abi_lib.h"
#include "d41f_internal.h"

namespace {

/* One thread per (token, word): read the four bytes of the word from the
 * row-major source, write the word at the MN-major destination element. The
 * source stride is the norm's row stride (`words * 4`), carried explicitly so
 * the kernel does not assume the descriptor's dense form beyond what the gate
 * checked. */
__global__ void pack_u8_words_kernel(const uint8_t *src, uint32_t *dst, int64_t rows,
                                     int64_t words, int64_t src_row_stride,
                                     int64_t dst_word_stride) {
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = rows * words;
    if (index >= total) {
        return;
    }
    // MN-fastest iteration: consecutive threads write consecutive destination
    // elements (t = index % rows), which is the whole span the GEMM reads.
    const int64_t t = index % rows;
    const int64_t w = index / rows;
    const uint8_t *group = src + t * src_row_stride + w * 4;
    const uint32_t word = static_cast<uint32_t>(group[0]) |
                          (static_cast<uint32_t>(group[1]) << 8u) |
                          (static_cast<uint32_t>(group[2]) << 16u) |
                          (static_cast<uint32_t>(group[3]) << 24u);
    dst[t + w * dst_word_stride] = word;
}

int set_cuda_error(const char *where, cudaError_t code) {
    char message[256];
    std::snprintf(message, sizeof(message), "sf pack: %s failed: %s (%d)", where,
                  cudaGetErrorString(code), static_cast<int>(code));
    d41f_internal_set_error(message);
    return D41F_ERR_BACKEND;
}

}  // namespace

extern "C" int32_t d41f_pack_sf_ue8m0(const d41f_tensor *src, d41f_tensor *dst, void *stream) {
    int64_t rows = 0;
    int64_t words = 0;
    const int32_t status = d41f_int_sf_pack_validate(src, dst, &rows, &words);
    if (status != D41F_OK) {
        return status;
    }
    const int64_t total = rows * words;
    if (total == 0) {
        return D41F_OK;
    }
    auto stream_handle = reinterpret_cast<cudaStream_t>(stream);
    constexpr int kThreads = 256;
    const int64_t blocks = (total + kThreads - 1) / kThreads;
    if (blocks > 0x7fffffffLL) {
        char message[128];
        std::snprintf(message, sizeof(message), "sf pack: %lld words exceed the launch grid",
                      static_cast<long long>(total));
        d41f_internal_set_error(message);
        return D41F_ERR_SHAPE;
    }
    pack_u8_words_kernel<<<static_cast<unsigned>(blocks), kThreads, 0, stream_handle>>>(
        static_cast<const uint8_t *>(src->data), static_cast<uint32_t *>(dst->data), rows, words,
        src->stride[0], dst->stride[1]);
    const cudaError_t launched = cudaGetLastError();
    if (launched != cudaSuccess) {
        return set_cuda_error("launch", launched);
    }
    return D41F_OK;
}
