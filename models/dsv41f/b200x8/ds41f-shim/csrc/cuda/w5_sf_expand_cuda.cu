/* w5_sf_expand_cuda.cu - the device body of the ue8m0 -> f32 scale-table
 * expansion (ABI entry d41f_expand_sf_ue8m0, contract in d41f_abi_lib.h).
 *
 * Why it exists: the block GEMM takes `sfa` as a row-major f32 table of
 * exact powers of two, while the norm and the einsum emit the packed
 * ue8m0 byte form the reference's own kernels consume. The drivers used to read
 * the bytes back, expand them on the host and upload the f32 table; this file
 * performs the same expansion on the device so the table never crosses the bus.
 *
 * The arithmetic is a bit expansion, not a conversion:
 *   byte 0x00        -> bits 0x00400000 (2^-127, the one subnormal power)
 *   bytes 0x01..0xfe -> bits b << 23     (2^(b-127), exact)
 *   byte 0xff        -> bits 0x7fc00000  (the port's f32::NAN sentinel)
 * The host reference in d41f_lib_ops.cpp builds the same bits, so the two paths
 * are byte-equal by construction; the shim's tests compare bytes.
 *
 * Two source layouts, both validated by the shared gate before any launch:
 *   * u8  [rows, 4*words] contiguous - the fused normalisation's row-major table;
 *   * i32 [rows, words] with element strides - the einsum's column-major packed
 *     table, four bytes per word, one word per four consecutive K blocks.
 *
 * One launch per call, on the caller's stream, so the expansion is ordered
 * between the producer that wrote the scales and the GEMM that reads the table.
 */

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>

#include "d41f_abi.h"
#include "d41f_abi_lib.h"
#include "d41f_internal.h"

extern "C" int32_t d41f_int_sf_expand_validate(const d41f_tensor *src, const d41f_tensor *dst,
                                               int64_t *rows, int64_t *words);

namespace {

__device__ __forceinline__ uint32_t ue8m0_byte_to_f32_bits(uint8_t byte) {
    if (byte == 0xffu) {
        return 0x7fc00000u;
    }
    if (byte == 0u) {
        return 0x00400000u;
    }
    return static_cast<uint32_t>(byte) << 23;
}

__global__ void expand_u8_kernel(const uint8_t *src, uint32_t *dst, int64_t total) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < total) {
        dst[i] = ue8m0_byte_to_f32_bits(src[i]);
    }
}

__global__ void expand_i32_kernel(const uint32_t *src, uint32_t *dst, int64_t rows, int64_t words,
                                  int64_t stride0, int64_t stride1) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = rows * words;
    if (i >= total) {
        return;
    }
    const int64_t t = i / words;
    const int64_t w = i - t * words;
    const uint32_t word = src[t * stride0 + w * stride1];
    for (int j = 0; j < 4; ++j) {
        dst[i * 4 + j] = ue8m0_byte_to_f32_bits(static_cast<uint8_t>((word >> (8 * j)) & 0xffu));
    }
}

int set_cuda_error(const char *where, cudaError_t code) {
    char message[256];
    std::snprintf(message, sizeof(message), "sf expand: %s failed: %s (%d)", where,
                  cudaGetErrorString(code), static_cast<int>(code));
    d41f_internal_set_error(message);
    return D41F_ERR_BACKEND;
}

}  // namespace

extern "C" int32_t d41f_expand_sf_ue8m0(const d41f_tensor *src, d41f_tensor *dst, void *stream) {
    int64_t rows = 0;
    int64_t words = 0;
    const int32_t status = d41f_int_sf_expand_validate(src, dst, &rows, &words);
    if (status != D41F_OK) {
        return status;
    }
    const int64_t total = rows * words * 4;
    if (total == 0) {
        return D41F_OK;
    }
    auto stream_handle = reinterpret_cast<cudaStream_t>(stream);
    constexpr int kThreads = 256;
    const int64_t blocks = (total + kThreads - 1) / kThreads;
    if (blocks > 0x7fffffffLL) {
        char message[128];
        std::snprintf(message, sizeof(message), "sf expand: %lld elements exceed the launch grid",
                      static_cast<long long>(total));
        d41f_internal_set_error(message);
        return D41F_ERR_SHAPE;
    }
    if (src->dtype == D41F_DTYPE_U8) {
        expand_u8_kernel<<<static_cast<unsigned>(blocks), kThreads, 0, stream_handle>>>(
            static_cast<const uint8_t *>(src->data), static_cast<uint32_t *>(dst->data), total);
    } else {
        expand_i32_kernel<<<static_cast<unsigned>(blocks), kThreads, 0, stream_handle>>>(
            static_cast<const uint32_t *>(src->data), static_cast<uint32_t *>(dst->data), rows,
            words, src->stride[0], src->stride[1]);
    }
    const cudaError_t launched = cudaGetLastError();
    if (launched != cudaSuccess) {
        return set_cuda_error("launch", launched);
    }
    return D41F_OK;
}
