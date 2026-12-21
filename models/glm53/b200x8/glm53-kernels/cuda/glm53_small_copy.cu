// A small copy between pinned host memory and the device, done by a kernel instead of a copy engine.
//
// After SGLang's `copy_to_gpu_no_ce` (python/sglang/kernels/aot/csrc/elementwise/copy.cu, v0.5.22),
// which writes a short integer list to the device from kernel parameters so that the upload does not
// queue on a copy engine. Here the kernel reads (or writes) the pinned bytes themselves: any length,
// both directions, and a captured launch reads what the host staged before each replay.
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
namespace {
template <typename T>
__global__ void glm53_small_copy_kernel(T* dst, const T* src, uint32_t count) {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) dst[i] = src[i];
}
template <typename T>
void launch(void* dst, const void* src, uint32_t count, uint32_t blocks, uint32_t threads, cudaStream_t stream) {
    glm53_small_copy_kernel<T><<<blocks, threads, 0, stream>>>(static_cast<T*>(dst), static_cast<const T*>(src), count);
}
}
// Returns the CUDA error code (peeked, so the caller can name it); `unit` is the width in bytes of the `count` elements.
extern "C" int glm53_small_copy(void* dst, const void* src, uint32_t count, uint32_t unit, uint32_t blocks,
                                uint32_t threads, void* stream) {
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    switch (unit) {
        case 8: launch<uint64_t>(dst, src, count, blocks, threads, s); break;
        case 4: launch<uint32_t>(dst, src, count, blocks, threads, s); break;
        case 1: launch<uint8_t>(dst, src, count, blocks, threads, s); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaPeekAtLastError();
}
