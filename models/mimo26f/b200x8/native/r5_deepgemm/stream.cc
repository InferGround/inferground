#include <cstdint>
#include <cuda_runtime_api.h>
#include <c10/cuda/CUDAStream.h>
#include "tvm_ffi_c_api.h"

extern "C" int r5_deepgemm_masked(TVMFFISafeCallType call, void *const pointers[6],
                                  int device, int64_t m, int64_t n, int64_t k,
                                  int64_t expected_m);

extern "C" int r5_deepgemm_masked_on_stream(
    TVMFFISafeCallType call, void *const pointers[6], int device, int64_t m,
    int64_t n, int64_t k, int64_t expected_m, cudaStream_t stream) {
    if (!call || !pointers || !stream || device < 0 || device >= 8) return 2;
    int actual = -1;
    if (cudaGetDevice(&actual) != cudaSuccess || actual != device) return 3;

    try {
        const auto target = c10::cuda::getStreamFromExternal(stream, device);
        const auto prior = c10::cuda::getCurrentCUDAStream(device);
        c10::cuda::setCurrentCUDAStream(target);
        // The packed call is a C ABI that reports its exception through TVM FFI.
        const int status = r5_deepgemm_masked(call, pointers, device, m, n, k, expected_m);
        c10::cuda::setCurrentCUDAStream(prior);
        return status;
    } catch (...) {
        return 4;
    }
}
