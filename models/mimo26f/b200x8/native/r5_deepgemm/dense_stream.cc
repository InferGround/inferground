#include <cstdint>
#include "current_stream.h"
#include "tvm_ffi_c_api.h"

using SetStream = int (*)(int32_t, int32_t, void *, void **);

extern "C" int r5_deepgemm_quant_dense(TVMFFISafeCallType quant, TVMFFISafeCallType gemm,
                                      SetStream set_stream, void *stream, void *const ptrs[6],
                                      int rank, int64_t m, int64_t n, int64_t k);

extern "C" int r5_deepgemm_quant_dense_on_stream(
    TVMFFISafeCallType quant, TVMFFISafeCallType gemm, SetStream set_stream,
    cudaStream_t stream, void *const ptrs[6], int rank, int64_t m, int64_t n, int64_t k) {
    // DeepGEMM resolves the C10 stream, while the quantizer resolves the TVM stream.
    return r5_with_c10_stream(rank, stream, [&] {
        return r5_deepgemm_quant_dense(quant, gemm, set_stream, stream, ptrs, rank, m, n, k);
    });
}
