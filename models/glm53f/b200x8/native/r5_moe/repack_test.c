#include <assert.h>
#include <stdio.h>
#include "repack.c"

static const CUfunction expand = (CUfunction)(uintptr_t)16;
static const CUfunction compact = (CUfunction)(uintptr_t)32;
static const CUstream expected_stream = (CUstream)(uintptr_t)48;
static int launches;
static int fills;

CUresult CUDAAPI cuFuncLoad(CUfunction function) {
    assert(function);
    return CUDA_SUCCESS;
}

CUresult CUDAAPI cuMemsetD32Async(CUdeviceptr dest, unsigned value, size_t count, CUstream stream) {
    assert(dest == 8 && !value && count == 1 && stream == expected_stream);
    ++fills;
    return CUDA_SUCCESS;
}

CUresult CUDAAPI cuLaunchKernel(CUfunction function, unsigned gx, unsigned gy, unsigned gz,
                                unsigned bx, unsigned by, unsigned bz, unsigned shared,
                                CUstream stream, void **args, void **extra) {
    assert(gx == 32 && gy == 64 && gz == 1 && bx == 128 && by == 1 && bz == 1);
    assert(!shared && stream == expected_stream && !extra);
    assert(*(CUdeviceptr *)args[0] == 1 && *(CUdeviceptr *)args[1] == 2);
    assert(*(int32_t *)args[2] == 6144 && *(CUdeviceptr *)args[3] == 3);
    if (function == expand) {
        assert(*(int32_t *)args[4] == 12288 && *(CUdeviceptr *)args[5] == 4);
        assert(*(int32_t *)args[6] == 6144 && *(CUdeviceptr *)args[7] == 5);
        assert(*(CUdeviceptr *)args[8] == 6 && *(CUdeviceptr *)args[9] == 8);
        assert(!*(CUdeviceptr *)args[10] && !*(CUdeviceptr *)args[11]);
    } else {
        assert(function == compact && *(int32_t *)args[4] == 6144);
        assert(*(CUdeviceptr *)args[5] == 4);
        assert(!*(CUdeviceptr *)args[6] && !*(CUdeviceptr *)args[7]);
    }
    ++launches;
    return CUDA_SUCCESS;
}

int main(void) {
    assert(r5_moe_expand(expand, expected_stream, 1, 2, 3, 4, 5, 6, 8, 1) == CUDA_SUCCESS);
    assert(r5_moe_expand(expand, expected_stream, 1, 2, 3, 4, 5, 6, 8, 0) == CUDA_SUCCESS);
    assert(r5_moe_compact(compact, expected_stream, 1, 2, 3, 4) == CUDA_SUCCESS);
    assert(r5_moe_compact(compact, NULL, 1, 2, 3, 4) == CUDA_ERROR_INVALID_VALUE);
    assert(launches == 3 && fills == 1);
    puts("R5_NATIVE_TRITON_REPACK_ABI PASS");
}
