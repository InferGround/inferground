#include <assert.h>
#include <stdio.h>
#include <string.h>
#include <pthread.h>
#include "repack.c"

static const CUfunction reset_kernel = (CUfunction)(uintptr_t)64;
static const CUfunction expand_kernel = (CUfunction)(uintptr_t)16;
static const CUstream expected_stream = (CUstream)(uintptr_t)48;
static CUresult load_result = CUDA_SUCCESS;
static CUresult reset_result = CUDA_SUCCESS;
static CUresult expand_result = CUDA_SUCCESS;
static char order[32];
static unsigned count;

static void event(char value) {
    assert(count + 1 < sizeof(order));
    order[count++] = value;
    order[count] = 0;
}

CUresult CUDAAPI cuFuncLoad(CUfunction kernel) {
    assert(kernel == reset_kernel);
    return load_result;
}

CUresult CUDAAPI cuMemsetD32Async(CUdeviceptr dest, unsigned value, size_t width, CUstream stream) {
    assert(dest == 8 && value == 0 && width == 1 && stream == expected_stream);
    event('F');
    return CUDA_SUCCESS;
}

CUresult CUDAAPI cuLaunchKernel(CUfunction kernel, unsigned gx, unsigned gy, unsigned gz,
    unsigned bx, unsigned by, unsigned bz, unsigned shared, CUstream stream, void **args, void **extra) {
    assert(stream == expected_stream && !shared && !extra);
    if (kernel == reset_kernel) {
        assert(gx == 1 && gy == 1 && gz == 1 && bx == 32 && by == 1 && bz == 1);
        assert(*(CUdeviceptr *)args[0] == 8);
        event('R');
        return reset_result;
    }
    assert(kernel == expand_kernel);
    assert(gx == 32 && gy == 64 && gz == 1 && bx == 128 && by == 1 && bz == 1);
    assert(*(CUdeviceptr *)args[0] == 1 && *(CUdeviceptr *)args[1] == 2);
    assert(*(int32_t *)args[2] == 6144 && *(CUdeviceptr *)args[3] == 3);
    assert(*(int32_t *)args[4] == 12288 && *(CUdeviceptr *)args[5] == 4);
    assert(*(int32_t *)args[6] == 6144 && *(CUdeviceptr *)args[7] == 5);
    assert(*(CUdeviceptr *)args[8] == 6 && *(CUdeviceptr *)args[9] == 8);
    assert(!*(CUdeviceptr *)args[10] && !*(CUdeviceptr *)args[11]);
    event('E');
    return expand_result;
}

static CUresult launch(int check) {
    return r7_moe_expand(expand_kernel, expected_stream, 1, 2, 3, 4, 5, 6, 8, check);
}

static void expect(const char *value) {
    assert(strcmp(order, value) == 0);
    count = 0;
    order[0] = 0;
}

static void *foreign_owner(void *unused) {
    (void)unused;
    assert(launch(1) == CUDA_ERROR_NOT_INITIALIZED);
    return NULL;
}

int main(void) {
    assert(r7_moe_expand(expand_kernel, NULL, 1, 2, 3, 4, 5, 6, 8, 1) == CUDA_ERROR_INVALID_VALUE);
    assert(launch(1) == CUDA_ERROR_NOT_INITIALIZED);
    expect("");
    load_result = CUDA_ERROR_INVALID_CONTEXT;
    assert(r7_moe_bind_status_reset(reset_kernel) == load_result);
    assert(launch(1) == CUDA_ERROR_NOT_INITIALIZED);
    expect("");
    load_result = CUDA_SUCCESS;
    assert(r7_moe_bind_status_reset(reset_kernel) == CUDA_SUCCESS);
    assert(launch(1) == CUDA_SUCCESS);
    expect("RE");
    pthread_t owner;
    assert(pthread_create(&owner, NULL, foreign_owner, NULL) == 0);
    assert(pthread_join(owner, NULL) == 0);
    expect("");
    reset_result = CUDA_ERROR_LAUNCH_FAILED;
    assert(launch(1) == reset_result);
    expect("R");
    reset_result = CUDA_SUCCESS;
    expand_result = CUDA_ERROR_INVALID_HANDLE;
    assert(launch(1) == expand_result);
    expect("RE");
    expand_result = CUDA_SUCCESS;
    assert(launch(0) == CUDA_SUCCESS);
    expect("E");
    assert(launch(2) == CUDA_ERROR_INVALID_VALUE);
    expect("");
    assert(r5_moe_expand(expand_kernel, expected_stream, 1, 2, 3, 4, 5, 6, 8, 1) == CUDA_SUCCESS);
    expect("FE");
    assert(r7_moe_bind_status_reset(NULL) == CUDA_ERROR_INVALID_VALUE);
    assert(launch(1) == CUDA_ERROR_NOT_INITIALIZED);
    expect("");
    puts("R7_MOE_STATUS_RESET_ABI_PASS bound_stream=true thread_local=true legacy=true unbound_rejected=true failures_preserved=true");
}
