#include <assert.h>
#include "topk.c"

static int expected_rows, expected_padded, expected_scaled, calls;
CUresult CUDAAPI cuLaunchKernelEx(const CUlaunchConfig *config, CUfunction kernel,
                                 void **params, void **extra) {
    const int variant = (expected_rows == 1) * 4 + expected_padded * 2 + expected_scaled;
    assert(kernel == (CUfunction)(uintptr_t)(variant+1) && !extra);
    assert(config->gridDimX == (unsigned)expected_rows && config->blockDimX == 32);
    assert(config->sharedMemBytes == SHARED_BYTES && config->numAttrs == 1);
    assert(config->attrs[0].id == CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION);
    assert(config->attrs[0].value.programmaticStreamSerializationAllowed == 1);
    if (expected_rows != 1) assert(*(int *)params[5+expected_padded] == expected_rows);
    ++calls;
    return CUDA_SUCCESS;
}
int main(void) {
    struct router_topk owner = {0};
    for (int i=0;i<VARIANTS;++i) owner.kernel[i]=(CUfunction)(uintptr_t)(i+1);
    CUstream stream = (CUstream)(uintptr_t)256;
    void *aligned = (void *)(uintptr_t)4096;
    const int rows[] = {1,3,IG_MIMO26F_CAPACITY_ROWS};
    assert(r5_topk_capacity_rows() == IG_MIMO26F_CAPACITY_ROWS);
    for (unsigned i=0;i<sizeof(rows)/sizeof(rows[0]);++i)
        for (int padded=0;padded<2;++padded)
            for (int scaled=0;scaled<2;++scaled) {
                expected_rows=rows[i];expected_padded=padded;expected_scaled=scaled;
                assert(r5_router_topk_run(&owner,stream,aligned,aligned,padded?aligned:NULL,
                                         aligned,aligned,rows[i],scaled,2.5f) == CUDA_SUCCESS);
            }
    assert(calls == 12);
    assert(r5_router_topk_run(&owner,stream,aligned,aligned,NULL,aligned,aligned,
                             IG_MIMO26F_CAPACITY_ROWS+1,0,2.5f) == CUDA_ERROR_INVALID_VALUE);
    assert(r5_router_topk_run(&owner,stream,(void *)(uintptr_t)4097,aligned,NULL,
                             aligned,aligned,1,0,2.5f) == CUDA_ERROR_INVALID_VALUE);
    assert(calls == 12);
}
