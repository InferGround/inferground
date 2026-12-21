// Single-word specialization of the mature CUDA constant-fill operation.
#include <stdint.h>

extern "C" __global__ void mimo26f_r7_zero_u32(uint32_t *value) {
    const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index == 0) *value = 0;
}
