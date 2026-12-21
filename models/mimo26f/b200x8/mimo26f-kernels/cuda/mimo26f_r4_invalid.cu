/*
 * SPDX-License-Identifier: Apache-2.0
 * Adapted from NVIDIA/TensorRT-LLM b7d6e624d1d5d297bbea8d6f4d383ca6e2d46711,
 * cpp/tensorrt_llm/runtime/utils/debugUtils.cu, lines 35-64 and 84-89.
 * Copyright (c) 2022-2026, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * Measurement-only wrapper: fixed F32, explicit stream, bounded size, reset flag.
 */
#include <cub/cub.cuh>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace {
template <typename T, int blockSize>
__global__ void checkTensorInvalidKernel(T const* data, std::size_t size, int* foundInvalid) {
    auto tidx = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t found = 0;
    for (auto idx = tidx; idx < size; idx += blockDim.x * gridDim.x) {
        auto value = static_cast<float>(data[idx]);
        if (isnan(value) || isinf(value)) {
            found = 1;
            break;
        }
    }
    typedef cub::BlockReduce<int32_t, blockSize> BlockReduceT;
    __shared__ typename BlockReduceT::TempStorage tempStorage;
    int blockFound = BlockReduceT(tempStorage).Reduce(found, cuda::maximum());
    if (threadIdx.x == 0) {
        atomicCAS(foundInvalid, 0, blockFound);
    }
}
}

extern "C" int mimo26f_r4_invalid(cudaStream_t stream, const float* data, std::size_t size,
                                int* foundInvalid) {
    constexpr uint32_t threads = 256;
    constexpr std::size_t max_elements = 4096u * 6144u;
    if (foundInvalid == nullptr || reinterpret_cast<std::uintptr_t>(foundInvalid) % alignof(int) ||
        size > max_elements || (size && (data == nullptr ||
        reinterpret_cast<std::uintptr_t>(data) % alignof(float)))) {
        return 0;
    }
    if (cudaMemsetAsync(foundInvalid, 0, sizeof(int), stream) != cudaSuccess) {
        return 0;
    }
    if (size) {
        checkTensorInvalidKernel<float, threads>
            <<<(size + threads - 1) / threads, threads, 0, stream>>>(data, size, foundInvalid);
    }
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}
